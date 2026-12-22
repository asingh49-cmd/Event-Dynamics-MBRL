#!/usr/bin/env python3
"""Read-only data audit for Event-Dynamics-MBRL (see docs/PROJECT_PLAN.md, Section 12, Step 0).

What it does (public APIs only, no accounts, no trading, no money):
  1. Lists Polymarket NFL game events (moneyline + spread markets) for the 2024-2026 seasons.
  2. Matches them to the free nflverse schedule file (closing lines, division flag, results).
  3. Identifies the "standard" spread per game (closest to the sportsbook closing line) and compares
     that rule with the "highest volume" rule.
  4. For a random sample of games, measures price-history and trade-level data density.
  5. Probes API rate limits.

Outputs (small files only):
  docs/audit/games.csv, docs/audit/sample_metrics.csv, docs/audit/summary.json
Raw API responses are cached in data/cache/ (git-ignored).

Usage:  .venv/bin/python scripts/data_audit/audit.py [--sample-per-season 40] [--refresh]
"""
import argparse
import datetime as dt
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "docs" / "audit"

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"
NFLVERSE_GAMES = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"

# Polymarket series ids found by exploration: 1 = generic "nfl" (holds the 2024 season games),
# 10187 = "nfl-2025", 12185 = "nfl-2026".
SERIES = {"nfl (2024 season games)": 1, "nfl-2025": 10187, "nfl-2026": 12185}

ET = ZoneInfo("America/New_York")
SLUG_RE = re.compile(r"^nfl-([a-z]+)-([a-z]+)-(\d{4})-(\d{2})-(\d{2})$")
SPREAD_Q_RE = re.compile(r"^Spread: (.+) \((-?\d+(?:\.\d+)?)\)$")

# Team nickname -> nfldata team code (the Rams are "LA" in nfldata).
NICK = {
    "Cardinals": "ARI", "Falcons": "ATL", "Ravens": "BAL", "Bills": "BUF", "Panthers": "CAR",
    "Bears": "CHI", "Bengals": "CIN", "Browns": "CLE", "Cowboys": "DAL", "Broncos": "DEN",
    "Lions": "DET", "Packers": "GB", "Texans": "HOU", "Colts": "IND", "Jaguars": "JAX",
    "Chiefs": "KC", "Rams": "LA", "Chargers": "LAC", "Raiders": "LV", "Dolphins": "MIA",
    "Vikings": "MIN", "Patriots": "NE", "Saints": "NO", "Giants": "NYG", "Jets": "NYJ",
    "Eagles": "PHI", "Steelers": "PIT", "Seahawks": "SEA", "49ers": "SF", "Buccaneers": "TB",
    "Titans": "TEN", "Commanders": "WAS",
    "LAR": "LA",  # some 2025 markets label the Rams by abbreviation
}
SLUG_ALIAS = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "LVR": "LV", "ARZ": "ARI", "LAS": "LV"}

_last_call = [0.0]


def http_get(url, params=None, min_interval=0.06, retries=5):
    """GET with light pacing and retry/backoff. Returns parsed JSON or raises."""
    for attempt in range(retries):
        wait = min_interval - (time.time() - _last_call[0])
        # Clamp: if the system clock ever steps backwards, `wait` could be huge and the call would
        # hang for that long. Pacing never needs more than min_interval.
        if wait > 0:
            time.sleep(min(wait, min_interval))
        _last_call[0] = time.time()
        try:
            r = requests.get(url, params=params, timeout=(10, 45))
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2.0 * (attempt + 1))
            continue
        raise RuntimeError("HTTP %s for %s %s: %s" % (r.status_code, url, params, r.text[:200]))
    raise RuntimeError("giving up on %s %s" % (url, params))


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- Polymarket listing
def fetch_series_events(series_id, refresh):
    path = CACHE / ("events_series_%s.json" % series_id)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    events, off = [], 0
    while True:
        batch = http_get(GAMMA + "/events", {"series_id": series_id, "limit": 100, "offset": off,
                                              "order": "startDate", "ascending": "true"})
        if not batch:
            break
        events += batch
        off += len(batch)
        if len(batch) < 100:
            break
    path.write_text(json.dumps(events))
    return events


def parse_ts(s):
    """Parse Polymarket timestamps such as '2026-12-08 01:15:00+00' or ISO strings."""
    if not s:
        return None
    s = s.replace(" ", "T")
    if re.search(r"[+-]\d{2}$", s):
        s += ":00"
    # Python 3.9 fromisoformat needs exactly 3 or 6 fractional digits; Polymarket sometimes sends 1-7
    s = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1) + "000000")[:6], s, count=1)
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def jl(x):
    return json.loads(x) if isinstance(x, str) else x


def resolution_of(market):
    """Return ('win', winner_index) / ('split', None) / ('open', None) from final outcome prices."""
    if not market.get("closed"):
        return ("open", None)
    try:
        p = [float(v) for v in jl(market["outcomePrices"])]
    except Exception:
        return ("open", None)
    if len(p) == 2 and max(p) >= 0.999:
        return ("win", int(np.argmax(p)))
    if len(p) == 2 and abs(p[0] - 0.5) < 0.01:
        return ("split", None)
    return ("open", None)


# --------------------------------------------------------------------------- matching / spreads
def build_game_table(events_by_series, nfl):
    games_nfl = nfl[nfl.season >= 2024].copy()
    games_nfl["gameday_d"] = pd.to_datetime(games_nfl["gameday"]).dt.date
    rows = []
    unmatched_abbr = set()
    for sname, events in events_by_series.items():
        for e in events:
            m = SLUG_RE.match(e.get("slug", ""))
            if not m:
                continue
            mls = [x for x in e["markets"] if x.get("sportsMarketType") == "moneyline"]
            if not mls:
                continue
            ml = mls[0]
            a1, a2 = [SLUG_ALIAS.get(a.upper(), a.upper()) for a in m.group(1, 2)]
            ko = parse_ts(ml.get("gameStartTime") or e.get("startTime"))
            if ko is None:
                continue
            et_date = ko.astimezone(ET).date()
            cand = games_nfl[
                ((games_nfl.home_team == a1) & (games_nfl.away_team == a2)) |
                ((games_nfl.home_team == a2) & (games_nfl.away_team == a1))
            ]
            cand = cand[cand.gameday_d.apply(lambda d: abs((d - et_date).days) <= 1)]
            row = {"series": sname, "slug": e["slug"], "pm_event_id": e["id"], "kickoff_utc": ko.isoformat(),
                   "abbr1": a1, "abbr2": a2}
            if len(cand) != 1:
                row["match"] = "none" if len(cand) == 0 else "ambiguous"
                if len(cand) == 0:
                    for a in (a1, a2):
                        if a not in set(nfl.home_team):
                            unmatched_abbr.add(a)
                rows.append(row)
                continue
            g = cand.iloc[0]
            row.update({"match": "ok", "season": int(g.season), "week": int(g.week), "game_type": g.game_type,
                        "nfl_game_id": g.game_id, "home": g.home_team, "away": g.away_team,
                        "div_game": int(g.div_game), "book_spread_line": g.spread_line,
                        "nfl_result": g.result, "nfl_home_ml": g.home_moneyline})
            rows.append(row)
            analyze_markets(row, e, ml, g)
    return pd.DataFrame(rows), unmatched_abbr


def analyze_markets(row, event, ml, g):
    """Fill moneyline / spread fields on `row` (mutates)."""
    home, away = g.home_team, g.away_team
    outs = jl(ml["outcomes"])
    codes = [NICK.get(o) for o in outs]
    row["ml_orientation_ok"] = set(codes) == {home, away}
    kind, idx = resolution_of(ml)
    row["ml_cid"] = ml["conditionId"]
    row["ml_volume"] = ml.get("volumeNum")
    row["ml_res"] = kind
    row["ml_token0"] = jl(ml["clobTokenIds"])[0]
    row["ml_token0_team"] = codes[0]
    if kind == "win" and row["ml_orientation_ok"]:
        winner = codes[idx]
        res = g.result
        if pd.notna(res):
            nfl_winner = home if res > 0 else (away if res < 0 else None)
            row["ml_matches_nfl"] = (winner == nfl_winner)
    elif kind == "split" and pd.notna(g.result):
        row["ml_matches_nfl"] = (g.result == 0)
    fs = ml.get("feeSchedule") or {}
    row["fees_enabled"] = ml.get("feesEnabled")
    row["fee_rate"] = fs.get("rate") if isinstance(fs, dict) else None
    row["tick"] = ml.get("orderPriceMinTickSize")
    row["ml_desc"] = (ml.get("description") or "")

    sp = [m for m in event["markets"] if m.get("sportsMarketType") == "spreads"]
    cand = []
    for m in sp:
        q = SPREAD_Q_RE.match(m.get("question") or "")
        if not q:
            continue
        team = NICK.get(q.group(1))
        if team not in (home, away):
            continue
        # The signed line comes from the question text. The API's `line` field is signed in 2026
        # but unsigned (absolute value) in 2025, so it is not used.
        line = float(q.group(2))
        h = line if team == home else -line  # home-team handicap implied by this contract
        cand.append({"m": m, "team": team, "line": line, "h": h, "vol": m.get("volumeNum") or 0.0})
    row["n_spread_markets"] = len(sp)
    row["n_spread_parsed"] = len(cand)
    if not cand or pd.isna(g.spread_line):
        return
    row["n_distinct_abs_lines"] = len({abs(c["line"]) for c in cand})
    row["whole_lines_listed"] = sum(1 for c in cand if c["line"] == int(c["line"]))
    book_h = -float(g.spread_line)
    row["book_whole_number"] = (float(g.spread_line) == int(g.spread_line))
    best = min(cand, key=lambda c: (abs(c["h"] - book_h), -c["vol"]))
    row["main_gap"] = abs(best["h"] - book_h)
    row["main_line"] = best["line"]
    row["main_team"] = best["team"]
    row["main_cid"] = best["m"]["conditionId"]
    row["main_volume"] = best["vol"]
    row["main_token0"] = jl(best["m"]["clobTokenIds"])[0]
    row["main_token0_team"] = NICK.get(jl(best["m"]["outcomes"])[0])
    vbest = max(cand, key=lambda c: c["vol"])
    row["vol_rule_same_market"] = (vbest["m"]["conditionId"] == best["m"]["conditionId"])
    row["vol_rule_line_gap"] = abs(vbest["h"] - best["h"])
    kind, idx = resolution_of(best["m"])
    row["main_res"] = kind
    row["main_desc"] = best["m"].get("description") or ""
    if kind == "win" and pd.notna(g.result):
        winner_team = NICK.get(jl(best["m"]["outcomes"])[idx])
        # margin from the perspective of the market's team
        margin_team = g.result if best["team"] == home else -g.result
        covered = margin_team + best["line"]  # > 0 covers, == 0 push
        row["main_push"] = (covered == 0)
        if covered != 0:
            row["main_label_matches"] = ((covered > 0) == (winner_team == best["team"]))
    elif kind == "split":
        row["main_push"] = True
    fs = best["m"].get("feeSchedule") or {}
    row["main_fee_rate"] = fs.get("rate") if isinstance(fs, dict) else None


# --------------------------------------------------------------------------- sample: trades + prices
def fetch_trades(cid):
    path = CACHE / "trades" / (cid + ".json")
    if path.exists():
        return json.loads(path.read_text())
    rows, cur = [], None
    for _ in range(200):
        params = {"condition": cid, "limit": 1000} if cur is None else {"condition": cid, "cursor": cur}
        j = http_get(DATA + "/v2/trades", params)
        rows += j["data"]
        cur = (j.get("pagination") or {}).get("next_cursor")
        if not cur:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def fetch_history(token, start, end):
    path = CACHE / "history" / ("%s_%d_%d.json" % (token, start, end))
    if path.exists():
        return json.loads(path.read_text())
    j = http_get(CLOB + "/prices-history", {"market": token, "startTs": start, "endTs": end, "fidelity": 1})
    path.parent.mkdir(parents=True, exist_ok=True)
    h = j.get("history", [])
    path.write_text(json.dumps(h))
    return h


def market_metrics(cid, token0, ko, reported_volume):
    """Density metrics for one market. Prices are expressed for token0."""
    trades = fetch_trades(cid)
    ko_ts = int(ko.timestamp())
    win_end = ko_ts + int(3.25 * 3600)
    out = {"n_trades_total": len(trades)}
    out["volume_check_ratio"] = (sum(t["size"] for t in trades) / reported_volume) if reported_volume else None
    tt = sorted(((t["timestamp"], t["price"] if t["token_id"] == token0 else 1 - t["price"]) for t in trades))
    pre = [t for t in tt if t[0] < ko_ts]
    ing = [t for t in tt if ko_ts <= t[0] <= win_end]
    out["n_trades_pregame"] = len(pre)
    out["n_trades_ingame"] = len(ing)
    out["first_trade_hours_before_ko"] = ((ko_ts - tt[0][0]) / 3600.0) if tt else None
    span = win_end - ko_ts
    for cad in (10, 60, 300):
        nb = span // cad
        occ = len({(t[0] - ko_ts) // cad for t in ing})
        out["occupied_frac_%ds" % cad] = occ / nb if nb else None
    mid = [t[1] for t in ing if 0.05 <= t[1] <= 0.95]
    if mid:
        out["midrange_trade_frac_on_cent_grid"] = float(np.mean([abs(x * 100 - round(x * 100)) < 1e-6 for x in mid]))
    if len(ing) > 2:
        p = np.array([t[1] for t in ing])
        d = np.abs(np.diff(p))
        out["trade_to_trade_median_abs_chg"] = float(np.median(d))
        out["trade_to_trade_frac_zero"] = float(np.mean(d == 0))
    # 1-minute price history (CLOB endpoint) and its relation to trades
    hist = fetch_history(token0, ko_ts - 3600, win_end + 1800)
    out["hist_points_total"] = len(hist)
    hin = [(h["t"], h["p"]) for h in hist if ko_ts <= h["t"] <= win_end]
    out["hist_points_ingame"] = len(hin)
    out["hist_ingame_cover_frac"] = len(hin) / (span / 60.0)
    if len(hin) > 5:
        hp = np.array([x[1] for x in hin])
        out["hist_1min_frac_zero_chg"] = float(np.mean(np.diff(hp) == 0))
        out["hist_1min_median_abs_chg"] = float(np.median(np.abs(np.diff(hp))))
        out["hist_1min_p90_abs_chg"] = float(np.quantile(np.abs(np.diff(hp)), 0.9))
        if len(hp) > 10:
            out["hist_5min_median_abs_chg"] = float(np.median(np.abs(hp[5:] - hp[:-5])))
        # is history trade-based? compare to the last trade before each history timestamp
        tts = np.array([t[0] for t in tt])
        tps = np.array([t[1] for t in tt])
        diffs = []
        for t_h, p_h in hin:
            i = np.searchsorted(tts, t_h, side="right") - 1
            if i >= 0:
                diffs.append(abs(p_h - tps[i]))
        if diffs:
            out["hist_vs_last_trade_median_abs_diff"] = float(np.median(diffs))
            out["hist_vs_last_trade_frac_within_1tick"] = float(np.mean(np.array(diffs) <= 0.0011))
    return out


def run_sample(games, per_season, seed):
    # every resolved regular-season game is eligible for the moneyline sample; the main spread is
    # added only where Polymarket lists the exact sportsbook line (2024 has no spread markets)
    ok = games[(games.match == "ok") & (games.game_type == "REG") & (games.ml_res.isin(["win", "split"]))].copy()
    rng = random.Random(seed)
    rows = []
    for season, grp in ok.groupby("season"):
        ids = list(grp.index)
        rng.shuffle(ids)
        for idx in ids[:per_season]:
            g = games.loc[idx]
            ko = dt.datetime.fromisoformat(g.kickoff_utc)
            todo = [("moneyline", g.ml_cid, g.ml_token0, g.ml_volume)]
            if pd.notna(g.get("main_gap")) and g.main_gap == 0:
                todo.append(("main_spread", g.main_cid, g.main_token0, g.main_volume))
            for mtype, cid, tok, vol in todo:
                try:
                    m = market_metrics(cid, tok, ko, vol)
                except Exception as ex:  # keep auditing; record the failure
                    m = {"error": str(ex)[:200]}
                m.update({"slug": g.slug, "season": int(season), "market": mtype, "reported_volume": vol})
                rows.append(m)
            log("  sampled %s %s" % (season, g.slug))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- rate probe
def rate_probe(n=40):
    res = {}
    targets = {
        "gamma /events": (GAMMA + "/events", {"limit": 1}),
        "clob /prices-history": (CLOB + "/prices-history", {"market": "1", "interval": "1h"}),
        "data /v2/trades": (DATA + "/v2/trades", {"limit": 1}),
    }
    for name, (url, params) in targets.items():
        codes, lat = {}, []
        for _ in range(n):
            t0 = time.time()
            try:
                r = requests.get(url, params=params, timeout=30)
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
            except requests.RequestException:
                codes["exc"] = codes.get("exc", 0) + 1
            lat.append(time.time() - t0)
        res[name] = {"status_counts": {str(k): v for k, v in codes.items()},
                     "median_latency_s": round(float(np.median(lat)), 3), "max_latency_s": round(max(lat), 3)}
    return res


# --------------------------------------------------------------------------- summary
def keyed(d):
    """Make dict keys JSON-safe (tuples -> 'a|b')."""
    return {("|".join(str(x) for x in k) if isinstance(k, tuple) else str(k)): v for k, v in d.items()}


def tf(series):
    s = series.dropna()
    return {"n": int(len(s)), "frac_true": float(s.astype(bool).mean()) if len(s) else None}


def summarize(games, sample):
    S = {}
    S["events_total_by_series"] = keyed(games.groupby("series").size().to_dict())
    S["match_status"] = games.match.value_counts().to_dict()
    ok = games[games.match == "ok"]
    S["matched_by_season_and_type"] = keyed(ok.groupby(["season", "game_type"]).size().to_dict())
    reg = ok[ok.game_type == "REG"]
    S["regular_season_matched_by_season"] = keyed(reg.groupby("season").size().to_dict())
    S["regular_season_weeks_covered"] = {str(s): sorted(int(w) for w in g.week.unique()) for s, g in reg.groupby("season")}
    S["ml_resolution"] = keyed(reg.groupby(["season", "ml_res"]).size().to_dict())
    S["ml_orientation_ok"] = tf(reg.ml_orientation_ok)
    S["ml_label_matches_nflverse"] = tf(reg.ml_matches_nfl)
    S["fees_enabled_by_season"] = keyed(reg.groupby(["season", "fees_enabled"], dropna=False).size().to_dict())
    S["fee_rate_by_season"] = keyed(reg.groupby(["season", "fee_rate"], dropna=False).size().to_dict())
    S["tick_sizes"] = keyed(reg.groupby("tick", dropna=False).size().to_dict())
    sp = reg[reg.main_gap.notna()]
    S["spread_games_with_book_line"] = int(len(sp))
    S["main_gap_distribution"] = keyed(sp.main_gap.round(1).value_counts().sort_index().to_dict())
    S["main_exact_line_available_frac"] = float((sp.main_gap == 0).mean()) if len(sp) else None
    S["median_spread_markets_per_game"] = float(reg.n_spread_markets.median())
    S["median_distinct_abs_lines_per_game"] = float(reg.n_distinct_abs_lines.median())
    S["vol_rule_agreement"] = tf(sp.vol_rule_same_market)
    S["vol_rule_line_gap_distribution"] = keyed(sp.vol_rule_line_gap.round(1).value_counts().sort_index().to_dict())
    S["book_line_whole_number"] = tf(sp.book_whole_number)
    S["games_with_any_whole_number_polymarket_lines"] = int((reg.whole_lines_listed.fillna(0) > 0).sum())
    S["main_label_matches_nflverse"] = tf(sp.main_label_matches)
    S["main_pushes"] = int(sp.main_push.fillna(False).sum())
    S["div_game_share_regular_season"] = float(reg.div_game.mean())
    by = {}
    for season, d in reg.groupby("season"):
        has = d[d.n_spread_parsed.fillna(0) > 0]
        half = has[has.book_whole_number == False]
        whole = has[has.book_whole_number == True]
        by[str(int(season))] = {
            "regular_season_games": int(len(d)),
            "games_with_spread_markets": int(len(has)),
            "median_spread_markets": float(d.n_spread_markets.median()),
            "median_distinct_abs_lines": float(d.n_distinct_abs_lines.median()) if d.n_distinct_abs_lines.notna().any() else None,
            "exact_book_line_listed": int((has.main_gap == 0).sum()),
            "within_half_point": int((has.main_gap <= 0.5).sum()),
            "exact_listed_when_book_line_is_half_point": [int((half.main_gap == 0).sum()), int(len(half))],
            "exact_listed_when_book_line_is_whole_number": [int((whole.main_gap == 0).sum()), int(len(whole))],
            "volume_rule_picks_same_market_as_book_rule": int(has.vol_rule_same_market.fillna(False).sum()),
            "main_label_agrees_with_actual_result": [int(has.main_label_matches.fillna(False).sum()), int(has.main_label_matches.notna().sum())],
        }
    S["spread_by_season"] = by
    S["fee_rate_by_week_2026"] = {str(int(w)): sorted(float(x) for x in set(d.fee_rate.dropna())) for w, d in reg[reg.season == 2026].groupby("week")}
    # pregame forward-holdout: 2026 regular season games not yet resolved
    now = pd.Timestamp.now(tz="UTC")
    r26 = reg[reg.season == 2026].copy()
    r26["ko"] = pd.to_datetime(r26.kickoff_utc, utc=True)
    S["2026_games_with_markets_future_kickoff"] = int((r26.ko > now).sum())
    S["2026_games_with_markets_resolved"] = int((r26.ml_res.isin(["win", "split"])).sum())
    if sample is not None and len(sample):
        sm = sample[sample.get("error").isna()] if "error" in sample.columns else sample
        S["sample_n_games_by_season"] = keyed(sm[sm.market == "moneyline"].groupby("season").size().to_dict())
        S["sample_errors"] = int(len(sample) - len(sm))
        agg = {}
        for (mk, season), grp in sm.groupby(["market", "season"]):
            agg["%s_%s" % (mk, season)] = {
                "median_trades_ingame": float(grp.n_trades_ingame.median()),
                "p10_trades_ingame": float(grp.n_trades_ingame.quantile(0.1)),
                "p90_trades_ingame": float(grp.n_trades_ingame.quantile(0.9)),
                "median_trades_pregame": float(grp.n_trades_pregame.median()),
                "occupied_10s": float(grp["occupied_frac_10s"].mean()),
                "occupied_60s": float(grp["occupied_frac_60s"].mean()),
                "occupied_300s": float(grp["occupied_frac_300s"].mean()),
                "hist_ingame_cover_frac": float(grp.hist_ingame_cover_frac.mean()),
                "hist_1min_frac_zero_chg": float(grp.hist_1min_frac_zero_chg.mean()),
                "hist_1min_median_abs_chg": float(grp.hist_1min_median_abs_chg.median()),
                "hist_5min_median_abs_chg": float(grp.hist_5min_median_abs_chg.median()),
                "volume_check_ratio_median": float(grp.volume_check_ratio.median()),
                "hist_vs_last_trade_frac_within_1tick": float(grp.hist_vs_last_trade_frac_within_1tick.mean()),
                "midrange_trade_frac_on_cent_grid": float(grp.midrange_trade_frac_on_cent_grid.mean()),
                "trade_to_trade_median_abs_chg": float(grp.trade_to_trade_median_abs_chg.median()),
                "trade_to_trade_frac_zero": float(grp.trade_to_trade_frac_zero.mean()),
            }
        S["sample_metrics"] = agg
        ml = sm[sm.market == "moneyline"]
        S["sample_usable_frac_by_min_ingame_trades"] = {
            str(k): float((ml.n_trades_ingame >= k).mean()) for k in (30, 60, 100, 200)}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-per-season", type=int, default=40)
    ap.add_argument("--refresh", action="store_true", help="re-download event listings")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--skip-rate-probe", action="store_true")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    log("1/5 listing Polymarket NFL events ...")
    ebs = {k: fetch_series_events(v, args.refresh) for k, v in SERIES.items()}
    for k, v in ebs.items():
        log("   %-26s %d events" % (k, len(v)))

    log("2/5 loading nflverse schedule and matching ...")
    nfl = pd.read_csv(NFLVERSE_GAMES)
    games, unmatched_abbr = build_game_table(ebs, nfl)
    log("   game events: %d  match status: %s" % (len(games), games.match.value_counts().to_dict()))
    if unmatched_abbr:
        log("   slug abbreviations not found in nflverse:", sorted(unmatched_abbr))

    log("3/5 spread-line and resolution analysis done (part of matching)")
    sample = None
    if not args.skip_sample:
        log("4/5 sampling price/trade density (%d games per season) ..." % args.sample_per_season)
        sample = run_sample(games, args.sample_per_season, args.seed)
        sample.to_csv(OUT / "sample_metrics.csv", index=False)
    summary = summarize(games, sample)
    if not args.skip_rate_probe:
        log("5/5 probing rate limits ...")
        summary["rate_probe"] = rate_probe()
    # keep the saved per-game table small: drop long text columns, keep one sample description each
    desc_cols = ["ml_desc", "main_desc"]
    summary["sample_ml_description"] = next((d for d in games.get("ml_desc", pd.Series([])).dropna() if d), "")
    whole = games[(games.get("book_whole_number") == True) & games.main_desc.notna()]
    summary["sample_whole_number_spread_description"] = whole.main_desc.iloc[0] if len(whole) else ""
    games.drop(columns=[c for c in desc_cols if c in games.columns]).to_csv(OUT / "games.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done. wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
