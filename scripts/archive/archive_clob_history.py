#!/usr/bin/env python3
"""Archive the legacy CLOB 1-minute price history for resolved regular-season NFL moneyline markets.

Why: Polymarket's new v2 history endpoint keeps 1-minute data for only ~7 days, and the legacy CLOB endpoint
that still serves it for 2024-2026 games may be retired (the v1 Data API already was). See docs/DATA_AUDIT.md.

What it does (read-only, public API, no account):
  - For each resolved regular-season moneyline market in docs/audit/games.csv, downloads the 1-minute history
    of the HOME team's token (project convention: model the home team's win probability) from the market's
    creation time to 8 hours after kickoff, in 7-day chunks.
  - Validates, on a sample (aligned to the minute), that the away token's price is approximately the complement of the home token's.
  - Writes data/archive/clob_1min/<season>.csv.gz and manifest.json (data/ is git-ignored).

Usage: .venv/bin/python scripts/archive/archive_clob_history.py [--validate 25]
"""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data_audit"))
import audit as A  # noqa: E402  (reuses NICK map, http_get, parse_ts, jl)

CACHE = ROOT / "data" / "cache"
ARCH = ROOT / "data" / "archive" / "clob_1min"
RAW = ARCH / "raw"
CLOB = "https://clob.polymarket.com/prices-history"
CHUNK = 7 * 86400
POST_GAME = 8 * 3600
PRE_PAD = 3600
SERIES_FILES = ["events_series_1.json", "events_series_10187.json", "events_series_12185.json"]


def log(*a):
    print(*a, flush=True)


def load_market_index():
    """slug -> (moneyline market dict) from the cached event listings."""
    idx = {}
    for fn in SERIES_FILES:
        for e in json.loads((CACHE / fn).read_text()):
            for m in e["markets"]:
                if m.get("sportsMarketType") == "moneyline":
                    idx[e["slug"]] = m
                    break
    return idx


def tokens_for(market, home):
    outs = A.jl(market["outcomes"])
    toks = A.jl(market["clobTokenIds"])
    codes = [A.NICK.get(o) for o in outs]
    assert home in codes and len(set(codes)) == 2, (outs, home)
    hi = codes.index(home)
    return toks[hi], toks[1 - hi]


def fetch_window(token, start, end):
    """Fetch [start, end] in CHUNK-sized windows; return sorted unique (t, p) rows."""
    rows = {}
    a = start
    while a < end:
        b = min(a + CHUNK, end)
        j = A.http_get(CLOB, {"market": token, "startTs": int(a), "endTs": int(b), "fidelity": 1})
        for h in j.get("history", []):
            rows[int(h["t"])] = float(h["p"])
        a = b
    return sorted(rows.items())


def archive_market(row, market):
    home_tok, away_tok = tokens_for(market, row.home)
    path = RAW / (home_tok + ".json")
    if path.exists():
        return home_tok, json.loads(path.read_text())
    ko = A.parse_ts(row.kickoff_utc).timestamp()
    created = A.parse_ts(market.get("startDate") or market.get("createdAt")).timestamp()
    start = min(created, ko - 86400) - PRE_PAD
    pts = fetch_window(home_tok, start, ko + POST_GAME)
    path.write_text(json.dumps(pts))
    return home_tok, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=25, help="games used for the home/away complement check")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    games = pd.read_csv(ROOT / "docs" / "audit" / "games.csv")
    todo = games[(games.match == "ok") & (games.game_type == "REG") & games.ml_res.isin(["win", "split"])].copy()
    todo = todo.sort_values("kickoff_utc")
    idx = load_market_index()
    log("markets to archive:", len(todo), " (open 2026 games are skipped; the live recorder will cover them)")

    out_rows, failures, meta = [], [], []
    t0 = time.time()
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        try:
            tok, pts = archive_market(r, idx[r.slug])
        except Exception as ex:
            failures.append({"slug": r.slug, "error": str(ex)[:200]})
            continue
        ko = A.parse_ts(r.kickoff_utc).timestamp()
        ingame = [p for p in pts if ko <= p[0] <= ko + 3.25 * 3600]
        meta.append({"slug": r.slug, "season": int(r.season), "week": int(r.week), "token_id": tok,
                     "n_points": len(pts), "first_t": pts[0][0] if pts else None, "last_t": pts[-1][0] if pts else None,
                     "ingame_cover_frac": len(ingame) / 195.0})
        for t, p in pts:
            out_rows.append((r.slug, r.nfl_game_id, int(r.season), int(r.week), r.kickoff_utc, tok, t, p))
        if n % 50 == 0:
            log("  %d/%d done  (%.0fs)" % (n, len(todo), time.time() - t0))

    log("failures:", len(failures))
    for f in failures[:10]:
        log("   ", f)
    df = pd.DataFrame(out_rows, columns=["slug", "nfl_game_id", "season", "week", "kickoff_utc", "token_id", "t", "p"])
    files = {}
    for season, d in df.groupby("season"):
        f = ARCH / ("%d.csv.gz" % season)
        d.to_csv(f, index=False, compression="gzip")
        files[f.name] = {"rows": int(len(d)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                         "bytes": f.stat().st_size, "games": int(d.slug.nunique())}
    log("wrote", files)

    # --- validation: away token should be the complement of the home token
    val = {}
    sample = todo.sample(min(args.validate, len(todo)), random_state=7)
    devs, worst = [], []
    for _, r in sample.iterrows():
        home_tok, away_tok = tokens_for(idx[r.slug], r.home)
        if not (RAW / (home_tok + ".json")).exists():
            continue  # this market failed to archive; skip it in the check
        ko = A.parse_ts(r.kickoff_utc).timestamp()
        # align both series to the minute (their second-level timestamps differ slightly)
        away = {t // 60: p for t, p in fetch_window(away_tok, ko, ko + 3.25 * 3600)}
        home = {t // 60: p for t, p in json.loads((RAW / (home_tok + ".json")).read_text())}
        common = sorted(set(away) & set(home))
        if len(common) > 30:
            dv = [abs(home[t] + away[t] - 1.0) for t in common]
            devs.append(float(np.median(dv)))
            worst.append(float(max(dv)))
    if devs:
        val = {"games_checked": len(devs), "median_of_median_abs_dev_from_1": float(np.median(devs)),
               "worst_single_minute_abs_dev": float(max(worst))}
    log("complement check:", val)

    m = pd.DataFrame(meta)
    summary = {
        "fetched_at_utc": dt.datetime.utcnow().isoformat() + "Z",
        "source": CLOB + " (legacy endpoint), fidelity=1 (1-minute), chunked in 7-day windows",
        "window": "market creation (or kickoff-24h if earlier) minus 1h, to kickoff + 8h",
        "token_convention": "history of the HOME team's outcome token; the away series is approximately 1 - home (exact in the median minute, up to a few cents in the worst minute; see complement_check)",
        "known_source_gaps": "the API occasionally omits 2-8 minute stretches mid-game; archived as returned (forward-fill downstream and flag as stale)",
        "markets_archived": int(len(m)), "failures": failures, "files": files,
        "points_per_market": {"median": float(m.n_points.median()), "min": int(m.n_points.min()), "max": int(m.n_points.max())},
        "ingame_cover_frac": {"median": float(m.ingame_cover_frac.median()),
                              "p05": float(m.ingame_cover_frac.quantile(0.05)),
                              "n_below_0.9": int((m.ingame_cover_frac < 0.9).sum())},
        "low_coverage_games": m[m.ingame_cover_frac < 0.9].sort_values("ingame_cover_frac")[["slug", "n_points", "ingame_cover_frac"]].round(3).to_dict("records"),
        "complement_check": val,
    }
    (ARCH / "manifest.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps({k: v for k, v in summary.items() if k != "low_coverage_games"}, indent=2))
    log("low-coverage games:", len(summary["low_coverage_games"]))


if __name__ == "__main__":
    sys.exit(main())
