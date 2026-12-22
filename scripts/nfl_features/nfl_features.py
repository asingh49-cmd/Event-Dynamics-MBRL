"""Historical NFL feature tables (see docs/NFL_FEATURES.md for the spec and data dictionary).

`build_features(games)` takes the nflverse `games.csv` table and returns one row per regular-season game
(2002 onward) with features known BEFORE kickoff. Games are processed one calendar date at a time:
features for every game on that date are computed first, then that date's results are added to the state.
No team plays twice on one date, so a game's features cannot depend on any other game from the same date.

All constants are fixed in advance (docs/NFL_FEATURES.md, Section 6); none is tuned on outcomes.
"""
import math
from collections import defaultdict

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ fixed constants
ELO_INIT = 1500.0
ELO_EXPANSION = 1300.0
ELO_MEAN = 1505.0
ELO_REVERSION = 1.0 / 3.0
ELO_K = 20.0
ELO_HFA = 65.0
ELO_PER_POINT = 25.0
H2H_HALF_LIFE_YEARS = 4.0
H2H_SHRINK = 3.0
FORM_SHORT, FORM_LONG, ROLE_WINDOW = 3, 5, 8
SHORT_WEEK_DAYS, POST_BYE_DAYS = 5, 13
FIRST_FEATURE_SEASON = 2002

FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}  # old code -> modern franchise code

# (conference, division) valid for 2002 onward
_DIVS = {
    ("AFC", "East"): ["BUF", "MIA", "NE", "NYJ"],
    ("AFC", "North"): ["BAL", "CIN", "CLE", "PIT"],
    ("AFC", "South"): ["HOU", "IND", "JAX", "TEN"],
    ("AFC", "West"): ["DEN", "KC", "LV", "LAC"],
    ("NFC", "East"): ["DAL", "NYG", "PHI", "WAS"],
    ("NFC", "North"): ["CHI", "DET", "GB", "MIN"],
    ("NFC", "South"): ["ATL", "CAR", "NO", "TB"],
    ("NFC", "West"): ["ARI", "LA", "SF", "SEA"],
}
CONF = {t: k[0] for k, ts in _DIVS.items() for t in ts}
DIVISION = {t: k for k, ts in _DIVS.items() for t in ts}
DIV_MATES = {t: [x for x in _DIVS[DIVISION[t]] if x != t] for t in DIVISION}


def season_length(season):
    return 17 if season >= 2021 else 16


def _pct(w, l, t):
    n = w + l + t
    return (w + 0.5 * t) / n if n else np.nan


def _mean_last(xs, n):
    return float(np.mean(xs[-n:])) if xs else np.nan


def _american_to_prob(ml):
    if pd.isna(ml):
        return np.nan
    return 100.0 / (ml + 100.0) if ml > 0 else -ml / (-ml + 100.0)


def _new_season_rec():
    return {"w": 0, "l": 0, "t": 0, "pf": 0.0, "pa": 0.0,
            "hw": 0, "hl": 0, "ht": 0, "aw": 0, "al": 0, "at": 0,
            "dw": 0, "dl": 0, "dt": 0, "cw": 0, "cl": 0, "ct": 0,
            "margins": [], "opps": []}


def prepare(games):
    """Canonicalize codes, build a sortable kickoff, order games chronologically."""
    g = games.copy()
    g["home_fr"] = g.home_team.map(lambda x: FRANCHISE.get(x, x))
    g["away_fr"] = g.away_team.map(lambda x: FRANCHISE.get(x, x))
    g["date"] = pd.to_datetime(g.gameday)
    g["gametime_f"] = g.gametime.fillna("13:00")
    g = g.sort_values(["date", "gametime_f", "game_id"]).reset_index(drop=True)
    return g


class _State:
    def __init__(self):
        self.elo = {}
        self.rec = defaultdict(_new_season_rec)
        self.prev_final = {}
        self.role_hist = defaultdict(lambda: {"home": [], "away": []})
        self.meetings = defaultdict(list)
        self.season = None

    def get_elo(self, fr, season):
        if fr not in self.elo:
            expansion = (fr == "HOU") or (fr == "CLE" and season == 1999)
            self.elo[fr] = ELO_EXPANSION if expansion else ELO_INIT
        return self.elo[fr]

    def rollover(self, new_season):
        """Start a new season: remember last finals, regress ratings, reset season counters."""
        if self.season is not None:
            for fr, r in self.rec.items():
                if r["w"] + r["l"] + r["t"] > 0:
                    self.prev_final[fr] = _pct(r["w"], r["l"], r["t"])
            for fr in list(self.elo):
                self.elo[fr] = self.elo[fr] * (1 - ELO_REVERSION) + ELO_MEAN * ELO_REVERSION
        self.rec = defaultdict(_new_season_rec)
        self.season = new_season


def _team_block(st, fr, role, prefix, season):
    r = st.rec[fr]
    gp = r["w"] + r["l"] + r["t"]
    rw, rl, rt = (r["hw"], r["hl"], r["ht"]) if role == "home" else (r["aw"], r["al"], r["at"])
    mates = DIV_MATES.get(fr, [])
    pcts = {m: _pct(st.rec[m]["w"], st.rec[m]["l"], st.rec[m]["t"]) for m in mates}
    mine = _pct(r["w"], r["l"], r["t"])
    # rank in division by win pct (ties share a rank); unplayed teams count as 0.5
    mine_f = 0.5 if np.isnan(mine) else mine
    rank = 1 + sum(1 for p in pcts.values() if (0.5 if np.isnan(p) else p) > mine_f + 1e-12)
    diffs = [r["w"] - r["l"]] + [st.rec[m]["w"] - st.rec[m]["l"] for m in mates]
    games_behind = (max(diffs) - (r["w"] - r["l"])) / 2.0
    hist = st.role_hist[fr][role]
    opp_elos = [st.elo[o] for o in r["opps"] if o in st.elo]
    out = {
        "w": r["w"], "l": r["l"], "t": r["t"], "gp": gp, "win_pct": mine,
        "role_win_pct": _pct(rw, rl, rt), "role_gp": rw + rl + rt,
        "div_win_pct": _pct(r["dw"], r["dl"], r["dt"]), "conf_win_pct": _pct(r["cw"], r["cl"], r["ct"]),
        "ppg": r["pf"] / gp if gp else np.nan, "papg": r["pa"] / gp if gp else np.nan,
        "pdpg": (r["pf"] - r["pa"]) / gp if gp else np.nan,
        "form3": _mean_last(r["margins"], FORM_SHORT), "form5": _mean_last(r["margins"], FORM_LONG),
        "prev_season_win_pct": st.prev_final.get(fr, np.nan),
        "sos": float(np.mean(opp_elos)) if opp_elos else np.nan,
        "div_rank": rank, "games_behind": games_behind,
        "games_remaining": season_length(season) - gp,
    }
    out = {prefix + k: v for k, v in out.items()}
    name = "home" if role == "home" else "away"
    out["%s_%s_margin_l%d" % (prefix.rstrip("_"), name, ROLE_WINDOW)] = _mean_last(hist, ROLE_WINDOW)
    out["%s_%s_margin_n" % (prefix.rstrip("_"), name)] = min(len(hist), ROLE_WINDOW)
    return out


def _h2h_block(st, row, date):
    h, a = row.home_fr, row.away_fr
    ms = st.meetings[frozenset((h, a))]
    out = {"h2h_n": len(ms), "h2h_eff_n": 0.0, "h2h_resid_shrunk": 0.0, "h2h_resid_raw": np.nan,
           "h2h_venue_n": 0, "h2h_venue_resid_shrunk": 0.0, "h2h_years_since": np.nan,
           "h2h_last_margin": np.nan, "h2h_last_resid": np.nan, "h2h_home_win_share": np.nan,
           "h2h_hc_same_h": np.nan, "h2h_hc_same_a": np.nan, "h2h_qb_same_h": np.nan, "h2h_qb_same_a": np.nan}
    if not ms:
        return out
    sw = swr = vsw = vswr = 0.0
    vn = 0
    wins = 0.0
    for m in ms:
        yrs = (date - m["date"]).days / 365.25
        w = 0.5 ** (yrs / H2H_HALF_LIFE_YEARS)
        sgn = 1.0 if m["home"] == h else -1.0  # current home team's point of view
        margin, exp = sgn * m["margin_home"], sgn * m["exp_margin_home"]
        res = margin - exp
        sw += w
        swr += w * res
        if m["home"] == h:
            vsw += w
            vswr += w * res
            vn += 1
        wins += 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
    last = ms[-1]
    sgn = 1.0 if last["home"] == h else -1.0
    out.update({
        "h2h_eff_n": sw, "h2h_resid_shrunk": swr / (sw + H2H_SHRINK), "h2h_resid_raw": swr / sw,
        "h2h_venue_n": vn, "h2h_venue_resid_shrunk": vswr / (vsw + H2H_SHRINK),
        "h2h_years_since": (date - last["date"]).days / 365.25,
        "h2h_last_margin": sgn * last["margin_home"],
        "h2h_last_resid": sgn * (last["margin_home"] - last["exp_margin_home"]),
        "h2h_home_win_share": wins / len(ms),
        "h2h_hc_same_h": float(last["coach"].get(h) == row.home_coach),
        "h2h_hc_same_a": float(last["coach"].get(a) == row.away_coach),
        "h2h_qb_same_h": float(last["qb"].get(h) == row.home_qb_id),
        "h2h_qb_same_a": float(last["qb"].get(a) == row.away_qb_id),
    })
    return out


def _features_for_game(st, row, date):
    h, a, season = row.home_fr, row.away_fr, int(row.season)
    eh, ea = st.get_elo(h, season), st.get_elo(a, season)
    neutral = (row.location == "Neutral")
    hfa = 0.0 if neutral else ELO_HFA
    diff = eh - ea
    ph, pa = _american_to_prob(row.home_moneyline), _american_to_prob(row.away_moneyline)
    f = {
        "game_id": row.game_id, "season": season, "week": int(row.week), "gameday": row.gameday,
        "gametime": row.gametime, "home_team": row.home_team, "away_team": row.away_team,
        "home_fr": h, "away_fr": a, "neutral_site": neutral, "is_future": bool(pd.isna(row.result)),
        "div_game": int(row.div_game), "same_conf": int(CONF.get(h) == CONF.get(a)),
        "interconf": int(CONF.get(h) != CONF.get(a)),
        "h_rest": row.home_rest, "a_rest": row.away_rest, "rest_diff": row.home_rest - row.away_rest,
        "h_short_week": int(row.home_rest <= SHORT_WEEK_DAYS), "a_short_week": int(row.away_rest <= SHORT_WEEK_DAYS),
        "h_post_bye": int(row.home_rest >= POST_BYE_DAYS), "a_post_bye": int(row.away_rest >= POST_BYE_DAYS),
        "h_elo": eh, "a_elo": ea, "elo_diff": diff, "hfa_applied": hfa,
        "elo_p_home": 1.0 / (1.0 + 10 ** (-(diff + hfa) / 400.0)),
        "elo_exp_margin_home": (diff + hfa) / ELO_PER_POINT,
    }
    f.update(_team_block(st, h, "home", "h_", season))
    f.update(_team_block(st, a, "away", "a_", season))
    f.update(_h2h_block(st, row, date))
    f.update({
        "book_spread_home": row.spread_line, "book_total": row.total_line,
        "book_home_ml": row.home_moneyline, "book_away_ml": row.away_moneyline,
        "book_p_home_ml": ph / (ph + pa) if not (np.isnan(ph) or np.isnan(pa)) else np.nan,
        "h_qb_id": row.home_qb_id, "a_qb_id": row.away_qb_id, "h_coach": row.home_coach, "a_coach": row.away_coach,
        "roof": row.roof, "surface": row.surface, "temp": row.temp, "wind": row.wind,
        "y_home_score": row.home_score, "y_away_score": row.away_score, "y_margin": row.result,
        "y_home_win": (np.nan if pd.isna(row.result) or row.result == 0 else float(row.result > 0)),
    })
    return f


def _update_with_result(st, row, date):
    h, a, season = row.home_fr, row.away_fr, int(row.season)
    eh, ea = st.get_elo(h, season), st.get_elo(a, season)
    hfa = 0.0 if row.location == "Neutral" else ELO_HFA
    diff = eh - ea + hfa
    margin = float(row.home_score - row.away_score)
    exp_p = 1.0 / (1.0 + 10 ** (-diff / 400.0))
    if margin > 0:
        s, winner_edge = 1.0, diff
    elif margin < 0:
        s, winner_edge = 0.0, -diff
    else:
        s, winner_edge = 0.5, 0.0
    mult = math.log(abs(margin) + 1.0) * 2.2 / (winner_edge * 0.001 + 2.2)
    shift = ELO_K * mult * (s - exp_p)
    st.meetings[frozenset((h, a))].append({
        "date": date, "home": h, "margin_home": margin, "exp_margin_home": diff / ELO_PER_POINT,
        "coach": {h: row.home_coach, a: row.away_coach}, "qb": {h: row.home_qb_id, a: row.away_qb_id}})
    st.elo[h] = eh + shift
    st.elo[a] = ea - shift
    if row.game_type != "REG":
        return
    same_conf = season >= FIRST_FEATURE_SEASON and CONF.get(h) == CONF.get(a)
    for fr, role, opp, pf, pa in ((h, "home", a, row.home_score, row.away_score),
                                  (a, "away", h, row.away_score, row.home_score)):
        r = st.rec[fr]
        k = "w" if pf > pa else ("l" if pf < pa else "t")
        r[k] += 1
        r["pf"] += pf
        r["pa"] += pa
        r[("h" if role == "home" else "a") + k] += 1
        if row.div_game == 1:
            r["d" + k] += 1
        if same_conf:
            r["c" + k] += 1
        r["margins"].append(pf - pa)
        r["opps"].append(opp)
        st.role_hist[fr][role].append(pf - pa)


def build_features(games, first_feature_season=FIRST_FEATURE_SEASON, return_state=False):
    g = prepare(games)
    st = _State()
    rows = []
    for date, day in g.groupby("date", sort=True):
        teams = list(day.home_fr) + list(day.away_fr)
        assert len(teams) == len(set(teams)), "a team plays twice on %s" % date
        seasons = day.season.unique()
        assert len(seasons) == 1, "two seasons on %s" % date
        if st.season != int(seasons[0]):
            st.rollover(int(seasons[0]))
        for row in day.itertuples(index=False):
            if row.game_type == "REG" and row.season >= first_feature_season:
                rows.append(_features_for_game(st, row, date))
        for row in day.itertuples(index=False):
            if not pd.isna(row.result):
                _update_with_result(st, row, date)
    df = pd.DataFrame(rows)
    return (df, st) if return_state else df
