"""Leakage and correctness tests for the historical NFL tables (spec: docs/NFL_FEATURES.md, Section 8).

Run:  .venv/bin/python -m pytest tests/test_nfl_features.py -q
Needs data/cache/nfl_games.csv (created by scripts/nfl_features/build_tables.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "nfl_features"))
import nfl_features as nf  # noqa: E402

GAMES_CSV = ROOT / "data" / "cache" / "nfl_games.csv"
OUTCOME_COLS = ["y_home_score", "y_away_score", "y_margin", "y_home_win", "is_future"]


@pytest.fixture(scope="module")
def games():
    return pd.read_csv(GAMES_CSV)


@pytest.fixture(scope="module")
def built(games):
    return nf.build_features(games, return_state=True)


@pytest.fixture(scope="module")
def full(built):
    return built[0]


def feature_cols(df):
    return [c for c in df.columns if c not in OUTCOME_COLS]


def assert_rows_equal(a, b, label):
    """Compare two single-row frames on every feature column; NaN == NaN."""
    for c in feature_cols(a):
        x, y = a.iloc[0][c], b.iloc[0][c]
        if isinstance(x, (float, np.floating)) or isinstance(y, (float, np.floating)):
            ok = (pd.isna(x) and pd.isna(y)) or np.isclose(float(x), float(y), rtol=1e-9, atol=1e-9)
        else:
            ok = (pd.isna(x) and pd.isna(y)) or x == y
        assert ok, "%s: column %s differs: %r vs %r" % (label, c, x, y)


def sample_game_ids(full, n_per_bucket=4, seed=1):
    """Played regular-season games spread over eras and weeks (plus edge cases)."""
    rng = np.random.RandomState(seed)
    played = full[~full.is_future]
    ids = []
    for lo, hi in [(2002, 2005), (2006, 2012), (2013, 2019), (2020, 2026)]:
        d = played[(played.season >= lo) & (played.season <= hi)]
        for wk in [(1, 1), (2, 3), (4, 9), (10, 15), (16, 18)]:
            dd = d[(d.week >= wk[0]) & (d.week <= wk[1])]
            ids += list(rng.choice(dd.game_id.values, size=min(n_per_bucket // 2, len(dd)), replace=False))
    first_hou = played[(played.home_fr == "HOU") | (played.away_fr == "HOU")].sort_values("gameday").game_id.iloc[0]
    first_2002 = played.sort_values("gameday").game_id.iloc[0]
    last_played = played.sort_values("gameday").game_id.iloc[-1]
    return list(dict.fromkeys(ids + [first_hou, first_2002, last_played]))


# --------------------------------------------------------------- 1. truncation test
def test_truncation_matches_full_build(games, full):
    """Rebuilding from only data dated before a game (same-day results hidden) must reproduce its row."""
    games = games.copy()
    games["d"] = pd.to_datetime(games.gameday)
    ids = sample_game_ids(full)
    assert len(ids) >= 25
    for gid in ids:
        d = games.loc[games.game_id == gid, "d"].iloc[0]
        sub = games[games.d <= d].copy()
        same_day = sub.d == d
        sub.loc[same_day, ["home_score", "away_score", "result", "total"]] = np.nan
        part = nf.build_features(sub.drop(columns="d"))
        a = part[part.game_id == gid]
        b = full[full.game_id == gid]
        assert len(a) == 1 and len(b) == 1
        assert_rows_equal(a, b, "truncation " + gid)


# --------------------------------------------------------------- 2. scramble test
@pytest.mark.parametrize("cutoff", ["2008-11-02", "2017-09-24", "2024-12-15"])
def test_scrambling_the_future_changes_nothing(games, full, cutoff):
    """Randomize every result on/after a date; all rows dated on/before that date must be unchanged."""
    cutoff = pd.Timestamp(cutoff)
    g = games.copy()
    d = pd.to_datetime(g.gameday)
    later = (d >= cutoff) & g.home_score.notna()
    rng = np.random.RandomState(0)
    n = int(later.sum())
    g.loc[later, "home_score"] = rng.randint(0, 50, n).astype(float)
    g.loc[later, "away_score"] = rng.randint(0, 50, n).astype(float)
    g.loc[later, "result"] = g.loc[later, "home_score"] - g.loc[later, "away_score"]
    scrambled = nf.build_features(g)
    fd = pd.to_datetime(full.gameday)
    a = full[fd <= cutoff].reset_index(drop=True)
    b = scrambled[pd.to_datetime(scrambled.gameday) <= cutoff].reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 1000
    cols = [c for c in feature_cols(a)]
    for c in cols:
        if a[c].dtype.kind == "f":
            assert np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-9), c
        else:
            assert (a[c].fillna("__nan__") == b[c].fillna("__nan__")).all(), c


# --------------------------------------------------------------- 3. precondition
def test_no_team_plays_twice_on_one_date(games):
    g = nf.prepare(games)
    long = pd.concat([g[["date", "home_fr"]].rename(columns={"home_fr": "t"}),
                      g[["date", "away_fr"]].rename(columns={"away_fr": "t"})])
    assert not long.duplicated(["date", "t"]).any()


# --------------------------------------------------------------- 4. records
def test_final_records_match_raw_results(games, full):
    played = full[~full.is_future].copy()
    played["d"] = pd.to_datetime(played.gameday)
    last = {}
    for r in played.sort_values("d").itertuples(index=False):
        for fr, pre_w, pre_l, pre_t, margin in ((r.home_fr, r.h_w, r.h_l, r.h_t, r.y_margin),
                                                (r.away_fr, r.a_w, r.a_l, r.a_t, -r.y_margin)):
            w, l, t = pre_w + (margin > 0), pre_l + (margin < 0), pre_t + (margin == 0)
            last[(r.season, fr)] = (int(w), int(l), int(t))
    raw = nf.prepare(games)
    raw = raw[(raw.game_type == "REG") & (raw.season >= 2002) & raw.result.notna()]
    expect = {}
    for r in raw.itertuples(index=False):
        for fr, m in ((r.home_fr, r.result), (r.away_fr, -r.result)):
            w, l, t = expect.get((r.season, fr), (0, 0, 0))
            expect[(r.season, fr)] = (w + (m > 0), l + (m < 0), t + (m == 0))
    expect = {k: tuple(int(x) for x in v) for k, v in expect.items()}
    assert last == expect
    # a team's games played = sum of its W-L-T at every row (no gaps, no doubles)
    assert ((full.h_w + full.h_l + full.h_t) == full.h_gp).all()


# --------------------------------------------------------------- 5. division table
def test_division_table_matches_file_flag(games):
    g = nf.prepare(games)
    g = g[(g.game_type == "REG") & (g.season >= 2002)]
    ours = g.apply(lambda r: nf.DIVISION[r.home_fr] == nf.DIVISION[r.away_fr], axis=1)
    assert (ours.astype(int) == g.div_game.astype(int)).all()


# --------------------------------------------------------------- 6. rating sanity
def test_ratings_complete_and_centered(full):
    assert full[["h_elo", "a_elo", "elo_p_home"]].notna().all().all()
    wk1 = full[(full.week == 1) & (full.season >= 2004)]
    both = pd.concat([wk1.h_elo, wk1.a_elo])
    assert abs(both.mean() - nf.ELO_MEAN) < 15
    assert ((full.elo_p_home > 0) & (full.elo_p_home < 1)).all()


# --------------------------------------------------------------- 7. head-to-head hand check
def test_h2h_matches_independent_recomputation(built):
    full, st = built
    rng = np.random.RandomState(3)
    sample = full[(full.h2h_n >= 3)].sample(40, random_state=3)
    for r in sample.itertuples(index=False):
        d = pd.Timestamp(r.gameday)
        past = [m for m in st.meetings[frozenset((r.home_fr, r.away_fr))] if m["date"] < d]
        assert len(past) == r.h2h_n
        yrs = np.array([(d - m["date"]).days / 365.25 for m in past])
        w = 0.5 ** (yrs / nf.H2H_HALF_LIFE_YEARS)
        sgn = np.array([1.0 if m["home"] == r.home_fr else -1.0 for m in past])
        res = sgn * np.array([m["margin_home"] - m["exp_margin_home"] for m in past])
        assert np.isclose(r.h2h_resid_shrunk, (w * res).sum() / (w.sum() + nf.H2H_SHRINK))
        assert np.isclose(r.h2h_resid_raw, (w * res).sum() / w.sum())
        assert np.isclose(r.h2h_eff_n, w.sum())
        v = sgn > 0
        expect_v = (w[v] * res[v]).sum() / (w[v].sum() + nf.H2H_SHRINK) if v.any() else 0.0
        assert np.isclose(r.h2h_venue_resid_shrunk, expect_v) and r.h2h_venue_n == int(v.sum())
        assert np.isclose(r.h2h_last_margin, sgn[-1] * past[-1]["margin_home"])


# --------------------------------------------------------------- 8. misc structure
def test_future_games_flagged_and_have_no_outcomes(full):
    fut = full[full.is_future]
    assert len(fut) > 0
    assert fut.y_margin.isna().all() and fut.y_home_win.isna().all()
    played = full[~full.is_future]
    assert played.y_margin.notna().all()


def test_swapping_nothing_is_symmetric_for_neutral_sites(full):
    neutral = full[full.neutral_site]
    assert (neutral.hfa_applied == 0).all()
    assert (full[~full.neutral_site].hfa_applied == nf.ELO_HFA).all()


def test_week1_records_are_empty_and_season_one_has_no_prev(full):
    w1 = full[(full.week == 1) & (full.season >= 2003)]
    assert (w1.h_gp == 0).all() and (w1.a_gp == 0).all()
    # 2002 uses the 2001 burn-in season, so only the 2002 expansion team (Houston) lacks a previous record
    s2002 = full[full.season == 2002]
    assert s2002[s2002.home_fr != "HOU"].h_prev_season_win_pct.notna().all()
    assert s2002[s2002.home_fr == "HOU"].h_prev_season_win_pct.isna().all()
    assert full[(full.season == 2003) & (full.week == 1)].h_prev_season_win_pct.notna().all()
