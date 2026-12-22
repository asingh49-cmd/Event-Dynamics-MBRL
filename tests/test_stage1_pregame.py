"""Tests for the Study P machinery (docs/STAGE1_DESIGN.md, Sections 4, 8, 11).

No real outcomes are examined here. Simulations draw synthetic outcomes from the real market offsets.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
import pregame as P  # noqa: E402

pytestmark = pytest.mark.skipif(not P.FEATURES.exists(), reason="feature table not built")


@pytest.fixture(scope="module")
def df():
    return P.load_pregame()


def sim_outcomes(df, rng, beta=0.0, col=None):
    """Synthetic outcomes: Bernoulli from the market, plus an injected effect beta per SD of `col`."""
    m = df.m.to_numpy()
    eff = 0.0
    if beta and col is not None:
        x = df[col].to_numpy(dtype=float)
        eff = beta * np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x))
    return (rng.uniform(size=len(df)) < 1 / (1 + np.exp(-(m + eff)))).astype(float)


# ----------------------------------------------------------------------------- the model and the statistics
def test_ridge_offset_recovers_a_known_coefficient_and_respects_the_offset():
    rng = np.random.default_rng(0)
    n = 400000
    off = rng.normal(0, 0.8, n)
    X = rng.normal(size=(n, 2))
    X[:, 0] = 0.8 * off + 0.6 * X[:, 0]       # the feature is correlated with the market, as real features are
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(off + 0.3 * X[:, 0])))).astype(float)
    b = P.fit_ridge_offset(X, y, off, lam=1e-6)
    assert b[0] == pytest.approx(0.3, abs=0.03) and abs(b[1]) < 0.03
    assert np.abs(P.fit_ridge_offset(X, y, off, lam=1e9)).max() < 1e-3      # a huge penalty collapses to the market


def test_holm_matches_hand_calculation():
    adj, rej = P.holm([0.01, 0.04, 0.03, 0.20], alpha=0.05)
    # sorted p: .01 (x4), .03 (x3), .04 (x2), .20 (x1) -> .04, .09, .08->.09 (running max), .20
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert list(rej) == [True, False, False, False]
    assert P.holm([0.001] * 3)[1].all()


def test_one_sided_z_sign_and_value():
    r = P.one_sided_z(np.array([0.1, 0.1, 0.1, 0.3]))
    assert r["mean"] == pytest.approx(0.15) and r["p"] < 0.5
    assert P.one_sided_z(-np.ones(30) + np.random.default_rng(0).normal(0, .1, 30))["p"] > 0.99


# ----------------------------------------------------------------------------- features and folds
def test_qb_change_uses_only_earlier_games_of_the_same_franchise():
    d = pd.DataFrame({
        "game_id": ["g1", "g2", "g3"], "gameday": ["2020-09-13", "2020-09-20", "2020-09-27"],
        "home_fr": ["AAA", "AAA", "AAA"], "away_fr": ["BBB", "CCC", "DDD"],
        "h_qb_id": ["q1", "q1", "q2"], "a_qb_id": ["x", "y", "z"]})
    out = P.add_qb_change(d)
    assert list(out.h_qb_changed) == [0.0, 0.0, 1.0]      # first game: no history; same QB; then a change
    assert list(out.a_qb_changed) == [0.0, 0.0, 0.0]      # each away team appears once: nothing to compare with


def test_folds_train_strictly_before_test_and_standardize_on_training_only(df):
    folds = P.prepare_folds(df, P.BLOCKS["P6 strength+record"])
    assert [f["season"] for f in folds] == list(range(2010, 2024))
    for f in folds:
        assert df.season.to_numpy()[f["tr"]].max() < f["season"]
        assert set(df.season.to_numpy()[f["te"]]) == {f["season"]}
        assert np.abs(f["Xtr"].mean(axis=0)).max() < 1e-6          # training columns are centred
    # changing a TEST season's raw values must not change its own standardization statistics
    d2 = df.copy()
    d2.loc[d2.season == 2015, "win_pct_d"] += 5.0
    f1 = {f["season"]: f for f in P.prepare_folds(df, ["win_pct_d"])}
    f2 = {f["season"]: f for f in P.prepare_folds(d2, ["win_pct_d"])}
    assert np.allclose(f1[2015]["Xtr"], f2[2015]["Xtr"])            # training part of the 2015 fold unaffected
    assert not np.allclose(f1[2015]["Xte"], f2[2015]["Xte"])        # the test part moved, as it should
    # the 2016 fold's training set includes 2015, so ITS standardization legitimately changes
    assert not np.allclose(f1[2016]["Xtr"][: (df.season < 2015).sum()], f2[2016]["Xtr"][: (df.season < 2015).sum()])
    # but a fold whose training set excludes 2015 is untouched
    assert np.allclose(f1[2014]["Xtr"], f2[2014]["Xtr"]) and np.allclose(f1[2014]["Xte"], f2[2014]["Xte"])


def test_real_table_is_sane(df):
    assert set(np.unique(df.y)) <= {0.0, 0.5, 1.0}
    assert df.m.notna().all() and df.season.min() == 2006 and df.season.max() >= 2025
    assert 0.03 < df.h_qb_changed.mean() < 0.4                     # QB changes are not rare-to-zero or ubiquitous
    for cols in list(P.BLOCKS.values()) + [["elo_diff"]]:
        assert all(c in df.columns for c in cols)
    assert (df[df.season <= 2023].groupby("season").size() > 150).all()


# ----------------------------------------------------------------------------- controls (Section 8)
def test_null_calibration_placebo_layer_rejects_at_about_the_nominal_rate(df):
    """With outcomes drawn from the market alone, a real feature block should look 'significant' rarely."""
    folds = P.prepare_folds(df, P.BLOCKS["P4 head-to-head"])
    rng = np.random.default_rng(11)
    hits = 0
    n_sims = 120
    for _ in range(n_sims):
        g, _ = P.run_folds(folds, sim_outcomes(df, rng), df.m.to_numpy())
        hits += P.one_sided_z(g)["p"] < 0.05
    assert hits / n_sims <= 0.10                                    # nominal 5%; ridge makes it conservative


def test_injected_effect_is_detected_and_pure_noise_is_not(df):
    rng = np.random.default_rng(5)
    folds = P.prepare_folds(df, P.BLOCKS["P4 head-to-head"])
    y_eff = sim_outcomes(df, rng, beta=0.4, col="h2h_resid_shrunk")
    g, _ = P.run_folds(folds, y_eff, df.m.to_numpy())
    assert P.one_sided_z(g)["p"] < 0.001 and g.mean() > 0.005
    y_null = sim_outcomes(df, rng)
    g0, _ = P.run_folds(folds, y_null, df.m.to_numpy())
    assert g0.mean() < g.mean() / 3


def test_leak_control_a_feature_equal_to_the_outcome_gives_a_huge_gain(df):
    rng = np.random.default_rng(3)
    y = sim_outcomes(df, rng)
    d2 = df.copy()
    d2["leak"] = y                                                  # the outcome itself, as a 'feature'
    folds = P.prepare_folds(d2, ["leak"])
    g, _ = P.run_folds(folds, y, d2.m.to_numpy())
    assert g.mean() > 0.2


def test_with_a_huge_penalty_the_layer_model_equals_the_market(df):
    folds = P.prepare_folds(df, P.BLOCKS["P6 strength+record"])
    g, _ = P.run_folds(folds, sim_outcomes(df, np.random.default_rng(2)), df.m.to_numpy(), lam=1e9)
    assert np.abs(g).max() < 1e-4


# ----------------------------------------------------------------------------- the score test (primary statistic)
def test_score_test_has_the_right_size_and_much_more_power_than_the_gain_test(df):
    folds = P.prepare_folds(df, P.BLOCKS["P4 head-to-head"])
    m = df.m.to_numpy()
    rng = np.random.default_rng(21)
    n_sims = 400
    rej_null = 0
    for _ in range(n_sims):
        y = sim_outcomes(df, rng)
        g, rows, s = P.run_folds_scores(folds, y, m)
        rej_null += P.score_test(y[rows], m[rows], s)["p"] < 0.05
    assert 0.02 <= rej_null / n_sims <= 0.09                       # nominal 5%: the test is correctly sized
    # a modest injected effect: the score test sees it, the log-loss-gain test mostly does not
    det_score = det_gain = 0
    for _ in range(100):
        y = sim_outcomes(df, rng, beta=0.10, col="h2h_resid_shrunk")
        g, rows, s = P.run_folds_scores(folds, y, m)
        det_score += P.score_test(y[rows], m[rows], s)["p"] < 0.05 / 6
        det_gain += P.one_sided_z(g)["p"] < 0.05 / 6
    assert det_score >= 40 and det_gain <= 15


def test_score_test_gamma_is_near_one_for_a_correctly_specified_layer(df):
    folds = P.prepare_folds(df, ["h2h_resid_shrunk"])
    m = df.m.to_numpy()
    rng = np.random.default_rng(8)
    gam = []
    for _ in range(40):
        y = sim_outcomes(df, rng, beta=0.25, col="h2h_resid_shrunk")
        g, rows, s = P.run_folds_scores(folds, y, m, lam=1.0)
        gam.append(P.score_test(y[rows], m[rows], s)["gamma_hat"])
    assert 0.8 < np.mean(gam) < 1.2


def test_score_test_leak_control(df):
    rng = np.random.default_rng(4)
    y = sim_outcomes(df, rng)
    d2 = df.copy()
    d2["leak"] = y
    folds = P.prepare_folds(d2, ["leak"])
    g, rows, s = P.run_folds_scores(folds, y, d2.m.to_numpy())
    assert P.score_test(y[rows], d2.m.to_numpy()[rows], s)["z"] > 20


def test_score_scores_use_only_earlier_seasons(df):
    """Changing a test season's outcomes must not change that season's own layer scores."""
    folds = P.prepare_folds(df, ["h2h_resid_shrunk", "h2h_venue_resid_shrunk"])
    m = df.m.to_numpy()
    y = sim_outcomes(df, np.random.default_rng(1))
    y2 = y.copy()
    y2[df.season.to_numpy() == 2015] = 1.0 - y2[df.season.to_numpy() == 2015]
    _, rows1, s1 = P.run_folds_scores(folds, y, m)
    _, rows2, s2 = P.run_folds_scores(folds, y2, m)
    sel = df.season.to_numpy()[rows1] == 2015
    assert np.allclose(s1[sel], s2[sel])                           # 2015 scores come from <= 2014 data only
    assert not np.allclose(s1[df.season.to_numpy()[rows1] == 2016], s2[df.season.to_numpy()[rows2] == 2016])
