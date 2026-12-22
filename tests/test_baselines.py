"""Tests for the baseline library (docs/BASELINES.md, Section 7). All use small synthetic data."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
import baselines as B  # noqa: E402

KO_MIN = 100_000                     # an arbitrary kickoff minute for synthetic games


def synth_game(slug, season, week, seed, start=-400, end=200, drop=()):
    """A fake game: a random walk in logit space sampled each minute, with optional dropped minutes."""
    rng = np.random.default_rng(seed)
    mins = np.arange(KO_MIN + start, KO_MIN + end + 1)
    x = np.cumsum(rng.normal(0, 0.05, len(mins)))
    p = 1 / (1 + np.exp(-x))
    keep = np.array([m - KO_MIN not in drop for m in mins])
    return pd.DataFrame({"slug": slug, "t": mins[keep] * 60 + rng.integers(-1, 2, keep.sum()), "p": p[keep]})


def synth_world(n_weeks=6, games_per_week=3):
    """Several weeks of fake games. Returns (archive, games) shaped like the real ones."""
    arch, rows = [], []
    k = 0
    for w in range(1, n_weeks + 1):
        for g in range(games_per_week):
            slug = "g%d" % k
            arch.append(synth_game(slug, 2025, w, seed=k))
            rows.append({"slug": slug, "season": 2025, "week": w, "kickoff_ts": KO_MIN * 60})
            k += 1
    return pd.concat(arch, ignore_index=True), pd.DataFrame(rows)


# ----------------------------------------------------------------------------- price helpers
def test_clip_and_logit():
    assert B.clip_logit(0.5) == pytest.approx(0.0)
    assert B.clip_logit(0.9999) == pytest.approx(math.log(0.99 / 0.01))      # clipped at the upper bound
    assert B.clip_logit(0.0001) == pytest.approx(-math.log(0.99 / 0.01))
    assert B.clip_logit(0.75) == pytest.approx(math.log(3))


def test_grid_rounds_to_nearest_minute_fills_limited_and_flags_stale():
    t = np.array([0, 61, 119, 180, 60 * 20])       # minutes 0,1,2,3 then a 16-minute hole to minute 20
    p = np.array([0.5, 0.51, 0.52, 0.53, 0.6])
    first, price, stale = B.build_grid(t, p)
    assert first == 0 and len(price) == 21
    assert list(stale[:4]) == [False] * 4
    assert stale[4:20].all() and not stale[20]
    assert price[4] == 0.53 and price[13] == 0.53           # filled for at most MAX_FILL = 10 minutes (minutes 4..13)
    assert math.isnan(price[14])                             # then left missing


def test_kickoff_minute_junk_is_removed_and_never_used_or_propagated():
    t = np.arange(0, 6) * 60
    p = np.array([0.70, 0.70, 0.50, 0.70, 0.70, 0.70])     # minute 2 is the book-wipe junk (0.50)
    first, price, stale = B.build_grid(t, p, drop_minute=2)
    assert stale[2] and not stale[1] and not stale[3]
    assert price[2] == 0.70                                  # carried from the previous CLEAN minute
    g = (first, price, stale)
    assert B.price_at(g, 2) == 0.70                          # "price at kickoff" = last clean observation (minute 1)
    # a hole right after the junk must not be filled from the junk
    t2 = np.array([0, 60, 120, 240]); p2 = np.array([0.7, 0.7, 0.5, 0.7])
    _, pr2, st2 = B.build_grid(t2, p2, drop_minute=2)
    assert pr2[3] == 0.7 and st2[2] and st2[3]


def test_price_at_never_looks_ahead_and_respects_max_age():
    t = np.array([0, 60, 120, 180])
    p = np.array([0.40, 0.45, 0.50, 0.99])                   # a huge jump at minute 3
    g = B.build_grid(t, p)
    assert B.price_at(g, 2) == 0.50                          # the jump at minute 3 is invisible at minute 2
    g2 = B.build_grid(np.array([0, 60 * 40]), np.array([0.4, 0.45]))   # observed at minute 0 and 40
    assert math.isnan(B.price_at(g2, 25))                   # last observation is 25 minutes old (> 10)
    assert B.price_at(g2, 5) == 0.4
    assert math.isnan(B.price_at(g2, -5))                   # before the series starts


# ----------------------------------------------------------------------------- scoring
def test_logloss_and_brier_hand_values():
    assert B.logloss(1, 0.8) == pytest.approx(-math.log(0.8))
    assert B.logloss(0, 0.8) == pytest.approx(-math.log(0.2))
    assert B.logloss(0.5, 0.5) == pytest.approx(math.log(2))      # a tie scored against 0.5
    assert B.brier(1, 0.8) == pytest.approx(0.04)
    assert np.isfinite(B.logloss(1, 0.0))                          # no infinities


def test_calibration_fit_recovers_known_slope():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.1, 0.9, 20000)
    x = np.log(p / (1 - p))
    y = (rng.uniform(size=p.size) < 1 / (1 + np.exp(-(0.1 + 0.7 * x)))).astype(float)
    a, b = B.calibration_fit(y, p)
    assert b == pytest.approx(0.7, abs=0.06) and a == pytest.approx(0.1, abs=0.05)


# ----------------------------------------------------------------------------- bootstrap
def test_bootstrap_of_identical_predictors_is_exactly_zero():
    a = np.random.default_rng(0).uniform(size=50)
    r = B.boot_mean_diff(a, a, n_boot=500)
    assert r["diff"] == 0 and r["se"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_bootstrap_interval_covers_a_clear_difference_and_ratio():
    rng = np.random.default_rng(1)
    a, b = rng.uniform(0.5, 1.0, 400), rng.uniform(0.4, 0.9, 400)
    r = B.boot_mean_diff(a, b, n_boot=2000)
    assert r["lo"] < r["diff"] < r["hi"] and r["lo"] > 0           # a is clearly worse
    assert r["mdd"] == pytest.approx(2.8 * r["se"])
    num, den = rng.uniform(0.8, 1.0, 300), np.ones(300)
    q = B.boot_ratio(num, den, n_boot=1000)
    assert q["lo"] < q["pct_reduction"] < q["hi"]


def test_pooled_mean_bootstrap_matches_direct_pooled_mean():
    sm, nn = np.array([10.0, 30.0, 5.0]), np.array([100.0, 200.0, 50.0])
    r = B.boot_pooled_mean(sm, nn, n_boot=500)
    assert r["diff"] == pytest.approx(45 / 350)
    assert r["lo"] <= r["diff"] <= r["hi"]


# ----------------------------------------------------------------------------- Part B table
def test_movement_table_target_and_features_are_correct_and_causal():
    arch, games = synth_world(n_weeks=1, games_per_week=1)
    tab = B.movement_table(arch, games, horizon=5)
    d = arch[arch.slug == "g0"]
    first, price, stale = B.build_grid(d.t.to_numpy(), d.p.to_numpy())
    x = B.clip_logit(price)
    r = tab.iloc[100]
    i = int(r.rel) + KO_MIN - first                                  # row index of this origin in the grid
    assert r.delta == pytest.approx(x[i + 5] - x[i])                  # target: change over the next 5 minutes
    assert r.d1 == pytest.approx(x[i] - x[i - 1])                     # d1 is the MOST RECENT change (<= origin)
    assert r.d5 == pytest.approx(x[i - 4] - x[i - 5])
    assert r.dev10 == pytest.approx(x[i] - x[i - 9:i + 1].mean())
    assert set(tab.phase) == {"pre", "in"}
    assert tab[tab.phase == "pre"].rel.max() <= -5 and tab[tab.phase == "in"].rel.min() >= 0


def test_movement_table_excludes_rows_touching_missing_minutes():
    arch = pd.concat([synth_game("g0", 2025, 1, 0, drop=(-50,))], ignore_index=True)
    games = pd.DataFrame([{"slug": "g0", "season": 2025, "week": 1, "kickoff_ts": KO_MIN * 60}])
    rel = B.movement_table(arch, games, 1).rel.to_numpy()
    # horizon 1: an origin t is unusable if t-10..t or t+1 touches the dropped minute -50, i.e. t in -51..-40
    for bad in range(-51, -39):
        assert bad not in rel, bad
    assert -39 in rel and -52 in rel


def test_origin_range_rule_uses_origin_price_only():
    rng = np.random.default_rng(0)
    mins = np.arange(KO_MIN - 100, KO_MIN + 100)
    p = np.full(len(mins), 0.5)
    p[150:] = 0.99                                                    # market has effectively decided
    arch = pd.DataFrame({"slug": "g0", "t": mins * 60, "p": p})
    games = pd.DataFrame([{"slug": "g0", "season": 2025, "week": 1, "kickoff_ts": KO_MIN * 60}])
    tab = B.movement_table(arch, games, 1)
    assert tab.rel.max() == 49           # last eligible origin is the one just before the price hits 0.99
    assert (tab.rel[tab.rel >= 50]).empty


# ----------------------------------------------------------------------------- walk-forward honesty
def test_walk_forward_trains_only_on_strictly_earlier_weeks(monkeypatch):
    arch, games = synth_world(n_weeks=6)
    tab = B.movement_table(arch, games, 5)
    seen = []
    real = B.fit_predict_week

    def spy(train, test):
        seen.append((train.season * 100 + train.week).max() < (test.season * 100 + test.week).min())
        return real(train, test)

    monkeypatch.setattr(B, "fit_predict_week", spy)
    res = B.walk_forward_movement(tab, first_test=(2025, 3))
    assert seen and all(seen)
    assert set(res.week) == {3, 4, 5, 6}                               # weeks 1-2 are training only


def test_a_deliberately_leaky_fit_is_detected():
    """Fit volatility on the test week itself: it must look implausibly good vs honest walk-forward."""
    rng = np.random.default_rng(0)
    rows = []
    for w in range(1, 9):
        scale = 0.02 * w                                              # volatility differs week to week
        n = 3000
        rows.append(pd.DataFrame({"slug": "g%d" % w, "season": 2025, "week": w, "phase": "in", "bucket": 0,
                                  "lvl": 0, "delta": rng.normal(0, scale, n), "rel": 1,
                                  **{c: rng.normal(0, .01, n) for c in ["d1", "d2", "d3", "d4", "d5", "dev10"]}}))
    tab = pd.concat(rows, ignore_index=True)
    honest = B.walk_forward_movement(tab, first_test=(2025, 4))
    leaky_parts = []
    for w in range(4, 9):
        t = tab[tab.week == w]
        leaky_parts.append(t.join(B.fit_predict_week(t, t)))          # train == test
    leaky = pd.concat(leaky_parts)
    leaky_q = (leaky.delta ** 2 / leaky.sigma0 ** 2 + np.log(leaky.sigma0 ** 2)).mean()
    assert leaky_q < honest.q_sigma0.mean() - 0.05


# ----------------------------------------------------------------------------- the holdout rule
def test_real_archive_is_development_only_and_holdout_is_refused(monkeypatch):
    if not (B.ARCHIVE / "2026.csv.gz").exists():
        pytest.skip("archive not present")
    a = B.load_archive()
    assert a.kickoff_ts.max() < B.HOLDOUT_START_TS
    real_read = pd.read_csv

    def fake_read(path, *args, **kw):
        df = real_read(path, *args, **kw)
        df["kickoff_utc"] = "2026-12-13T18:00:00+00:00"               # pretend a holdout game slipped in
        return df

    monkeypatch.setattr(pd, "read_csv", fake_read)
    with pytest.raises(RuntimeError):
        B.load_archive()
