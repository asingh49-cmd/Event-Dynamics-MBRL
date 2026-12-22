"""Tests for the volatility model (scripts/volatility/vol_model.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "volatility"))
import vol_model as V  # noqa: E402

B = V.B


def synth(n_weeks=10, per_week=3000, seed=0, dist="normal", week_scale=False):
    """Synthetic in-game rows: scale grows with game time, depends on price level; optional heavy tails and a per-week scale shock."""
    rng = np.random.default_rng(seed)
    n = n_weeks * per_week
    rel = rng.integers(0, 180, n)
    x0 = rng.uniform(-3, 3, n)
    week = np.repeat(np.arange(1, n_weeks + 1), per_week)
    sig = 0.15 * np.exp(0.012 * rel) * np.exp(-0.15 * np.abs(x0))
    if week_scale:
        sig = sig * np.exp(0.5 * rng.normal(size=n_weeks))[week - 1]
    z = rng.standard_normal(n) if dist == "normal" else rng.standard_t(3, n) / np.sqrt(3.0)   # unit-variance heavy tails
    return pd.DataFrame({"slug": "g" + (np.arange(n) // 120).astype(str), "season": 2025, "week": week, "bucket": rel // 30,
                         "lvl": B.level_bucket(x0), "rel": rel, "x0": x0, "delta": sig * z, "sig_true": sig})


def test_hat_basis_is_a_partition_of_unity_and_interpolates():
    """Each row of the hat basis sums to 1; at a knot it is exactly that knot; halfway it splits 50/50; outside it is flat."""
    h = V.hat_basis([0.0, 7.5, 15.0, 500.0, -3.0], V.REL_KNOTS)
    assert np.allclose(h.sum(axis=1), 1.0)
    assert h[0, 0] == 1 and h[2, 1] == 1 and np.isclose(h[1, 0], 0.5) and np.isclose(h[1, 1], 0.5)
    assert h[3, -1] == 1 and h[4, 0] == 1


def test_v0_matches_the_baselines_b1b_scale():
    """V0 reproduces baselines.fit_predict_week's sigma1b exactly on the same train/test split."""
    t = synth(n_weeks=6, per_week=2500)
    t["phase"] = "in"
    for j in range(1, 6):
        t["d%d" % j] = 0.0
    t["dev10"] = 0.0
    train, test = t[t.week <= 4], t[t.week == 5]
    ref = B.fit_predict_week(train, test).sigma1b.to_numpy()
    assert np.allclose(V.V0().fit(train).sigma(test), ref)


def test_quantiles_are_ordered_for_every_model():
    """Quantiles never cross (lower levels never exceed higher ones) for V0, V1, V2."""
    t = synth(dist="t")
    for cls in V.MODELS.values():
        q = cls().fit(t[t.week <= 8]).quantiles(t[t.week > 8])
        assert (np.diff(q, axis=1) >= -1e-12).all()


def test_empirical_quantiles_fix_heavy_tails_that_gaussian_gets_wrong():
    """On heavy-tailed data the Gaussian V0 misses nominal coverage (80% interval over-covers); V1 hits it within 2 points."""
    t = synth(dist="t", seed=1)
    tr, te = t[t.week <= 8], t[t.week > 8]
    d = te.delta.to_numpy()
    c0 = V.covered(d, V.V0().fit(tr).quantiles(te), 0.80).mean()
    c1 = V.covered(d, V.V1().fit(tr).quantiles(te), 0.80).mean()
    assert c0 > 0.85 and abs(c1 - 0.80) < 0.02


def test_v2_recovers_a_planted_smooth_scale():
    """On data whose true scale is smooth in time and level, V2's predicted scale tracks the truth within about 10%."""
    t = synth(n_weeks=10, per_week=4000, seed=2)
    tr, te = t[t.week <= 8], t[t.week > 8]
    ratio = V.V2().fit(tr).sigma(te) / te.sig_true.to_numpy()
    assert 0.9 < np.median(ratio) < 1.1 and np.percentile(ratio, 5) > 0.75 and np.percentile(ratio, 95) < 1.3


def test_walk_forward_trains_only_on_strictly_earlier_weeks():
    """A spy model records the weeks it trained on; every training week is strictly before every test week."""
    seen = []

    class Spy(V.V0):
        def fit(self, train):
            seen.append(train.week.max())
            return super().fit(train)

        def quantiles(self, rows):
            seen.append(("test", rows.week.min()))
            return super().quantiles(rows)

    t = synth(n_weeks=8, per_week=2500)
    V.walk_forward(t, {"S": Spy}, first_test=(2025, 4))
    pairs = [(seen[i], seen[i + 1]) for i in range(0, len(seen), 2)]
    assert len(pairs) == 5 and all(tr < te[1] for tr, te in pairs)


def test_a_leaky_fit_would_look_better_and_so_the_harness_can_expose_leaks():
    """If training included the test week (leak), QLIKE would be clearly better when weeks differ in scale: leaks are detectable."""
    t = synth(n_weeks=8, per_week=2500, week_scale=True, seed=3)
    te = t[t.week == 8]
    honest = V.qlike(te.delta.to_numpy(), V.V0().fit(t[t.week < 8]).sigma(te)).mean()
    leaky = V.qlike(te.delta.to_numpy(), V.V0().fit(t).sigma(te)).mean()
    assert leaky < honest - 0.02


def test_pinball_and_coverage_hand_values():
    """Pinball of a perfect forecast is 0; for a forecast of 0 at delta=1 it is the mean of the levels; coverage flags inside/outside."""
    q0 = np.zeros((1, 9))
    assert V.pinball(np.array([0.0]), q0)[0] == 0.0
    assert np.isclose(V.pinball(np.array([1.0]), q0)[0], V.LEVELS.mean())
    q = np.tile(np.linspace(-1, 1, 9), (2, 1))
    assert list(V.covered(np.array([0.0, 5.0]), q, 0.90)) == [1.0, 0.0]


def test_predict_distribution_is_monotone_valid_and_centered():
    """Prices at the quantiles increase, stay inside (0, 1), and the median change is about 0 so the median price is about the current price."""
    t = synth(dist="t", seed=4)
    m = V.fit_final(t, "V1")
    out = V.predict_distribution(m, minutes_since_kickoff=100, market_logit=1.0)
    p = np.array(out["price"])
    assert (np.diff(p) >= 0).all() and p.min() > 0 and p.max() < 1
    assert abs(p[4] - out["current_price"]) < 0.02


def test_sizing_ratio_is_about_one_when_the_scale_is_right():
    """With true scale known, the RMS of dP / sigma_P is about 1 (small changes, so the delta method is accurate)."""
    rng = np.random.default_rng(5)
    x0 = rng.uniform(-2, 2, 200000)
    sig = np.full(200000, 0.05)
    delta = rng.normal(size=200000) * sig
    _, r = V.sizing_ratio(delta, x0, sig)
    assert abs(np.sqrt(np.mean(r ** 2)) - 1.0) < 0.02


# ----------------------------------------------------------------------------- V3 (late-game mixture)
def synth_mixture(n=30000, seed=0, p0=0.8, p1=-1.5, m_live=1.2, m_dec=0.4):
    """Late and early rows; late-game changes are a decided/live mixture whose live-probability falls with the lead's z-score."""
    rng = np.random.default_rng(seed)
    rel = rng.integers(60, 190, n)
    x0 = rng.uniform(-2.5, 2.5, n)
    lead = rng.uniform(0, 30, n)
    secs = np.full(n, 1800.0)
    u = V.lead_z(lead, secs)
    s = 0.2 * np.exp(0.008 * rel)
    live = rng.random(n) < 1 / (1 + np.exp(-(p0 + p1 * u)))
    mult = np.where(rel >= V.LATE_START, np.where(live, m_live, m_dec), 1.0)
    week = rng.integers(1, 11, n)
    return pd.DataFrame({"slug": "g" + (np.arange(n) // 100).astype(str), "season": 2025, "week": week, "bucket": rel // 30,
                         "lvl": B.level_bucket(x0), "rel": rel, "x0": x0, "lead_abs": lead, "secs_rem": secs,
                         "delta": s * mult * rng.standard_normal(n)})


def test_norm_cdf_matches_the_exact_function():
    """The fast CDF approximation agrees with math.erf to better than 2e-7."""
    from math import erf, sqrt
    x = np.linspace(-6, 6, 1001)
    exact = np.array([0.5 * (1 + erf(v / sqrt(2))) for v in x])
    assert np.abs(V.norm_cdf(x) - exact).max() < 2e-7


def test_lead_z_scales_with_lead_and_shrinks_with_time_left():
    """A 7-point lead is a bigger deal with 2 minutes left than with 50 minutes left; zero lead is zero."""
    assert V.lead_z(0, 1800) == 0
    assert V.lead_z(7, 120) > V.lead_z(7, 3000) * 3
    assert np.isclose(V.lead_z(13.86, 3600), 1.0)


def test_v3_equals_v2_outside_the_late_game_region():
    """For origins before LATE_START, V3's scale and quantiles are exactly V2's."""
    t = synth_mixture()
    tr, te = t[t.week <= 8], t[t.week > 8]
    v3, v2 = V.V3().fit(tr), V.V2().fit(tr)
    early = te[te.rel < 120]                         # 120 is the spec's region start (Section 11), written out on purpose
    assert len(early) > 500
    assert np.allclose(v3.sigma(early), v2.sigma(early)) and np.allclose(v3.quantiles(early), v2.quantiles(early))


def test_v3_recovers_the_planted_mixture():
    """On simulated decided/live data: live component clearly wider than the decided one; live-probability falls as the lead grows."""
    t = synth_mixture()
    m = V.V3().fit(t[t.week <= 8])
    assert 2.2 < m.m_live / m.m_dec < 4.0
    assert m.w[1] < -0.8
    rows = pd.DataFrame({"rel": [150.0] * 3, "x0": [0.0] * 3, "lead_abs": [0.0, 10.0, 25.0], "secs_rem": [1800.0] * 3})
    p = m._pi(rows)
    assert p[0] > p[1] > p[2]


def test_v3_quantiles_are_ordered_and_invert_the_mixture_cdf():
    """Quantiles never cross, and the mixture CDF evaluated at each returned quantile equals its level."""
    t = synth_mixture(seed=1)
    m = V.V3().fit(t[t.week <= 8])
    te = t[(t.week > 8) & (t.rel >= V.LATE_START)].head(400)
    q = m.quantiles(te)
    assert (np.diff(q, axis=1) >= -1e-9).all()
    s, pi = m.base.sigma(te), m._pi(te)
    for k, tau in enumerate(V.LEVELS):
        cdf = pi * V.norm_cdf(q[:, k] / (m.m_live * s)) + (1 - pi) * V.norm_cdf(q[:, k] / (m.m_dec * s))
        assert np.abs(cdf - tau).max() < 1e-4


def test_game_state_is_what_improves_v3_not_just_extra_flexibility():
    """With the live-probability driven by the lead, V3 beats V2 in the late game by a clear margin and beats the no-state control V3p too."""
    t = synth_mixture(seed=2)
    tr, te = t[t.week <= 8], t[(t.week > 8) & (t.rel >= V.LATE_START)]
    d = te.delta.to_numpy()
    loss = {n: V.qlike(d, c().fit(tr).sigma(te)).mean() for n, c in (("V2", V.V2), ("V3", V.V3), ("V3p", V.V3p))}
    assert loss["V2"] - loss["V3"] > 0.05
    assert loss["V3p"] - loss["V3"] > 0.03


def test_v3_survives_games_with_no_state_information():
    """Rows with no ESPN data (lead 0, 3600 s left) still give valid, ordered quantiles."""
    t = synth_mixture(seed=3)
    m = V.V3().fit(t[t.week <= 8])
    te = t[t.week > 8].head(500).assign(lead_abs=0.0, secs_rem=3600.0)
    q = m.quantiles(te)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= -1e-9).all()


def test_v3_components_cannot_collapse_onto_exact_zero_changes():
    """Many exactly-zero changes (price unchanged) used to let a component shrink to nothing and break the fit; now scales stay above the floor and finite."""
    t = synth_mixture(seed=4)
    late = t.rel >= 120
    t.loc[late & (t.lead_abs > 15), "delta"] = 0.0                 # decided games: no price movement at all
    m = V.V3().fit(t[t.week <= 8])
    assert m.m_dec >= V.M_FLOOR - 1e-12 and m.m_live >= V.M_FLOOR
    te = t[t.week > 8]
    assert np.isfinite(m.sigma(te)).all() and np.isfinite(m.quantiles(te)).all() and (np.abs(m.w) < 30).all()
