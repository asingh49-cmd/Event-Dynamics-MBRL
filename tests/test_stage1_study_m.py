"""Tests for Study M (scripts/stage1/inplay.py): feature timing, sign conventions, models, leakage controls."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "stage1"))
import inplay as I  # noqa: E402


def test_stern_probability_basics():
    """Even game at kickoff with no spread = 50%; a 7-point lead with a minute left is nearly certain; a home favorite raises it."""
    assert abs(float(I.stern_prob(0, 3600, 0.0)) - 0.5) < 1e-9
    assert float(I.stern_prob(7, 60, 0.0)) > 0.99
    assert float(I.stern_prob(0, 3600, 6.0)) > 0.6
    assert float(I.stern_prob(-7, 60, 0.0)) < 0.01


def _st():
    """A tiny state timeline: plays stamped at t=100, 200, 300."""
    return {"ts": np.array([100.0, 200.0, 300.0]), "score_diff": np.array([0.0, 7.0, 7.0]), "secs_rem": np.array([3500.0, 3000.0, 2900.0]),
            "poss": np.array([1.0, -1.0, 1.0]), "ytg": np.array([75.0, 40.0, 60.0])}


def test_state_uses_last_play_at_or_before_origin_and_never_a_later_one():
    """Before the first stamp: default state. Exactly on a stamp: that play. Between stamps: the earlier play."""
    s = I.state_at(_st(), [50, 100, 199, 200, 299, 1000])
    assert list(s["score_diff"]) == [0, 0, 0, 7, 7, 7]
    assert list(s["secs_rem"]) == [3600, 3500, 3500, 3000, 3000, 2900]
    assert list(s["poss"]) == [0, 1, 1, -1, -1, 1]


def test_flow_window_excludes_the_last_30_seconds_and_signs_volume():
    """Trades within 30 s before the origin are excluded; older trades count with their sign; windows are 1/5/15 minutes."""
    ts = np.array([1000.0, 1100.0, 1250.0, 1270.0, 1299.0])          # origin T = 1300
    signed = np.array([10.0, -4.0, 5.0, 100.0, 1000.0])              # the last two are within 30 s of T (>= 1270)
    f = I.flow_features(ts, signed, [1300.0], 0.0)
    assert np.isclose(f["a_sv15"][0], np.log1p(11.0))                # 10 - 4 + 5 = 11 (1270 and 1299 excluded)
    assert np.isclose(f["sv1"][0], np.log1p(5.0))                    # last minute before the cutoff (1210, 1270): only the 1250 trade
    assert np.isclose(f["sv5"][0], np.log1p(11.0))                   # all three inside 5 minutes
    f2 = I.flow_features(ts, signed, [1320.0], 0.0)                  # origin 1320: cutoff 1290, so 1270 is allowed, 1299 still not
    assert np.isclose(f2["a_sv15"][0], np.log1p(111.0))
    f3 = I.flow_features(ts, signed, [1330.0], 0.0)                  # origin 1330: cutoff 1300, now 1299 is allowed too
    assert np.isclose(f3["a_sv15"][0], np.log1p(1111.0))


def test_flow_never_uses_a_trade_after_the_origin():
    """Adding a huge trade AFTER the origin must not change any flow feature at that origin."""
    ts = np.array([1000.0, 1100.0]); signed = np.array([3.0, -1.0])
    a = I.flow_features(ts, signed, [1300.0], 0.0)
    b = I.flow_features(np.append(ts, 1301.0), np.append(signed, 1e6), [1300.0], 0.0)
    assert all(np.allclose(a[k], b[k]) for k in a)


def test_load_flow_sign_convention(tmp_path, monkeypatch):
    """BUY home and SELL away are +size; SELL home and BUY away are -size; duplicate rows are dropped."""
    pd.DataFrame({"timestamp": [1, 2, 3, 4, 4], "side": ["BUY", "SELL", "BUY", "SELL", "SELL"], "outcome_index": [0, 0, 1, 1, 1],
                  "size": [10.0, 20.0, 30.0, 40.0, 40.0], "price": .5, "token_id": "t", "transaction_hash": "h"}).to_csv(tmp_path / "g.csv.gz", index=False)
    monkeypatch.setattr(I, "TRADES", tmp_path)
    ts, s = I.load_flow("g", home_idx=0)
    assert list(s) == [10.0, -20.0, -30.0, 40.0]


def test_ridge_and_scale_fits_recover_known_parameters():
    """Ridge recovers a planted slope; the QLIKE scale fit recovers a planted log-variance slope."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2)); y = X @ np.array([0.5, -0.2]) + rng.normal(size=20000)
    assert np.allclose(I.ridge_fit(X, y, lam=1.0), [0.5, -0.2], atol=0.03)
    Z = rng.normal(size=(40000, 1)); base = np.zeros(40000)
    d = rng.normal(size=40000) * np.exp(0.5 * (0.6 * Z[:, 0]))
    assert abs(I.scale_fit(Z, d ** 2, base, lam=1.0)[0] - 0.6) < 0.05


def test_standardize_uses_training_statistics_only():
    """Test columns are shifted/scaled by the TRAIN mean and std, never their own."""
    tr = np.array([[0.0], [2.0]]); te = np.array([[10.0]])
    ztr, zte = I.standardize(tr, te)
    assert np.isclose(zte[0, 0], (10 - 1.0) / 1.0)


def _synthetic(n_games=80, leak=False, seed=0):
    """A synthetic in-game table: 80 games over 8 weeks, a real predictor `x` of the target, a noise column and (optionally) a leak."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for rel in range(20, 150, 3):
            rows.append({"slug": "g%d" % g, "season": 2025, "week": 1 + g % 8, "phase": "in", "bucket": rel // 30,
                         "lvl": int(rng.integers(0, 3)), "rel": rel})
    t = pd.DataFrame(rows)
    n = len(t)
    t["x"], t["noise"] = rng.normal(size=n), rng.normal(size=n)
    t["delta"] = 0.4 * t.x + rng.normal(size=n)
    for j in range(1, 6):
        t["d%d" % j] = rng.normal(size=n)
    t["dev10"] = rng.normal(size=n)
    if leak:
        t["leak"] = t.delta
    return t


def _run(t, cols):
    """Walk-forward + score one mean layer on synthetic data; first test week is week 4."""
    folds = I.make_folds(t, first_test=(2025, 4))
    res = I.run_layers(t, folds, {"L": cols}, {})
    return I.score_layers(res, ["L"], [], n_boot=300).iloc[0]


def test_planted_signal_is_found_placebo_is_not_and_leak_is_huge():
    """Mean layer: a real predictor gives a clear reduction, noise gives ~0, and the target itself as a feature gives a huge reduction."""
    t = _synthetic(leak=True)
    assert _run(t, ["x"])["est"] > 0.05 and _run(t, ["x"])["p"] < 0.01
    assert abs(_run(t, ["noise"])["est"]) < 0.01
    assert _run(t, ["leak"])["est"] > 0.9


def test_folds_train_only_on_strictly_earlier_weeks():
    """Every fold's training rows are from weeks strictly before the test week."""
    t = _synthetic()
    for f in I.make_folds(t, first_test=(2025, 4)):
        assert t.week.to_numpy()[f["tr"]].max() < t.week.to_numpy()[f["te"]].min()
