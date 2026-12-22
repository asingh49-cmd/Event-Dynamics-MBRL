"""Tests for the Study M cost backtest helpers (scripts/stage1/backtest_m.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "stage1"))
import backtest_m as K  # noqa: E402


def _rows():
    """Two rows: one price rising 0.50 -> 0.60 (entry 0.52), one falling 0.50 -> 0.40 (entry 0.48); fee rate 0.05."""
    return pd.DataFrame({"p0": [0.5, 0.5], "p1": [0.52, 0.48], "p2": [0.6, 0.4], "fee_rate": [0.05, 0.05]})


def test_trade_profit_direction_costs_and_fees():
    """Predicting 'up' on the rising row and 'down' on the falling row both gain 8 cents gross; costs are the 1 cent spread plus fees."""
    t = _rows()
    dp, net = K.trade_profit(t, pd.Series([0.4, -0.4]), cost=True)
    _, gross = K.trade_profit(t, pd.Series([0.4, -0.4]), cost=False)
    assert np.allclose(gross, [0.08, 0.08])
    fee0 = 0.05 * (0.52 * 0.48 + 0.6 * 0.4)
    assert np.isclose(net[0], 0.08 - 0.01 - fee0)
    _, wrong = K.trade_profit(t, pd.Series([-0.4, 0.4]), cost=False)         # wrong direction loses the same amount
    assert np.allclose(wrong, [-0.08, -0.08])


def test_threshold_uses_only_earlier_weeks():
    """A fantastic week-3 result must not influence the threshold chosen for week 3 (or earlier weeks)."""
    n = 300
    dp = np.full(3 * n, 0.03)
    net = np.concatenate([np.full(n, -0.01), np.full(n, -0.01), np.full(n, 0.5)])   # only the third week is profitable
    wk = np.repeat([1, 2, 3], n)
    assert K.pick_threshold(dp, net, wk, 3) is None          # weeks 1-2 never profitable -> no trading in week 3
    assert K.pick_threshold(dp, net, wk, 4) is not None      # by week 4, week 3's profit is legitimately in the past
    assert K.pick_threshold(dp, net, wk, 1) is None          # no earlier week at all
