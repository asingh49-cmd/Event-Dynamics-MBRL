"""POST-HOC diagnostics for Study M's state-layer result (NOT part of the frozen design; labelled as such everywhere).

Why: the frozen test found the state layer (L2) reduces squared error of the 5/15-minute logit change. A logit-space
'no change' forecast is not exactly fair: if the PROBABILITY is a fair bet, the LOGIT drifts toward the favorite by an amount
that depends on the price level and on how much volatility is left. The state gap contains the market price (gap = Stern
logit - market logit), so L2 could be capturing that mechanical drift instead of real information. This script asks:
  1. How much does a market-price-only control (no ESPN data) reduce squared error?
  2. How much does each piece of L2 (gap alone; state without gap) reduce it?
  3. Does L2 add anything on top of the price-only control?
  4. What is the sign of the gap coefficient (does the market move toward or away from the state-implied value)?
Same folds, models, bootstrap as the frozen run; only the feature sets differ.

    .venv/bin/python scripts/stage1/diagnose_m.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inplay as I  # noqa: E402
import run_study_m as M  # noqa: E402

B = I.B


def add_price_controls(t):
    """Price-only features (no ESPN data): odd polynomials of the market logit x0, alone and times minutes since kickoff.

    The mechanical logit drift of a fair-bet probability is an odd function of the level, growing with remaining variance.
    """
    t["c_x"], t["c_x3"] = t.x0, t.x0 ** 3
    t["c_xr"], t["c_x3r"] = t.x0 * t.rel / 100.0, t.x0 ** 3 * t.rel / 100.0
    return t


PRICE = ["c_x", "c_x3", "c_xr", "c_x3r"]
SETS = {"C price-only (no ESPN)": PRICE,
        "L2 state (frozen)": I.STATE_COLS,
        "gap only": ["gap"],
        "state without gap": ["score_diff", "secs_rem", "poss", "fp"],
        "price-only + L2": PRICE + I.STATE_COLS,
        "price-only + gap": PRICE + ["gap"]}


def main():
    """Rebuild each horizon's table, score every diagnostic set, and print the gap coefficient from the last fold."""
    arch, games, mu_by_game, home_idx = M.load_inputs()
    rows = []
    for h in M.HORIZONS:
        table, _ = I.build_table(h, games, arch, mu_by_game, home_idx)
        table = add_price_controls(table.dropna(subset=I.STATE_COLS + ["x0"]).reset_index(drop=True))
        folds = I.make_folds(table)
        res = I.run_layers(table, folds, SETS, {})
        sc = I.score_layers(res, list(SETS), [], M.N_BOOT, M.SEED)
        sc["horizon"] = h
        rows.append(sc)
        # increments over the price-only control (paired, same rows): does ESPN state add anything once price is controlled?
        codes, _ = pd.factorize(res.slug.to_numpy())
        k = codes.max() + 1
        se = lambda name: np.bincount(codes, weights=((res.delta - res["mu_" + name]) ** 2).to_numpy(), minlength=k)
        for name in ("price-only + L2", "price-only + gap"):
            inc = I.boot_stat(se(name), se("C price-only (no ESPN)"), M.N_BOOT, M.SEED, "ratio")
            print("h=%d INCREMENT of %s over price-only: %.5f  95%% [%.5f, %.5f]  p=%.4f" % (h, name, inc["est"], inc["lo"], inc["hi"], inc["p"]), flush=True)
            rows.append(pd.DataFrame([{"family": "increment", "layer": name + " over price-only", **inc, "horizon": h}]))
        # direction of the gap effect: refit on all rows but the last week and read the standardized coefficients
        tr = folds[-1]["tr"]
        z, _ = I.standardize(table.iloc[tr][I.STATE_COLS].to_numpy(float), table.iloc[tr][I.STATE_COLS].to_numpy(float))
        b = I.ridge_fit(z, table.delta.to_numpy()[tr])
        print("h=%d standardized coefficients (per 1 SD):" % h, dict(zip(I.STATE_COLS, np.round(b, 4))), flush=True)
        print(sc.to_string(index=False, float_format=lambda v: "%.5f" % v), flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(M.OUT / "study_m_diagnostics_posthoc.csv", index=False)


if __name__ == "__main__":
    main()
