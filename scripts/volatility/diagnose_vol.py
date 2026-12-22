"""POST-HOC diagnostic (not part of the pre-declared criteria): why does the risk-sizing check fail in late-game buckets?

Two competing explanations:
  (a) the scale forecast itself is miscalibrated late in the game (decided games barely move, close games move a lot), or
  (b) the delta-method conversion sigma_P = p(1-p) sigma overstates probability moves when logit moves are large (the price saturates).
Test: per game-time bucket, compute the RMS of (1) the logit-space standardized change delta / sigma (no conversion involved),
(2) dP / sigma_P with the delta method (the pre-declared check), (3) dP / sigma_P with an EXACT transform that integrates
sigmoid(x0 + sigma z) - sigmoid(x0) over a standard normal z (Gauss-Hermite). If (1) is about 1 but (2) is below 1 while (3) is closer to 1, the
shortfall is the delta method; if (1) is also off, the scale forecast itself is wrong in that bucket.

    .venv/bin/python scripts/volatility/diagnose_vol.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vol_model as V  # noqa: E402

B = V.B
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(30)      # nodes/weights for integrals against exp(-z^2/2)
GH_W = GH_W / GH_W.sum()                                  # normalized to a standard normal expectation


def exact_sigma_p(x0, sigma):
    """sqrt( E[(sigmoid(x0 + sigma z) - sigmoid(x0))^2] ) for z ~ N(0,1): the exact probability-space RMS of a Gaussian logit move."""
    p0 = 1 / (1 + np.exp(-x0))
    dp = 1 / (1 + np.exp(-(x0[:, None] + sigma[:, None] * GH_X[None, :]))) - p0[:, None]
    return np.sqrt(np.einsum("nk,k->n", dp ** 2, GH_W))


def main():
    """Rebuild each horizon's walk-forward predictions and print the three ratios per bucket for V0 and V2."""
    arch = B.load_archive()
    games = B.load_games(arch)
    out = []
    for h in (5, 15):
        rows = V.build_rows(h, games, arch)
        test, sig, _ = V.walk_forward(rows, {"V0": V.V0, "V2": V.V2})
        d, x0 = test.delta.to_numpy(), test.x0.to_numpy()
        for m in ("V0", "V2"):
            dp, r_delta = V.sizing_ratio(d, x0, sig[m])
            r_exact = dp / exact_sigma_p(x0, sig[m])
            for bk, ix in pd.Series(np.arange(len(test))).groupby(test.bucket.to_numpy()).groups.items():
                ix = np.array(list(ix))
                if len(ix) < 500:
                    continue
                out.append({"horizon": h, "model": m, "bucket": bk, "rows": len(ix),
                            "logit_space": float(np.sqrt(np.mean((d[ix] / sig[m][ix]) ** 2))),
                            "delta_method": float(np.sqrt(np.mean(r_delta[ix] ** 2))),
                            "exact_transform": float(np.sqrt(np.mean(r_exact[ix] ** 2)))})
    t = pd.DataFrame(out)
    t.to_csv(V.ROOT / "data" / "volatility" / "vol_sizing_diagnostic_posthoc.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
