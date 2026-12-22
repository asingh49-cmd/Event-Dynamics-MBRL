"""Design-time power analysis for Study P (docs/STAGE1_DESIGN.md, Section 11.1).

Question answered BEFORE any real result is looked at: "if a layer had a true effect of a given size,
how often would our pipeline detect it?"

Method (semi-synthetic, so real outcomes are never used):
  1. Take the real games (2006-2025) and their real market offsets and real feature values.
  2. Make up outcomes: each game's home-win probability is the market probability PLUS an injected
     effect of `beta` log-odds per standard deviation of one chosen feature of the block.
  3. Run the exact walk-forward pipeline (test seasons 2010-2023) on those outcomes.
  4. Record whether the layer is detected by TWO statistics, each at the plain 5% level and at the Holm
     first-step level 5%/6 (the strictest a single test faces in a family of 6):
       - "gain test": one-sided z-test on the mean log-loss gain (the draft primary statistic; found
         to be nearly powerless for small effects because the gain is second-order in the effect);
       - "score test": the one-parameter score test on the walk-forward layer score (first-order in the
         effect; this became the primary statistic after this analysis).
  5. Repeat many times. beta = 0 measures the false-positive rate ("size"); beta > 0 measures power.

Also reported: the TRUE expected log-loss gain of each injected effect, to compare with delta_min
(0.0005), the smallest gain that could pay for trading costs.

Run:  .venv/bin/python scripts/stage1/power_study_p.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pregame as P  # noqa: E402

N_SIMS = 400
BETAS = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30]       # log-odds per SD of the injected feature
INJECT = {                                               # one realistic feature per block
    "P1 schedule": "rest_diff", "P2 environment": "wind", "P3 starting QB": "h_qb_changed",
    "P4 head-to-head": "h2h_resid_shrunk", "P5 game type": "div_game", "P6 strength+record": "pdpg_d"}
DELTA_MIN = 0.0005
OUT = P.ROOT / "data" / "stage1"


def true_gain(df, test_rows, eff):
    """Exact expected log-loss gain of knowing the injected effect, averaged over the test games.

    Equals the mean KL divergence between the true probability and the market probability.
    """
    m = df.m.to_numpy()[test_rows]
    pt = 1 / (1 + np.exp(-(m + eff[test_rows])))
    pm = 1 / (1 + np.exp(-m))
    return float(np.mean(pt * np.log(pt / pm) + (1 - pt) * np.log((1 - pt) / (1 - pm))))


def run_block(df, name, cols, inject_col, lam, rng):
    """Simulate N_SIMS data sets per beta for one block; return a list of result rows."""
    folds = P.prepare_folds(df, cols)
    test_rows = np.concatenate([f["te"] for f in folds])
    x = df[inject_col].to_numpy(dtype=float)
    z = np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x))     # standardized injected feature
    m = df.m.to_numpy()
    results = []
    for beta in BETAS:
        eff = beta * z
        p_true = 1 / (1 + np.exp(-(m + eff)))
        gains, det05, det_holm, sc05, sc_holm = [], 0, 0, 0, 0
        for _ in range(N_SIMS):
            y = (rng.uniform(size=len(df)) < p_true).astype(float)
            g, rows, sc = P.run_folds_scores(folds, y, m, lam)
            r = P.one_sided_z(g)
            gains.append(r["mean"])
            det05 += r["p"] < 0.05
            det_holm += r["p"] < 0.05 / 6
            t = P.score_test(y[rows], m[rows], sc)
            sc05 += t["p"] < 0.05
            sc_holm += t["p"] < 0.05 / 6
        results.append({"block": name, "injected_feature": inject_col, "lambda": lam, "beta_per_sd": beta,
                     "true_gain": true_gain(df, test_rows, eff), "mean_estimated_gain": float(np.mean(gains)),
                     "gain_test_5pct": det05 / N_SIMS, "gain_test_holm": det_holm / N_SIMS,
                     "score_test_5pct": sc05 / N_SIMS, "score_test_holm": sc_holm / N_SIMS})
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = P.load_pregame()
    test = df[(df.season >= P.FIRST_TEST_SEASON) & (df.season <= P.LAST_TEST_SEASON)]
    print("games 2006-2025 with a closing line: %d; walk-forward test games 2010-2023: %d" % (len(df), len(test)))
    rng = np.random.default_rng(2026)
    rows = []
    for name, cols in P.BLOCKS.items():
        rows += run_block(df, name, cols, INJECT[name], P.LAMBDA, rng)
    for lam in (10.0, 1000.0):                                   # sensitivity of power to the fixed penalty
        for name in ("P4 head-to-head", "P6 strength+record"):
            rows += run_block(df, name, P.BLOCKS[name], INJECT[name], lam, rng)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "power_p.csv", index=False)

    pd.set_option("display.width", 220)
    main_ = res[res["lambda"] == P.LAMBDA]
    print("\n=== Power by block (lambda = 100). 'size' row is beta = 0. ===")
    for name, d in main_.groupby("block", sort=False):
        print("\n%s (injected on %s)" % (name, d.injected_feature.iloc[0]))
        print(d[["beta_per_sd", "true_gain", "mean_estimated_gain", "gain_test_5pct", "gain_test_holm",
                 "score_test_5pct", "score_test_holm"]].round(5).to_string(index=False))
    # smallest tested effect detected with >= 80% power at the strict (Holm first step) level, per statistic
    print("\n=== Smallest tested effect with >= 80% power at the strict level ===")
    summ = []
    for name, d in main_.groupby("block", sort=False):
        row = {"block": name}
        for stat, col in (("gain_test", "gain_test_holm"), ("score_test", "score_test_holm")):
            ok = d[d[col] >= 0.8]
            row["min_beta_" + stat] = ok.beta_per_sd.iloc[0] if len(ok) else None
            row["true_gain_" + stat] = ok.true_gain.iloc[0] if len(ok) else None
        z = d[d.beta_per_sd == 0]
        row["false_pos_score_5pct"] = float(z.score_test_5pct.iloc[0])
        row["false_pos_score_holm"] = float(z.score_test_holm.iloc[0])
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "power_p_summary.csv", index=False)
    print(summ.round(5).to_string(index=False))
    print("\n=== Sensitivity to lambda (P4, P6) ===")
    sens = res[res.block.isin(["P4 head-to-head", "P6 strength+record"])]
    print("score test, strict level:")
    print(sens.pivot_table(index=["block", "beta_per_sd"], columns="lambda", values="score_test_holm").round(3).to_string())
    print("\ndelta_min = %.4f (smallest gain that could pay for costs if spread over all games)" % DELTA_MIN)


if __name__ == "__main__":
    main()
