"""Run Study P (pre-game layers vs. the sportsbook closing line) exactly as frozen in docs/STAGE1_DESIGN.md.

    .venv/bin/python scripts/stage1/run_study_p.py

What it does (design Sections 4, 7, 8):
  1. PRIMARY: for each layer block P1..P6, walk-forward over test seasons 2010-2023 (fit on earlier seasons
     only), compute the out-of-sample layer score per game, and run the one-sided SCORE TEST. The six
     p-values are Holm-adjusted at a 5% family-wise level. Effect size = mean log-loss gain over the
     market-only model, with a game-clustered bootstrap interval (10,000 resamples, fixed seed) and a
     week-clustered interval as a sensitivity check.
  2. REPORTED BUT OUTSIDE THE FAMILY: the Elo control C0, the combined ALL block, and the penalty
     sensitivity (lambda 10 and 1000).
  3. CONTROLS: (a) shuffled outcomes (outcomes permuted across games within each season; as in the design);
     (b) ADDED, labelled as an addition: a parametric null where outcomes are drawn from the market's own
     probability, which is the cleaner "layer adds nothing" world for the score test.
  4. TRANSFER: fit each block once on 2006-2023 with the closing-line offset, freeze it, and apply it to the
     737 Polymarket development games with the Polymarket kickoff price as the offset.

The forward holdout is never touched (the Polymarket games come from the baselines' development table).
Outputs go to data/stage1/ (git-ignored, reproducible).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pregame as P  # noqa: E402

B = P.B
OUT = P.ROOT / "data" / "stage1"
N_BOOT = 10000          # bootstrap resamples (design Section 7)
SEED = 20261221         # fixed seed, recorded in the design's freeze date
N_PERM = 200            # permutations / simulated nulls for the control runs
DELTA_MIN = 0.0005      # smallest economically relevant log-loss gain (design Section 7)
FAMILY = list(P.BLOCKS)  # the six primary tests, in the order of the design


def ll_gain_ci(gain, cluster=None, n_boot=N_BOOT, seed=SEED):
    """Mean log-loss gain with a 95% bootstrap interval.

    `gain` is one number per test game. If `cluster` is given (an array of labels, e.g. season-week),
    whole clusters are resampled together instead of single games; with cluster=None each game is its own
    cluster (the game-clustered bootstrap that the design names as primary).
    """
    gain = np.asarray(gain, dtype=float)
    if cluster is None:
        return B.boot_mean_diff(gain, np.zeros(len(gain)), n_boot, seed)
    codes, uniq = pd.factorize(np.asarray(cluster))
    sums = np.bincount(codes, weights=gain)             # total gain per cluster
    cnt = np.bincount(codes).astype(float)              # games per cluster
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return {"diff": float(gain.mean()), "se": float(means.std(ddof=1)),
            "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def evaluate_block(df, cols, y, m, lam=P.LAMBDA, with_ci=True):
    """Walk-forward one block and return its test statistics (and optionally bootstrap intervals).

    Returns a dict: n_games, gain (mean log-loss gain), score-test z / p / gamma_hat, and (if with_ci)
    game- and week-clustered 95% intervals for the gain. Games are put back in row order so the
    cluster labels line up.
    """
    folds = P.prepare_folds(df, cols)
    gain, rows, s = P.run_folds_scores(folds, y, m, lam)
    order = np.argsort(rows)                              # restore game order
    gain, rows, s = gain[order], rows[order], s[order]
    t = P.score_test(y[rows], m[rows], s)
    res = {"n_games": int(len(rows)), "gain": float(gain.mean()), "z": t["z"], "p": t["p"],
           "gamma_hat": t["gamma_hat"], "gamma_se": t["gamma_se"], "score_sd": float(s.std())}
    if with_ci:
        g = ll_gain_ci(gain)
        wk = (df.season.astype(str) + "-" + df.week.astype(str)).to_numpy()[rows]
        w = ll_gain_ci(gain, cluster=wk)
        res.update({"gain_lo": g["lo"], "gain_hi": g["hi"], "gain_lo_week": w["lo"], "gain_hi_week": w["hi"]})
    return res


def primary_and_extras(df, y, m):
    """The main table: P1..P6 (Holm family), then C0 Elo, ALL, and lambda sensitivity for the family."""
    rows = []
    for name, cols in P.BLOCKS.items():
        r = evaluate_block(df, cols, y, m)
        rows.append({"block": name, "role": "primary", "lambda": P.LAMBDA, **r})
    adj, rej = P.holm([r["p"] for r in rows], alpha=0.05)
    for r, a, j in zip(rows, adj, rej):
        r["p_holm"], r["detected"] = float(a), bool(j)
    for name, cols in P.CONTROLS.items():
        rows.append({"block": name, "role": "control", "lambda": P.LAMBDA, **evaluate_block(df, cols, y, m)})
    rows.append({"block": "ALL (combined)", "role": "sensitivity", "lambda": P.LAMBDA,
                 **evaluate_block(df, P.ALL_FEATURES, y, m)})
    for lam in (10.0, 1000.0):                            # penalty sensitivity (outside the family)
        for name, cols in P.BLOCKS.items():
            rows.append({"block": name, "role": "sensitivity", "lambda": lam,
                         **evaluate_block(df, cols, y, m, lam=lam, with_ci=False)})
    return pd.DataFrame(rows)


def control_runs(df, y, m, kind, n=N_PERM, seed=SEED):
    """Rerun the six primary tests on fake outcomes and report how often they 'detect'.

    kind='shuffle': outcomes permuted across games within each season (the design's control).
    kind='parametric': outcomes redrawn as Bernoulli(market probability) (added control: a world where the
    layers truly add nothing and the market is perfectly calibrated).
    Returns the unadjusted rejection rate at 5% per block and the Holm family-wise rate. Folds are built
    once (they do not depend on outcomes).
    """
    rng = np.random.default_rng(seed + (1 if kind == "shuffle" else 2))
    folds = {nm: P.prepare_folds(df, cols) for nm, cols in P.BLOCKS.items()}
    pm = 1 / (1 + np.exp(-m))
    seasons = df.season.to_numpy()
    zs, fw = {nm: [] for nm in FAMILY}, 0
    for _ in range(n):
        if kind == "shuffle":
            yy = y.copy()
            for s in np.unique(seasons):
                ix = np.where(seasons == s)[0]
                yy[ix] = y[rng.permutation(ix)]
        else:
            yy = (rng.random(len(y)) < pm).astype(float)
        ps = []
        for nm in FAMILY:
            _, rows, s = P.run_folds_scores(folds[nm], yy, m)
            t = P.score_test(yy[rows], m[rows], s)
            zs[nm].append(t["z"])
            ps.append(t["p"])
        fw += bool(P.holm(ps, 0.05)[1].any())
    out = [{"control": kind, "block": nm, "n_sims": n, "reject_rate_5pct": float(np.mean(np.array(zs[nm]) > 1.645)),
            "mean_z": float(np.mean(zs[nm])), "sd_z": float(np.std(zs[nm]))} for nm in FAMILY]
    out.append({"control": kind, "block": "FAMILY (Holm, any of 6)", "n_sims": n, "reject_rate_5pct": fw / n,
                "mean_z": np.nan, "sd_z": np.nan})
    return pd.DataFrame(out)


def transfer(df, y, m):
    """Frozen transfer check: fit on 2006-2023 (closing line), apply to the Polymarket games (Polymarket offset).

    Features are standardized on the 2006-2023 training games only. For every block we report the score
    test and the log-loss gain on the Polymarket games, and, for comparison, the same frozen score with the
    closing line as offset on the same games.
    """
    o = pd.read_csv(B.ROOT / "data" / "baselines" / "outcomes_per_game.csv").dropna(subset=["a3"])
    te = np.where(df.game_id.isin(o.nfl_game_id).to_numpy())[0]
    poly = o.set_index("nfl_game_id").a3.reindex(df.game_id.iloc[te]).to_numpy()
    m_poly = B.clip_logit(poly)                        # Polymarket offset, clipped like every price
    tr = np.where(df.season.to_numpy() <= 2023)[0]
    blocks = dict(P.BLOCKS, **P.CONTROLS)
    blocks["ALL (combined)"] = P.ALL_FEATURES
    rows = []
    for name, cols in blocks.items():
        X = df[cols].to_numpy(dtype=float)
        ztr, zte = P._standardize(X[tr], X[te])
        b = P.fit_ridge_offset(ztr, y[tr], m[tr], P.LAMBDA)
        s = np.einsum("ij,j->i", zte, b)
        rec = {"block": name, "n_games": int(len(te))}
        for tag, off in (("poly", m_poly), ("book", m[te])):
            t = P.score_test(y[te], off, s)
            p_mkt = 1 / (1 + np.exp(-off))
            p_mod = 1 / (1 + np.exp(-(off + s)))
            g = B.logloss(y[te], p_mkt) - B.logloss(y[te], p_mod)
            ci = ll_gain_ci(g)
            rec.update({tag + "_z": t["z"], tag + "_p": t["p"], tag + "_gamma": t["gamma_hat"], tag + "_gain": float(g.mean()),
                        tag + "_lo": ci["lo"], tag + "_hi": ci["hi"]})
        rec["score_sd"] = float(s.std())
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    """Run everything and write results; print a compact table."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = P.load_pregame()
    y, m = df.y.to_numpy(dtype=float), df.m.to_numpy(dtype=float)
    n_test = int(((df.season >= P.FIRST_TEST_SEASON) & (df.season <= P.LAST_TEST_SEASON)).sum())
    print("games with closing line: %d; test games 2010-2023: %d" % (len(df), n_test), flush=True)

    res = primary_and_extras(df, y, m)
    res.to_csv(OUT / "study_p_results.csv", index=False)
    show = res[(res["lambda"] == P.LAMBDA)][["block", "role", "n_games", "gain", "gain_lo", "gain_hi", "z", "p", "p_holm", "detected", "gamma_hat"]]
    print(show.to_string(index=False, float_format=lambda v: "%.5f" % v), flush=True)
    print("elapsed %.0fs" % (time.time() - t0), flush=True)

    tr = transfer(df, y, m)
    tr.to_csv(OUT / "study_p_transfer.csv", index=False)
    print(tr[["block", "n_games", "poly_z", "poly_gain", "poly_lo", "poly_hi", "book_z", "book_gain", "poly_gamma"]]
          .to_string(index=False, float_format=lambda v: "%.5f" % v), flush=True)

    ctl = pd.concat([control_runs(df, y, m, "shuffle"), control_runs(df, y, m, "parametric")])
    ctl.to_csv(OUT / "study_p_controls.csv", index=False)
    print(ctl.to_string(index=False, float_format=lambda v: "%.3f" % v), flush=True)

    summary = {"test_games": n_test, "n_boot": N_BOOT, "seed": SEED, "n_perm": N_PERM, "delta_min": DELTA_MIN,
               "detected": res[(res.role == "primary") & (res.detected)].block.tolist(),
               "elapsed_s": time.time() - t0}
    (OUT / "study_p_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
