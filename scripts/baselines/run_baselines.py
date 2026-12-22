"""Run every baseline in docs/BASELINES.md on the DEVELOPMENT data and write the results.

    .venv/bin/python scripts/baselines/run_baselines.py

Outputs (data/baselines/, git-ignored, reproducible):
  outcomes_per_game.csv   Part A: one row per game, outcome and every predictor
  part_a_scores.csv       Part A: mean log loss / Brier per predictor (paired set)
  part_a_diffs.csv        Part A: the pre-declared differences with 95% intervals
  part_b_summary.csv      Part B: every pre-declared comparison, 3 horizons x 2 phases
  summary.json            everything above plus sample sizes, calibration and descriptive facts
The forward holdout is never loaded (see load_archive).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as B  # noqa: E402

OUT = B.ROOT / "data" / "baselines"
N_BOOT = 10000


def part_a(games, archive, summary):
    """Outcome baselines: score every predictor on one common set of games and compare to the market."""
    t = B.outcome_table(games, archive)
    t.to_csv(OUT / "outcomes_per_game.csv", index=False)
    summary["part_a_sample"] = {"games_total": int(len(t)), "missing_kickoff_price": int(t.a3.isna().sum()),
                                "missing_book": int(t.book_p.isna().sum()), "missing_elo": int(t.elo_p.isna().sum())}
    common = t.dropna(subset=["a3", "elo_p", "book_p", "a0"]).reset_index(drop=True)
    summary["part_a_sample"]["games_common_set"] = int(len(common))
    preds = {"A0 constant": "a0", "A1 Elo": "elo_p", "A2 sportsbook close": "book_p", "A3 Polymarket at kickoff": "a3"}

    # --- mean scores per predictor on the common set (with game-bootstrap intervals for the mean)
    rows = []
    for label, col in preds.items():
        ll, br = B.logloss(common.y, common[col]), B.brier(common.y, common[col])
        m = B.boot_mean_diff(ll, np.zeros(len(ll)), n_boot=2000)
        rows.append({"predictor": label, "n_games": len(common), "log_loss": ll.mean(), "ll_lo": m["lo"],
                     "ll_hi": m["hi"], "brier": br.mean()})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "part_a_scores.csv", index=False)

    # --- the pre-declared differences (candidate minus market at kickoff; positive = candidate worse)
    diffs = []
    ll3 = B.logloss(common.y, common.a3)
    for label, col in list(preds.items())[:3]:
        d = B.boot_mean_diff(B.logloss(common.y, common[col]), ll3, N_BOOT)
        diffs.append({"comparison": "%s minus A3 (log loss)" % label, **d})
    for label, col in (("A3-24h", "a3_24h"), ("A3-6h", "a3_6h"), ("A3-1h", "a3_1h")):
        sub = common.dropna(subset=[col])
        d = B.boot_mean_diff(B.logloss(sub.y, sub[col]), B.logloss(sub.y, sub.a3), N_BOOT)
        diffs.append({"comparison": "%s minus A3 at kickoff (log loss)" % label, **d})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "part_a_diffs.csv", index=False)

    # --- by season, descriptive
    by_season = {}
    for s_, d in common.groupby("season"):
        by_season[int(s_)] = {"n": int(len(d)), **{lab: float(B.logloss(d.y, d[c]).mean()) for lab, c in preds.items()}}
    # --- calibration of the market at kickoff, with a game bootstrap
    a, b = B.calibration_fit(common.y, common.a3)
    rng = np.random.default_rng(1)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(common), len(common))
        boots.append(B.calibration_fit(common.y.to_numpy()[i], common.a3.to_numpy()[i]))
    boots = np.array(boots)
    calib = {"intercept": a, "slope": b, "slope_ci": [float(np.percentile(boots[:, 1], 2.5)), float(np.percentile(boots[:, 1], 97.5))],
             "intercept_ci": [float(np.percentile(boots[:, 0], 2.5)), float(np.percentile(boots[:, 0], 97.5))]}
    # --- how fast the market resolves uncertainty during the game (descriptive)
    ingame = {}
    for col, mins in (("a3", 0), ("in30", 30), ("in60", 60), ("in120", 120)):
        d = t.dropna(subset=[col])
        ingame[mins] = {"n": int(len(d)), "log_loss": float(B.logloss(d.y, d[col]).mean())}
    # --- the same predictors on the out-of-sample test weeks only (2025 week 1 onward), descriptive
    test = common[common.season >= 2025]
    on_test = {lab: float(B.logloss(test.y, test[c]).mean()) for lab, c in preds.items()}
    summary.update({"part_a_scores": scores.to_dict("records"), "part_a_diffs": diffs.to_dict("records"),
                    "part_a_by_season": by_season, "calibration_a3": calib, "in_game_log_loss_a3": ingame,
                    "part_a_on_2025plus_games": {"n": int(len(test)), **on_test}})
    return scores, diffs


def part_b(games, archive, summary):
    """Movement baselines: martingale (constant/learned volatility) and the short-memory linear model."""
    rows, descr = [], {}
    for h in B.HORIZONS:
        tab = B.movement_table(archive, games, h)
        res = B.walk_forward_movement(tab)
        for phase in ("pre", "in"):
            r = res[res.phase == phase]
            g = r.groupby("slug").agg(n=("delta", "size"), se0=("se0", "sum"), se2=("se2", "sum"),
                                      q0=("q_sigma0", "sum"), q1=("q_sigma1", "sum"), q1b=("q_sigma1b", "sum"))
            # (1) mean forecast: martingale vs short-memory linear model, % reduction in squared error
            m = B.boot_ratio(g.se2, g.se0, N_BOOT)
            rows.append({"horizon_min": h, "phase": phase, "comparison": "B2 vs martingale: % reduction in squared error",
                         "n_games": m["n_games"], "n_obs": int(g.n.sum()), "estimate": m["pct_reduction"],
                         "se": m["se"], "lo": m["lo"], "hi": m["hi"], "mdd": 2.8 * m["se"]})
            # (2) spread forecasts, QLIKE loss differences (positive = first model worse)
            for lab, a_, b_ in (("B0 minus B1 (QLIKE)", "q0", "q1"), ("B1 minus B1b (QLIKE)", "q1", "q1b")):
                d = B.boot_pooled_mean(g[a_] - g[b_], g.n, N_BOOT)
                rows.append({"horizon_min": h, "phase": phase, "comparison": lab, "n_games": d["n_games"],
                             "n_obs": int(g.n.sum()), "estimate": d["diff"], "se": d["se"], "lo": d["lo"],
                             "hi": d["hi"], "mdd": d["mdd"]})
            descr["h%d_%s" % (h, phase)] = {
                "n_obs_test": int(len(r)), "rms_change": float(np.sqrt(r.se0.mean())),
                "share_zero_change": float((r.delta == 0).mean()),
                "mean_sigma0": float(r.sigma0.mean())}
        # descriptive: full-development-sample least-squares coefficients (NOT used for scoring)
        for phase in ("pre", "in"):
            tr = tab[tab.phase == phase]
            cols = ["d1", "d2", "d3", "d4", "d5", "dev10"]
            beta = np.linalg.lstsq(tr[cols].to_numpy(), tr.delta.to_numpy(), rcond=None)[0]
            descr["h%d_%s" % (h, phase)]["full_sample_ols_coefficients"] = dict(zip(cols, map(float, beta)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "part_b_summary.csv", index=False)
    summary["part_b_descriptive"] = descr
    summary["part_b_n_comparisons"] = int(len(out))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = B.load_archive()
    games = B.load_games(archive)
    summary = {"development_games": int(len(games)), "seasons": sorted(int(x) for x in games.season.unique())}
    pd.set_option("display.width", 200)
    print("development games:", len(games))
    scores, diffs = part_a(games, archive, summary)
    print("\n=== Part A: scores on the common game set ===\n", scores.round(4).to_string(index=False))
    print("\n=== Part A: pre-declared differences (positive = worse than Polymarket at kickoff) ===\n",
          diffs.round(4).to_string(index=False))
    print("\ncalibration of Polymarket at kickoff:", {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3))
                                                    for k, v in summary["calibration_a3"].items()})
    partb = part_b(games, archive, summary)
    print("\n=== Part B: 18 pre-declared comparisons ===\n", partb.round(5).to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
