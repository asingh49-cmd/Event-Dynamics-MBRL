"""Evaluate the volatility models exactly as specified in docs/VOLATILITY_MODEL_SCOPE.md (Sections 5, 6, 10).

    .venv/bin/python scripts/volatility/run_vol_eval.py

For horizons 5 and 15 minutes: walk-forward by week from 2025 week 1 (training on strictly earlier weeks) for V0, V1, V2;
QLIKE, pinball loss and interval coverage with game-clustered bootstrap; coverage by (bucket, level) cell, by season and just after a
scoring play; the risk-sizing check; then the pre-declared selection rule and the success criteria. The forward holdout is never
loaded (baselines.load_archive refuses it). Outputs: data/volatility/*.csv and summary.json; the chosen final model is saved there.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vol_model as V  # noqa: E402

B = V.B
OUT = B.ROOT / "data" / "volatility"
HORIZONS = (5, 15)
MIN_ROWS = 500          # a cell/bucket needs this many test rows to be judged
STEP = 0.007            # criterion 3: smallest improvement that earns added complexity (own units)
N_BOOT = 10000


def scoring_flags(test, games):
    """True for test rows whose origin is within 10 minutes AFTER an ESPN-stamped scoring play (a calibration diagnostic only)."""
    meta = games.set_index("slug")
    flag = np.zeros(len(test), dtype=bool)
    slugs = test.slug.to_numpy()
    for slug, ix in pd.Series(np.arange(len(test))).groupby(slugs).groups.items():
        gid, ko = meta.loc[slug, "nfl_game_id"], int(meta.loc[slug, "kickoff_ts"] // 60)
        plays = json.load(gzip.open(B.ROOT / "data" / "espn" / "plays" / ("%s.json.gz" % gid)))
        stamps = np.array([pd.Timestamp(p["wallclock"]).timestamp() / 60.0 for p in plays if p.get("scoringPlay") and p.get("wallclock")])
        if len(stamps) == 0:
            continue
        origin = ko + test.rel.to_numpy()[list(ix)]
        flag[list(ix)] = ((origin[:, None] - stamps[None, :] >= 0) & (origin[:, None] - stamps[None, :] <= 10)).any(axis=1)
    return flag


def evaluate_horizon(h, games, archive, models=V.MODELS, with_state=False, pairs=(("V0", "V1"), ("V1", "V2"), ("V0", "V2")),
                     sizing_models=("V0", "V2")):
    """Run the walk-forward for one horizon and return all result tables plus the per-model criteria.

    Defaults reproduce the original V0-V2 evaluation. For V3 pass models=V.MODELS_V3, with_state=True and the pairs to compare;
    paired improvements are reported on all rows and, separately, on the late-game region (rel >= LATE_START).
    """
    rows = V.build_rows(h, games, archive, with_state=with_state)
    test, sig, qs = V.walk_forward(rows, models)
    d, g = test.delta.to_numpy(), test.slug.to_numpy()
    loss = {m: {"qlike": V.qlike(d, sig[m]), "pinball": V.pinball(d, qs[m])} for m in models}
    cov = {m: {n: V.covered(d, qs[m], n) for n in V.INTERVALS} for m in models}
    res = {"n_rows": len(test), "n_games": int(test.slug.nunique())}

    main = []                                              # overall metrics with intervals
    for m in models:
        r = {"horizon": h, "model": m}
        for k in ("qlike", "pinball"):
            b = V.boot_pooled(loss[m][k], g, N_BOOT)
            r.update({k: b["est"], k + "_lo": b["lo"], k + "_hi": b["hi"]})
        for n in V.INTERVALS:
            b = V.boot_pooled(cov[m][n], g, N_BOOT)
            r.update({"cov%d" % round(100 * n): b["est"], "cov%d_lo" % round(100 * n): b["lo"], "cov%d_hi" % round(100 * n): b["hi"]})
        main.append(r)
    main = pd.DataFrame(main)

    diffs = []                                             # paired improvements (positive = the newer model is better)
    late = (test.rel >= V.LATE_START).to_numpy()
    for a, b_ in pairs:
        for k in ("qlike", "pinball"):
            for region, mask in (("all", np.ones(len(test), dtype=bool)), ("late", late)):
                bs = V.boot_pooled((loss[a][k] - loss[b_][k])[mask], g[mask], N_BOOT)
                diffs.append({"horizon": h, "old": a, "new": b_, "metric": k, "region": region, "improvement": bs["est"], "lo": bs["lo"], "hi": bs["hi"]})
    diffs = pd.DataFrame(diffs)

    cells = []                                             # coverage by (bucket, level) cell with enough rows
    for (bk, lv), ix in pd.Series(np.arange(len(test))).groupby([test.bucket.to_numpy(), test.lvl.to_numpy()]).groups.items():
        if len(ix) < MIN_ROWS:
            continue
        ix = np.array(list(ix))
        for m in models:
            for n in V.INTERVALS:
                b = V.boot_pooled(cov[m][n][ix], g[ix], 2000)
                cells.append({"horizon": h, "bucket": bk, "lvl": lv, "model": m, "nominal": n, "rows": len(ix), "coverage": b["est"],
                              "lo": b["lo"], "hi": b["hi"], "off_by": b["est"] - n})
    cells = pd.DataFrame(cells)

    sub = []                                               # diagnostics: by season, and just after a scoring play
    after = scoring_flags(test, games)
    for name, mask in [("season %d" % s, (test.season == s).to_numpy()) for s in sorted(test.season.unique())] + \
                      [("within 10 min after a scoring play", after), ("other times", ~after)]:
        for m in models:
            sub.append({"horizon": h, "subset": name, "model": m, "rows": int(mask.sum()),
                        **{"cov%d" % round(100 * n): float(cov[m][n][mask].mean()) for n in V.INTERVALS}})
    sub = pd.DataFrame(sub)

    sizing = []                                            # risk-sizing check per game-time bucket
    dp_all = None
    for m in sizing_models:
        dp, r = V.sizing_ratio(d, test.x0.to_numpy(), sig[m])
        dp_all = dp
        for bk, ix in pd.Series(np.arange(len(test))).groupby(test.bucket.to_numpy()).groups.items():
            ix = np.array(list(ix))
            sizing.append({"horizon": h, "model": m, "bucket": bk, "rows": len(ix), "ratio_model": float(np.sqrt(np.mean(r[ix] ** 2))),
                           "ratio_constant_size": float(np.sqrt(np.mean(dp[ix] ** 2)) / np.sqrt(np.mean(dp ** 2)))})
    sizing = pd.DataFrame(sizing)
    return main, diffs, cells, sub, sizing, res, rows


def criteria(h, model, main, diffs, cells, sizing):
    """Success criteria 1, 2, 4 of the scope for one horizon and model. Returns a dict of booleans and the failing details."""
    m = main[(main.horizon == h) & (main.model == model)].iloc[0]
    c1_overall = all(abs(m["cov%d" % k] - k / 100) <= 0.02 for k in (80, 90, 95))
    cc = cells[(cells.horizon == h) & (cells.model == model)]
    c1_cells = bool((cc.off_by.abs() <= 0.05).all()) if len(cc) else True
    worse = diffs[(diffs.horizon == h) & (diffs.old == "V0") & (diffs.new == model) & (diffs.region == "all")]
    c2 = bool((worse.improvement >= 0).all()) if model != "V0" else True          # no worse than V0 (positive improvement = better)
    sz = sizing[(sizing.horizon == h) & (sizing.model == ("V0" if model in ("V0", "V1") else model)) & (sizing.rows >= MIN_ROWS)]
    c4 = bool(sz.ratio_model.between(0.85, 1.15).all())
    return {"c1_overall": bool(c1_overall), "c1_cells": c1_cells, "c2_no_worse": c2, "c4_sizing": c4,
            "passes_all": bool(c1_overall and c1_cells and c2 and c4),
            "worst_cell_off_by": float(cc.off_by.abs().max()) if len(cc) else 0.0}


def improves(h, old, new, diffs, region="all"):
    """Criterion 3: the newer model earns its place only if QLIKE or pinball improves by >= STEP with an interval excluding zero."""
    d = diffs[(diffs.horizon == h) & (diffs.old == old) & (diffs.new == new) & (diffs.region == region)]
    return bool(((d.improvement >= STEP) & (d.lo > 0)).any())


def select(h, main, diffs, cells, sizing):
    """The pre-declared stop-early rule: start at V0, move up only if the current model fails and the next one earns its place."""
    current, log = "V0", []
    for nxt in ("V1", "V2"):
        c = criteria(h, current, main, diffs, cells, sizing)
        log.append("%s: %s" % (current, "passes all criteria" if c["passes_all"] else "fails " + ", ".join(k for k, v in c.items() if k.startswith("c") and not v)))
        if c["passes_all"]:
            break
        if improves(h, current, nxt, diffs):
            log.append("%s earns its place over %s (criterion 3)" % (nxt, current))
            current = nxt
        else:
            log.append("%s does NOT earn its place over %s (improvement below %.3f or interval includes zero)" % (nxt, current, STEP))
    final = criteria(h, current, main, diffs, cells, sizing)
    return current, final, log


def main():
    """Evaluate both horizons, apply the selection rule, fit and save the chosen final model per horizon, write summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    arch = B.load_archive()
    games = B.load_games(arch)
    tabs = {k: [] for k in ("main", "diffs", "cells", "sub", "sizing")}
    summary = {}
    all_rows = {}
    for h in HORIZONS:
        main_, diffs, cells, sub, sizing, res, rows = evaluate_horizon(h, games, arch)
        for k, t in zip(tabs, (main_, diffs, cells, sub, sizing)):
            tabs[k].append(t)
        all_rows[h] = rows
        print("\n=== horizon %d: %d test rows, %d games ===" % (h, res["n_rows"], res["n_games"]), flush=True)
        print(main_.round(4).to_string(index=False), flush=True)
        print(diffs.round(4).to_string(index=False), flush=True)
        print(sizing.round(3).to_string(index=False), flush=True)
        print(sub.round(3).to_string(index=False), flush=True)
        chosen, crit, log = select(h, main_, diffs, cells, sizing)
        print("selection:", log, "->", chosen, crit, flush=True)
        summary[h] = {"chosen": chosen, "criteria": crit, "log": log, **res}
    for k, ts in tabs.items():
        pd.concat(ts, ignore_index=True).to_csv(OUT / ("vol_%s.csv" % k), index=False)
    for h in HORIZONS:                                     # final models on all development rows (for predict_distribution)
        V.save_model(V.fit_final(all_rows[h], summary[h]["chosen"]), OUT / ("final_model_h%d.pkl" % h))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
