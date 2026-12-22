"""Evaluate V3 (the narrow late-game mixture) exactly as specified in docs/VOLATILITY_MODEL_SCOPE.md Section 11.

    .venv/bin/python scripts/volatility/run_v3_eval.py

Walk-forward for V0, V2, V3 and the no-state control V3p (training on strictly earlier weeks) at 5 and 15 minutes. Reports the four
success criteria for V3 on the full test sample, criterion 3 (V3 earns its place over V2, >= 0.007 with an interval excluding zero) on the
late-game rows (origins >= 120 minutes after kickoff), the no-state control, and the coverage and sizing tables.
The forward holdout is never loaded. Outputs: data/volatility/v3_*.csv, v3_summary.json and, if V3 is adopted, final_model_v3_h*.pkl.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_vol_eval as E  # noqa: E402

V, B, OUT = E.V, E.B, E.OUT
PAIRS = (("V0", "V3"), ("V2", "V3"), ("V0", "V2"), ("V2", "V3p"), ("V3p", "V3"))


def main():
    """Evaluate both horizons, judge V3 by the pre-declared rule, save the outputs."""
    OUT.mkdir(parents=True, exist_ok=True)
    arch = B.load_archive()
    games = B.load_games(arch)
    models = {k: V.MODELS_V3[k] for k in ("V0", "V2", "V3", "V3p")}
    tabs = {k: [] for k in ("main", "diffs", "cells", "sub", "sizing")}
    summary, rows_by_h = {}, {}
    for h in E.HORIZONS:
        main_, diffs, cells, sub, sizing, res, rows = E.evaluate_horizon(h, games, arch, models, True, PAIRS, ("V0", "V2", "V3", "V3p"))
        for k, t in zip(tabs, (main_, diffs, cells, sub, sizing)):
            tabs[k].append(t)
        rows_by_h[h] = rows
        print("\n=== horizon %d: %d test rows, %d games ===" % (h, res["n_rows"], res["n_games"]), flush=True)
        print(main_.round(4).to_string(index=False), flush=True)
        print(diffs.round(4).to_string(index=False), flush=True)
        late_sz = sizing[sizing.bucket >= 4]
        print(late_sz.round(3).to_string(index=False), flush=True)
        crit = {m: E.criteria(h, m, main_, diffs, cells, sizing) for m in ("V2", "V3", "V3p")}
        earns = E.improves(h, "V2", "V3", diffs, region="late")
        control = E.improves(h, "V3p", "V3", diffs, region="late")
        print("criteria:", json.dumps(crit), "\nV3 earns its place over V2 on late rows (criterion 3):", earns,
              "\nV3 beats the no-state control V3p on late rows (>= 0.007, interval excludes zero):", control, flush=True)
        cc = cells[(cells.horizon == h) & cells.model.isin(["V2", "V3", "V3p"])]
        print(cc.assign(fail=cc.off_by.abs() > 0.05).groupby("model").fail.sum().to_dict(), "failing cell checks per model", flush=True)
        summary[h] = {"criteria": crit, "v3_earns_place_over_v2": earns, "v3_beats_state_free_control": control, **res}
    for k, ts in tabs.items():
        pd.concat(ts, ignore_index=True).to_csv(OUT / ("v3_%s.csv" % k), index=False)
    (OUT / "v3_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    adopt = all(summary[h]["v3_earns_place_over_v2"] and summary[h]["criteria"]["V3"]["passes_all"] for h in E.HORIZONS)
    print("\nADOPT V3 as the final model (earns its place and passes all criteria at both horizons):", adopt, flush=True)
    if adopt:
        for h in E.HORIZONS:
            V.save_model(V.MODELS_V3["V3"]().fit(rows_by_h[h]), OUT / ("final_model_v3_h%d.pkl" % h))


if __name__ == "__main__":
    main()
