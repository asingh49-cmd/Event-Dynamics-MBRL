"""ONE-SHOT forward-holdout integrity check of the final volatility model V2 (protocol: docs/VOLATILITY_MODEL_SCOPE.md Section 12).

    .venv/bin/python scripts/volatility/run_vol_holdout.py

Applies the SAVED development-fitted V2 (no refit, no tuning) to the finalized forward-holdout games from the live recorder and asks only whether
the result badly contradicts the development result. This is the only place that loads holdout games; it refuses any slug that is in the
development archive and any game that kicked off before the holdout start. Output: data/volatility/holdout_check.json and holdout_check.csv.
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
LIVE = B.ROOT / "data" / "live"
OUT = B.ROOT / "data" / "volatility"
HORIZONS = (5, 15)
N_BOOT = 10000


def load_holdout():
    """Finalized holdout games -> (archive-like DataFrame, games-like DataFrame, excluded slugs) in the format baselines.movement_table expects.

    Uses the recorder's after-game history: home-token rows with 60-second resolution (the 0-second settlement rows are dropped).
    Finalized games with no registry entry (no verified kickoff time) are excluded and reported.
    Guards: kickoff must be on or after the holdout start, and the slug must not be a development game.
    """
    reg = json.loads((LIVE / "registry.json").read_text())
    dev_slugs = set(B.load_archive().slug.unique())
    arch, games, excluded = [], [], []
    for d in sorted((LIVE / "final").iterdir()):
        if not (d / "done.json").exists():
            continue
        slug = d.name
        if slug not in reg:                                    # no registry entry = no verified kickoff time: excluded and counted
            excluded.append(slug)
            continue
        r = reg[slug]
        if r["kickoff_ts"] < B.HOLDOUT_START_TS or slug in dev_slugs:
            raise RuntimeError("not a holdout game: %s" % slug)
        h = pd.read_csv(d / "history_1min.csv.gz")
        h = h[h.is_home.astype(str).str.lower().eq("true") & (h.resolution_seconds == 60)]
        if len(h) == 0:
            continue
        arch.append(pd.DataFrame({"slug": slug, "nfl_game_id": slug, "season": 2026, "week": 0, "t": h.t.to_numpy(), "p": h.p.to_numpy()}))
        games.append({"nfl_game_id": slug, "slug": slug, "season": 2026, "week": 0, "kickoff_ts": r["kickoff_ts"]})
    print("excluded (no registry entry, so no verified kickoff):", excluded, flush=True)
    return pd.concat(arch, ignore_index=True), pd.DataFrame(games), excluded


def main():
    """Run the protocol once and write the result."""
    arch_dev = B.load_archive()
    games_dev = B.load_games(arch_dev)
    arch_ho, games_ho, excluded = load_holdout()
    print("holdout games:", len(games_ho), flush=True)
    out, rows_out = {"n_holdout_games": int(len(games_ho)), "excluded_no_kickoff": excluded}, []
    for h in HORIZONS:
        dev = V.build_rows(h, games_dev, arch_dev)
        ho = V.build_rows(h, games_ho, arch_ho)
        v2 = V.load_model(OUT / ("final_model_h%d.pkl" % h))
        assert type(v2).__name__ == "V2"
        v0 = V.V0().fit(dev)
        d, g = ho.delta.to_numpy(), ho.slug.to_numpy()
        sig2, q2, sig0 = v2.sigma(ho), v2.quantiles(ho), v0.sigma(ho)
        r = {"horizon": h, "rows": int(len(ho)), "games": int(ho.slug.nunique())}
        for n in V.INTERVALS:
            b = V.boot_pooled(V.covered(d, q2, n), g, N_BOOT)
            r.update({"cov%d" % round(100 * n): b["est"], "cov%d_lo" % round(100 * n): b["lo"], "cov%d_hi" % round(100 * n): b["hi"]})
        qd = V.boot_pooled(V.qlike(d, sig0) - V.qlike(d, sig2), g, N_BOOT)          # positive = V2 better than V0
        r.update({"qlike_v2": float(V.qlike(d, sig2).mean()), "qlike_v0": float(V.qlike(d, sig0).mean()), "v2_better_by": qd["est"],
                  "v2_better_lo": qd["lo"], "v2_better_hi": qd["hi"]})
        dp, ratio = V.sizing_ratio(d, ho.x0.to_numpy(), sig2)
        # the pooled sizing ratio is the RMS of dP/sigma_P; bootstrap its square (a pooled mean) and take the square root
        sb = V.boot_pooled(ratio ** 2, g, N_BOOT)
        r.update({"sizing": float(np.sqrt(sb["est"])), "sizing_lo": float(np.sqrt(sb["lo"])), "sizing_hi": float(np.sqrt(sb["hi"]))})
        # the protocol's three contradiction tests
        c1 = any(abs(r["cov%d" % k] - k / 100) > 0.05 and not (r["cov%d_lo" % k] <= k / 100 <= r["cov%d_hi" % k]) for k in (80, 90, 95))
        c2 = r["v2_better_hi"] < 0                                            # V2 worse than V0 with the interval excluding zero
        c3 = (r["sizing"] < 0.85 or r["sizing"] > 1.15) and (r["sizing_hi"] < 0.85 or r["sizing_lo"] > 1.15)
        r.update({"contradiction_coverage": bool(c1), "contradiction_qlike": bool(c2), "contradiction_sizing": bool(c3),
                  "any_contradiction": bool(c1 or c2 or c3)})
        rows_out.append(r)
        print(json.dumps(r, indent=1), flush=True)
    pd.DataFrame(rows_out).to_csv(OUT / "holdout_check.csv", index=False)
    out["results"] = rows_out
    (OUT / "holdout_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
