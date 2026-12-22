"""Run Study M (in-game movement layers) exactly as frozen in docs/STAGE1_DESIGN.md Section 5 and
specified in docs/STUDY_M_IMPLEMENTATION.md.

    .venv/bin/python scripts/stage1/run_study_m.py

Steps: build the in-game table for horizons 5 and 15 minutes (baseline rows + state/flow/regime features); walk-forward
by week from 2025 week 1; score the mean layers (L2, L3, L2+3: percent reduction in squared error vs 'no change') and the
scale layers (L2, L3, L5 regime: QLIKE improvement vs B1b) with a game-clustered bootstrap; Holm at 5% within each
family of 6 (layers x horizons); placebo runs; the ESPN-vs-price timing diagnostic.
The forward holdout is never loaded (baselines.load_archive refuses it). Outputs: data/stage1/study_m_*.csv.
"""
import json
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inplay as I  # noqa: E402
import pregame as P  # noqa: E402  (reuses the Holm procedure)

B = I.B
OUT = B.ROOT / "data" / "stage1"
HORIZONS = (5, 15)
N_BOOT = 10000
SEED = 20261221
N_PERM = 30            # placebo permutations per layer and horizon
N_BOOT_PERM = 500      # cheaper bootstrap inside the placebo runs
DELTA_MIN_M = 0.005    # 0.5% reduction in squared error (design Section 7)


def load_inputs():
    """Development games, their archive rows, expected home margin mu (spread, else implied by the closing line), home-token index."""
    arch = B.load_archive()
    games = B.load_games(arch)
    feat = pd.read_csv(B.FEATURES, usecols=["game_id", "book_spread_home", "book_p_home_ml"]).set_index("game_id")
    f = feat.reindex(games.nfl_game_id)
    nd = NormalDist()
    implied = f.book_p_home_ml.map(lambda p: I.STERN_SD * nd.inv_cdf(min(max(p, 1e-3), 1 - 1e-3)) if pd.notna(p) else np.nan)
    mu = f.book_spread_home.fillna(implied)                 # spread if present, else what the closing line implies
    mu_by_game = dict(zip(games.nfl_game_id, mu.to_numpy()))
    g = pd.read_csv(B.ROOT / "docs" / "audit" / "games.csv").set_index("slug")
    home_idx = {s: (0 if g.loc[s, "ml_token0_team"] == g.loc[s, "home"] else 1) for s in games.slug}
    return arch, games, mu_by_game, home_idx


def permute_within_weeks(table, cols, rng):
    """Placebo: shuffle the rows of `cols` among rows of the same (season, week), jointly (the layer's features stay together)."""
    t = table.copy()
    key = (t.season * 100 + t.week).to_numpy()
    for k in np.unique(key):
        ix = np.where(key == k)[0]
        t.iloc[ix, [t.columns.get_loc(c) for c in cols]] = t.iloc[rng.permutation(ix)][cols].to_numpy()
    return t


def placebo(table, folds, h):
    """Rerun each layer on permuted features N_PERM times; report the share rejecting at p < 0.05 and the mean estimate."""
    rng = np.random.default_rng(SEED + h)
    out = []
    for fam, sets in (("mean", I.MEAN_LAYERS), ("scale", I.SCALE_LAYERS)):
        for name, cols in sets.items():
            ps, ests = [], []
            for _ in range(N_PERM):
                t = permute_within_weeks(table, cols, rng)
                r = I.run_layers(t, folds, {name: cols} if fam == "mean" else {}, {name: cols} if fam == "scale" else {})
                sc = I.score_layers(r, [name] if fam == "mean" else [], [name] if fam == "scale" else [], N_BOOT_PERM, SEED)
                ps.append(sc.p.iloc[0])
                ests.append(sc.est.iloc[0])
            out.append({"horizon": h, "family": fam, "layer": name, "n_sims": N_PERM,
                        "reject_rate_5pct": float(np.mean(np.array(ps) < 0.05)), "mean_est": float(np.mean(ests))})
    return pd.DataFrame(out)


def timing_diagnostic(arch, games):
    """For every scoring play: minute of the largest 1-minute price move within [-10, +5] min of the ESPN stamp.

    Reports jump time minus stamp (minutes; negative = the price moved BEFORE ESPN stamped the play). Only plays where
    that move is at least 0.3 logit. Diagnostic only; nothing here feeds a model.
    """
    meta = games.set_index("slug")
    by_slug = {s: d for s, d in arch.groupby("slug")}
    lags = []
    for slug, d in by_slug.items():
        gid, ko = meta.loc[slug, "nfl_game_id"], int(meta.loc[slug, "kickoff_ts"] // 60)
        first, price, stale = B.build_grid(d.t.to_numpy(), d.p.to_numpy(), drop_minute=ko)
        x = B.clip_logit(price)
        dx = np.abs(np.diff(x, prepend=x[0]))
        import gzip
        plays = json.load(gzip.open(I.PLAYS / ("%s.json.gz" % gid)))
        for p in plays:
            if not p.get("scoringPlay") or not p.get("wallclock"):
                continue
            m0 = int(round(I._parse_ts(p["wallclock"]) / 60.0)) - first
            lo, hi = m0 - 10, m0 + 5
            if lo < 0 or hi >= len(dx) or np.isnan(dx[lo:hi + 1]).all():
                continue
            seg = np.nan_to_num(dx[lo:hi + 1])
            j = int(np.argmax(seg))
            if seg[j] >= 0.3 and (lo + j + first) > ko + 1:
                lags.append(j - 10)
    lags = np.array(lags)
    return {"n_plays": int(len(lags)), "median_min": float(np.median(lags)), "q25": float(np.percentile(lags, 25)),
            "q75": float(np.percentile(lags, 75)), "share_price_before_stamp": float(np.mean(lags < 0)),
            "share_within_1min": float(np.mean(np.abs(lags) <= 1))}


def main():
    """Run everything and write results."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    arch, games, mu_by_game, home_idx = load_inputs()
    print("games", len(games), flush=True)
    results, week_results, quality, placebos, tables = [], [], {}, [], {}
    for h in HORIZONS:
        table, qual = I.build_table(h, games, arch, mu_by_game, home_idx)
        feat_cols = sorted({c for cs in list(I.MEAN_LAYERS.values()) + list(I.SCALE_LAYERS.values()) for c in cs})
        n0 = len(table)
        table = table.dropna(subset=feat_cols + ["x0"]).reset_index(drop=True)
        quality[h] = {"rows_before_drop": n0, "rows": len(table), "games": int(table.slug.nunique()),
                      "unstamped_plays": int(sum(q["n_unstamped"] for q in qual.values())),
                      "plays": int(sum(q["n_plays"] for q in qual.values())),
                      "games_home_vote_not_clean": int(sum(not q["home_vote_ok"] for q in qual.values())),
                      "games_without_trades": int(sum(q["n_trades"] == 0 for q in qual.values()))}
        print("h=%d" % h, quality[h], "elapsed %.0fs" % (time.time() - t0), flush=True)
        folds = I.make_folds(table)
        res = I.run_layers(table, folds, I.MEAN_LAYERS, I.SCALE_LAYERS)
        sc = I.score_layers(res, list(I.MEAN_LAYERS), list(I.SCALE_LAYERS), N_BOOT, SEED)
        sc["horizon"], sc["test_games"], sc["test_rows"] = h, int(res.slug.nunique()), len(res)
        results.append(sc)
        wk = I.score_layers(res, list(I.MEAN_LAYERS), list(I.SCALE_LAYERS), N_BOOT, SEED, by="week")
        wk["horizon"] = h
        week_results.append(wk)
        print(sc.to_string(index=False, float_format=lambda v: "%.5f" % v), "elapsed %.0fs" % (time.time() - t0), flush=True)
        tables[h] = (table, folds)
        res.to_csv(OUT / ("study_m_predictions_h%d.csv.gz" % h), index=False)
    allr = pd.concat(results, ignore_index=True)
    for fam in ("mean", "scale"):                              # Holm within each family of 6 (3 layers x 2 horizons)
        ix = allr.index[allr.family == fam]
        adj, rej = P.holm(allr.loc[ix, "p"].to_numpy(), 0.05)
        allr.loc[ix, "p_holm"], allr.loc[ix, "detected"] = adj, rej
    allr["relevant_size"] = (allr.family == "mean") & (allr.est >= DELTA_MIN_M)
    allr.to_csv(OUT / "study_m_results.csv", index=False)
    pd.concat(week_results).to_csv(OUT / "study_m_results_weekclustered.csv", index=False)
    print(allr.to_string(index=False, float_format=lambda v: "%.5f" % v), flush=True)
    diag = timing_diagnostic(arch, games)
    print("timing diagnostic", diag, flush=True)
    for h in HORIZONS:
        placebos.append(placebo(*tables[h], h))
        print(placebos[-1].to_string(index=False, float_format=lambda v: "%.3f" % v), "elapsed %.0fs" % (time.time() - t0), flush=True)
    pd.concat(placebos).to_csv(OUT / "study_m_placebo.csv", index=False)
    (OUT / "study_m_summary.json").write_text(json.dumps({"quality": quality, "timing": diag, "elapsed_s": time.time() - t0,
        "detected": allr[allr.detected].apply(lambda r: "%s h=%d %s" % (r.layer, r.horizon, r.family), axis=1).tolist()}, indent=1))


if __name__ == "__main__":
    main()
