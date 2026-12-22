"""Study M library: in-game features (state, trade flow, regime) and the walk-forward models.

Spec and every implementation choice: docs/STUDY_M_IMPLEMENTATION.md (written before this code).
Frozen question/families/statistics: docs/STAGE1_DESIGN.md.

Pipeline in one picture:
  baselines.movement_table  ->  in-game rows (slug, rel = minutes since kickoff, target delta, cell keys)
  per game: ESPN plays -> state features; REST trades -> flow features; price grid -> regime features
  merge on (slug, rel)      ->  one big table per horizon
  walk-forward by week      ->  ridge mean models and log-linear scale models, scored out of sample
"""
import gzip
import json
import re
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
import baselines as B  # noqa: E402

ROOT = B.ROOT
PLAYS = ROOT / "data" / "espn" / "plays"
TRADES = ROOT / "data" / "trades_full"
STERN_SD = 13.86          # Stern (1994): standard deviation of an NFL game's final margin, in points
FLOW_LAG = 30             # seconds: flow window ends this long before the origin (see spec Section 2)
LAMBDA = 100.0            # ridge penalty (same as Study P)
REL_MAX = B.INGAME_LEN    # in-game origins run up to this many minutes after kickoff
RV_FLOOR = 0.05           # floor inside log() for realized-volatility features

STATE_COLS = ["score_diff", "secs_rem", "poss", "fp", "gap"]
FLOW_COLS = ["sv1", "sv5", "sv15", "imb15", "cnt15", "share15"]
MEAN_LAYERS = {"L2 state": STATE_COLS, "L3 flow": FLOW_COLS, "L2+3": STATE_COLS + FLOW_COLS}
# scale-model features: magnitudes of the signed features (spec Section 3); regime ones are made relative per fold
SCALE_STATE = ["a_score", "secs_rem", "a_gap", "ytg_off", "poss_known"]
SCALE_FLOW = ["a_sv1", "a_sv5", "a_sv15", "a_imb15", "cnt15", "share15"]
SCALE_REGIME = ["lg_rv5", "lg_rv15", "lg_mx15"]
SCALE_LAYERS = {"L2 state": SCALE_STATE, "L3 flow": SCALE_FLOW, "L5 regime": SCALE_REGIME}


def phi(x):
    """Standard normal CDF for an array, using the error function (no scipy needed)."""
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=float) / sqrt(2.0)))


def stern_prob(lead, secs_rem, mu):
    """Stern's Brownian win probability for the HOME team.

    The final margin minus the current lead is Normal(mu x tau, 13.86^2 x tau) with tau the fraction of the
    game left, so P(home wins) = Phi((lead + mu x tau) / (13.86 x sqrt(tau))). `mu` is the pre-game expected
    home margin (the sportsbook spread, positive = home favored). tau is floored at 1 second.
    """
    tau = np.maximum(np.asarray(secs_rem, dtype=float), 1.0) / 3600.0
    return phi((np.asarray(lead, dtype=float) + mu * tau) / (STERN_SD * np.sqrt(tau)))


def _team_id(ref):
    """ESPN team id from a play's team reference url (None if absent)."""
    if not ref:
        return None
    m = re.search(r"/teams/(\d+)", ref.get("$ref", "") if isinstance(ref, dict) else str(ref))
    return int(m.group(1)) if m else None


def _parse_ts(s):
    """ISO wall-clock string like 2024-10-20T20:59:28Z -> epoch seconds (NaN if missing)."""
    if not s:
        return np.nan
    return pd.Timestamp(s).timestamp()


def load_espn_state(nfl_game_id):
    """Read one game's ESPN plays and return its state timeline plus data-quality counters.

    Returns a dict of arrays, one entry per STAMPED play in sequence order:
      ts (running-maximum wall-clock seconds), score_diff (home - away), secs_rem, poss (+1 home / -1 away / 0),
      ytg (yards to the offense's end zone, NaN if unknown),
    and counters: n_plays, n_unstamped, home_vote_ok (whether the home-team vote was unambiguous).
    The home team's ESPN id is the id with the largest (plays that raised the home score minus plays that
    raised the away score), which handles defensive touchdowns credited to the other team.
    """
    plays = json.load(gzip.open(PLAYS / ("%s.json.gz" % nfl_game_id)))
    plays = sorted(plays, key=lambda p: int(p["sequenceNumber"]))
    net, hs, as_ = {}, 0, 0
    for p in plays:                                         # vote for the home team's ESPN id
        h, a, t = p.get("homeScore"), p.get("awayScore"), _team_id(p.get("team"))
        if t is not None:
            if h is not None and h > hs:
                net[t] = net.get(t, 0) + 1
            if a is not None and a > as_:
                net[t] = net.get(t, 0) - 1
        hs, as_ = (h if h is not None else hs), (a if a is not None else as_)
    ranked = sorted(net.items(), key=lambda kv: kv[1], reverse=True)
    home_id = ranked[0][0] if ranked else None
    vote_ok = len(ranked) >= 2 and ranked[0][1] > 0 > ranked[-1][1]
    rows = []
    for p in plays:
        ts = _parse_ts(p.get("wallclock"))
        if np.isnan(ts):
            continue                                       # unstamped plays are skipped (spec Section 2)
        per, clk = p.get("period", {}).get("number"), p.get("clock", {}).get("value")
        if per is None or clk is None:
            continue
        secs = (4 - per) * 900 + clk if per <= 4 else clk
        end = p.get("end") or {}
        tm = _team_id(end.get("team")) or _team_id((p.get("start") or {}).get("team"))
        poss = 0 if (tm is None or home_id is None) else (1 if tm == home_id else -1)
        ytg = end.get("yardsToEndzone", np.nan) if end.get("team") else (p.get("start") or {}).get("yardsToEndzone", np.nan)
        rows.append((ts, (p.get("homeScore") or 0) - (p.get("awayScore") or 0), secs, poss, ytg))
    a = np.array(rows, dtype=float).reshape(-1, 5)
    return {"ts": np.maximum.accumulate(a[:, 0]) if len(a) else a[:, 0], "score_diff": a[:, 1], "secs_rem": a[:, 2],
            "poss": a[:, 3], "ytg": a[:, 4], "n_plays": len(plays), "n_unstamped": len(plays) - len(a),
            "home_vote_ok": bool(vote_ok)}


def state_at(st, T):
    """State arrays at each origin time in `T` (epoch seconds): the last stamped play at or before T.

    Before the first stamped play: 0-0, 3600 s left, no possession, yards unknown. Exactly as stamped, no shift.
    """
    T = np.asarray(T, dtype=float)
    i = np.searchsorted(st["ts"], T, side="right") - 1
    pre = i < 0
    j = np.clip(i, 0, max(len(st["ts"]) - 1, 0))
    take = (lambda k, default: np.where(pre, default, st[k][j])) if len(st["ts"]) else (lambda k, default: np.full(len(T), default))
    return {"score_diff": take("score_diff", 0.0), "secs_rem": take("secs_rem", 3600.0), "poss": take("poss", 0.0),
            "ytg": take("ytg", np.nan)}


def load_flow(slug, home_idx):
    """Read a game's trades and return (timestamps, signed size in home-token terms), sorted by time.

    BUY home / SELL away count +size; SELL home / BUY away count -size. Exact duplicate rows are dropped.
    """
    t = pd.read_csv(TRADES / ("%s.csv.gz" % slug)).drop_duplicates()
    home_side = (t.outcome_index == home_idx).to_numpy()
    buy = (t.side == "BUY").to_numpy()
    sign = np.where(home_side == buy, 1.0, -1.0)           # home&buy or away&sell -> +1
    order = np.argsort(t.timestamp.to_numpy(), kind="stable")
    return t.timestamp.to_numpy(dtype=float)[order], (sign * t["size"].to_numpy(dtype=float))[order]


def flow_features(ts, signed, T, kickoff_sec):
    """Trade-flow features at each origin time in T, using only trades before T - FLOW_LAG seconds.

    Returns a dict of arrays: sv1/sv5/sv15 (signed log-volume over the last 1/5/15 minutes), imb15 (net / total
    volume over 15 min), cnt15 (log(1+trades in 15 min)), share15 (15-minute volume / all volume since kickoff),
    plus raw (untransformed) signed volumes for the magnitude features of the scale model.
    """
    cs = np.concatenate([[0.0], np.cumsum(signed)])                 # cumulative signed volume
    ca = np.concatenate([[0.0], np.cumsum(np.abs(signed))])         # cumulative total volume
    cut = np.asarray(T, dtype=float) - FLOW_LAG

    def upto(x):                                                    # index of first trade at or after x (trades strictly before x)
        return np.searchsorted(ts, x, side="left")

    hi = upto(cut)
    out, raw = {}, {}
    for w in (1, 5, 15):
        lo = upto(cut - 60 * w)
        raw[w] = cs[hi] - cs[lo]
        out["sv%d" % w] = np.sign(raw[w]) * np.log1p(np.abs(raw[w]))
    lo15 = upto(cut - 900)
    vol15 = ca[hi] - ca[lo15]
    out["imb15"] = np.where(vol15 > 0, raw[15] / np.where(vol15 > 0, vol15, 1.0), 0.0)
    out["cnt15"] = np.log1p(hi - lo15)
    since_ko = ca[hi] - ca[upto(kickoff_sec)]
    out["share15"] = np.where(since_ko > 0, vol15 / np.where(since_ko > 0, since_ko, 1.0), 0.0)
    out["a_sv1"], out["a_sv5"], out["a_sv15"] = [np.log1p(np.abs(raw[w])) for w in (1, 5, 15)]
    out["a_imb15"] = np.abs(out["imb15"])
    return out


def regime_features(x, idx):
    """Realized-volatility features at grid positions `idx` (using the grid up to and including each position).

    `x` is the game's gap-free 1-minute logit grid (forward-filled). Returns log(rv5+floor), log(rv15+floor),
    log(max |1-min change| over 15 min + floor), where rv is the root mean square of the one-minute changes.
    """
    dx = np.concatenate([[0.0], np.diff(x)])
    sq = np.concatenate([[0.0], np.cumsum(np.nan_to_num(dx) ** 2)])
    idx = np.asarray(idx)
    rv5 = np.sqrt((sq[idx + 1] - sq[np.maximum(idx - 4, 0)]) / np.minimum(idx + 1, 5))
    rv15 = np.sqrt((sq[idx + 1] - sq[np.maximum(idx - 14, 0)]) / np.minimum(idx + 1, 15))
    mx15 = pd.Series(np.abs(np.nan_to_num(dx))).rolling(15, min_periods=1).max().to_numpy()[idx]
    return {"lg_rv5": np.log(rv5 + RV_FLOOR), "lg_rv15": np.log(rv15 + RV_FLOOR), "lg_mx15": np.log(mx15 + RV_FLOOR)}


def game_features(slug, nfl_game_id, kickoff_ts, archive_rows, home_idx, mu):
    """All Study M features for ONE game at every in-game minute rel = 0..REL_MAX.

    Returns (DataFrame keyed by slug/rel, data-quality dict). The market logit at the origin (x0) comes from the
    same gap-free grid the baselines use, so rows merge cleanly with movement_table.
    """
    ko = int(kickoff_ts // 60)
    first, price, stale = B.build_grid(archive_rows.t.to_numpy(), archive_rows.p.to_numpy(), drop_minute=ko)
    x = B.clip_logit(price)
    rel = np.arange(0, REL_MAX + 1)
    pos = ko + rel - first
    ok = (pos >= 0) & (pos < len(x))
    pos_c = np.clip(pos, 0, len(x) - 1)
    T = (ko + rel) * 60.0
    st_raw = load_espn_state(nfl_game_id)
    st = state_at(st_raw, T)
    ts, sg = load_flow(slug, home_idx)
    fl = flow_features(ts, sg, T, ko * 60.0)
    rg = regime_features(pd.Series(x).ffill().bfill().to_numpy(), pos_c)   # no fake jumps from NaN holes
    x0 = np.where(ok, x[pos_c], np.nan)
    p_stern = stern_prob(st["score_diff"], st["secs_rem"], mu)
    gap = B.clip_logit(p_stern) - x0
    ytg = st["ytg"]
    f = pd.DataFrame({"slug": slug, "rel": rel, "x0": x0, "score_diff": st["score_diff"], "secs_rem": st["secs_rem"],
                      "poss": st["poss"], "fp": st["poss"] * (100.0 - np.nan_to_num(ytg, nan=100.0)) / 100.0,
                      "gap": gap, "a_score": np.abs(st["score_diff"]), "a_gap": np.abs(gap),
                      "ytg_off": np.nan_to_num(ytg, nan=0.0), "poss_known": (st["poss"] != 0).astype(float)})
    for k in FLOW_COLS + ["a_sv1", "a_sv5", "a_sv15", "a_imb15"]:
        f[k] = fl[k]
    for k, v in rg.items():
        f[k] = v
    quality = {"n_plays": st_raw["n_plays"], "n_unstamped": st_raw["n_unstamped"], "home_vote_ok": st_raw["home_vote_ok"],
               "n_trades": int(len(ts))}
    return f, quality


def build_table(horizon, games_meta, archive, mu_by_game, home_idx_by_slug):
    """Study M table for one horizon: baseline in-game rows joined with every layer's features.

    `games_meta` is baselines.load_games output; `mu_by_game` maps nfl_game_id -> expected home margin (points).
    Rows with any missing feature (e.g. missing market logit) are dropped and counted by the caller.
    """
    mt = B.movement_table(archive, games_meta, horizon)
    mt = mt[mt.phase == "in"].reset_index(drop=True)
    by_slug = {s: d for s, d in archive.groupby("slug")}
    meta = games_meta.set_index("slug")
    feats, qual = [], {}
    for slug in mt.slug.unique():
        gid = meta.loc[slug, "nfl_game_id"]
        f, q = game_features(slug, gid, meta.loc[slug, "kickoff_ts"], by_slug[slug], home_idx_by_slug[slug], mu_by_game[gid])
        feats.append(f)
        qual[slug] = q
    feats = pd.concat(feats, ignore_index=True)
    return mt.merge(feats, on=["slug", "rel"], how="left"), qual


# ----------------------------------------------------------------------------- models
def ridge_fit(X, y, lam=LAMBDA):
    """Closed-form ridge regression without intercept: b = (X'X + lam I)^-1 X'y. Uses einsum (numpy 2.0/Accelerate warning)."""
    k = X.shape[1]
    A = np.einsum("ni,nj->ij", X, X) + lam * np.eye(k)
    return np.linalg.solve(A, np.einsum("ni,n->i", X, y))


def scale_fit(Z, d2, base_ls, lam=LAMBDA, iters=50):
    """Fit theta in  log sigma^2 = base_ls + Z theta  by minimizing QLIKE + ridge penalty (Newton steps).

    QLIKE per row = d2 * exp(-a) + a with a = base_ls + Z theta; it is convex in theta. `d2` is the squared target.
    """
    k = Z.shape[1]
    th = np.zeros(k)
    for _ in range(iters):
        a = base_ls + np.einsum("ij,j->i", Z, th)
        e = d2 * np.exp(-a)
        grad = np.einsum("ni,n->i", Z, 1.0 - e) + lam * th
        hess = np.einsum("ni,n,nj->ij", Z, e, Z) + lam * np.eye(k)
        step = np.linalg.solve(hess, grad)
        th -= step
        if np.abs(step).max() < 1e-8:
            break
    return th


def standardize(tr, te):
    """Standardize train and test columns with the TRAIN mean/std only (zero-variance columns left unscaled)."""
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (tr - mu) / sd, (te - mu) / sd


def make_folds(table, first_test=B.FIRST_TEST):
    """Walk-forward folds by (season, week): train = strictly earlier weeks, test = the week.

    For each fold also computes the baseline B1b cell scale for the train and test rows from the TRAIN rows
    (via baselines.fit_predict_week). Outcome-independent features are not touched here, so one set of folds
    serves the real run and every placebo run.
    """
    key = (table.season * 100 + table.week).to_numpy()
    folds = []
    for s, w in sorted(set(zip(table.season, table.week))):
        if (s, w) < first_test:
            continue
        cur = s * 100 + w
        tr, te = np.where(key < cur)[0], np.where(key == cur)[0]
        if len(tr) < 1000 or len(te) == 0:
            continue
        sig_te = B.fit_predict_week(table.iloc[tr], table.iloc[te]).sigma1b.to_numpy()
        sig_tr = B.fit_predict_week(table.iloc[tr], table.iloc[tr]).sigma1b.to_numpy()
        folds.append({"tr": tr, "te": te, "sig_tr": sig_tr, "sig_te": sig_te})
    return folds


def run_layers(table, folds, mean_sets, scale_sets):
    """Fit every layer on each fold's training rows and predict its test rows. Returns a test-row DataFrame.

    Columns: slug, season, week, delta, se0 (squared error of 'no change'), ls_base (log of the B1b variance),
    mu_<layer> (mean prediction) and ls_<layer> (predicted log variance) for each requested layer.
    """
    parts = []
    delta = table.delta.to_numpy()
    for f in folds:
        tr, te = f["tr"], f["te"]
        out = table.iloc[te][["slug", "season", "week", "delta"]].copy()
        out["se0"] = delta[te] ** 2
        out["ls_base"] = 2 * np.log(f["sig_te"])
        for name, cols in mean_sets.items():
            ztr, zte = standardize(table.iloc[tr][cols].to_numpy(float), table.iloc[te][cols].to_numpy(float))
            b = ridge_fit(np.nan_to_num(ztr), delta[tr])
            out["mu_" + name] = np.einsum("ij,j->i", np.nan_to_num(zte), b)
        for name, cols in scale_sets.items():
            rel_tr, rel_te = table.iloc[tr][cols].to_numpy(float), table.iloc[te][cols].to_numpy(float)
            if name == "L5 regime":                           # make the regime features relative to the B1b scale
                rel_tr, rel_te = rel_tr - np.log(f["sig_tr"])[:, None], rel_te - np.log(f["sig_te"])[:, None]
            ztr, zte = standardize(rel_tr, rel_te)
            th = scale_fit(np.nan_to_num(ztr), delta[tr] ** 2, 2 * np.log(f["sig_tr"]))
            out["ls_" + name] = out.ls_base + np.einsum("ij,j->i", np.nan_to_num(zte), th)
        parts.append(out)
    return pd.concat(parts)


def qlike(delta, ls):
    """QLIKE loss given the predicted log variance: delta^2 / sigma^2 + log sigma^2."""
    return delta ** 2 * np.exp(-ls) + ls


def boot_stat(num_by_game, den_by_game, n_boot=10000, seed=0, kind="ratio"):
    """Game-clustered bootstrap of a pooled statistic.

    kind='ratio': stat = 1 - sum(num)/sum(den)   (percent reduction in squared error, num = model, den = no-change)
    kind='mean' : stat = sum(num)/sum(den)       (num = per-game QLIKE improvement sums, den = row counts)
    Returns dict: est, se, lo, hi (95%), p (one-sided: share of resamples with stat <= 0, +1 smoothing).
    """
    n = len(num_by_game)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    nb, db = num_by_game[idx].sum(axis=1), den_by_game[idx].sum(axis=1)
    s = 1.0 - nb / db if kind == "ratio" else nb / db
    est = 1.0 - num_by_game.sum() / den_by_game.sum() if kind == "ratio" else num_by_game.sum() / den_by_game.sum()
    return {"est": float(est), "se": float(s.std(ddof=1)), "lo": float(np.percentile(s, 2.5)),
            "hi": float(np.percentile(s, 97.5)), "p": float((1 + np.sum(s <= 0)) / (n_boot + 1))}


def score_layers(res, mean_names, scale_names, n_boot=10000, seed=20261221, by="game"):
    """Score every layer in a run_layers result with game-clustered bootstrap statistics.

    Mean layers: percent reduction in squared error vs 'no change'. Scale layers: mean QLIKE improvement over B1b.
    `by`='game' (primary) or 'week' (sensitivity) sets what gets resampled together.
    Returns a DataFrame with one row per layer: est, se, lo, hi, p.
    """
    g = res.slug.to_numpy() if by == "game" else (res.season * 100 + res.week).to_numpy()   # cluster = game, or week
    codes, _ = pd.factorize(g)
    k = codes.max() + 1
    rows = []
    for name in mean_names:
        se_m = (res.delta - res["mu_" + name]) ** 2
        r = boot_stat(np.bincount(codes, weights=se_m.to_numpy(), minlength=k), np.bincount(codes, weights=res.se0.to_numpy(), minlength=k),
                      n_boot, seed, "ratio")
        rows.append({"family": "mean", "layer": name, **r})
    q0 = qlike(res.delta.to_numpy(), res.ls_base.to_numpy())
    for name in scale_names:
        gain = q0 - qlike(res.delta.to_numpy(), res["ls_" + name].to_numpy())
        r = boot_stat(np.bincount(codes, weights=gain, minlength=k), np.bincount(codes, minlength=k).astype(float), n_boot, seed, "mean")
        rows.append({"family": "scale", "layer": name, **r})
    return pd.DataFrame(rows)
