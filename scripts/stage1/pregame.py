"""Study P library: do pre-game layers add value beyond the market? (docs/STAGE1_DESIGN.md, Sections 3-4)

Plain-language map of this file:

  load_pregame()       the game table with derived features (differences, QB-change flags) and the
                       outcome; every feature is known before kickoff
  BLOCKS               the six layer blocks, with the exact feature lists fixed in the design doc
  prepare_folds()      walk-forward folds: for each test season, standardize features using ONLY
                       earlier seasons. Depends on features, never on outcomes (so a simulation can
                       reuse it with made-up outcomes)
  fit_ridge_offset()   the model: logit P(home win) = market_logit + b . z, ridge penalty on b only
  run_folds()          fit on each fold's training part, score its test season; returns the
                       per-game gain in log loss over "market only"
  holm()               Holm step-down multiple-testing adjustment

The model's offset (the market logit) is never fitted. With no useful layer, b shrinks to 0 and the
model equals the market.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
import baselines as B  # noqa: E402  (reuses logloss, logit clipping, bootstrap)

FEATURES = ROOT / "data" / "features" / "nfl_game_features.csv.gz"
LAMBDA = 100.0                        # fixed ridge penalty (design doc, Section 4); 10 and 1000 are sensitivity checks
FIRST_TEST_SEASON, LAST_TEST_SEASON = 2010, 2023

# Feature lists per layer block, fixed in the design doc (Section 4). Names with a _d suffix are
# home-minus-away differences built below.
BLOCKS = {
    "P1 schedule": ["rest_diff", "h_short_week", "a_short_week", "h_post_bye", "a_post_bye", "neutral_site"],
    "P2 environment": ["temp", "wind", "dome", "wx_missing"],
    "P3 starting QB": ["h_qb_changed", "a_qb_changed"],
    "P4 head-to-head": ["h2h_resid_shrunk", "h2h_venue_resid_shrunk"],
    "P5 game type": ["div_game", "interconf"],
    "P6 strength+record": ["win_pct_d", "pdpg_d", "form3_d", "form5_d", "sos_d", "prev_wp_d", "role_wp_d"],
}
CONTROLS = {"C0 Elo (control)": ["elo_diff"]}
ALL_FEATURES = sorted({c for cols in BLOCKS.values() for c in cols} | {"elo_diff"})


def add_qb_change(df):
    """Flag each side's starting QB as 'changed' versus that team's PREVIOUS game's starter.

    Built from the team's earlier games only (shift within team, by date). The current starter is
    known before kickoff, which is the same information the market has. Uses the franchise code so
    relocated teams keep their history. Returns df with h_qb_changed and a_qb_changed (0/1).
    """
    h = df[["game_id", "gameday", "home_fr", "h_qb_id"]].rename(columns={"home_fr": "team", "h_qb_id": "qb"})
    a = df[["game_id", "gameday", "away_fr", "a_qb_id"]].rename(columns={"away_fr": "team", "a_qb_id": "qb"})
    h["side"], a["side"] = "h", "a"
    long = pd.concat([h, a]).sort_values(["team", "gameday", "game_id"])
    long["prev_qb"] = long.groupby("team").qb.shift(1)               # the team's previous starter
    long["changed"] = ((long.qb != long.prev_qb) & long.qb.notna() & long.prev_qb.notna()).astype(float)
    for side in ("h", "a"):
        m = long[long.side == side].set_index("game_id").changed
        df[side + "_qb_changed"] = df.game_id.map(m).fillna(0.0)
    return df


def load_pregame():
    """Load the feature table and add every Study P feature and the outcome.

    Keeps played regular-season games that have a closing line. Adds: y (home win, ties = 0.5),
    m (market logit of the closing line), home-minus-away differences, dome/weather flags, QB-change flags.
    """
    f = pd.read_csv(FEATURES)
    f = add_qb_change(f)                                              # needs ALL games, so before filtering
    f["y"] = f.y_home_win
    f.loc[f.y_margin == 0, "y"] = 0.5                                  # ties are stored as missing; the market pays 50-50
    f["interconf"] = f.interconf.astype(float)
    f["dome"] = f.roof.isin(["dome", "closed"]).astype(float)
    f["wx_missing"] = (f.temp.isna() & (f.dome == 0)).astype(float)
    f["win_pct_d"] = f.h_win_pct - f.a_win_pct
    f["pdpg_d"] = f.h_pdpg - f.a_pdpg
    f["form3_d"] = f.h_form3 - f.a_form3
    f["form5_d"] = f.h_form5 - f.a_form5
    f["sos_d"] = f.h_sos - f.a_sos
    f["prev_wp_d"] = f.h_prev_season_win_pct - f.a_prev_season_win_pct
    f["role_wp_d"] = f.h_role_win_pct - f.a_role_win_pct
    f["m"] = B.clip_logit(f.book_p_home_ml)                            # market offset = closing line, clipped like all prices
    f = f[f.y.notna() & f.book_p_home_ml.notna()].reset_index(drop=True)
    return f.sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def _standardize(train, test):
    """Standardize the columns of `test` using the mean/std of `train` only; NaN becomes 0 (the training mean)."""
    mu = np.nanmean(train, axis=0)
    sd = np.nanstd(train, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
    mu = np.where(np.isfinite(mu), mu, 0.0)
    ztr = np.nan_to_num((train - mu) / sd, nan=0.0)
    zte = np.nan_to_num((test - mu) / sd, nan=0.0)
    return ztr, zte


def prepare_folds(df, cols, first_test=FIRST_TEST_SEASON, last_test=LAST_TEST_SEASON):
    """Walk-forward folds: one per test season, with features standardized on earlier seasons only.

    Returns a list of dicts: season, tr (row indices of all earlier seasons), te (the season itself),
    Xtr, Xte. Outcomes are NOT used here, so the same folds serve real and simulated outcomes.
    """
    X = df[cols].to_numpy(dtype=float)
    folds = []
    for s in range(first_test, last_test + 1):
        tr = np.where(df.season.to_numpy() < s)[0]
        te = np.where(df.season.to_numpy() == s)[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        ztr, zte = _standardize(X[tr], X[te])
        folds.append({"season": s, "tr": tr, "te": te, "Xtr": ztr, "Xte": zte})
    return folds


def fit_ridge_offset(X, y, offset, lam=LAMBDA, iters=50):
    """Fit b in  P(y=1) = sigmoid(offset + X b)  with a ridge penalty lam*|b|^2/2 (offset is fixed).

    Newton's method (iteratively reweighted least squares). `y` may contain 0.5 for ties.
    einsum is used instead of @ because numpy 2.0 on macOS Accelerate emits spurious warnings from matmul.
    """
    k = X.shape[1]
    b = np.zeros(k)
    for _ in range(iters):
        eta = offset + np.einsum("ij,j->i", X, b)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-9, None)
        grad = np.einsum("ni,n->i", X, y - mu) - lam * b
        hess = np.einsum("ni,n,nj->ij", X, w, X) + lam * np.eye(k)
        step = np.linalg.solve(hess, grad)
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    return b


def run_folds(folds, y, m, lam=LAMBDA):
    """Score every fold: return arrays (season, per-game gain in log loss over market-only, game row index).

    gain = logloss(market only) - logloss(market + layer). Positive means the layer helped.
    """
    gains, rows = [], []
    for f in folds:
        b = fit_ridge_offset(f["Xtr"], y[f["tr"]], m[f["tr"]], lam)
        p_model = 1 / (1 + np.exp(-(m[f["te"]] + np.einsum("ij,j->i", f["Xte"], b))))
        p_mkt = 1 / (1 + np.exp(-m[f["te"]]))
        gains.append(B.logloss(y[f["te"]], p_mkt) - B.logloss(y[f["te"]], p_model))
        rows.append(f["te"])
    return np.concatenate(gains), np.concatenate(rows)


def run_folds_scores(folds, y, m, lam=LAMBDA):
    """Like run_folds, but also return each test game's walk-forward LAYER SCORE s = z . b.

    s is the layer's out-of-sample opinion about the game: how many log-odds the layer would add to the
    market. It uses only earlier seasons' coefficients and the game's own pre-kickoff features, so it is
    a legitimate out-of-sample quantity. Returns (gain, rows, s) in the same game order.
    """
    gains, rows, scores = [], [], []
    for f in folds:
        b = fit_ridge_offset(f["Xtr"], y[f["tr"]], m[f["tr"]], lam)
        s = np.einsum("ij,j->i", f["Xte"], b)
        p_model = 1 / (1 + np.exp(-(m[f["te"]] + s)))
        p_mkt = 1 / (1 + np.exp(-m[f["te"]]))
        gains.append(B.logloss(y[f["te"]], p_mkt) - B.logloss(y[f["te"]], p_model))
        rows.append(f["te"])
        scores.append(s)
    return np.concatenate(gains), np.concatenate(rows), np.concatenate(scores)


def score_test(y, m, s):
    """One-parameter score test of  logit P = m + gamma * s  against gamma = 0 (one-sided: gamma > 0).

    Under 'the layer adds nothing', the quantity  sum (y - p_m) s  has mean zero given m and s, where
    p_m is the market probability, so  z = sum (y - p_m) s / sqrt(sum p_m (1 - p_m) s^2)  is standard
    normal. This is first-order in the effect size (the log-loss gain is second-order), which is why it
    has far more power. Also returns gamma_hat, the fitted multiplier on the layer score (about 1 means
    the walk-forward score was well scaled; below 1 means it was too aggressive), and its standard error.
    """
    from math import erfc, sqrt
    pm = 1 / (1 + np.exp(-m))
    num = float(np.sum((y - pm) * s))
    var = float(np.sum(pm * (1 - pm) * s ** 2))
    z = num / sqrt(var) if var > 0 else 0.0
    gamma = fit_ridge_offset(s.reshape(-1, 1), y, m, lam=0.0)[0] if var > 0 else 0.0
    return {"z": z, "p": 0.5 * erfc(z / sqrt(2)), "gamma_hat": float(gamma), "gamma_se": 1 / sqrt(var) if var > 0 else float("inf")}


def one_sided_z(gain):
    """Mean gain, its standard error, z and the one-sided p-value for 'mean gain > 0' (normal approximation).

    Used for the fast design-time simulations; the real study reports game-clustered bootstrap intervals.
    """
    from math import erfc, sqrt
    n = len(gain)
    mean, se = float(gain.mean()), float(gain.std(ddof=1) / np.sqrt(n))
    z = mean / se if se > 0 else 0.0
    return {"n": n, "mean": mean, "se": se, "z": z, "p": 0.5 * erfc(z / sqrt(2))}


def holm(pvals, alpha=0.05):
    """Holm step-down procedure. Returns (adjusted p-values, reject flags) in the input order.

    Sort p-values ascending; the k-th smallest (k = 1..K) is compared with alpha/(K-k+1); stop at the
    first failure. Adjusted p = running maximum of (K-k+1) * p, capped at 1.
    """
    p = np.asarray(pvals, dtype=float)
    K = len(p)
    order = np.argsort(p)
    adj = np.empty(K)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (K - rank) * p[i]))
        adj[i] = running
    return adj, adj <= alpha
