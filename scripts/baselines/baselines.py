"""Baseline library (spec and rationale: docs/BASELINES.md).

Everything here is a small, separately testable function. Plain-language map:

  loading        load_games(), load_archive()          -> the development data only
  price helpers  clip_logit(), build_grid(), price_at() -> turn raw 1-minute points into a clean grid
  Part A         outcome_table(), logloss(), brier(), calibration_fit()
  Part B         movement_table(), walk_forward_movement()
  statistics     boot_mean_diff(), boot_pct_reduction() -> game-clustered bootstrap

The two rules that matter most for honesty:
  * the forward holdout is never loaded (load_archive refuses it), and
  * any fitted number is fitted only on weeks strictly earlier than the week it is scored on.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "features" / "nfl_game_features.csv.gz"
ARCHIVE = ROOT / "data" / "archive" / "clob_1min"

# ----------------------------------------------------------------------------- fixed conventions
HOLDOUT_START_TS = pd.Timestamp("2026-12-09T00:00:00Z").timestamp()  # games from here on are the forward holdout
CLIP = (0.01, 0.99)          # prices are clipped to this range before taking the logit
ORIGIN_RANGE = (0.03, 0.97)  # a forecast may start only from a price inside this range
MAX_FILL = 10                # forward-fill at most this many minutes (filled minutes are flagged stale)
MAX_AGE = 10                 # a "price at time X" may be at most this many minutes old
HORIZONS = (1, 5, 15)        # forecast horizons in minutes
PRE_WINDOW = 360             # pre-game origins start 6 hours before kickoff
INGAME_LEN = 195             # in-game origins run up to 195 minutes after kickoff
BUCKET = 30                  # in-game volatility bucket width, minutes
MIN_CELL = 500               # a volatility cell needs at least this many observations, else it falls back
FIRST_TEST = (2025, 1)       # first (season, week) scored out of sample
LEVEL_EDGES = (0.5, 1.5)     # |logit| edges for the price-level buckets


# ----------------------------------------------------------------------------- loading
def load_archive():
    """Load the archived 1-minute history (home-team token) for all development games.

    Refuses to proceed if any game kicks off in the forward holdout period.
    Returns a DataFrame: slug, nfl_game_id, season, week, kickoff_utc, t (seconds), p (price).
    """
    a = pd.concat([pd.read_csv(ARCHIVE / ("%d.csv.gz" % y)) for y in (2024, 2025, 2026)], ignore_index=True)
    ko = pd.to_datetime(a.kickoff_utc, utc=True).astype("int64") // 10**9
    if (ko >= HOLDOUT_START_TS).any():
        raise RuntimeError("archive contains forward-holdout games; refusing to load")
    a["kickoff_ts"] = ko
    return a


def load_games(archive):
    """One row per development game with its outcome and the non-Polymarket predictors.

    Joins the archive's game list to the NFL feature table. Ties (margin 0) get outcome 0.5.
    Columns: game_id, season, week, kickoff_ts, y (home outcome), elo_p, book_p.
    """
    f = pd.read_csv(FEATURES, usecols=["game_id", "season", "week", "y_home_win", "y_margin", "elo_p_home",
                                       "book_p_home_ml"])
    y = f.y_home_win.copy()
    y[(f.y_margin == 0)] = 0.5               # the feature table stores ties as missing; the market pays 50-50
    f["y"] = y
    g = archive.groupby("nfl_game_id").agg(slug=("slug", "first"), kickoff_ts=("kickoff_ts", "first")).reset_index()
    out = g.merge(f.rename(columns={"game_id": "nfl_game_id", "elo_p_home": "elo_p", "book_p_home_ml": "book_p"}),
                  on="nfl_game_id", how="left")
    if out.y.isna().any():
        raise RuntimeError("some archived games have no outcome: %s" % out[out.y.isna()].nfl_game_id.tolist()[:5])
    return out[["nfl_game_id", "slug", "season", "week", "kickoff_ts", "y", "elo_p", "book_p"]]


# ----------------------------------------------------------------------------- price helpers
def clip_logit(p):
    """Clip prices to CLIP, then return ln(p/(1-p)). Works on numbers or arrays."""
    p = np.clip(p, CLIP[0], CLIP[1])
    return np.log(p / (1 - p))


def build_grid(t_sec, p, drop_minute=None):
    """Turn one game's raw (time, price) points into a gap-free 1-minute grid.

    `drop_minute`: an absolute minute (seconds // 60) to treat as missing. Used for the kickoff
    minute: Polymarket wipes the order book when a game starts, so the quote-like price in that one
    minute is junk (see docs/BASELINES.md, Section 3). The dropped minute is flagged stale and the
    previous clean price is carried over it (flagged), never the junk value.

    Times are rounded to the nearest minute (the source timestamps drift by a second or two; if
    two points land on one minute the later wins). Missing minutes inside the series are
    forward-filled for at most MAX_FILL minutes and flagged stale; longer holes stay NaN (also stale).
    Returns (first_minute, price array, stale boolean array), indexed from first_minute.
    """
    m = np.rint(np.asarray(t_sec, dtype=float) / 60.0).astype(np.int64)
    p = np.asarray(p, dtype=float)
    first, last = int(m.min()), int(m.max())
    price = np.full(last - first + 1, np.nan)
    price[m - first] = p                       # later points overwrite earlier ones on the same minute
    if drop_minute is not None and 0 <= drop_minute - first < len(price):
        price[drop_minute - first] = np.nan     # remove the junk value BEFORE filling, so it cannot propagate
    observed = ~np.isnan(price)
    filled = pd.Series(price).ffill(limit=MAX_FILL).to_numpy()
    stale = ~observed                          # anything not directly observed is stale (filled or NaN)
    return first, filled, stale


def price_at(grid, minute, max_age=MAX_AGE):
    """The last OBSERVED price at or before `minute`, if no older than max_age minutes; else NaN.

    Uses only data at or before the requested time (no look-ahead).
    """
    first, price, stale = grid
    i = int(minute) - first
    for k in range(i, i - max_age - 1, -1):       # look back from the requested minute, at most max_age minutes
        if 0 <= k < len(price) and not stale[k]:  # minutes outside the series count as missing
            return float(price[k])
    return math.nan


# ----------------------------------------------------------------------------- scoring (Part A)
def logloss(y, p):
    """Per-game log loss. `y` may be 0, 0.5 or 1. Probabilities are kept away from exactly 0 or 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-3, 1 - 1e-3)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(y, p):
    """Per-game Brier score (squared error of the probability)."""
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def outcome_table(games, archive):
    """Per game: outcome and every Part A predictor, all computed from information available at the time.

    Adds the Polymarket price at kickoff (a3), 24 h / 6 h / 1 h before (a3_24h, a3_6h, a3_1h) and at
    0/30/60/120 minutes into the game (in0, in30, in60, in120; descriptive only), plus the expanding
    home-win rate of EARLIER weeks (a0).
    """
    grids = {}
    for slug, d in archive.groupby("slug"):
        grids[slug] = build_grid(d.t.to_numpy(), d.p.to_numpy(),
                                 drop_minute=int(games.set_index("slug").kickoff_ts[slug] // 60))
    rows = []
    for r in games.itertuples():
        ko_min = int(r.kickoff_ts // 60)
        gr = grids[r.slug]
        row = {"nfl_game_id": r.nfl_game_id, "season": r.season, "week": r.week, "y": r.y, "elo_p": r.elo_p,
               "book_p": r.book_p, "a3": price_at(gr, ko_min)}
        for name, off in (("a3_24h", -1440), ("a3_6h", -360), ("a3_1h", -60),
                          ("in0", 0), ("in30", 30), ("in60", 60), ("in120", 120)):
            row[name] = price_at(gr, ko_min + off)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["season", "week"]).reset_index(drop=True)
    # A0: home-win rate over all strictly earlier weeks (0.5 before any history exists)
    a0 = []
    for r in t.itertuples():
        prior = t[(t.season < r.season) | ((t.season == r.season) & (t.week < r.week))]
        a0.append(prior.y.mean() if len(prior) else 0.5)
    t["a0"] = a0
    return t


def calibration_fit(y, p, iters=25):
    """Logistic regression of the outcome on the market logit: y ~ intercept + slope * logit(p).

    Slope 1 and intercept 0 means perfectly calibrated. Fitted by Newton's method (iteratively
    reweighted least squares); `y` may include 0.5 for ties. Returns (intercept, slope).
    """
    x = clip_logit(np.asarray(p, dtype=float))
    X = np.column_stack([np.ones_like(x), x])
    y = np.asarray(y, dtype=float)
    b = np.zeros(2)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.einsum('ij,j->i', X, b)))
        W = np.clip(mu * (1 - mu), 1e-9, None)
        # (einsum instead of @: numpy 2.0 + macOS Accelerate emits spurious floating-point warnings from matmul)
        step = np.linalg.solve(np.einsum('ni,n,nj->ij', X, W, X) + 1e-9 * np.eye(2), np.einsum('ni,n->i', X, y - mu))
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    return float(b[0]), float(b[1])


# ----------------------------------------------------------------------------- bootstrap (statistics)
def boot_mean_diff(a, b, n_boot=10000, seed=0):
    """Paired difference in mean loss, with a game-clustered bootstrap.

    `a` and `b` are per-game losses for the same games, in the same order. Returns a dict with the
    mean of (a - b), its bootstrap standard error, a 95% interval, and the minimum detectable
    difference (2.8 x SE: about 80% power at the 5% level).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    se = float(means.std(ddof=1))
    return {"n_games": n, "diff": float(d.mean()), "se": se, "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "mdd": 2.8 * se}


def boot_ratio(num_by_game, den_by_game, n_boot=10000, seed=0):
    """Bootstrap of 1 - sum(num)/sum(den) over games (e.g. the % reduction in squared error).

    `num_by_game` / `den_by_game` are per-game summed losses (a game with many minutes simply has
    more weight, as in the pooled statistic). Resamples whole games.
    """
    num = np.asarray(num_by_game, dtype=float)
    den = np.asarray(den_by_game, dtype=float)
    n = len(num)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)])  # games drawn per resample
    stat = 1 - np.einsum('bn,n->b', counts, num) / np.einsum('bn,n->b', counts, den)
    point = 1 - num.sum() / den.sum()
    return {"n_games": n, "pct_reduction": float(point), "se": float(stat.std(ddof=1)),
            "lo": float(np.percentile(stat, 2.5)), "hi": float(np.percentile(stat, 97.5))}


def boot_pooled_mean(sum_by_game, n_by_game, n_boot=10000, seed=0):
    """Bootstrap of a pooled mean (sum of all values / number of values) over whole games.

    Used when each game contributes a different number of minute-level observations: a game with
    more minutes counts proportionally more, but games are still resampled as units.
    Returns the point estimate, SE, 95% interval and minimum detectable difference.
    """
    sm = np.asarray(sum_by_game, dtype=float)
    nn = np.asarray(n_by_game, dtype=float)
    n = len(sm)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)])
    stat = np.einsum('bn,n->b', counts, sm) / np.einsum('bn,n->b', counts, nn)
    se = float(stat.std(ddof=1))
    return {"n_games": n, "diff": float(sm.sum() / nn.sum()), "se": se, "lo": float(np.percentile(stat, 2.5)),
            "hi": float(np.percentile(stat, 97.5)), "mdd": 2.8 * se}


# ----------------------------------------------------------------------------- Part B: movement
def level_bucket(x):
    """0, 1 or 2 according to |logit| below LEVEL_EDGES[0], below LEVEL_EDGES[1], or above."""
    return np.digitize(np.abs(x), LEVEL_EDGES)


def movement_table(archive, games, horizon):
    """All eligible forecast origins for one horizon, with the target and the predictors.

    One row per (game, origin minute). Columns: slug, season, week, phase ('pre'/'in'), bucket
    (30-minute in-game bucket, 0 for pre-game), lvl (price-level bucket), delta (the target:
    logit at t+h minus logit at t), d1..d5 (the last five one-minute changes), dev10 (current logit
    minus the average of the last 10 minutes), rel (minutes from kickoff).
    A row is kept only when the origin, the target, and the 10 minutes of history are all
    directly observed (not stale) and the origin price is inside ORIGIN_RANGE.
    """
    meta = games.set_index("slug")
    out = []
    for slug, d in archive.groupby("slug"):
        ko = int(meta.loc[slug, "kickoff_ts"] // 60)
        first, price, stale = build_grid(d.t.to_numpy(), d.p.to_numpy(), drop_minute=ko)
        x = clip_logit(price)
        n = len(price)
        ok = ~stale
        # origins: pre-game [ko-PRE_WINDOW, ko-h], in-game [ko, ko+INGAME_LEN-h]
        rel_all = np.arange(first, first + n) - ko
        pre = (rel_all >= -PRE_WINDOW) & (rel_all <= -horizon)
        ing = (rel_all >= 0) & (rel_all <= INGAME_LEN - horizon)
        idx = np.where(pre | ing)[0]
        idx = idx[(idx >= 10) & (idx + horizon < n)]
        if len(idx) == 0:
            continue
        # every observed? need t-10..t and t+h to be observed
        good = ok[idx + horizon]
        for k in range(0, 11):
            good &= ok[idx - k]
        p_o = np.clip(price[idx], CLIP[0], CLIP[1])
        good &= (p_o > ORIGIN_RANGE[0]) & (p_o < ORIGIN_RANGE[1])
        idx = idx[good]
        if len(idx) == 0:
            continue
        rel = rel_all[idx]
        df = pd.DataFrame({
            "slug": slug, "season": meta.loc[slug, "season"], "week": meta.loc[slug, "week"],
            "phase": np.where(rel < 0, "pre", "in"),
            "bucket": np.where(rel < 0, 0, rel // BUCKET), "lvl": level_bucket(x[idx]),
            "delta": x[idx + horizon] - x[idx], "rel": rel,
            "dev10": x[idx] - np.mean([x[idx - k] for k in range(0, 10)], axis=0)})
        for j in range(1, 6):
            df["d%d" % j] = x[idx - j + 1] - x[idx - j]   # d1 = most recent one-minute change
        out.append(df)
    return pd.concat(out, ignore_index=True)


def _rms_cells(train, keys):
    """RMS of delta (root mean square, mean assumed 0) and counts per cell defined by `keys`."""
    d2 = train.assign(d2=train.delta.to_numpy() ** 2)
    g = d2.groupby(keys).d2
    return pd.DataFrame({"rms": np.sqrt(g.mean()), "n": g.size()})


def fit_predict_week(train, test):
    """Fit all Part B models on `train` rows and predict `test` rows. Returns a DataFrame of predictions.

    sigma0: one RMS per phase.                       (B0)
    sigma1: RMS per phase and 30-minute bucket.      (B1) falls back to sigma0 for thin cells
    sigma1b: RMS per phase, bucket and level bucket. (B1b) falls back to sigma1 for thin cells
    mu2: least-squares prediction from d1..d5 and dev10, no intercept (martingale drift = 0). (B2)
    """
    pred = pd.DataFrame(index=test.index)
    s0 = _rms_cells(train, ["phase"])
    pred["sigma0"] = test.phase.map(s0.rms).to_numpy()
    s1 = _rms_cells(train, ["phase", "bucket"])
    s1 = s1[s1.n >= MIN_CELL]
    key1 = list(zip(test.phase, test.bucket))
    pred["sigma1"] = [s1.rms.get(k, np.nan) for k in key1]
    pred["sigma1"] = pred.sigma1.fillna(pred.sigma0)
    s1b = _rms_cells(train, ["phase", "bucket", "lvl"])
    s1b = s1b[s1b.n >= MIN_CELL]
    key1b = list(zip(test.phase, test.bucket, test.lvl))
    pred["sigma1b"] = [s1b.rms.get(k, np.nan) for k in key1b]
    pred["sigma1b"] = pred.sigma1b.fillna(pred.sigma1)
    cols = ["d1", "d2", "d3", "d4", "d5", "dev10"]
    mu = np.zeros(len(test))
    for ph in ("pre", "in"):               # one linear model per phase
        tr, te = train[train.phase == ph], (test.phase == ph).to_numpy()
        if len(tr) > 100 and te.any():
            beta = np.linalg.lstsq(tr[cols].to_numpy(), tr.delta.to_numpy(), rcond=None)[0]
            mu[te] = np.einsum('ij,j->i', test.loc[te, cols].to_numpy(), beta)
    pred["mu2"] = mu
    return pred


def walk_forward_movement(table, first_test=FIRST_TEST):
    """Score every Part B model out of sample, week by week.

    For each (season, week) from `first_test` on, models are fitted on all rows from STRICTLY EARLIER
    weeks and applied to that week. Returns the test rows with predictions and per-row losses:
    se0 (squared error of the martingale, mean 0), se2 (squared error of B2), and QLIKE for each
    sigma forecast: q = delta^2/sigma^2 + ln(sigma^2).
    """
    weeks = sorted(set(zip(table.season, table.week)))
    key = table.season * 100 + table.week
    parts = []
    for (s, w) in weeks:
        if (s, w) < first_test:
            continue
        cur = s * 100 + w
        train, test = table[key < cur], table[key == cur]
        if len(train) < 1000 or test.empty:
            continue
        pred = fit_predict_week(train, test)
        t = test.join(pred)
        parts.append(t)
    r = pd.concat(parts)
    r["se0"] = r.delta ** 2
    r["se2"] = (r.delta - r.mu2) ** 2
    for name in ("sigma0", "sigma1", "sigma1b"):
        v = r[name] ** 2
        r["q_" + name] = r.delta ** 2 / v + np.log(v)
    return r
