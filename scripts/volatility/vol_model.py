"""In-game volatility and risk model (spec: docs/VOLATILITY_MODEL_SCOPE.md, Section 10 for the implementation details).

Forecasts the DISTRIBUTION of the next-h-minute change in the market's logit price during a game (h = 5 or 15), and
converts it to probability units. It predicts the SIZE of moves, not their direction (Stage 1 found no direction signal).

Models (each has fit(train_rows) -> self, sigma(rows) -> array, quantiles(rows) -> array of shape (n, 9)):
  V0  the baseline B1b: RMS of the change per (30-minute game bucket, price-level bucket) cell; Gaussian quantiles
  V1  V0's scale x empirical quantiles of the standardized changes (captures heavy tails)
  V2  smooth log-variance in minutes-since-kickoff and |market logit|, fitted by QLIKE; empirical quantiles

A "rows" DataFrame has the columns produced by build_rows(): slug, season, week, bucket, lvl, rel, x0, delta.
"""
import gzip
import json
import pickle
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
import baselines as B  # noqa: E402

ROOT = B.ROOT
LEVELS = np.array([0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975])   # quantile levels (spec Section 10)
Z_NORM = np.array([NormalDist().inv_cdf(q) for q in LEVELS])                  # standard normal quantiles at LEVELS
INTERVALS = {0.80: (2, 6), 0.90: (1, 7), 0.95: (0, 8)}                          # nominal coverage -> (low, high) level index
REL_KNOTS = np.arange(0, 196, 15, dtype=float)                                 # V2 knots in minutes since kickoff
LVL_KNOTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])                      # V2 knots in |market logit|
RIDGE_V2 = 1e-3                                                                # tiny ridge so V2's Newton fit is identifiable
MIN_CELL = B.MIN_CELL                                                          # a baseline cell needs this many rows


# ----------------------------------------------------------------------------- data
def build_rows(h, games, archive, with_state=False):
    """In-game forecast origins for horizon h with the market logit at the origin.

    Starts from baselines.movement_table (same eligibility rules: kickoff minute removed, origin price 3-97%, origin/target/10-minute
    history directly observed) keeping in-game rows, and adds x0 = market logit at the origin from the same gap-free grid.
    With with_state=True (needed only by V3) it also adds the ESPN game state as stamped at or before the origin, exactly as Study M
    uses it: lead_abs (absolute score difference) and secs_rem (seconds left in regulation); games without ESPN data get 0 / 3600.
    """
    mt = B.movement_table(archive, games, h)
    mt = mt[mt.phase == "in"].reset_index(drop=True)
    meta = games.set_index("slug")
    x0 = np.full(len(mt), np.nan)
    for slug, ix in mt.groupby("slug").indices.items():
        d = archive[archive.slug == slug]
        ko = int(meta.loc[slug, "kickoff_ts"] // 60)
        first, price, _ = B.build_grid(d.t.to_numpy(), d.p.to_numpy(), drop_minute=ko)
        x0[ix] = B.clip_logit(price[ko + mt.rel.to_numpy()[ix] - first])
    mt["x0"] = x0
    cols = ["slug", "season", "week", "bucket", "lvl", "rel", "x0", "delta"]
    if with_state:
        sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
        import inplay as I                                   # Study M's ESPN state code, reused unchanged
        lead, secs = np.zeros(len(mt)), np.full(len(mt), 3600.0)
        for slug, ix in mt.groupby("slug").indices.items():
            try:
                st = I.state_at(I.load_espn_state(meta.loc[slug, "nfl_game_id"]), (int(meta.loc[slug, "kickoff_ts"] // 60) + mt.rel.to_numpy()[ix]) * 60.0)
            except FileNotFoundError:
                continue                                      # no ESPN file: leave the defaults (no lead information)
            lead[ix], secs[ix] = np.abs(st["score_diff"]), st["secs_rem"]
        mt["lead_abs"], mt["secs_rem"] = lead, secs
        cols += ["lead_abs", "secs_rem"]
    return mt[cols].dropna().reset_index(drop=True)


# ----------------------------------------------------------------------------- shared helpers
def hat_basis(x, knots):
    """Piecewise-linear ('hat') basis: column j is 1 at knot j, 0 at the other knots, linear in between, flat outside.

    The columns sum to 1 for every x, so they also act as an intercept.
    """
    x = np.asarray(x, dtype=float)
    return np.stack([np.interp(x, knots, np.eye(len(knots))[j]) for j in range(len(knots))], axis=1)


def fit_log_variance(Z, d2, base, lam=RIDGE_V2, iters=60):
    """Fit theta in  log sigma^2 = base + Z theta  by minimizing QLIKE + ridge (Newton steps; convex in theta).

    QLIKE per row = d2 exp(-a) + a with a = base + Z theta. `d2` is the squared change. Uses einsum (numpy 2.0 / Accelerate warnings).
    """
    k = Z.shape[1]
    th = np.zeros(k)
    for _ in range(iters):
        a = base + np.einsum("ij,j->i", Z, th)
        e = d2 * np.exp(-a)
        grad = np.einsum("ni,n->i", Z, 1.0 - e) + lam * th
        hess = np.einsum("ni,n,nj->ij", Z, e, Z) + lam * np.eye(k)
        step = np.linalg.solve(hess, grad)
        th -= step
        if np.abs(step).max() < 1e-9:
            break
    return th


# ----------------------------------------------------------------------------- models
class V0:
    """B1b as a distribution: cell RMS (bucket x level, falling back to bucket, then overall) and Gaussian quantiles."""

    def fit(self, train):
        """Learn the cell RMS tables from training rows (cells with fewer than MIN_CELL rows are dropped, as in the baselines)."""
        d2 = train.assign(d2=train.delta.to_numpy() ** 2)
        self.s0 = float(np.sqrt(d2.d2.mean()))
        g1 = d2.groupby("bucket").d2
        t1 = pd.DataFrame({"rms": np.sqrt(g1.mean()), "n": g1.size()})
        self.s1 = t1[t1.n >= MIN_CELL].rms.to_dict()
        g2 = d2.groupby(["bucket", "lvl"]).d2
        t2 = pd.DataFrame({"rms": np.sqrt(g2.mean()), "n": g2.size()})
        self.s1b = t2[t2.n >= MIN_CELL].rms.to_dict()
        return self

    def sigma(self, rows):
        """Scale forecast per row: the (bucket, level) cell, else the bucket, else the overall RMS."""
        out = []
        for b, l in zip(rows.bucket.to_numpy(), rows.lvl.to_numpy()):
            out.append(self.s1b.get((b, l), self.s1.get(b, self.s0)))
        return np.array(out, dtype=float)

    def quantiles(self, rows):
        """Gaussian quantiles with mean 0 and the cell scale."""
        return self.sigma(rows)[:, None] * Z_NORM[None, :]


class V1(V0):
    """V0's scale times the empirical quantiles of the standardized changes (delta / sigma) over the training rows."""

    def fit(self, train):
        """Fit V0, then take empirical quantiles of delta / sigma on the training rows (in-sample scale, 2 parameters per cell)."""
        super().fit(train)
        self.qr = np.quantile(train.delta.to_numpy() / super().sigma(train), LEVELS)
        return self

    def quantiles(self, rows):
        """Scale x the empirical standardized quantiles."""
        return self.sigma(rows)[:, None] * self.qr[None, :]


class V2:
    """Smooth scale: log sigma^2 additive in hat bases of minutes-since-kickoff and |market logit|, fitted by QLIKE; empirical quantiles."""

    def _design(self, rows):
        """Design matrix: hat basis in rel (all knots, doubles as intercept) and in |x0| (first knot dropped for identifiability)."""
        h_rel = hat_basis(np.clip(rows.rel.to_numpy(float), 0, REL_KNOTS[-1]), REL_KNOTS)
        h_lvl = hat_basis(np.clip(np.abs(rows.x0.to_numpy(float)), 0, LVL_KNOTS[-1]), LVL_KNOTS)[:, 1:]
        return np.concatenate([h_rel, h_lvl], axis=1)

    def fit(self, train):
        """Fit the log-variance coefficients by QLIKE, then the empirical quantiles of delta / sigma on the training rows."""
        d2 = train.delta.to_numpy() ** 2
        self.base = float(np.log(d2.mean()))
        self.theta = fit_log_variance(self._design(train), d2, self.base)
        self.qr = np.quantile(train.delta.to_numpy() / self.sigma(train), LEVELS)
        return self

    def sigma(self, rows):
        """Scale forecast: exp(0.5 x predicted log variance)."""
        return np.exp(0.5 * (self.base + np.einsum("ij,j->i", self._design(rows), self.theta)))

    def quantiles(self, rows):
        """Scale x the empirical standardized quantiles."""
        return self.sigma(rows)[:, None] * self.qr[None, :]


LATE_START = 120          # V3 applies to origins at least this many minutes after kickoff (spec Section 11)
M_FLOOR = 0.1            # V3: smallest allowed component scale relative to V2 (stops a component collapsing onto exact-zero changes)
STERN_SD = 13.86          # Stern's standard deviation of an NFL game margin, points


def norm_cdf(x):
    """Standard normal CDF via the Abramowitz-Stegun 7.1.26 erf approximation (max error 1.5e-7; vectorized, no scipy needed)."""
    x = np.asarray(x, dtype=float) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(x) * erf)


def lead_z(lead_abs, secs_rem):
    """The lead in standard deviations of the rest of the game: |lead| / (13.86 sqrt(secs remaining / 3600)). Bigger = more decided."""
    return np.asarray(lead_abs, dtype=float) / (STERN_SD * np.sqrt(np.maximum(np.asarray(secs_rem, dtype=float), 1.0) / 3600.0))


def _sigmoid(x):
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


class V3:
    """V2 outside the late game; inside it (rel >= LATE_START) a two-component 'decided / live' Gaussian scale mixture (spec Section 11).

    delta ~ pi N(0, (m_live s)^2) + (1 - pi) N(0, (m_dec s)^2), s = V2's scale for the row,
    pi = sigmoid(w0 + w1 u + w2 |x0| + w3 (rel - 150) / 30), u = lead_z (game state). Fitted by EM. use_state=False removes the u term (control V3p).
    Rows need the columns lead_abs and secs_rem (build_rows(..., with_state=True)).
    """
    use_state = True

    def _x(self, rows):
        """Mixing-probability features: [1, u (zero for the control), |x0|, (rel - 150) / 30]."""
        u = lead_z(rows.lead_abs.to_numpy(), rows.secs_rem.to_numpy()) if self.use_state else np.zeros(len(rows))
        return np.stack([np.ones(len(rows)), u, np.abs(rows.x0.to_numpy(float)), (rows.rel.to_numpy(float) - 150.0) / 30.0], axis=1)

    def fit(self, train, iters=200, ridge=1.0):
        """Fit V2 on all training rows, then the mixture by EM on the training rows inside the late-game region."""
        self.base = V2().fit(train)
        late = train[train.rel >= LATE_START]
        s = self.base.sigma(late)
        z2 = (late.delta.to_numpy() / s) ** 2
        X = self._x(late)
        pen = np.diag([0.0, ridge if self.use_state else 1e9, ridge, ridge])          # no penalty on the intercept; w1 frozen at 0 for V3p
        m_l, m_d, w = 1.3, 0.5, np.zeros(4)
        prev = -np.inf
        for _ in range(iters):
            pi = np.clip(_sigmoid(np.einsum("ij,j->i", X, w)), 1e-9, 1 - 1e-9)
            ll_l = np.log(pi + 1e-300) - np.log(m_l) - z2 / (2 * m_l ** 2)
            ll_d = np.log(1 - pi + 1e-300) - np.log(m_d) - z2 / (2 * m_d ** 2)
            mx = np.maximum(ll_l, ll_d)
            tot = mx + np.log(np.exp(ll_l - mx) + np.exp(ll_d - mx))
            r = np.exp(ll_l - tot)                                                      # E-step: probability the row is 'live'
            m_l = max(np.sqrt(np.sum(r * z2) / max(np.sum(r), 1e-12)), M_FLOOR)        # floors: prices move in ticks and many changes are exactly 0,
            m_d = max(np.sqrt(np.sum((1 - r) * z2) / max(np.sum(1 - r), 1e-12)), M_FLOOR)  # so an unbounded component would shrink onto them
            for _ in range(3):                                                           # M-step for w: weighted logistic Newton steps with soft labels
                pi = _sigmoid(np.einsum("ij,j->i", X, w))
                grad = np.einsum("ni,n->i", X, r - pi) - pen @ w
                hess = np.einsum("ni,n,nj->ij", X, pi * (1 - pi), X) + pen + 1e-9 * np.eye(4)
                w = w + np.linalg.solve(hess, grad)
            ll = float(np.sum(tot))
            if abs(ll - prev) < 1e-8 * max(1.0, abs(ll)):
                break
            prev = ll
        if m_d > m_l:                                                                    # keep the labels ordered: component 1 is the livelier one
            m_l, m_d, w = m_d, m_l, -w
        self.m_live, self.m_dec, self.w = float(m_l), float(m_d), w
        return self

    def _pi(self, rows):
        """Probability that the game is 'live' for each row (late-game rows only are meaningful)."""
        return np.clip(_sigmoid(np.einsum("ij,j->i", self._x(rows), self.w)), 1e-9, 1 - 1e-9)

    def sigma(self, rows):
        """V2's scale outside the region; the mixture's standard deviation inside it."""
        s = self.base.sigma(rows)
        late = rows.rel.to_numpy() >= LATE_START
        if late.any():
            pi = self._pi(rows[late])
            s = s.copy()
            s[late] = s[late] * np.sqrt(pi * self.m_live ** 2 + (1 - pi) * self.m_dec ** 2)
        return s

    def quantiles(self, rows):
        """V2's quantiles outside the region; the inverted mixture CDF inside it (60 bisection steps per level)."""
        q = self.base.quantiles(rows).copy()
        late = np.where(rows.rel.to_numpy() >= LATE_START)[0]
        if len(late) == 0:
            return q
        sub = rows.iloc[late]
        s, pi = self.base.sigma(sub), self._pi(sub)
        for k, tau in enumerate(LEVELS):
            lo, hi = np.full(len(sub), -12.0) * self.m_live * s, np.full(len(sub), 12.0) * self.m_live * s
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                cdf = pi * norm_cdf(mid / (self.m_live * s)) + (1 - pi) * norm_cdf(mid / (self.m_dec * s))
                lo, hi = np.where(cdf < tau, mid, lo), np.where(cdf < tau, hi, mid)
            q[late, k] = 0.5 * (lo + hi)
        return q


class V3p(V3):
    """Control: the same mixture without the game-state term (only price level and game time can say whether a game is decided)."""
    use_state = False


MODELS = {"V0": V0, "V1": V1, "V2": V2}
MODELS_V3 = {**MODELS, "V3": V3, "V3p": V3p}


# ----------------------------------------------------------------------------- walk-forward evaluation
def walk_forward(rows, models=MODELS, first_test=B.FIRST_TEST, min_train=1000):
    """Fit every model on strictly earlier weeks and predict each test week (the baselines' rule).

    Returns (test_rows DataFrame, {model: sigma array}, {model: quantile array}) in the same row order.
    """
    key = (rows.season * 100 + rows.week).to_numpy()
    parts, sig, qs = [], {m: [] for m in models}, {m: [] for m in models}
    for s, w in sorted(set(zip(rows.season, rows.week))):
        if (s, w) < first_test:
            continue
        cur = s * 100 + w
        tr, te = np.where(key < cur)[0], np.where(key == cur)[0]
        if len(tr) < min_train or len(te) == 0:
            continue
        train, test = rows.iloc[tr], rows.iloc[te]
        for name, cls in models.items():
            m = cls().fit(train)
            sig[name].append(m.sigma(test))
            qs[name].append(m.quantiles(test))
        parts.append(test)
    return pd.concat(parts), {m: np.concatenate(v) for m, v in sig.items()}, {m: np.concatenate(v) for m, v in qs.items()}


def qlike(delta, sigma):
    """QLIKE loss per row: delta^2 / sigma^2 + ln sigma^2 (the standard volatility-forecast loss)."""
    return delta ** 2 / sigma ** 2 + np.log(sigma ** 2)


def pinball(delta, q):
    """Pinball (quantile) loss per row, averaged over the nine quantile levels. `q` has shape (n, 9)."""
    e = delta[:, None] - q
    return np.mean(np.maximum(LEVELS[None, :] * e, (LEVELS[None, :] - 1) * e), axis=1)


def covered(delta, q, nominal):
    """1.0 where the realized change lies inside the central interval of the given nominal coverage, else 0.0."""
    lo, hi = INTERVALS[nominal]
    return ((delta >= q[:, lo]) & (delta <= q[:, hi])).astype(float)


def boot_pooled(vals, groups, n_boot=10000, seed=20261222):
    """Game-clustered bootstrap of a pooled mean: resample whole games, pool their rows. Returns est, lo, hi (95%)."""
    codes, _ = pd.factorize(np.asarray(groups))
    k = codes.max() + 1
    s = np.bincount(codes, weights=np.asarray(vals, dtype=float), minlength=k)
    n = np.bincount(codes, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    m = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return {"est": float(s.sum() / n.sum()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def sizing_ratio(delta, x0, sigma):
    """Risk-sizing check per row: realized probability change dP divided by the predicted probability spread sigma_P.

    dP = sigmoid(x0 + delta) - sigmoid(x0); sigma_P = p (1 - p) sigma (delta method) at the origin. If sigma is right, the RMS of
    dP / sigma_P is 1 in every game phase, so a position sized 1 / sigma_P carries constant risk.
    Returns (dP, ratio_per_row).
    """
    p = 1 / (1 + np.exp(-x0))
    dp = 1 / (1 + np.exp(-(x0 + delta))) - p
    return dp, dp / (p * (1 - p) * sigma)


# ----------------------------------------------------------------------------- using the model
def fit_final(rows, model="V1"):
    """Fit the chosen model on ALL given rows (for use after evaluation). Returns the fitted model object."""
    return MODELS[model]().fit(rows)


def predict_distribution(model, minutes_since_kickoff, market_logit):
    """Quantiles of the next-h-minute change for one game situation.

    Returns a dict: levels, change_logit (quantiles of the logit change) and price (the market probability at each quantile,
    sigmoid(x0 + change); exact because the transform is monotone), plus sigma and the current price.
    """
    x0 = float(np.clip(market_logit, B.clip_logit(B.CLIP[0]), B.clip_logit(B.CLIP[1])))
    rows = pd.DataFrame({"rel": [float(minutes_since_kickoff)], "x0": [x0], "bucket": [int(minutes_since_kickoff // B.BUCKET)],
                         "lvl": [int(B.level_bucket(x0))]})
    q = model.quantiles(rows)[0]
    return {"levels": LEVELS.tolist(), "change_logit": q.tolist(), "price": (1 / (1 + np.exp(-(x0 + q)))).tolist(),
            "sigma": float(model.sigma(rows)[0]), "current_price": float(1 / (1 + np.exp(-x0)))}


def save_model(model, path):
    """Pickle a fitted model to a local (git-ignored) file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path):
    """Load a model saved by save_model (only load files you created yourself: pickle executes code)."""
    with open(path, "rb") as f:
        return pickle.load(f)
