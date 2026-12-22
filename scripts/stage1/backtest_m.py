"""Cost backtest for Study M signals (spec: docs/STUDY_M_IMPLEMENTATION.md Section 6; rule from the frozen design Section 7).

    .venv/bin/python scripts/stage1/backtest_m.py

For each signal (the frozen layers that were detected, plus the post-hoc price-only control for comparison) and horizon:
  * predicted probability change  dp = p (1 - p) mu   (mu = predicted logit change, p = market price at the origin)
  * trade the YES token if dp > threshold, the NO token if dp < -threshold; enter at the price ONE MINUTE AFTER the origin,
    exit at the horizon price; both prices must be directly observed
  * the threshold is chosen each week on strictly earlier weeks' out-of-sample predictions (never on the week traded)
  * costs: 1 cent round trip for the spread + taker fee  rate * p * (1 - p)  per share on entry and on exit (market's own rate)
Profit is per share in probability units (cents). Reported with a game-clustered bootstrap, for every origin and for
non-overlapping trades only (after a trade the game waits h minutes).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inplay as I  # noqa: E402
import run_study_m as M  # noqa: E402
import diagnose_m as D  # noqa: E402

B = I.B
THRESHOLDS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]   # in probability units
SPREAD = 0.01                                              # round-trip spread cost, per share
MIN_TRADES = 200                                           # a threshold needs this many prior trades to be eligible
SIGNALS = {"L2 state (frozen)": I.STATE_COLS, "L2+3 (frozen)": I.MEAN_LAYERS["L2+3"],
           "C price-only (post-hoc control)": D.PRICE, "price-only + L2 (post-hoc)": D.PRICE + I.STATE_COLS}


def sigmoid(x):
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


def attach_trade_prices(table, archive, games, h):
    """Add p1 (price one minute after the origin, NaN if not directly observed) and the market fee rate to each row.

    p0/p2 (origin and horizon prices) come from x0 and delta (clipped prices, same grid the baselines use).
    """
    meta = games.set_index("slug")
    fee = pd.read_csv(B.ROOT / "docs" / "audit" / "games.csv").set_index("slug").fee_rate.fillna(0.0)
    p1 = np.full(len(table), np.nan)
    for slug, ix in table.groupby("slug").indices.items():
        d = archive[archive.slug == slug]
        ko = int(meta.loc[slug, "kickoff_ts"] // 60)
        first, price, stale = B.build_grid(d.t.to_numpy(), d.p.to_numpy(), drop_minute=ko)
        pos = ko + table.rel.to_numpy()[ix] + 1 - first
        ok = (pos >= 0) & (pos < len(price))
        pos = np.clip(pos, 0, len(price) - 1)
        good = ok & ~stale[pos]
        p1[ix] = np.where(good, np.clip(price[pos], *B.CLIP), np.nan)
    t = table.copy()
    t["p0"], t["p2"] = sigmoid(t.x0), sigmoid(t.x0 + t.delta)
    t["p1"], t["fee_rate"] = p1, t.slug.map(fee).to_numpy()
    return t


def trade_profit(t, mu, cost=True):
    """Per-row profit per share for the direction implied by mu (NaN where the entry price is unobserved).

    gross = direction * (p_exit - p_entry); net = gross - spread - fees(entry) - fees(exit).
    """
    dp = t.p0 * (1 - t.p0) * mu
    direction = np.sign(dp)
    gross = direction * (t.p2 - t.p1)
    fees = t.fee_rate * (t.p1 * (1 - t.p1) + t.p2 * (1 - t.p2))
    return dp.to_numpy(), np.asarray(gross - (SPREAD + fees if cost else 0.0))


def pick_threshold(dp, net, week_ids, cur):
    """Best threshold using only rows from weeks strictly before `cur`: max mean net profit per trade with >= MIN_TRADES trades.

    Returns None if there is no earlier week or no threshold has positive net profit.
    """
    prior = week_ids < cur
    best, best_val = None, 0.0
    for th in THRESHOLDS:
        m = prior & (np.abs(dp) > th) & np.isfinite(net)
        if m.sum() >= MIN_TRADES and net[m].mean() > best_val:
            best, best_val = th, float(net[m].mean())
    return best


def run_backtest(res, t, name, h):
    """Walk through test weeks; trade with the pre-chosen threshold; return per-trade rows with game, profit, overlap flag."""
    dp, net = trade_profit(t.loc[res.index], res["mu_" + name], cost=True)
    _, gross = trade_profit(t.loc[res.index], res["mu_" + name], cost=False)
    wk = (res.season * 100 + res.week).to_numpy()
    out = []
    for cur in sorted(set(wk)):
        th = pick_threshold(dp, net, wk, cur)
        if th is None:
            continue
        m = (wk == cur) & (np.abs(dp) > th) & np.isfinite(net)
        out.append(pd.DataFrame({"slug": res.slug.to_numpy()[m], "rel": t.loc[res.index].rel.to_numpy()[m], "net": net[m], "gross": gross[m],
                                 "week": cur, "th": th}))
    if not out:
        return pd.DataFrame(columns=["slug", "rel", "net", "gross", "week", "th", "non_overlap"])
    tr = pd.concat(out, ignore_index=True).sort_values(["slug", "rel"])
    keep, last = [], {}
    for s, r in zip(tr.slug, tr.rel):                       # non-overlapping: wait h minutes after each trade in the same game
        ok = s not in last or r >= last[s] + h
        keep.append(ok)
        if ok:
            last[s] = r
    tr["non_overlap"] = keep
    return tr


def summarize(tr, label, h, which):
    """Mean net/gross profit per share (cents) with a game-clustered 95% interval."""
    d = tr if which == "all origins" else tr[tr.non_overlap]
    if len(d) == 0:
        return {"signal": label, "horizon": h, "which": which, "trades": 0}
    codes, _ = pd.factorize(d.slug.to_numpy())
    k = codes.max() + 1
    cnt = np.bincount(codes).astype(float)
    r = {"signal": label, "horizon": h, "which": which, "trades": len(d), "games": int(k)}
    for col in ("net", "gross"):
        b = I.boot_stat(np.bincount(codes, weights=d[col].to_numpy(), minlength=k), cnt, 5000, M.SEED, "mean")
        r.update({col + "_c": 100 * b["est"], col + "_lo": 100 * b["lo"], col + "_hi": 100 * b["hi"]})
    return r


def main():
    """Rebuild tables, predict, backtest every signal, write the summary."""
    arch, games, mu_by_game, home_idx = M.load_inputs()
    rows = []
    for h in M.HORIZONS:
        table, _ = I.build_table(h, games, arch, mu_by_game, home_idx)
        table = D.add_price_controls(table.dropna(subset=I.STATE_COLS + ["x0"]).reset_index(drop=True))
        t = attach_trade_prices(table, arch, games, h)
        res = I.run_layers(table, I.make_folds(table), SIGNALS, {})
        for name in SIGNALS:
            # sanity row: trade EVERY eligible origin with no threshold (no selection at all) to show the raw gross/net edge
            dp0, net0 = trade_profit(t.loc[res.index], res["mu_" + name], cost=True)
            _, gross0 = trade_profit(t.loc[res.index], res["mu_" + name], cost=False)
            ok0 = np.isfinite(net0)
            allr = pd.DataFrame({"slug": res.slug.to_numpy()[ok0], "net": net0[ok0], "gross": gross0[ok0], "non_overlap": True})
            rows.append(summarize(allr, name + " [no threshold, every origin]", h, "all origins"))
            tr = run_backtest(res, t, name, h)
            for which in ("all origins", "non-overlapping"):
                rows.append(summarize(tr, name, h, which))
        print(pd.DataFrame(rows).tail(8).to_string(index=False, float_format=lambda v: "%.3f" % v), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(M.OUT / "study_m_backtest.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: "%.3f" % v))


if __name__ == "__main__":
    main()
