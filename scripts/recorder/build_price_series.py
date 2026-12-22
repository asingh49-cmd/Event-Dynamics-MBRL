"""Turn the recorder's raw messages into a clean price table (see docs/LIVE_RECORDER.md, Section 4).

The raw files contain every change to the order book. This script replays them
in order, keeping an exact copy of each token's book, and writes one row per
token at every grid time (for example every 60 seconds on the clock).

Each row is the book "as it stood at that instant":
    best_bid, best_ask, their sizes, mid price, spread, microprice,
    depth within 5 ticks of the best, last trade price,
    number/volume of trades in the last interval, and a `gap` flag.

`gap = 1` means our connection was down at that moment, so the row is carried
over from before the outage and must not be trusted. We flag it; we never
silently fill it.

It also runs self-checks (written to data/live/quality.json) so we can see
whether the recording is trustworthy.

Run:  .venv/bin/python scripts/recorder/build_price_series.py
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import live_common as L

CADENCES = (60, 10, 300)      # seconds; 60 is the primary one declared in the plan
DEPTH_TICKS = 5               # "depth" = shares resting within this many ticks of the best price
TICK = 0.01                   # Polymarket NFL moneyline tick size (checked in the audit)


class Book:
    """One token's order book: a dictionary of price -> shares waiting, per side."""

    def __init__(self):
        self.bids = {}   # buyers:  price -> size
        self.asks = {}   # sellers: price -> size

    def reset(self, bids, asks):
        """Replace the whole book with a snapshot (a `book` message). Levels are [{price,size},...]."""
        self.bids = {round(float(x["price"]), 4): float(x["size"]) for x in bids if float(x["size"]) > 0}
        self.asks = {round(float(x["price"]), 4): float(x["size"]) for x in asks if float(x["size"]) > 0}

    def set_level(self, side, price, size):
        """Apply one change: the size now waiting at `price` on `side` ('BUY' = bid, 'SELL' = ask).
        A size of 0 removes the level. Sizes in the feed are absolute, not increments."""
        d = self.bids if side == "BUY" else self.asks
        price = round(float(price), 4)
        size = float(size)
        if size > 0:
            d[price] = size
        else:
            d.pop(price, None)

    def best_bid(self):
        """(price, size) of the highest bid, or (nan, nan) if there are no bids."""
        if not self.bids:
            return (math.nan, math.nan)
        p = max(self.bids)
        return (p, self.bids[p])

    def best_ask(self):
        """(price, size) of the lowest ask, or (nan, nan) if there are no asks."""
        if not self.asks:
            return (math.nan, math.nan)
        p = min(self.asks)
        return (p, self.asks[p])

    def depth(self, side, ticks=DEPTH_TICKS):
        """Total shares resting within `ticks` ticks of the best price on one side."""
        if side == "BUY":
            if not self.bids:
                return 0.0
            lo = max(self.bids) - ticks * TICK - 1e-9
            return sum(s for p, s in self.bids.items() if p >= lo)
        if not self.asks:
            return 0.0
        hi = min(self.asks) + ticks * TICK + 1e-9
        return sum(s for p, s in self.asks.items() if p <= hi)


class TokenState:
    """Everything we track for one token while replaying."""

    def __init__(self):
        self.book = Book()
        self.trusted = False       # True once we hold a snapshot taken after the last disconnect
        self.started = False       # True after the first snapshot
        self.next_grid = None      # next grid time (seconds) to write a row for
        self.last_event_t = None   # exchange time of the latest event (seconds)
        self.last_trade_price = math.nan
        self.trades_n = 0          # trades since the last row
        self.trades_shares = 0.0
        self.events_n = 0          # events since the last row
        self.ended = False         # unsubscribed: stop writing rows


class SeriesBuilder:
    """Replays raw lines and produces grid rows plus quality counters for one cadence."""

    def __init__(self, cadence, registry):
        self.step = cadence
        # token id -> (slug, is_home); registry.json is written by the recorder.
        self.meta = {}
        for e in registry.values():
            for t in e["tokens"]:
                self.meta[t["token_id"]] = (e["slug"], t["is_home"])
        self.tokens = defaultdict(TokenState)
        self.rows = []
        self.q = defaultdict(lambda: defaultdict(int))   # per-token counters: q[token][name]
        self.latency_ms = defaultdict(list)              # per-token rx - exchange time
        self.gaps = []                                   # (start_ms, end_ms or None) of connection outages
        self.unknown_types = defaultdict(int)
        self.last_time = None                            # latest stream time seen (seconds)

    # ---------------------------------------------------------------- writing rows
    def _emit_until(self, tok, st, until_t):
        """Write rows for every grid time strictly before `until_t` (seconds).

        Because nothing happened to this token between its events, every one of
        those rows shows the same book: the state just before the next event.
        """
        if st.next_grid is None or st.ended:
            return
        slug, is_home = self.meta.get(tok, ("?", None))
        while st.next_grid < until_t:
            bb, bs = st.book.best_bid()
            ba, as_ = st.book.best_ask()
            mid = (bb + ba) / 2 if not (math.isnan(bb) or math.isnan(ba)) else math.nan
            micro = (bb * as_ + ba * bs) / (bs + as_) if not (math.isnan(bb) or math.isnan(ba)) and (bs + as_) > 0 else math.nan
            self.rows.append({
                "slug": slug, "token_id": tok, "is_home": is_home, "t": st.next_grid,
                "best_bid": bb, "best_bid_size": bs, "best_ask": ba, "best_ask_size": as_,
                "mid": mid, "spread": ba - bb if not math.isnan(mid) else math.nan, "microprice": micro,
                "depth_bid_5": st.book.depth("BUY"), "depth_ask_5": st.book.depth("SELL"),
                "last_trade_price": st.last_trade_price,
                "trades_n": st.trades_n, "trades_shares": st.trades_shares, "events_n": st.events_n,
                "age_s": st.next_grid - st.last_event_t if st.last_event_t is not None else math.nan,
                "gap": 0 if st.trusted else 1})
            st.trades_n, st.trades_shares, st.events_n = 0, 0.0, 0   # the interval is closed; start counting anew
            st.next_grid += self.step

    def _start(self, st, t):
        """First time we see a token: its first row is the next grid time at or after `t`."""
        st.started = True
        st.next_grid = math.ceil(t / self.step) * self.step

    # ---------------------------------------------------------------- one message
    def feed(self, rx_ms, text):
        """Process one raw line: a control marker or a WebSocket message."""
        if text.startswith("#"):
            self._control(rx_ms, text[1:])
            return
        try:
            data = json.loads(text)
        except ValueError:
            self.unknown_types["unparseable"] += 1
            return
        for item in (data if isinstance(data, list) else [data]):
            if isinstance(item, dict):
                self._item(rx_ms, item)

    def _control(self, rx_ms, text):
        """Handle our own marker lines (#CONNECT, #DISCONNECT, #UNSUBSCRIBE ..., #SLEEP_GAP ...)."""
        t = rx_ms / 1000
        self.last_time = t
        kind, _, arg = text.partition(" ")
        if kind in ("DISCONNECT", "SLEEP_GAP"):
            # Write rows up to the outage with the old (still valid) book, then mark every book untrusted.
            for tok, st in self.tokens.items():
                self._emit_until(tok, st, t)
                st.trusted = False
            if not self.gaps or self.gaps[-1][1] is not None:
                self.gaps.append([rx_ms, None])
        elif kind == "CONNECT":
            if self.gaps and self.gaps[-1][1] is None:
                self.gaps[-1][1] = rx_ms
        elif kind == "UNSUBSCRIBE":
            for tok in arg.split(","):
                st = self.tokens.get(tok)
                if st is not None:
                    self._emit_until(tok, st, t)
                    st.ended = True

    def _item(self, rx_ms, item):
        """Handle one decoded message object by its event type."""
        et = item.get("event_type")
        if et == "book":
            self._on_book(rx_ms, item)
        elif et == "price_change":
            self._on_price_change(rx_ms, item)
        elif et == "last_trade_price":
            self._on_trade(rx_ms, item)
        elif et in ("best_bid_ask", "tick_size_change", "new_market", "market_resolved"):
            self.unknown_types["noted_" + et] += 1   # counted for the quality report; not needed for the series
        else:
            self.unknown_types[str(et)] += 1

    def _time_of(self, rx_ms, item):
        """Exchange time of a message in seconds (falls back to our receive time)."""
        try:
            return int(item["timestamp"]) / 1000, rx_ms - int(item["timestamp"])
        except (KeyError, ValueError, TypeError):
            return rx_ms / 1000, None

    def _on_book(self, rx_ms, item):
        """A full snapshot: replace the book, and trust it from now on."""
        tok = item["asset_id"]
        # A snapshot's own timestamp is when the book last CHANGED, which for a quiet market can be
        # long before we looked. We only know the state at the moment we received it, so use that.
        _, lat = self._time_of(rx_ms, item)
        t = rx_ms / 1000
        st = self.tokens[tok]
        if st.ended:
            st.ended = False   # re-subscribed later
            st.next_grid = math.ceil(t / self.step) * self.step
        if not st.started:
            self._start(st, t)
        self._emit_until(tok, st, t)
        st.book.reset(item.get("bids", []), item.get("asks", []))
        st.trusted = True
        st.last_event_t = t
        st.events_n += 1
        self.q[tok]["book"] += 1
        self.last_time = max(self.last_time or 0, t)
        # (snapshot latency is not recorded: its timestamp is the last change, not the send time)

    def _on_price_change(self, rx_ms, item):
        """Changes to one or more price levels (possibly for both tokens of a game)."""
        t, lat = self._time_of(rx_ms, item)
        last_quote = {}   # token -> (best_bid, best_ask) as stated by the message, for our self-check
        for ch in item.get("price_changes", []):
            tok = ch["asset_id"]
            st = self.tokens[tok]
            if not st.started:
                continue     # change for a token whose snapshot we never saw: cannot apply it
            self._emit_until(tok, st, t)
            st.book.set_level(ch["side"], ch["price"], ch["size"])
            st.last_event_t = t
            st.events_n += 1
            self.q[tok]["price_change"] += 1
            if lat is not None:
                self.latency_ms[tok].append(lat)
            try:
                last_quote[tok] = (float(ch["best_bid"]), float(ch["best_ask"]))
            except (KeyError, ValueError, TypeError):
                pass
        # Self-check: after applying the whole message, does our book agree with the feed's own best quotes?
        for tok, (bb_msg, ba_msg) in last_quote.items():
            bb, _ = self.tokens[tok].book.best_bid()
            ba, _ = self.tokens[tok].book.best_ask()
            # The feed reports an EMPTY side as best bid 0 / best ask 1; our book has no price (NaN) there.
            ok = (abs(bb - bb_msg) < 1e-6 or (math.isnan(bb) and bb_msg == 0.0)) and \
                 (abs(ba - ba_msg) < 1e-6 or (math.isnan(ba) and ba_msg == 1.0))
            self.q[tok]["quote_check_ok" if ok else "quote_check_bad"] += 1
            if not (math.isnan(bb) or math.isnan(ba)) and bb >= ba:
                self.q[tok]["crossed"] += 1
        self.last_time = max(self.last_time or 0, t)

    def _on_trade(self, rx_ms, item):
        """A trade. Counted in the current interval and remembered as the last trade price."""
        tok = item.get("asset_id")
        st = self.tokens.get(tok)
        t, _ = self._time_of(rx_ms, item)
        if st is None or not st.started:
            return
        self._emit_until(tok, st, t)
        try:
            st.last_trade_price = float(item["price"])
            st.trades_n += 1
            st.trades_shares += float(item.get("size", 0))
            self.q[tok]["trade"] += 1
        except (KeyError, ValueError, TypeError):
            self.unknown_types["bad_trade"] += 1
        self.last_time = max(self.last_time or 0, t)

    def finish(self):
        """After the last message: write the remaining rows up to the end of the stream."""
        if self.last_time is None:
            return
        for tok, st in self.tokens.items():
            self._emit_until(tok, st, self.last_time + 1e-9)

    def frame(self):
        """All rows so far as a pandas DataFrame."""
        return pd.DataFrame(self.rows)


# ------------------------------------------------------------------------------ driver + checks
def build(cadence, live_dir):
    """Replay all raw files for one cadence. Returns (DataFrame, SeriesBuilder)."""
    reg_path = Path(live_dir) / "registry.json"
    registry = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    b = SeriesBuilder(cadence, registry)
    for rx_ms, text in L.read_all_raw(live_dir):
        b.feed(rx_ms, text)
    b.finish()
    return b.frame(), b


def mirror_check(df):
    """Home mid vs (1 - away mid) at the same grid time: should be nearly equal. Returns dict of stats."""
    d = df[(df.gap == 0) & df.mid.notna() & df.is_home.notna()]
    if d.empty:
        return {}
    h = d[d.is_home == True].set_index(["slug", "t"]).mid  # noqa: E712
    a = d[d.is_home == False].set_index(["slug", "t"]).mid  # noqa: E712
    j = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
    if j.empty:
        return {}
    dev = (j.h + j.a - 1).abs()
    return {"n": int(len(j)), "median_abs_dev": float(dev.median()), "p95_abs_dev": float(dev.quantile(.95)),
            "max_abs_dev": float(dev.max())}


def quality_report(df, b, live_dir):
    """Summarize recording quality: counts, self-checks, outages, and comparison to the REST files."""
    rep = {"rows": int(len(df)), "cadence_s": b.step,
           "message_type_counts_other": dict(b.unknown_types),
           "outages": [{"start_utc": L.utc_iso(g[0] / 1000), "end_utc": L.utc_iso(g[1] / 1000) if g[1] else None,
                        "seconds": round((g[1] - g[0]) / 1000, 1) if g[1] else None} for g in b.gaps]}
    # Per-game counters.
    per_game = defaultdict(lambda: defaultdict(float))
    lat = defaultdict(list)
    for tok, c in b.q.items():
        slug = b.meta.get(tok, ("?", None))[0]
        for k, v in c.items():
            per_game[slug][k] += v
        lat[slug] += b.latency_ms.get(tok, [])
    games = {}
    for slug, c in per_game.items():
        ok, bad = c.get("quote_check_ok", 0), c.get("quote_check_bad", 0)
        l = np.array(lat[slug]) if lat[slug] else None
        games[slug] = {**{k: int(v) for k, v in c.items()},
                       "quote_check_match_rate": round(ok / (ok + bad), 4) if ok + bad else None,
                       "latency_ms_median": float(np.median(l)) if l is not None else None,
                       "latency_ms_p95": float(np.percentile(l, 95)) if l is not None else None}
    rep["games"] = games
    if not df.empty:
        rep["mirror_check"] = mirror_check(df)
        rep["gap_row_fraction"] = float(df.gap.mean())
        rep["spread_median_in_game"] = float(df[(df.gap == 0)].spread.median())
    # Compare with the REST files when they exist (1-minute history and trades), per finished game.
    if b.step == 60 and not df.empty:
        cmp_ = {}
        for slug in games:
            fdir = Path(live_dir) / "final" / slug
            if not (fdir / "done.json").exists():
                continue
            h = pd.read_csv(fdir / "history_1min.csv.gz")
            h = h[(h.is_home == True) & (h.resolution_seconds == 60)].copy()  # noqa: E712  (drop settlement/coarse rows)
            h["t"] = h.t // 60 * 60
            ours = df[(df.slug == slug) & (df.is_home == True) & (df.gap == 0)][["t", "mid", "last_trade_price"]]  # noqa: E712
            j = ours.merge(h[["t", "p"]].drop_duplicates("t"), on="t")
            tr = pd.read_csv(fdir / "trades.csv.gz")
            t0, t1 = df[df.slug == slug].t.min(), df[df.slug == slug].t.max()
            cmp_[slug] = {
                "minutes_compared": int(len(j)),
                "mid_vs_history_mae": float((j.mid - j.p).abs().mean()) if len(j) else None,
                "mid_vs_history_median_abs": float((j.mid - j.p).abs().median()) if len(j) else None,
                "ws_trade_events": int(games[slug].get("trade", 0)),
                "rest_trades_in_recorded_window": int(((tr.timestamp >= t0) & (tr.timestamp <= t1)).sum())}
        rep["vs_rest_files"] = cmp_
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live-dir", default=str(L.LIVE))
    ap.add_argument("--cadences", default=",".join(map(str, CADENCES)), help="comma-separated seconds")
    args = ap.parse_args()
    live = Path(args.live_dir)
    for i, c in enumerate(int(x) for x in args.cadences.split(",")):
        df, b = build(c, live)
        out = live / ("price_series_%ds.csv.gz" % c)
        df.to_csv(out, index=False, compression="gzip")
        print("cadence %ds: %d rows -> %s" % (c, len(df), out))
        if i == 0:  # the quality report is written from the first (primary) cadence
            L.write_json_atomic(live / "quality.json", quality_report(df, b, live))
            print("quality report -> %s" % (live / "quality.json"))


if __name__ == "__main__":
    main()
