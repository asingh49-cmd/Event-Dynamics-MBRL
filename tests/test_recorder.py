"""Tests for the live recorder (docs/LIVE_RECORDER.md, Section 8).

None of these need the real Polymarket servers except the registry test, which
reads the Gamma records we already cached on disk.
"""
import asyncio
import gzip
import json
import math
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "recorder"))
import build_price_series as B  # noqa: E402
import live_common as L  # noqa: E402

TOK_H, TOK_A = "111", "222"   # fake token ids: home and away
REG = {"g": {"slug": "nfl-aaa-bbb-2026-12-13", "tokens": [
    {"token_id": TOK_H, "is_home": True}, {"token_id": TOK_A, "is_home": False}]}}


def book_msg(tok, t_ms, bids, asks):
    """Build a fake `book` snapshot message."""
    return json.dumps([{"event_type": "book", "asset_id": tok, "market": "m", "timestamp": str(t_ms),
                        "bids": [{"price": str(p), "size": str(s)} for p, s in bids],
                        "asks": [{"price": str(p), "size": str(s)} for p, s in asks]}])


def change_msg(t_ms, changes):
    """Build a fake `price_change` message. changes = [(token, side, price, size, best_bid, best_ask)]."""
    return json.dumps({"event_type": "price_change", "market": "m", "timestamp": str(t_ms),
                       "price_changes": [{"asset_id": t, "side": s, "price": str(p), "size": str(z),
                                          "best_bid": str(bb), "best_ask": str(ba)}
                                         for t, s, p, z, bb, ba in changes]})


def trade_msg(tok, t_ms, price, size):
    """Build a fake `last_trade_price` message."""
    return json.dumps({"event_type": "last_trade_price", "asset_id": tok, "market": "m", "price": str(price),
                       "size": str(size), "side": "BUY", "timestamp": str(t_ms)})


T0 = 1_800_000_000_000  # an arbitrary start, exactly on a minute boundary (ms)


# ----------------------------------------------------------------------------- 1. the book
def test_book_snapshot_levels_and_removal():
    b = B.Book()
    b.reset([{"price": "0.40", "size": "10"}, {"price": "0.41", "size": "5"}],
            [{"price": "0.45", "size": "7"}, {"price": "0.44", "size": "3"}])
    assert b.best_bid() == (0.41, 5.0) and b.best_ask() == (0.44, 3.0)
    b.set_level("BUY", "0.42", "9")          # a new better bid
    assert b.best_bid() == (0.42, 9.0)
    b.set_level("BUY", "0.42", "0")          # size 0 removes the level
    assert b.best_bid() == (0.41, 5.0)
    b.set_level("SELL", "0.44", "4")         # sizes are absolute, not increments
    assert b.best_ask() == (0.44, 4.0)
    assert b.depth("BUY", 5) == 15.0         # 0.41 and 0.40 are both within 5 ticks of 0.41
    assert b.depth("BUY", 0) == 5.0          # only the best level
    empty = B.Book()
    assert math.isnan(empty.best_bid()[0]) and empty.depth("SELL") == 0.0


# ----------------------------------------------------------------------------- 2. the grid
def make_builder(lines, cadence=60):
    s = B.SeriesBuilder(cadence, REG)
    for rx, text in lines:
        s.feed(rx, text)
    s.finish()
    return s


def test_grid_rows_land_on_clock_multiples_and_show_the_book_at_that_instant():
    lines = [
        (T0 + 5_000, book_msg(TOK_H, T0 + 5_000, [(0.40, 10)], [(0.44, 10)])),
        # a change at +70 s moves the best bid to 0.42; the row for +60 s must NOT show it yet
        (T0 + 70_000, change_msg(T0 + 70_000, [(TOK_H, "BUY", 0.42, 6, 0.42, 0.44)])),
        (T0 + 130_000, trade_msg(TOK_H, T0 + 130_000, 0.43, 20)),
    ]
    s = make_builder(lines)
    df = s.frame()
    assert (df.t % 60 == 0).all()
    r60 = df[df.t == T0 / 1000 + 60].iloc[0]
    assert r60.best_bid == 0.40 and r60.best_ask == 0.44 and r60.mid == pytest.approx(0.42)
    r120 = df[df.t == T0 / 1000 + 120].iloc[0]
    assert r120.best_bid == 0.42 and r120.spread == pytest.approx(0.02)
    # microprice leans toward the thinner side: bid size 6, ask size 10
    assert r120.microprice == pytest.approx((0.42 * 10 + 0.44 * 6) / 16)
    assert r120.events_n == 1
    # the trade at +130 s lands in the interval ending at +180 s only if the stream reaches that time
    assert (df.gap == 0).all()


def test_event_stamped_exactly_on_a_grid_time_is_included_in_that_row():
    """Convention: the row at time g shows the book after every event with time <= g."""
    lines = [(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
             (T0 + 60_000, change_msg(T0 + 60_000, [(TOK_H, "BUY", 0.43, 2, 0.43, 0.44)])),
             (T0 + 125_000, trade_msg(TOK_H, T0 + 125_000, 0.43, 1))]
    by = make_builder(lines).frame().set_index("t")
    assert by.loc[T0 / 1000 + 60, "best_bid"] == 0.43
    assert by.loc[T0 / 1000 + 0, "best_bid"] == 0.40


def test_snapshot_is_stamped_with_receive_time_not_its_stale_internal_timestamp():
    """A quiet market's snapshot can carry an hours-old timestamp; rows must not start hours before we looked."""
    stale = T0 - 3 * 3600 * 1000
    lines = [(T0, book_msg(TOK_H, stale, [(0.40, 10)], [(0.44, 10)])),
             (T0 + 130_000, change_msg(T0 + 130_000, [(TOK_H, "BUY", 0.41, 1, 0.41, 0.44)]))]
    df = make_builder(lines).frame()
    assert df.t.min() >= T0 / 1000 and len(df) <= 3


def test_trades_are_counted_in_the_interval_they_happen_in():
    lines = [(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
             (T0 + 20_000, trade_msg(TOK_H, T0 + 20_000, 0.43, 5)),
             (T0 + 30_000, trade_msg(TOK_H, T0 + 30_000, 0.44, 7)),
             (T0 + 90_000, trade_msg(TOK_H, T0 + 90_000, 0.41, 1)),
             (T0 + 200_000, change_msg(T0 + 200_000, [(TOK_H, "BUY", 0.40, 11, 0.40, 0.44)]))]
    df = make_builder(lines).frame()
    by = df.set_index("t")
    assert by.loc[T0 / 1000 + 60, "trades_n"] == 2 and by.loc[T0 / 1000 + 60, "trades_shares"] == 12
    assert by.loc[T0 / 1000 + 120, "trades_n"] == 1
    assert by.loc[T0 / 1000 + 120, "last_trade_price"] == 0.41
    assert by.loc[T0 / 1000 + 180, "trades_n"] == 0       # no trades, but the last price is carried


def test_disconnect_marks_gap_rows_and_snapshot_restores_trust():
    lines = [(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
             (T0 + 30_000, "#CONNECT 2 tokens"),
             (T0 + 125_000, "#DISCONNECT"),
             (T0 + 400_000, "#CONNECT 2 tokens"),
             (T0 + 400_500, book_msg(TOK_H, T0 + 400_500, [(0.50, 10)], [(0.54, 10)])),
             (T0 + 500_000, change_msg(T0 + 500_000, [(TOK_H, "SELL", 0.55, 3, 0.50, 0.54)]))]
    s = make_builder(lines)
    by = s.frame().set_index("t")
    t = lambda sec: T0 / 1000 + sec  # noqa: E731
    assert by.loc[t(120), "gap"] == 0                       # before the outage
    assert by.loc[t(180), "gap"] == 1 and by.loc[t(360), "gap"] == 1   # during the outage
    assert by.loc[t(420), "gap"] == 0 and by.loc[t(420), "best_bid"] == 0.50   # after the new snapshot
    assert len(s.gaps) == 1 and s.gaps[0][1] == T0 + 400_000


def test_quote_self_check_detects_agreement_and_disagreement():
    ok = make_builder([(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
                       (T0 + 1000, change_msg(T0 + 1000, [(TOK_H, "BUY", 0.42, 3, 0.42, 0.44)]))])
    assert ok.q[TOK_H]["quote_check_ok"] == 1 and ok.q[TOK_H]["quote_check_bad"] == 0
    bad = make_builder([(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
                        (T0 + 1000, change_msg(T0 + 1000, [(TOK_H, "BUY", 0.42, 3, 0.41, 0.44)]))])
    assert bad.q[TOK_H]["quote_check_bad"] == 1


def test_empty_side_matches_the_feeds_zero_and_one_sentinels():
    """When the game is decided one side of the book empties; the feed says best bid 0 / best ask 1."""
    lines = [(T0, book_msg(TOK_H, T0, [(0.998, 10)], [(0.999, 4)])),
             (T0 + 1000, change_msg(T0 + 1000, [(TOK_H, "SELL", 0.999, 0, 0.998, 1)])),   # last ask removed
             (T0 + 2000, change_msg(T0 + 2000, [(TOK_H, "BUY", 0.998, 0, 0, 1)]))]       # last bid removed
    s = make_builder(lines)
    assert s.q[TOK_H]["quote_check_ok"] == 2 and s.q[TOK_H]["quote_check_bad"] == 0


def test_change_for_unseen_token_is_ignored_not_crashing():
    s = make_builder([(T0, change_msg(T0, [("999", "BUY", 0.4, 1, 0.4, 0.5)]))])
    assert s.frame().empty


def test_mirror_check_on_consistent_books():
    lines = [(T0, book_msg(TOK_H, T0, [(0.40, 10)], [(0.44, 10)])),
             (T0, book_msg(TOK_A, T0, [(0.56, 10)], [(0.60, 10)])),
             (T0 + 200_000, change_msg(T0 + 200_000, [(TOK_H, "BUY", 0.40, 9, 0.40, 0.44)]))]
    m = B.mirror_check(make_builder(lines).frame())
    assert m["n"] >= 2 and m["max_abs_dev"] < 1e-9


# ----------------------------------------------------------------------------- 3. raw files
def test_raw_writer_roundtrip_hour_rollover_and_append(tmp_path):
    w = L.RawWriter(tmp_path / "raw")
    h1 = 1_800_000_000_000                 # some instant
    h2 = h1 + 3_600_000                    # one hour later -> a different file
    w.write(h1, '{"a":1}')
    w.control(h1 + 1, "CONNECT 1 tokens")
    w.write(h2, '{"b":2}')
    w.close()
    w2 = L.RawWriter(tmp_path / "raw")     # simulate a restart in the same hour: must append, not overwrite
    w2.write(h2 + 5, '{"c":3}')
    w2.close()
    files = L.raw_files(tmp_path)
    assert len(files) == 2
    got = list(L.read_all_raw(tmp_path))
    assert [t for _, t in got] == ['{"a":1}', "#CONNECT 1 tokens", '{"b":2}', '{"c":3}']
    assert [r for r, _ in got] == [h1, h1 + 1, h2, h2 + 5]


def test_raw_writer_keeps_one_message_per_line(tmp_path):
    w = L.RawWriter(tmp_path / "raw")
    w.write(T0, '{"x":\n1}')
    w.close()
    assert len(list(L.read_all_raw(tmp_path))) == 1


def test_reader_survives_a_file_cut_off_by_a_crash(tmp_path):
    w = L.RawWriter(tmp_path / "raw", flush_every=0)
    for i in range(2000):
        w.write(T0 + i, json.dumps({"i": i, "pad": "x" * 50}))
    w.close()
    f = L.raw_files(tmp_path)[0]
    data = f.read_bytes()
    f.write_bytes(data[: len(data) * 2 // 3])           # chop off the end of the compressed file
    got = list(L.read_raw_file(f))
    assert 0 < len(got) < 2000                           # we keep the readable part, no exception
    assert [json.loads(t)["i"] for _, t in got] == list(range(len(got)))


# ----------------------------------------------------------------------------- 4. registry
def test_registry_entry_for_a_real_cached_game_has_correct_home_and_tokens():
    cache = ROOT / "data" / "cache" / "events_series_12185.json"
    if not cache.exists() or L.load_schedule() is None:
        pytest.skip("cached Polymarket/NFL data not present")
    events = {e["slug"]: e for e in json.loads(cache.read_text())}
    entry = L.parse_event(events["nfl-ne-sea-2026-09-10"], L.load_schedule())
    assert (entry["home"], entry["away"], entry["game_type"], entry["week"]) == ("SEA", "NE", "REG", 1)
    by_team = {t["team"]: t for t in entry["tokens"]}
    assert by_team["SEA"]["is_home"] is True and by_team["NE"]["is_home"] is False
    assert len(entry["tokens"]) == 2 and by_team["SEA"]["token_id"] != by_team["NE"]["token_id"]
    # the raw event's token order must be preserved and map to the right outcomes
    ml = [m for m in events["nfl-ne-sea-2026-09-10"]["markets"] if m["sportsMarketType"] == "moneyline"][0]
    toks = json.loads(ml["clobTokenIds"])
    assert [t["token_id"] for t in entry["tokens"]] == toks


def test_active_window():
    e = {"closed": False, "kickoff_ts": 1_000_000.0}
    assert not L.is_active(e, 1_000_000 - 4.1 * 3600)
    assert L.is_active(e, 1_000_000 - 3.9 * 3600)
    assert L.is_active(e, 1_000_000 + 8.9 * 3600)
    assert not L.is_active(e, 1_000_000 + 9.1 * 3600)
    assert not L.is_active({**e, "closed": True}, 1_000_000)


def test_non_game_event_is_skipped():
    assert L.parse_event({"slug": "nfl-mvp-2026", "markets": []}, None) is None


# ----------------------------------------------------------------------------- 5. reconnect end to end
def test_reconnect_after_server_drops_the_connection(tmp_path):
    """Run the real recorder against a local fake server that cuts the first connection.

    Expected: two CONNECTs, a DISCONNECT in between, every message the server
    sent is in the raw files, and the rebuilt series flags the outage.
    """
    websockets = pytest.importorskip("websockets")
    import record_live as R

    now = time.time()
    entry = {"slug": "nfl-aaa-bbb-2026-12-13", "event_id": "1", "condition_id": "0xabc",
             "kickoff_utc": "x", "kickoff_ts": now + 3600, "created_ts": now - 86400, "closed": False,
             "tick_size": 0.01, "min_order_size": 5, "season": 2026, "week": 14, "game_type": "REG",
             "nfl_game_id": "g", "home": "BBB", "away": "AAA",
             "tokens": [{"token_id": TOK_H, "outcome": "B", "team": "BBB", "is_home": True},
                        {"token_id": TOK_A, "outcome": "A", "team": "AAA", "is_home": False}]}
    sent = []
    connections = []

    async def handler(ws, *_):
        connections.append(1)
        n = len(connections)
        sub = json.loads(await ws.recv())
        assert sub["type"] == "market" and set(sub["assets_ids"]) == {TOK_H, TOK_A}
        t = int(time.time() * 1000)
        for m in (book_msg(TOK_H, t, [(0.40, 10)], [(0.44, 10)]), book_msg(TOK_A, t, [(0.56, 10)], [(0.60, 10)])):
            sent.append(m)
            await ws.send(m)
        for i in range(5):
            m = change_msg(int(time.time() * 1000), [(TOK_H, "BUY", 0.40 + 0.001 * (n * 10 + i), 5 + i, 0.40, 0.44)])
            sent.append(m)
            await ws.send(m)
            await asyncio.sleep(0.05)
        if n == 1:
            await ws.close(code=1011)        # the server drops us
            return
        async for _ in ws:                    # second connection: stay open, answer PINGs
            await ws.send("PONG")

    async def main():
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            rec = R.Recorder(tmp_path, ws_url="ws://127.0.0.1:%d" % port, discover_fn=lambda: [entry],
                             finalize=False, discover_every=300, ping_every=1, max_seconds=6)
            await rec.run()
            return rec

    rec = asyncio.run(main())
    lines = [t for _, t in L.read_all_raw(tmp_path)]
    assert sum(t.startswith("#CONNECT") for t in lines) == 2
    assert sum(t == "#DISCONNECT" for t in lines) == 2
    assert [t for t in lines if not t.startswith("#")] == sent     # nothing lost, nothing altered, order kept
    assert rec.stats["connects"] == 2
    assert (tmp_path / "registry.json").exists() and (tmp_path / "status.json").exists()
    # and the builder sees one outage between the two connections
    df, b = B.build(1, tmp_path)
    assert len(b.gaps) >= 1 and b.gaps[0][1] is not None
    assert (b.gaps[0][1] - b.gaps[0][0]) >= 900     # the outage lasted at least the 1 s reconnect backoff (ms)


# ----------------------------------------------------------------------------- 7. after-game pull
def test_history_fetch_chunks_long_windows_follows_cursors_and_terminates(monkeypatch):
    """The v2 history endpoint allows at most 15 days per request and pages by cursor."""
    import finalize_games as F
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append(dict(params))
        assert params["end"] - params["start"] <= 15 * 86400          # never ask for more than the API allows
        if params["start"] == 1_000_000 and "cursor" not in params:   # first window has two pages
            return {"data": [{"timestamp": 1_000_060, "price": 0.5, "resolution_seconds": 60}],
                    "pagination": {"has_more": True, "next_cursor": "c1"}}
        if params.get("cursor") == "c1":
            return {"data": [{"timestamp": 1_000_120, "price": 0.6, "resolution_seconds": 60}],
                    "pagination": {"has_more": False, "next_cursor": None}}
        return {"data": [], "pagination": {"has_more": False, "next_cursor": None}}

    monkeypatch.setattr(F.A, "http_get", fake_get)
    start, end = 1_000_000, 1_000_000 + 31 * 86400 + 0.7              # a float end, as time.time() gives
    rows = F.fetch_history_v2("tok", start, end)
    assert rows == [(1_000_060, 0.5, 60), (1_000_120, 0.6, 60)]
    assert len(calls) == 4                                             # 3 windows, plus the extra page


def test_finalize_game_writes_all_files_and_drops_trader_identity(monkeypatch, tmp_path):
    """Full after-game pull against a faked network: files, contents, privacy, and idempotence."""
    import finalize_games as F
    entry = {"slug": "nfl-aaa-bbb-2026-12-13", "condition_id": "0xabc", "created_ts": 1_000_000.0,
             "kickoff_ts": 1_086_400.0,
             "tokens": [{"token_id": TOK_H, "is_home": True}, {"token_id": TOK_A, "is_home": False}]}
    event = [{"markets": [{"sportsMarketType": "moneyline", "closed": True, "outcomes": '["B", "A"]',
                           "outcomePrices": '["1", "0"]'}]}]
    trade = {"proxy_wallet": "0xSECRET", "name": "Some Person", "pseudonym": "x", "bio": "private",
             "timestamp": 1_086_500, "token_id": TOK_H, "side": "BUY", "price": 0.6, "size": 10.0,
             "outcome_index": 0, "transaction_hash": "0xhash"}

    def fake_get(url, params=None, **kw):
        if url.endswith("/events"):
            return event
        if url.endswith("/v2/trades"):
            return {"data": [trade], "pagination": {"next_cursor": None}}
        if url.endswith("/v2/prices-history"):
            return {"data": [{"timestamp": 1_000_060, "price": 0.5, "resolution_seconds": 60},
                             {"timestamp": 1_090_000, "price": 1.0, "resolution_seconds": 0}],
                    "pagination": {"has_more": False, "next_cursor": None}}
        raise AssertionError(url)

    monkeypatch.setattr(F.A, "http_get", fake_get)
    assert F.finalize_game(entry, tmp_path, log=lambda *_: None) is True
    d = tmp_path / "final" / entry["slug"]
    import pandas as pd
    tr = pd.read_csv(d / "trades.csv.gz")
    assert list(tr.columns) == F.TRADE_FIELDS and len(tr) == 1
    assert not any(c in tr.columns for c in ("proxy_wallet", "name", "pseudonym", "bio"))
    assert "SECRET" not in (d / "trades.csv.gz").read_bytes().decode("latin1")
    h = pd.read_csv(d / "history_1min.csv.gz")
    assert set(h.token_id.astype(str)) == {TOK_H, TOK_A} and set(h.resolution_seconds) == {60, 0}
    res = json.loads((d / "resolution.json").read_text())
    assert res["status"] == "win" and res["winner"] == "B"
    assert json.loads((d / "done.json").read_text())["n_trades"] == 1
    # a second call must not hit the network again
    monkeypatch.setattr(F.A, "http_get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("refetched")))
    assert F.finalize_game(entry, tmp_path, log=lambda *_: None) is True


def test_finalize_waits_while_the_market_is_not_settled(monkeypatch, tmp_path):
    import finalize_games as F
    entry = {"slug": "s", "condition_id": "c", "created_ts": 0.0, "kickoff_ts": 1.0, "tokens": []}
    open_event = [{"markets": [{"sportsMarketType": "moneyline", "closed": False, "outcomes": '["B","A"]',
                                "outcomePrices": '["0.6","0.4"]'}]}]
    monkeypatch.setattr(F.A, "http_get", lambda url, params=None, **k: open_event)
    assert F.finalize_game(entry, tmp_path, log=lambda *_: None) is False
    assert not (tmp_path / "final" / "s" / "done.json").exists()
