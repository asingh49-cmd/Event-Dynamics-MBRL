"""After-game data pull for the live recorder (decision R8 in docs/LIVE_RECORDER.md).

When Polymarket marks a game closed, this script saves three things for it
into data/live/final/<slug>/ :

  trades.csv.gz        every trade, with only the fields we need
  history_1min.csv.gz  Polymarket's own 1-minute price history, both tokens (v2 endpoint)
  resolution.json      who won, as settled by Polymarket

Why do this when the WebSocket already gave us the live data?
  * The 1-minute history is only served for a limited time (about 7 days on the
    current endpoint), so we must grab it soon after the game.
  * The REST trade list is complete even if our WebSocket was down for a while,
    so it fills any hole in the live trades.

It is safe to run repeatedly: a game with a done.json marker is skipped.
The recorder calls this automatically; you can also run it by hand:
    .venv/bin/python scripts/recorder/finalize_games.py
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

import live_common as L
from live_common import A

# Only these trade fields are kept. The raw REST trade records also carry the
# trader's wallet address and display name; we do not need them, so we drop them.
TRADE_FIELDS = ["timestamp", "token_id", "side", "price", "size", "outcome_index", "transaction_hash"]


def archived_slugs():
    """Slugs already covered by the one-off 2024-26 archive (so we do not repeat them)."""
    out = set()
    for f in (L.ROOT / "data" / "archive" / "clob_1min").glob("*.csv.gz"):
        try:
            out |= set(pd.read_csv(f, usecols=["slug"]).slug.unique())
        except Exception:
            pass
    return out


def fetch_trades_clean(condition_id):
    """Download all trades of one market (cursor pagination) and keep only TRADE_FIELDS.

    Returns a list of dicts. Raises if the API keeps failing (caller retries later).
    """
    rows, cursor = [], None
    for _ in range(300):  # hard stop so a bad cursor cannot loop forever
        params = {"condition": condition_id, "limit": 1000} if cursor is None \
            else {"condition": condition_id, "cursor": cursor}
        j = A.http_get(A.DATA + "/v2/trades", params)
        rows += [{k: r.get(k) for k in TRADE_FIELDS} for r in j["data"]]
        cursor = (j.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
    return rows


def fetch_history_v2(token_id, start, end):
    """Download Polymarket's price history for one token from the v2 endpoint.

    IMPORTANT: the old CLOB endpoint (/prices-history) was retired (HTTP 410)
    between 2026-12-10 and 2026-12-12; this is its replacement. Differences:
      * parameters are tokenId/start/end/bucketSeconds (not market/startTs/endTs/fidelity);
      * each row carries `resolution_seconds` (60 = a 1-minute point). The final
        row is the settlement price (resolution_seconds = 0, price 0 or 1);
        keep it but filter it out when comparing with market prices;
      * a request may span at most 15 days, so we fetch in 14-day chunks;
      * results are paged by cursor.
    Returns a list of (timestamp, price, resolution_seconds), oldest first.
    """
    rows = []
    chunk = 14 * 86400                  # the endpoint rejects spans longer than 15 days
    a, end = int(start), int(end)       # whole seconds, so the loop below is guaranteed to finish
    while a < end:
        b = min(a + chunk, end)
        cursor = None
        for _ in range(50):             # follow the cursor if one window needs several pages
            params = {"tokenId": token_id, "start": a, "end": b, "bucketSeconds": 60}
            if cursor:
                params["cursor"] = cursor
            j = A.http_get(A.DATA + "/v2/prices-history", params)
            rows += [(r["timestamp"], r["price"], r.get("resolution_seconds")) for r in j["data"]]
            pg = j.get("pagination") or {}
            cursor = pg.get("next_cursor") if pg.get("has_more") else None
            if not cursor:
                break
        a = b
    return sorted(set(rows))


def resolution_record(event):
    """Read the settled outcome from a Gamma event.

    Returns a dict: status ('win' / 'split' / 'open'), the winning team name
    (None unless 'win'), and the final outcome prices as published.
    """
    ml = [m for m in event["markets"] if m.get("sportsMarketType") == "moneyline"][0]
    status, idx = A.resolution_of(ml)
    outcomes = A.jl(ml["outcomes"])
    return {"status": status, "winner": outcomes[idx] if status == "win" else None,
            "outcomes": outcomes, "final_prices": A.jl(ml["outcomePrices"]),
            "closed": bool(ml.get("closed")), "checked_at": L.utc_iso()}


def finalize_game(entry, live_dir=L.LIVE, log=print):
    """Pull and save the after-game data for one registry entry.

    Returns True if the game is now finalized, False if it was not ready yet
    (e.g. Polymarket has not settled the outcome). Raises on network failure.
    """
    out_dir = Path(live_dir) / "final" / entry["slug"]
    if (out_dir / "done.json").exists():
        return True

    # Fetch a fresh copy of the event: its `closed` flag and outcome prices may have changed.
    ev = A.http_get(A.GAMMA + "/events", {"slug": entry["slug"]})
    if not ev:
        return False
    res = resolution_record(ev[0])
    if res["status"] == "open":
        return False  # not settled yet; try again at the next discovery

    out_dir.mkdir(parents=True, exist_ok=True)
    trades = fetch_trades_clean(entry["condition_id"])
    pd.DataFrame(trades, columns=TRADE_FIELDS).sort_values("timestamp").to_csv(
        out_dir / "trades.csv.gz", index=False, compression="gzip")

    # History for both tokens, from market creation to kickoff + 8 h (same window as the archive).
    # Only the last ~7 days come back at 1-minute resolution; older parts are coarser (see resolution_seconds).
    start = min(entry["created_ts"], entry["kickoff_ts"] - 86400) - 3600
    end = time.time()
    hist = []
    for t in entry["tokens"]:
        for ts, p, bucket_s in fetch_history_v2(t["token_id"], start, end):
            hist.append((t["token_id"], t["is_home"], ts, p, bucket_s))
    pd.DataFrame(hist, columns=["token_id", "is_home", "t", "p", "resolution_seconds"]).to_csv(
        out_dir / "history_1min.csv.gz", index=False, compression="gzip")

    (out_dir / "resolution.json").write_text(json.dumps(res, indent=1))
    L.write_json_atomic(out_dir / "done.json", {"finalized_at": L.utc_iso(), "n_trades": len(trades),
                                                "n_history_points": len(hist), "resolution": res["status"]})
    log("finalized %s: %d trades, %d history points, %s" % (entry["slug"], len(trades), len(hist), res["status"]))
    return True


def finalize_closed(schedule, days_back=14, live_dir=L.LIVE, log=print):
    """Find recently closed games we have not saved yet and finalize each.

    Skips games already in the one-off archive. Returns the number finalized.
    """
    skip = archived_slugs()
    now = time.time()
    n = 0
    for e in L.fetch_events(L.SERIES_2026, closed=True, stop_before_ts=now - days_back * 86400):
        entry = L.parse_event(e, schedule)
        if entry is None or entry["slug"] in skip:
            continue
        if not (now - days_back * 86400 <= entry["kickoff_ts"] <= now):
            continue
        if (Path(live_dir) / "final" / entry["slug"] / "done.json").exists():
            continue  # already saved on an earlier run
        try:
            n += int(finalize_game(entry, live_dir, log))
        except Exception as ex:  # one bad game must not stop the rest
            log("finalize failed for %s: %s" % (entry["slug"], str(ex)[:200]))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days-back", type=int, default=14, help="how far back to look for closed games")
    args = ap.parse_args()
    n = finalize_closed(L.load_schedule(), days_back=args.days_back)
    print("finalized this run:", n)


if __name__ == "__main__":
    main()
