"""The live recorder: watches Polymarket NFL markets and writes every message to disk.

What it does, in plain terms
----------------------------
1. Every few minutes it asks Polymarket which NFL games exist and picks the
   ones worth recording right now (from 4 hours before kickoff until the game
   closes).
2. It keeps one WebSocket connection open and subscribes to both outcome
   tokens of each of those games. Polymarket then pushes us a full order-book
   snapshot, followed by every change to the book and every trade.
3. Every message is written, unmodified, to an hourly compressed file along
   with the time we received it (see RawWriter in live_common.py).
4. It looks after its own health: heartbeats, automatic reconnects, sleep
   detection, a status file, a log, and a lock that stops a second copy.
5. When a game closes, it saves the after-game data (trades, 1-minute history,
   result) via finalize_games.py.

Turning the raw files into a price table is a separate step: build_price_series.py.

Run:   bash scripts/recorder/run_recorder.sh        (recommended, keeps the Mac awake)
Check: .venv/bin/python scripts/recorder/record_live.py --status
"""
import argparse
import asyncio
import calendar
import faulthandler
import fcntl
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import websockets

import live_common as L

WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
PING_EVERY = 8          # seconds between heartbeats we send
STALE_AFTER = 30        # reconnect if we hear nothing at all (not even PONG) for this long
WALL_JUMP = 10          # a gap this large between loop ticks means the computer slept
DISCOVER_EVERY = 300    # seconds between game-list refreshes
STATUS_EVERY = 30       # seconds between status-file writes
FINALIZE_SCAN_EVERY = 3600  # how often to look for closed games to finalize
MAX_BACKOFF = 60        # longest wait between failed connection attempts
REFRESH_TIMEOUT = 180   # a game-list refresh taking longer than this is treated as stuck and abandoned


class Recorder:
    """One recorder process. Create it, then `await recorder.run()`."""

    def __init__(self, live_dir=L.LIVE, ws_url=WS_URL, discover_fn=None, finalize=True,
                 discover_every=DISCOVER_EVERY, ping_every=PING_EVERY, max_seconds=None):
        self.live = Path(live_dir)
        self.live.mkdir(parents=True, exist_ok=True)
        self.ws_url = ws_url
        self.discover_every = discover_every
        self.ping_every = ping_every
        self.finalize = finalize
        self.max_seconds = max_seconds          # stop by itself after this long (smoke tests)
        self.schedule = L.load_schedule()
        # discover_fn lets tests supply fake games; by default we ask Polymarket.
        self.discover_fn = discover_fn or (lambda: L.discover_open(self.schedule, live_dir=self.live))
        self.writer = L.RawWriter(self.live / "raw")
        self.registry = {}                      # slug -> entry (kept across refreshes)
        self.target = set()                     # token ids we want to be subscribed to
        self.subscribed = set()                 # token ids actually subscribed on this connection
        self.stop = False
        self.started = time.time()
        self.stats = {"messages": 0, "connects": 0, "disconnects": 0, "sleep_gaps": 0,
                      "last_message_ts": None, "last_error": None, "finalized": 0}
        self.last_seen = {}                     # token id -> time of its latest message
        self.last_discover = 0.0
        self.last_finalize_scan = 0.0
        self.last_status = 0.0
        self.archived = None                    # filled lazily by the finalize step

    # ------------------------------------------------------------------ logging / status
    def log(self, msg):
        """Print a timestamped line and append it to data/live/recorder.log."""
        line = "%s %s" % (L.utc_iso(), msg)
        print(line, flush=True)
        try:
            with open(self.live / "recorder.log", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def write_status(self, connected):
        """Write status.json (a heartbeat other tools can read to see if we are alive)."""
        now = time.time()
        free_gb = shutil.disk_usage(self.live).free / 1e9
        active = sorted(e["slug"] for e in self.registry.values() if L.is_active(e, now))
        age = {}
        for e in self.registry.values():
            if e["slug"] in active:
                seen = [self.last_seen.get(t["token_id"]) for t in e["tokens"]]
                seen = [s for s in seen if s]
                age[e["slug"]] = round(now - max(seen), 1) if seen else None
        L.write_json_atomic(self.live / "status.json", {
            "pid": os.getpid(), "now_utc": L.utc_iso(now), "started_utc": L.utc_iso(self.started),
            "connected": connected, "tokens_subscribed": len(self.subscribed), "active_games": active,
            "seconds_since_last_message_per_game": age, "disk_free_gb": round(free_gb, 1), **self.stats})
        if free_gb < 2:
            self.log("WARNING: only %.1f GB of disk left" % free_gb)
        self.last_status = now

    # ------------------------------------------------------------------ discovery (runs in a worker thread)
    def refresh_blocking(self):
        """Refresh the game list and return the set of tokens to record.

        This does slow network calls, so the caller runs it in a thread so the
        WebSocket keeps being read meanwhile. It also triggers the after-game
        data pull for games that have closed.
        """
        entries = self.discover_fn()
        open_slugs = {e["slug"] for e in entries}
        # Build the new registry as a copy and swap it in at the end, because the main
        # thread reads self.registry (for the status file) while this thread runs.
        new = {k: dict(v) for k, v in self.registry.items()}
        # A game we knew about that is no longer in the open list has closed: mark it so we stop recording.
        for slug, old in new.items():
            if slug not in open_slugs and not old.get("closed"):
                old["closed"] = True
        new.update({e["slug"]: e for e in entries})
        self.registry = new
        L.write_json_atomic(self.live / "registry.json", new)
        if self.finalize:
            self.finalize_blocking()
        return L.tokens_of(list(self.registry.values()), time.time())

    def finalize_blocking(self):
        """Save after-game data for closed games (trades, 1-min history, result)."""
        import finalize_games as F  # imported here so tests without network never need it
        now = time.time()
        if now - self.last_finalize_scan >= FINALIZE_SCAN_EVERY or not self.last_finalize_scan:
            self.last_finalize_scan = now
            self.stats["finalized"] += F.finalize_closed(self.schedule, live_dir=self.live, log=self.log)
        # Cheap check for games we were recording that have just closed.
        for e in list(self.registry.values()):
            if e.get("closed") and not (self.live / "final" / e["slug"] / "done.json").exists():
                try:
                    self.stats["finalized"] += int(F.finalize_game(e, self.live, self.log))
                except Exception as ex:
                    self.log("finalize failed for %s: %s" % (e["slug"], str(ex)[:200]))

    # ------------------------------------------------------------------ messages
    def handle_message(self, text, rx_ms):
        """Save one WebSocket message and update our counters.

        We store the raw text first (that is what matters) and only then
        peek inside to keep health statistics; a parse problem never loses data.
        """
        self.writer.write(rx_ms, text)
        self.stats["messages"] += 1
        self.stats["last_message_ts"] = rx_ms / 1000
        try:
            data = json.loads(text)
        except ValueError:
            return
        for item in (data if isinstance(data, list) else [data]):
            if not isinstance(item, dict):
                continue
            ids = [item.get("asset_id")] + [c.get("asset_id") for c in item.get("price_changes", [])]
            for a in ids:
                if a:
                    self.last_seen[a] = rx_ms / 1000
            if item.get("event_type") == "market_resolved":
                self.log("market_resolved received: %s" % str(item)[:200])

    async def send_json(self, ws, obj):
        """Send a JSON message to the server."""
        await ws.send(json.dumps(obj))

    async def sync_subscriptions(self, ws):
        """Make the live subscription list equal to self.target (add new, drop finished)."""
        add, drop = sorted(self.target - self.subscribed), sorted(self.subscribed - self.target)
        if add:
            await self.send_json(ws, {"assets_ids": add, "operation": "subscribe"})
            self.writer.control(L.now_ms(), "SUBSCRIBE " + ",".join(add))
            self.log("subscribed to %d more tokens" % len(add))
        if drop:
            await self.send_json(ws, {"assets_ids": drop, "operation": "unsubscribe"})
            self.writer.control(L.now_ms(), "UNSUBSCRIBE " + ",".join(drop))
            self.log("unsubscribed from %d tokens" % len(drop))
        self.subscribed = set(self.target)

    # ------------------------------------------------------------------ one connection
    async def session(self):
        """Hold one WebSocket connection until something requires a reconnect.

        Returns normally when there is nothing left to record (all games done).
        Raises on any problem (dead socket, sleep detected, protocol error);
        the caller reconnects.
        """
        loop = asyncio.get_event_loop()
        # max_size=None: the first snapshot for many games can exceed the default 1 MB limit.
        # ping_interval=None: Polymarket uses its own text PING/PONG, not WebSocket-level pings.
        async with websockets.connect(self.ws_url, ping_interval=None, max_size=None, max_queue=None) as ws:
            await self.send_json(ws, {"assets_ids": sorted(self.target), "type": "market",
                                      "custom_feature_enabled": True})
            self.subscribed = set(self.target)
            self.stats["connects"] += 1
            self.writer.control(L.now_ms(), "CONNECT %d tokens" % len(self.target))
            self.log("connected, %d tokens" % len(self.target))

            last_tick = time.time()
            last_ping = 0.0
            last_heard = time.time()
            refresh_task = None
            refresh_started = 0.0
            try:
                while not self.stop:
                    now = time.time()
                    if self.max_seconds and now - self.started > self.max_seconds:
                        return
                    # (1) Sleep detection: if far more time than one tick passed, the computer was asleep.
                    if now - last_tick > WALL_JUMP:
                        self.stats["sleep_gaps"] += 1
                        self.writer.control(L.now_ms(), "SLEEP_GAP %.0fs" % (now - last_tick))
                        raise RuntimeError("wall clock jumped %.0fs (computer slept?)" % (now - last_tick))
                    last_tick = now
                    # (2) Heartbeat out, and give up if the server has gone silent.
                    if now - last_ping >= self.ping_every:
                        await ws.send("PING")
                        last_ping = now
                    if now - last_heard > STALE_AFTER:
                        raise RuntimeError("no data or PONG for %.0fs" % (now - last_heard))
                    # (3) Periodic game-list refresh, done in a worker thread.
                    if refresh_task is None and now - self.last_discover >= self.discover_every:
                        refresh_task = loop.run_in_executor(None, self.refresh_blocking)
                        refresh_started = now
                    if refresh_task is not None and not refresh_task.done() and now - refresh_started > REFRESH_TIMEOUT:
                        self.log("game-list refresh stuck for %ds; abandoning it (connection kept)" % REFRESH_TIMEOUT)
                        refresh_task = None
                        self.last_discover = now
                    if refresh_task is not None and refresh_task.done():
                        task, refresh_task = refresh_task, None
                        self.last_discover = time.time()
                        try:
                            self.target = task.result()
                        except Exception as ex:  # a failed refresh must not drop a healthy connection
                            self.log("game-list refresh failed (keeping current list): %s" % str(ex)[:200])
                            continue
                        if not self.target:
                            self.log("no active games; closing connection")
                            return
                        await self.sync_subscriptions(ws)
                    # (4) Status heartbeat file.
                    if now - self.last_status >= STATUS_EVERY:
                        self.write_status(True)
                    # (5) Read one message (wait at most 1 s so the checks above keep running).
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    last_heard = time.time()
                    if msg == "PONG":
                        continue
                    self.handle_message(msg if isinstance(msg, str) else msg.decode("utf-8", "replace"), L.now_ms())
            finally:
                self.stats["disconnects"] += 1
                self.writer.control(L.now_ms(), "DISCONNECT")
                self.subscribed = set()
                if refresh_task is not None:
                    try:
                        await refresh_task  # let a running refresh finish cleanly
                    except Exception:
                        pass

    # ------------------------------------------------------------------ main loop
    async def run(self):
        """Keep recording until told to stop: discover games, connect, reconnect on trouble."""
        loop = asyncio.get_event_loop()
        backoff = 1
        self.log("recorder starting (pid %d)" % os.getpid())
        while not self.stop:
            if self.max_seconds and time.time() - self.started > self.max_seconds:
                break
            try:
                # Refresh the game list whenever we are not connected (start-up and idle periods).
                if time.time() - self.last_discover >= self.discover_every or not self.target:
                    try:
                        self.target = await asyncio.wait_for(
                            loop.run_in_executor(None, self.refresh_blocking), timeout=REFRESH_TIMEOUT)
                        self.log("game-list refresh ok: %d games known, %d tokens to record" % (
                            len(self.registry), len(self.target)))
                    except asyncio.TimeoutError:
                        # The worker thread cannot be killed, but we stop waiting on it so the
                        # status heartbeat and shutdown keep working, and try again shortly.
                        self.log("game-list refresh stuck for %ds; abandoning it and retrying" % REFRESH_TIMEOUT)
                        self.target = set()
                    self.last_discover = time.time()
                if not self.target:
                    self.write_status(False)
                    for _ in range(int(min(60, self.discover_every))):  # sleep in 1 s steps so a stop request is quick
                        if self.stop:
                            break
                        await asyncio.sleep(1)
                    self.last_discover = 0.0  # re-check soon while idle
                    continue
                await self.session()
                backoff = 1
            except Exception as ex:
                self.stats["last_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
                self.log("connection problem: %s (retry in %ds)" % (self.stats["last_error"], backoff))
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
        self.writer.close()
        self.write_status(False)
        self.log("recorder stopped")


def acquire_lock(live_dir):
    """Take an exclusive lock so only one recorder runs at a time (decision R9).

    Returns the open file (keep it referenced for the life of the process), or
    None if another recorder already holds the lock.
    """
    Path(live_dir).mkdir(parents=True, exist_ok=True)
    fh = open(Path(live_dir) / "recorder.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    return fh


def print_status(live_dir):
    """Print status.json and say plainly whether the recorder seems alive."""
    p = Path(live_dir) / "status.json"
    if not p.exists():
        print("no status file: the recorder has never run here")
        return 1
    s = json.loads(p.read_text())
    age = time.time() - calendar.timegm(time.strptime(s["now_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    print(json.dumps(s, indent=1))
    alive = age < 3 * STATUS_EVERY
    print("\n=> %s (status last written %.0fs ago)" % ("RUNNING" if alive else "NOT RUNNING / STALE", age))
    return 0 if alive else 2


def main():
    ap = argparse.ArgumentParser(description="Record Polymarket NFL markets live.")
    ap.add_argument("--status", action="store_true", help="show whether a recorder is running and exit")
    ap.add_argument("--live-dir", default=str(L.LIVE))
    ap.add_argument("--no-finalize", action="store_true", help="skip after-game REST pulls")
    ap.add_argument("--lead-hours", type=float, default=None,
                    help="start recording this many hours before kickoff (default 4; larger for testing)")
    ap.add_argument("--max-seconds", type=float, default=None, help="stop by itself after this long")
    args = ap.parse_args()
    if args.status:
        sys.exit(print_status(args.live_dir))
    if args.lead_hours is not None:
        L.LEAD_HOURS = args.lead_hours
    lock = acquire_lock(args.live_dir)
    if lock is None:
        print("another recorder is already running (lock held); exiting")
        sys.exit(3)
    # `kill -USR1 <pid>` prints every thread's stack to the terminal: handy if the recorder ever looks stuck.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    rec = Recorder(args.live_dir, finalize=not args.no_finalize, max_seconds=args.max_seconds)
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):  # Ctrl-C / kill: finish writing, then exit
        loop.add_signal_handler(sig, lambda: setattr(rec, "stop", True))
    loop.run_until_complete(rec.run())


if __name__ == "__main__":
    main()
