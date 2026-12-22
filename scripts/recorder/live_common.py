"""Shared building blocks for the live recorder (see docs/LIVE_RECORDER.md).

This file holds the pieces that more than one script needs:

  * where files live on disk,
  * finding the NFL games on Polymarket and turning each one into a small
    "registry entry" (teams, home/away, kickoff, the two token ids),
  * deciding which games are worth recording right now,
  * the writer and reader for the raw message files.

Nothing in here talks to the WebSocket; that is record_live.py.
"""
import gzip
import json
import os
import re
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# The recorder re-uses helpers we already built and tested for the data audit
# (HTTP with retries, timestamp parsing, team-name map) instead of copying them.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data_audit"))
sys.path.insert(0, str(ROOT / "scripts" / "archive"))
import audit as A  # noqa: E402

# ----------------------------------------------------------------------------- settings
LIVE = ROOT / "data" / "live"            # everything the recorder writes goes under here
SERIES_2026 = 12185                      # Polymarket's id for the 2026 NFL games series
LEAD_HOURS = 4.0                         # start recording this long before kickoff (decision R4)
POST_HOURS = 9.0                         # stop at most this long after kickoff even if not closed
NFL_SCHEDULE = ROOT / "data" / "cache" / "nfl_games.csv"


# ----------------------------------------------------------------------------- tiny utilities
def now_ms():
    """Current time as integer milliseconds since 1970 (the unit Polymarket uses)."""
    return int(time.time() * 1000)


def utc_iso(ts=None):
    """A UTC timestamp as readable text, e.g. 2026-12-13T14:00:05Z (now if no argument)."""
    t = time.time() if ts is None else ts
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path, obj):
    """Write JSON so a crash can never leave a half-written file.

    We write to a temporary name first and then rename, which is an
    all-or-nothing operation on the same disk.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- finding games
def load_schedule():
    """Load the NFL schedule (2024 onward) so we can tell which team is at home.

    Polymarket's market does not say who is home, but the nflverse schedule
    file we already downloaded does. Returns None if the file is missing; the
    recorder then still records, it just cannot label home/away.
    """
    if not NFL_SCHEDULE.exists():
        return None
    s = pd.read_csv(NFL_SCHEDULE, usecols=["game_id", "season", "game_type", "week", "gameday",
                                           "home_team", "away_team"])
    s = s[s.season >= 2024].copy()
    s["gameday_d"] = pd.to_datetime(s["gameday"]).dt.date
    return s


def fetch_events(series_id, closed, max_pages=20, stop_before_ts=None):
    """Download Polymarket events (one event = one game) for a series.

    closed=False -> games that are still open (what we want to record now).
    closed=True  -> finished games (used to find games to finalize).
    Newest first when closed=True so we can stop paging once we pass stop_before_ts.
    """
    events, offset = [], 0
    for _ in range(max_pages):
        params = {"series_id": series_id, "limit": 100, "offset": offset,
                  "closed": "true" if closed else "false",
                  "order": "startDate", "ascending": "false" if closed else "true"}
        batch = A.http_get(A.GAMMA + "/events", params)
        if not batch:
            break
        events += batch
        offset += len(batch)
        if len(batch) < 100:
            break
        if closed and stop_before_ts is not None:
            oldest = min(A.parse_ts(e.get("startDate") or e.get("creationDate")).timestamp() for e in batch)
            if oldest < stop_before_ts:
                break
    return events


def parse_event(event, schedule):
    """Turn one Polymarket game event into a registry entry (a plain dict).

    The entry holds everything the recorder and the later scripts need:
    slug, kickoff time, the two token ids with their team and whether that
    team is home, and (when the NFL schedule matches) season/week/game id.
    Returns None for events that are not a single-game moneyline.
    """
    m = A.SLUG_RE.match(event.get("slug", ""))
    if not m:
        return None  # e.g. futures or other non-game markets
    mls = [x for x in event.get("markets", []) if x.get("sportsMarketType") == "moneyline"]
    if not mls:
        return None
    ml = mls[0]
    ko = A.parse_ts(ml.get("gameStartTime") or event.get("startTime"))
    if ko is None:
        return None

    # Which token is which team: outcomes and clobTokenIds are parallel lists.
    outcomes, tokens = A.jl(ml["outcomes"]), A.jl(ml["clobTokenIds"])
    teams = [A.NICK.get(o) for o in outcomes]

    # Match to the NFL schedule by the two team codes and a date within one day of kickoff.
    a1, a2 = [A.SLUG_ALIAS.get(a.upper(), a.upper()) for a in m.group(1, 2)]
    info = {"season": None, "week": None, "game_type": "UNKNOWN", "nfl_game_id": None, "home": None, "away": None}
    if schedule is not None:
        et_date = ko.astimezone(A.ET).date()
        cand = schedule[(((schedule.home_team == a1) & (schedule.away_team == a2)) |
                         ((schedule.home_team == a2) & (schedule.away_team == a1)))]
        cand = cand[cand.gameday_d.apply(lambda d: abs((d - et_date).days) <= 1)]
        if len(cand) == 1:
            g = cand.iloc[0]
            info = {"season": int(g.season), "week": int(g.week), "game_type": g.game_type,
                    "nfl_game_id": g.game_id, "home": g.home_team, "away": g.away_team}

    toks = [{"token_id": t, "outcome": o, "team": tm, "is_home": (tm == info["home"]) if info["home"] else None}
            for t, o, tm in zip(tokens, outcomes, teams)]
    return {
        "slug": event["slug"], "event_id": event.get("id"), "condition_id": ml.get("conditionId"),
        "kickoff_utc": ko.isoformat(), "kickoff_ts": ko.timestamp(),
        "created_ts": A.parse_ts(ml.get("startDate") or event.get("startDate")).timestamp(),
        "closed": bool(event.get("closed") or ml.get("closed")),
        "tick_size": ml.get("orderPriceMinTickSize"), "min_order_size": ml.get("orderMinSize"),
        "tokens": toks, **info,
    }


def discover_open(schedule, series_id=SERIES_2026, live_dir=LIVE):
    """List every still-open NFL game market as registry entries.

    Also saves each event's raw Gamma record under data/live/meta/ for
    provenance (fee fields, rules text, exact tick size as published).
    """
    out = []
    for e in fetch_events(series_id, closed=False):
        entry = parse_event(e, schedule)
        if entry is None:
            continue
        write_json_atomic(Path(live_dir) / "meta" / (entry["slug"] + ".json"), e)
        out.append(entry)
    return out


def is_active(entry, now_s, lead_hours=None, post_hours=None):
    """Should we be recording this game right now?

    Yes if it is not closed and we are inside [kickoff - lead, kickoff + post].
    """
    if entry.get("closed"):
        return False
    # Defaults are read at call time so a command-line override of LEAD_HOURS takes effect.
    lead_hours = LEAD_HOURS if lead_hours is None else lead_hours
    post_hours = POST_HOURS if post_hours is None else post_hours
    ko = entry["kickoff_ts"]
    return ko - lead_hours * 3600 <= now_s <= ko + post_hours * 3600


def tokens_of(entries, now_s, **kw):
    """The set of token ids (both outcomes) of every game that is active now."""
    return {t["token_id"] for e in entries if is_active(e, now_s, **kw) for t in e["tokens"]}


# ----------------------------------------------------------------------------- raw files
class RawWriter:
    """Append raw WebSocket messages to hourly gzip files.

    One line per message:  <our receive time in ms> TAB <the message exactly as received>
    Control lines (connect, disconnect, gaps) start with '#'.
    Files are named by the UTC hour of the receive time: raw/YYYY-MM-DD/HH.tsv.gz.
    We flush about once a second, so a crash loses at most about a second.
    If the file already exists (restart within the same hour) we append a new
    gzip block; gzip readers treat that as one continuous file.
    """

    def __init__(self, root, flush_every=1.0):
        self.root = Path(root)
        self.flush_every = flush_every
        self._fh = None
        self._key = None
        self._last_flush = 0.0

    def _path_for(self, ms):
        """The file path that a message received at time `ms` belongs in."""
        d = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        return self.root / d.strftime("%Y-%m-%d") / (d.strftime("%H") + ".tsv.gz")

    def write(self, rx_ms, text):
        """Write one line. Opens a new hourly file when the hour changes."""
        path = self._path_for(rx_ms)
        if path != self._key:
            self.close()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = gzip.GzipFile(path, "ab")
            self._key = path
        if "\n" in text or "\r" in text:  # keep the one-message-per-line guarantee
            text = text.replace("\r", " ").replace("\n", " ")
        self._fh.write(("%d\t%s\n" % (rx_ms, text)).encode("utf-8"))
        now = time.time()
        if now - self._last_flush >= self.flush_every:
            self._fh.flush()
            self._last_flush = now

    def control(self, rx_ms, text):
        """Write a control line (marker), always flushed immediately."""
        self.write(rx_ms, "#" + text)
        self._fh.flush()

    def close(self):
        """Flush and close the current file."""
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh, self._key = None, None


def read_raw_file(path):
    """Yield (rx_ms, text) for each line of one raw file.

    If the file's last block was cut off by a crash, we return everything that
    could be read and stop quietly instead of raising.
    """
    try:
        with gzip.open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    return  # half-written last line
                rx, _, text = line[:-1].decode("utf-8", "replace").partition("\t")
                try:
                    yield int(rx), text
                except ValueError:
                    continue
    except (EOFError, zlib.error, OSError):
        return


def raw_files(live_dir=LIVE):
    """All raw files in time order (the names sort chronologically)."""
    return sorted(Path(live_dir, "raw").glob("*/*.tsv.gz"))


def read_all_raw(live_dir=LIVE):
    """Yield every (rx_ms, text) from every raw file, oldest first."""
    for p in raw_files(live_dir):
        yield from read_raw_file(p)
