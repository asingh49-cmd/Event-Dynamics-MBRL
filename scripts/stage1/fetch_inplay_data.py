"""Download the two data sets Study M needs, for the 737 development games (docs/STAGE1_DESIGN.md, Section 5).

  1. ESPN play-by-play (free, unofficial endpoint, approved for research use on 2026-12-21).
     One file per game: data/espn/plays/<nfl_game_id>.json.gz  (the raw response, compressed).
     Each play carries a wall-clock time, the score, the period and clock, whether it was a scoring
     play, and the down/distance/field position.
  2. Polymarket trades (the public REST list), complete for each game, with trader identity removed.
     One file per game: data/trades_full/<slug>.csv.gz

Both downloads are RESUMABLE (a game already on disk is skipped), polite (a pause between requests),
and tolerant of single failures (a failed game is listed at the end and retried on the next run).
The forward-holdout games are deliberately not fetched here.

Run:  caffeinate -i .venv/bin/python scripts/stage1/fetch_inplay_data.py
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "recorder"))
import finalize_games as F  # noqa: E402  (reuses the cleaned-trades downloader; drops trader identity)

ESPN_PLAYS = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{eid}/competitions/{eid}/plays"
ESPN_DIR = ROOT / "data" / "espn" / "plays"
TRADES_DIR = ROOT / "data" / "trades_full"
HOLDOUT_START = pd.Timestamp("2026-12-09", tz="UTC")     # same development/holdout boundary as the baselines
PAUSE = 0.4                                              # seconds between ESPN requests


def development_games():
    """The 737 archived regular-season games: slug, nfl_game_id, ESPN event id, market condition id."""
    g = pd.read_csv(ROOT / "data" / "cache" / "nfl_games.csv", usecols=["game_id", "espn"])
    a = pd.read_csv(ROOT / "docs" / "audit" / "games.csv")
    a = a[(a.match == "ok") & (a.game_type == "REG") & a.ml_res.isin(["win", "split"])]
    a = a[pd.to_datetime(a.kickoff_utc, utc=True) < HOLDOUT_START]       # never touch the forward holdout
    m = a.merge(g, left_on="nfl_game_id", right_on="game_id", how="left")
    return m[["slug", "nfl_game_id", "espn", "ml_cid"]].dropna().astype({"espn": int}).reset_index(drop=True)


def fetch_espn_plays(espn_id, session, retries=4):
    """Download every play of one game from ESPN (following pages if there are several).

    Returns the list of play objects. Retries on network errors / server errors with a growing pause.
    """
    plays, page = [], 1
    while True:
        for attempt in range(retries):
            try:
                r = session.get(ESPN_PLAYS.format(eid=espn_id), params={"limit": 500, "page": page}, timeout=(10, 60))
                if r.status_code == 200:
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 * (attempt + 1))
                    continue
                raise RuntimeError("ESPN HTTP %s" % r.status_code)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError("giving up on ESPN event %s page %s" % (espn_id, page))
        j = r.json()
        plays += j.get("items", [])
        if page >= j.get("pageCount", 1):
            return plays
        page += 1


def save_json_gz(path, obj):
    """Write an object as compressed JSON (via a temporary file so a crash cannot leave a half file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="only the first N games (testing)")
    ap.add_argument("--skip-trades", action="store_true")
    ap.add_argument("--skip-espn", action="store_true")
    args = ap.parse_args()
    games = development_games()
    if args.limit:
        games = games.head(args.limit)
    print("development games:", len(games), flush=True)
    session = requests.Session()
    session.headers["User-Agent"] = "research-data-fetch/1.0"        # generic client name, no personal details
    failures = []
    t0 = time.time()
    for n, r in enumerate(games.itertuples(), 1):
        try:
            if not args.skip_espn and not (ESPN_DIR / (r.nfl_game_id + ".json.gz")).exists():
                save_json_gz(ESPN_DIR / (r.nfl_game_id + ".json.gz"), fetch_espn_plays(r.espn, session))
                time.sleep(PAUSE)
            if not args.skip_trades and not (TRADES_DIR / (r.slug + ".csv.gz")).exists():
                rows = F.fetch_trades_clean(r.ml_cid)
                TRADES_DIR.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows, columns=F.TRADE_FIELDS).sort_values("timestamp").to_csv(
                    TRADES_DIR / (r.slug + ".csv.gz"), index=False, compression="gzip")
        except Exception as ex:                                      # one bad game must not stop the rest
            failures.append((r.nfl_game_id, str(ex)[:120]))
        if n % 50 == 0:
            print("  %d/%d games (%.0fs), failures so far: %d" % (n, len(games), time.time() - t0, len(failures)), flush=True)
    print("done in %.0fs. failures: %d" % (time.time() - t0, len(failures)), flush=True)
    for f in failures[:20]:
        print("   ", f, flush=True)


if __name__ == "__main__":
    main()
