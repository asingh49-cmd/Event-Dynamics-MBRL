#!/usr/bin/env python3
"""Build data/features/nfl_game_features.csv.gz from the free nflverse schedule file.

Usage: .venv/bin/python scripts/nfl_features/build_tables.py [--refresh]
See docs/NFL_FEATURES.md for the spec and data dictionary.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import nfl_features as nf  # noqa: E402

URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
CACHE = ROOT / "data" / "cache" / "nfl_games.csv"
OUT = ROOT / "data" / "features" / "nfl_game_features.csv.gz"


def load_games(refresh=False):
    if refresh or not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download the schedule file")
    args = ap.parse_args()
    games = load_games(args.refresh)
    feats = nf.build_features(games)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(OUT, index=False, compression="gzip")
    print("games in:", len(games), "| feature rows out:", len(feats), "| columns:", feats.shape[1])
    print("seasons:", feats.season.min(), "-", feats.season.max(), "| future (unplayed) rows:", int(feats.is_future.sum()))
    print("wrote", OUT, "(%.1f MB)" % (OUT.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
