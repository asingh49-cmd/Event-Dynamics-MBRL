# Live Recorder: design, data layout and operations

*Written 2026-12-12, before the code (scripts in `scripts/recorder/`). Section 9 holds the results once built and tested. This document is the reference for what the recorder captures, why, and how to run and check it.*

---

## 1. What problem this solves (plain language)

Three things about the data we have so far limit the study, and the recorder fixes all three for the rest of the 2026 regular season:

1. **The order book was never saved.** Polymarket keeps no history of the order book (best bid, best ask, how many shares are waiting at each price). Without it we cannot measure the bid-ask spread, depth, or realistic trading costs. The only way to get it is to watch the live feed and write it down ourselves.
2. **The convenient 1-minute price history is about to expire.** The legacy endpoint may be retired and the new endpoint keeps 1-minute data only about 7 days. For games not yet played, we must save it ourselves.
3. **We need a clean forward holdout.** Games played after the study design is frozen, recorded by our own tool, are the final untouched test set (plan, Section 3, Dataset C).

**The recorder is also the price series.** The user's decision: the live recorder produces the price series for the forward games, not a separate tool. Concretely, it writes every raw message it receives, and a second script (`build_price_series.py`) replays those messages into a clean price table at any cadence (10 s, 1 min, 5 min), including bid, ask, mid, spread, depth and trades.

---

## 2. What is recorded

| Source | What | Why | Where |
|---|---|---|---|
| **WebSocket market channel** (live, push) | Full book snapshot on connect, then every change to a price level, plus trades and best-quote updates, for both outcome tokens of each game | Source of truth for the book and the price series. Our only way to get spread and depth | `data/live/raw/` |
| **REST trades** (after the game closes) | All trades for the market, with only the fields we need (no trader identity) | Complete, durable record of trades; fills any hole left by downtime | `data/live/final/<slug>/trades.csv.gz` |
| **REST 1-minute price history** (after the game closes) | Both tokens, from market creation until the pull, from the **v2 endpoint** (the legacy endpoint was retired, see Section 6) | Cross-check and fallback for the price series | `data/live/final/<slug>/history_1min.csv.gz` |
| **Resolution** (after the game closes) | Which team won, as settled by Polymarket | Outcome label for the holdout | `data/live/final/<slug>/resolution.json` |
| **Market registry** | Game, teams, home/away, kickoff, token ids, tick size for every market we record | Join key to the NFL feature table | `data/live/registry.json` and `data/live/meta/<slug>.json` (raw Gamma record) |

**Both tokens of each game are subscribed.** The two outcomes mirror each other (a bid for one team at 43¢ is an ask for the other at 57¢, which we saw directly in the probe). We record both because it costs little, and it lets us verify the mirror property and survive if the home/away mapping is ever wrong.

**What is not recorded:** spreads, totals, props (out of scope); other sports; trader identities (wallet addresses and display names appear in the REST trade records; we drop them, we do not need them and they are other people's data).

---

## 3. Design decisions and why

| # | Decision | Why |
|---|---|---|
| R1 | **Save raw messages exactly as received, plus our receive time. Derive everything else afterwards.** | If we only saved a processed series we could never fix a mistake in the processing. Raw data lets us rebuild any cadence or any definition of "price" later. Raw is the source of truth; all tables are derived and can be regenerated. |
| R2 | **Raw format: one line per message, `<receive-time-ms><TAB><raw JSON text>`, in hourly gzip files `data/live/raw/YYYY-MM-DD/HH.tsv.gz`.** Control lines start with `#`. | Lossless, trivially readable, compresses about 10x. Hourly files keep any one file small and make a crash cost at most the current hour's tail. |
| R3 | **The file is flushed to disk about every second.** | A crash or kill loses at most about 1 second. |
| R4 | **Record a game from 4 hours before kickoff until Polymarket marks it closed (or 9 hours after kickoff).** Games are discovered automatically every 5 minutes and subscribed or unsubscribed on the live connection. | 4 h covers the Sunday-morning information flow (inactive lists about 90 min before kickoff). Automatic discovery means no weekly manual setup. Windowing keeps the file size down. |
| R5 | **Reconnect automatically, and take a fresh snapshot each time.** Every new connection starts with a full book for every subscribed token, so replay can re-sync. A `#CONNECT` or `#DISCONNECT` line is written to the raw stream each time so gaps are explicit. | Connections do drop. Self-describing gaps mean we never mistake missing data for a calm market. |
| R6 | **Sleep detection.** If the wall clock jumps more than 10 s between loop ticks (the laptop slept), force a reconnect and log a gap. | On this Mac, sleep silently freezes the process (seen during the archive). The socket is usually dead afterwards, so reconnecting is the only safe response. |
| R7 | **Heartbeat.** Send `PING` every 8 s. If no message or `PONG` arrives for 30 s, reconnect. | The server drops silent clients; quiet pre-game books can go minutes without an update, so silence alone does not mean trouble. |
| R8 | **After a game closes, the recorder itself pulls trades, 1-minute history and the resolution** (idempotent; retried at the next discovery if it fails). History comes from the v2 endpoint (`data-api.polymarket.com/v2/prices-history`), which keeps 1-minute data only about 7 days, so the pull must happen within a week of the game. | This is the plan's "must archive within about a week" requirement, handled automatically. It also covers any window when the WebSocket was down. |
| R9 | **One instance only** (a file lock). | Two recorders writing the same files would duplicate data. |
| R10 | **Price definition for the series: mid-price of the best bid and best ask of the home token, in probability units**, with best bid, best ask, spread, sizes, last trade price and trade volume alongside. Logit and any other transformation are applied downstream. | The mid is the natural, symmetric estimate of "the market's probability" and is robust to a single odd trade. Last-trade is also kept because it is what a trader just paid. The study can compare both. |
| R11 | **Grid time is the exchange timestamp of each change, falling back to our receive time. A full `book` snapshot is stamped with our receive time instead.** Our receive time is stored for measuring latency. | Exchange time is the market's own clock. A snapshot's own timestamp is when the book last *changed*, which for a quiet market can be hours before we looked; using it would invent hours of rows we never observed. (Found in the smoke test: one snapshot looked 10.9 s old.) |
| R12 | **Run under `caffeinate` with a restart loop (`run_recorder.sh`).** | `caffeinate -i` prevents idle sleep (on this Mac, background jobs only advance while awake). The loop restarts the recorder if it crashes. |

---

## 4. The price series: how raw messages become a table

`build_price_series.py` replays the raw files in order and keeps an exact copy of each token's book:

- A **`book`** message replaces the whole book (it is a full snapshot).
- A **`price_change`** message sets the size at one price level (size 0 removes the level). Side `BUY` is a bid, `SELL` is an ask.
- A **`last_trade_price`** message records a trade (price, size, side).
- A **`#DISCONNECT`** line marks the book as untrusted until the next `book` snapshot.

At every grid time (for example every 60 s on the clock) it writes one row of the book as it stood at that instant: best bid, best ask, mid, spread, size at the best, depth within 5 ticks, last trade price, number and volume of trades in the interval, and a `gap` flag if the connection was down. Rows inside a gap are kept but flagged, never silently filled.

**Self-checks built into the builder** (written to `data/live/quality.json`): our rebuilt best bid/ask versus the best bid/ask Polymarket sends with each change (should match about 100%), home mid versus 1 − away mid (mirror), message latency, crossed books, and, once the REST files exist, our grid versus the REST 1-minute history and the number of WebSocket trades versus REST trades.

---

## 5. Data layout (all under `data/live/`, git-ignored, **not backed up by git**)

```
data/live/
  raw/YYYY-MM-DD/HH.tsv.gz         raw messages (source of truth)
  registry.json                    all known games and tokens
  meta/<slug>.json                 raw Gamma record of each event
  final/<slug>/trades.csv.gz       REST trades (no trader identity)
  final/<slug>/history_1min.csv.gz REST 1-minute history, both tokens
  final/<slug>/resolution.json     outcome
  price_series_60s.csv.gz          derived grid (also _10s, _300s)
  quality.json                     self-check results
  status.json                      heartbeat written every 30 s
  recorder.log                     human-readable event log
  recorder.lock                    single-instance lock
```

Storage estimate: a full Sunday of 14 to 16 games is likely 50 to 300 MB compressed; the season's remaining weeks fit comfortably on disk. *(Measured values are in Section 9.)*

---

## 6. Known limits and how they are handled

| Risk | Handling |
|---|---|
| **The legacy 1-minute history endpoint is gone.** It returned data on 2026-12-10 and **HTTP 410 (retired) on 2026-12-12.** | The 737 resolved games were archived on 12-10, just in time (`data/archive/clob_1min/`). New games use the v2 endpoint, whose 1-minute data lasts only about 7 days, so the after-game pull must run within a week. The live WebSocket series is the primary source for the forward games anyway. **The v2 series may not be defined exactly like the archived legacy series (unconfirmed); we compare it with our own recorded mid in `quality.json`.** |
| The laptop sleeps or closes its lid. | `caffeinate` blocks idle sleep, but a closed lid on battery still sleeps. The recorder detects the jump, reconnects and marks the gap. Trades and 1-minute history for the gap are recovered by the REST pulls (Section 2), but **order-book detail for that period is lost for good.** Best practice: plugged in, lid open, or a machine that stays on. |
| The WebSocket message format changes. | Raw storage means nothing is lost; only the builder needs updating. The builder counts unknown message types and reports them. |
| The Polymarket server drops us. | Automatic reconnect with backoff, snapshot on reconnect. |
| Disk fills. | `status.json` reports free space; the recorder logs a warning below 2 GB. |
| Duplicates after a restart. | Replay applies absolute sizes per level, so duplicated messages are harmless; trades are de-duplicated on the REST side. |

---

## 7. Operating it

```
# start (foreground, keeps the Mac awake, restarts itself if it crashes)
bash scripts/recorder/run_recorder.sh                 # add --lead-hours 24 to record earlier (testing)

# is it alive?
.venv/bin/python scripts/recorder/record_live.py --status

# rebuild the price series from the raw files
.venv/bin/python scripts/recorder/build_price_series.py

# pull REST data for closed games by hand (the recorder also does this automatically)
.venv/bin/python scripts/recorder/finalize_games.py
```

---

## 8. Tests (written with the code, in `tests/test_recorder.py`)

1. **Book replay**: snapshots, level updates, deletions, ordering, best bid/ask, depth.
2. **Grid alignment and gaps**: rows land on exact multiples of the cadence; rows inside a disconnect are flagged.
3. **Raw writer**: round-trip, hourly rollover, append after restart, and reading a file whose last block was cut off by a crash.
4. **Registry parsing** on a real stored Gamma event: tokens, home/away, kickoff.
5. **Reconnect end-to-end** against a local fake WebSocket server that drops the connection mid-stream: no lost messages after reconnect, markers written.
6. **Live smoke test**: record real markets for a few minutes, rebuild the series, and require the self-checks to pass.

---

## 9. Results

*Built and tested 2026-12-12. The recorder started at 22:56 CST (04:56 UTC on 12-13) and idles until each game's window opens (4 hours before kickoff; the first Sunday window opens about 14:00 UTC).*

**Tests: 19 pass** (`tests/test_recorder.py`, about 9 s, no network). To confirm the tests can fail, I broke the code on purpose three ways (grid boundary rule, not marking books untrusted on disconnect, not removing a level whose size is 0). The outage and level-deletion breaks were caught; the grid-boundary break slipped through, so I added a test for an event stamped exactly on a grid time, and that break is now caught too.

**Live smoke test (150 s, 13 games, 26 tokens, overnight so very quiet):**

| Check | Result |
|---|---|
| Messages recorded | 140 (26 initial snapshots, price changes, and 2 best-quote events; one game had 18 price changes) |
| Rebuilt best bid/ask vs. the feed's own best bid/ask | **100% match** (18 of 18 changes checked) |
| Home mid vs. 1 - away mid | **0.000 deviation** on all 27 grid points |
| Median spread | 1 cent |
| Latency (our clock minus exchange clock), median | 12 ms |
| Clean shutdown | Yes (DISCONNECT marker written, file readable) |

**Not yet verified on real data:** the format of live **trade** messages (`last_trade_price`), because no trade happened overnight. The builder reads them defensively and counts what it sees; Sunday's games will confirm it, and the `vs_rest_files` section of `quality.json` compares our trade count with the REST trade list.

**After-game pull on a real game** (`nfl-min-ne-2026-12-11`): 2,702 trades, 16,032 history points (both tokens), resolution recorded. Trader names and wallet addresses are confirmed absent from the saved file (a test checks this).

**Problems found while building (all fixed):**

| Problem | Fix |
|---|---|
| Legacy history endpoint retired (HTTP 410) | Migrated to the v2 endpoint (Section 6) |
| v2 allows at most 15 days per request | Fetch in 14-day chunks |
| My chunking loop never ended when the end time was a fraction of a second | Whole-second times; a test with a faked API now covers it |
| A loop variable overwrote the game-result variable in the after-game pull | Renamed; an end-to-end test with a faked network now covers it |
| A quiet market's snapshot carried an hours-old internal timestamp | Snapshots use our receive time (R11) |
| An idle recorder took up to a minute to stop | Idle sleep checks the stop flag every second |
| The idle recorder's game-list refresh thread hung for about 16 minutes (status and heartbeat froze). Cause not confirmed; leading suspect is the shared request-pacing code sleeping for the size of a backward clock step | Pacing sleep clamped to its normal 0.06 s; refreshes now time out after 180 s in both idle and connected modes and are abandoned and retried; `kill -USR1 <pid>` dumps all thread stacks for diagnosis if it recurs |

**What to expect and check after Sunday:** run `build_price_series.py`, then open `data/live/quality.json`. Healthy looks like: quote-match rate near 100% per game, mirror deviation near 0, few or no outages, and `vs_rest_files` showing small differences from the REST history.

### 9b. First real slate (2026-12-13 to 12-15): what actually happened

14 games recorded (13 on Sunday-Monday plus Monday night): **2.26 million messages, 33 connections, 159 MB compressed raw**, all 14 finalized automatically (trades, 1-minute history, result), so the storage estimate in Section 5 was too high (about 11 MB per game, not 50-300 MB per day).

| Finding | Detail |
|---|---|
| **Live trade message format verified** | `{"event_type":"last_trade_price","asset_id","price","size","fee_rate_bps","side","timestamp","transaction_hash"}`. The builder's field names were right. (My first search matched the `last_trade_price` *field* that every book snapshot also carries; the real event is the one with that `event_type`.) |
| **The Mac slept repeatedly despite `caffeinate`** | 17 sleep-gap detections (typically about 15 minutes each) plus 16 connection drops, 33 outages in all (1,465 minutes total including the idle overnight). The recorder detected every one, reconnected, and marked it, as designed. |
| **Order-book coverage during game time is uneven** | Trusted minutes in the first 195 minutes: about 92% for the 1 PM slate (9 games), but 36-37% for the three late-afternoon games, 69% Sunday night and 41% Monday night. **Spread and depth are reliable for about 9 of 14 games.** Prices for all 14 games are complete via the REST history, so the price series is unaffected. |
| Self-check: rebuilt vs. feed best quotes | Median game 99.8% match. One game (PIT-JAX) showed 71%; **the cause was the check, not the data**: after the game was decided one side of the book emptied, the feed reports an empty side as best bid 0 / best ask 1, and the check treated our "no price" as a mismatch. Fixed, with a test. |
| Home vs. away mirror | Worst deviation 1.5 cents over 3,581 grid points; median exactly 0. |
| WebSocket trades vs. REST trades | WebSocket trade events are only about 38% of REST trades in the recorded window (range 6% to 70%), as expected with the outages. **The REST list is the trade source of record; the WebSocket stream is supplementary.** |
| Latency | Median about -6 ms (our clock is slightly behind the exchange clock), p95 occasionally seconds after reconnects. Irrelevant at 1-minute cadence. |

**Practical consequence:** to get reliable order-book data for the remaining weeks, the recorder needs a machine that does not sleep (see Section 6). Without it we keep a complete price and trade record but a partial book record. This does not affect the baselines, which use prices only.

