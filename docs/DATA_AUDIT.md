# Data Audit Report

**Run date:** 2026-12-09. **Spec:** `docs/PROJECT_PLAN.md`, Section 12 (Step 0).
**Code:** `scripts/data_audit/audit.py`. **Machine-readable outputs:** `docs/audit/summary.json`, `docs/audit/games.csv` (one row per Polymarket game), `docs/audit/sample_metrics.csv` (per-market density measurements).
**Nature of the audit:** read-only, public APIs only, no accounts, no trading, no money spent.

---

## 1. Bottom line

1. **There is enough moneyline data to run Stage 1.** 737 resolved regular-season games across three seasons (2024: 272, 2025: 272, 2026 so far: 193), every one matched to the free nflverse schedule, with moneyline outcomes agreeing with the real results 100% of the time. 252 of them (34%) are divisional games.
2. **Spread data is much thinner than assumed.** 2024 has **no spread markets at all**. 2025 has only a few lines per game and almost no in-game trading. Only **2026** has full spread ladders with usable in-game activity.
3. **The "standard spread" has to be defined from the sportsbook closing line, not from volume.** Volume picks a different line than the closing line 29% of the time, and volume is hindsight information. Polymarket lists half-point lines only, so for the 26% of games with a whole-number sportsbook line (e.g. -3, -7) no exactly matching contract exists.
4. **Price data is complete at trade level but fragile at 1-minute level.** The trade-by-trade record is complete for every game we sampled. The convenient 1-minute price history only works through a legacy endpoint, while Polymarket's new endpoint keeps 1-minute data for only about a week. **We should archive the 1-minute history now.**
5. **Finer than 1 minute is mostly empty.** On a 10-second grid, even liquid moneyline markets have a trade in only about half the bins (about 21% in 2024); spreads are far sparser. This supports keeping 1 minute as the primary cadence for moneyline and moving spreads to 5 minutes.
6. **Costs are not constant.** There were no fees in the 2024 and 2025 markets. In 2026 a taker fee exists and its rate changed during the season (0.05, then 0, then 0.03, then 0.05).

## 2. What was done

| Step | What | Result |
|---|---|---|
| 1 | Listed Polymarket NFL events from three series (2024 games, 2025, 2026) through the public Gamma API | 844 game events |
| 2 | Matched each to the nflverse schedule (teams + date within one day) | 793 matched; the other 51 are all August preseason games, which are out of scope |
| 3 | Identified standard spreads, checked resolution labels against real results | See Sections 3 and 4 |
| 4 | Random sample of **40 regular-season games per season (120 games, 169 markets)**: downloaded all trades and the 1-minute price history, measured density | See Sections 5 and 6 |
| 5 | Probed rate limits with 40 rapid requests per endpoint | All succeeded, about 0.1 s each |

All sample percentages below come from 40 games per season, so treat them as estimates (roughly plus or minus 10 percentage points for a share near 50%).

## 3. Coverage

Regular season only (playoff and preseason events exist but are excluded by decision).

| Season | Games | Weeks covered | Moneyline | Spread markets | Notes |
|---|---|---|---|---|---|
| 2024 | 272 / 272 | 1-18 | 272 resolved | **none** | Events contain a moneyline only |
| 2025 | 272 / 272 | 1-18 | 271 resolved + 1 tie | 256 games, **median 4 lines per game** (1 to 25) | Sparse ladders |
| 2026 | 224 / 272 so far | 1-15 | 192 resolved + 1 tie, 31 still open | all 224 games, **median 17 lines per game** (34 markets) | Full ladders |

- **Ties** (2025 GB-DAL, 2026 NYG-WAS) settle 50-50 for moneyline, as the market rules state. For spreads, a tie resolves to the underdog's side.
- **Label check:** all 737 resolved moneyline outcomes match the nflverse result. The standard-spread labels match too (256 of 256 in 2025, 193 of 193 in 2026), after fixing a data quirk: the API's `line` field is signed in 2026 but unsigned in 2025, so the audit reads the sign from the question text.
- **Games with markets still open (31)** are the start of our forward holdout. nflverse lists 79 regular-season games remaining; the rest will get markets as the weeks approach.

## 4. The standard spread

**Structure.** Each line is a separate contract with a fixed handicap (e.g. "Seahawks (-6.5)": Seahawks must win by 7 or more). There is no "main line" flag in the API, so the choice is ours.

**Rule tested.** Pick the Polymarket line closest to the sportsbook closing line from nflverse, compared with picking the highest-volume line.

| | 2025 | 2026 |
|---|---|---|
| Games with spread markets | 256 | 224 |
| Polymarket lists the exact sportsbook line | 181 (71%) | 151 (67%) |
| ...within half a point | 245 (96%) | 214 (96%) |
| Exact line listed when the book line is a half-point | 181 of 192 (94%) | 151 of 161 (94%) |
| Exact line listed when the book line is a whole number | **0 of 64** | **0 of 63** |
| Highest-volume line is the same market as the closing-line rule | 182 (71%) | 160 (71%) |

**Why the closing-line rule wins.**
- Volume is only known after the game; using it to select a contract is lookahead.
- It disagrees with the sportsbook line about 29% of the time, sometimes by many points.
- The nflverse closing line is free and exists for every game.

**The whole-number problem.** Polymarket never lists a whole-number line (zero across all games). A sportsbook line of -3 or -7 sits on the most common NFL margins, and the neighboring contracts (-2.5 and -3.5) are genuinely different bets. About 26% of games are affected. Options, to be decided in the plan: (a) use the nearest half-point line and carry the gap as a feature, (b) use both bracketing lines, or (c) limit the spread study to half-point games.

**Caveat on timing.** The closing line is only known at kickoff, so this rule is clean for in-game analysis. For pregame analysis earlier in the week it would be mild lookahead in *which contract we study* (not in the prices).

## 5. Price data: two sources

### Source A: trade-by-trade fills (Data API v2)
- **Complete.** In all 169 sampled markets, summed trade size equals the market's reported volume to within 0.0005%.
- **Reaches back to 2024.** No retention problem found.
- Prices can be rebuilt at any cadence from these. **This is the durable foundation.**
- The v1 trades endpoint has been shut down (HTTP 410); everything now uses `/v2/trades`.

### Source B: the "price history" series (CLOB)
- Gives one point per minute and covers 98-100% of in-game minutes in the sample.
- **It is not the last-trade price.** It matches the last trade within one tick only 7-11% of the time, so it appears to be a quote-based or smoothed series. Its exact definition is not documented where we looked.
- 30-44% of its one-minute changes are exactly zero in moneyline markets (stale stretches).
- **Retention risk.** The new v2 history endpoint documents that 1-minute data is kept for at least 7 days, 5-minute for at least 60, 30-minute for at least 90, and only 3-hour and 12-hour data permanently. We confirmed this: a 2-day-old game serves 1-minute data from v2, a 74-day-old game serves only 30-minute data, and 2024-2025 games serve only 3-hour data. The **legacy CLOB endpoint still serves 1-minute data for every game back to 2024**, but it is the legacy path and could be retired as the v1 Data API was.

**Recommendation:** archive the legacy 1-minute history for all games now (small data, roughly 300 points per market), and record 1-minute data going forward within a few days of each game.

## 6. Cadence evidence

In-game window = kickoff to 3.25 hours later. "Occupied" = share of time bins containing at least one trade (trades only, no forward-filling).

| Market | Median in-game trades | 10 s bins | 1 min bins | 5 min bins |
|---|---|---|---|---|
| Moneyline 2024 | 254 | 21% | 62% | 94% |
| Moneyline 2025 | 1,148 | 51% | 90% | 99.7% |
| Moneyline 2026 | 1,225 | 49% | 88% | 98% |
| Standard spread 2025 | **10** | 1% | 6% | 22% |
| Standard spread 2026 | 121 | 8% | 32% | 71% |

- Moneyline in-game trades scale with volume: the lowest-volume quartile (2025-26) has about 620 trades and 78% occupied 1-minute bins, the highest has about 2,100 and 97%.
- **Typical moves**, moneyline: median 1-minute change about 0.4 to 1.0 cents, median 5-minute change about 3 cents.
- **Effective tick** is 1 cent in the mid-range (75-81% of moneyline trades between 5 and 95 cents land exactly on the cent grid). The 0.001 tick appears only at extreme prices and in the final state of closed markets.
- Share of sampled games with at least 100 in-game trades: moneyline 92% (2024), 100% (2025), 100% (2026); standard spread **0%** (2025), 76% (2026).

**What this means for the plan:** 1 minute is well supported for moneyline in 2025-26 and marginal in 2024; spreads need a coarser grid (5 minutes); 10 seconds is only meaningful for busy moneyline games and stays exploratory.

## 7. Costs and access

| Item | Finding |
|---|---|
| Fees, 2024 and 2025 markets | None (`feesEnabled` false on all 544 games) |
| Fees, 2026 markets | Taker only: fee = shares x rate x p x (1 - p). Rate by week of the season: week 1: 0.05; weeks 2-3: 0 (some 0.05); week 4: 0 or 0.03; weeks 5-10: 0.03; week 11: 0.03 or 0.05; weeks 12-15: 0.05 |
| What a fee costs | At a 50% price: 1.25 cents per share at rate 0.05, 0.75 cents at 0.03. Compare with a typical 5-minute move of about 3 cents |
| Caveat | The fee fields reflect each market's current metadata; the schedule appears to have changed during 2026, so any cost model must read it per market |
| Order delay | Markets show a 1-second order delay |
| Rate limits (documented) | Roughly 300 trade requests per 10 s, 1,000 price-history requests per 10 s; excess is throttled, not rejected. Observed: 40 rapid requests per endpoint all succeeded in about 0.1 s |
| Authentication | None needed for anything used so far |

## 8. Free NFL data (nflverse schedule file)

- **Covers 2024 and 2025 completely** and 2026 through 193 played games. Includes the closing spread, total and moneylines, the **divisional-game flag**, rest days, starting QBs, head coaches, roof, surface, temperature and wind.
- **Betting lines are missing for 48 of the remaining 2026 games** (later weeks not yet set). Lines for upcoming games will need refreshing.
- **Conference (AFC/NFC) is not a column**; it is derived from a division lookup.
- **Not checked in this audit:** play-by-play wall-clock timing, which book the nflverse lines come from, and injury/weather feeds.

## 9. How many games each study can use

| Study | 2024 | 2025 | 2026 (resolved) | Approx. total |
|---|---|---|---|---|
| Moneyline, in-game, at least 100 in-game trades | about 250 | 272 | 193 | **about 715** |
| ...of which divisional | | | | about 245 |
| Spread, exact line, pregame prices | 0 | 181 | 128 | **309** |
| Spread, exact line, in-game, at least 30 trades | 0 | about 50 (est.) | about 120 | about 170 |
| Spread, within half a point (line as a feature) | 0 | 245 | 184 | 429 |
| Forward holdout (markets open now) | | | 31 and growing | up to 79 |

Games are clusters, so the effective sample is roughly the game count, not the trade count. The in-game spread figures are rough estimates from the sample, and 2025 spreads are effectively pregame-only.

## 10. Answers to the open questions from the plan

| Question | Answer |
|---|---|
| How does Polymarket mark the main spread? | It doesn't. We define it from the nflverse closing line |
| Does the main line change during the week? | Contracts are fixed-line; which one is "main" depends on the sportsbook line, which can move. We use the closing line |
| How are pushes settled? | Moot: no whole-number lines are listed, so pushes cannot occur. Ties go to the underdog side |
| How dense is in-game trade data? | Section 6 |
| Is a sub-$10 sportsbook data option worth it? | Not assessed; nothing here changes the free-data plan |

## 11. Limits of this audit

- Sample of 40 games per season, not every game.
- No order-book history exists in the public APIs; spread, depth and quote-based features are only possible from forward recording, which has not been tested yet.
- The meaning of the CLOB price-history series was not confirmed.
- Pre-game price depth was only measured through first-trade timing (moneyline markets begin trading about 6 to 10 days before kickoff).
- Cache note: the local raw-data cache is large (about 730 MB for 169 markets) because each trade row carries trader profile fields. A real pipeline should keep only the needed columns.

## 12. Reproduce

```
.venv/bin/python scripts/data_audit/audit.py --sample-per-season 40
```
Raw API responses are cached in `data/cache/` (git-ignored); `--refresh` re-downloads event listings.

---

## 13. Follow-up: 1-minute history archive (2026-12-10)

**Approved by you, done.** Script: `scripts/archive/archive_clob_history.py`. Location: `data/archive/clob_1min/` (git-ignored, so **not backed up by git**; copy it somewhere safe if you want protection against disk loss).

| | |
|---|---|
| Markets archived | 737 of 737 resolved regular-season moneyline markets (2024: 272, 2025: 272, 2026: 193), 0 failures |
| Rows | 14,611,579 (2024: 2.30M, 2025: 3.62M, 2026: 8.69M); about 50 MB compressed |
| Window | From market creation to 8 hours after kickoff (median first point 180 hours before kickoff; some 2026 markets 40 days before) |
| Series | 1-minute history of the **home team's** token. Columns: slug, nfl_game_id, season, week, kickoff_utc, token_id, t (epoch seconds), p |
| Integrity | Files match their SHA-256 in `manifest.json`; no duplicates, no nulls, no prices outside 0-1, times strictly increasing in every market; 96.7% of series end at a settled price (0.98 or above, or 0.02 or below) |
| Not included | The 31 open 2026 games (they are still trading; the live recorder will cover them) and any playoff or preseason games |

**Things to know when using it**
- **Source gaps.** The API sometimes omits 2-8 minute stretches during a game (19 of 737 games have less than 90% of in-game minutes; the worst has 74%). The archive stores exactly what the API returned. Downstream code should forward-fill and flag these minutes as stale.
- **Away price.** The away team's series is approximately, not exactly, 1 minus the home series: in 25 checked games it matched in the median minute, but the worst single minute differed by 8.5 cents. We archive the home series only and treat it as the source of truth.
- **Still not last-trade.** This series remains quote-like and is not the same as the trade-based series; use both (see Section 5).

**Problems hit and fixed along the way (for the record)**
1. *61 markets failed at first.* Python 3.9 cannot parse timestamps with 5 fractional digits, which some Polymarket creation times have. Fixed in the shared parser; all 61 then archived.
2. *Background runs repeatedly stalled.* The laptop is on battery with a 1-minute sleep setting, and macOS timeouts do not count sleeping time, so a background job only advanced while a command of mine was actively running. Workaround: long downloads run in the foreground under `caffeinate`. **This will matter again for the live recorder**: it needs a machine that stays awake (plugged in, sleep disabled) or a different host.

---

## 14. Addendum (2026-12-12): the legacy history endpoint was retired

Section 5's warning came true. `clob.polymarket.com/prices-history` now returns **HTTP 410** with the message "CLOB price history has been retired" and points to `data-api.polymarket.com/v2/prices-history`. It was still serving on 2026-12-10, when we archived all 737 resolved games, so **the archive is complete and is now the only source of 1-minute history for those games.**

The v2 endpoint differs: parameters `tokenId`, `start`, `end`, `bucketSeconds` (not `market`, `startTs`, `endTs`, `fidelity`); at most a 15-day span per request; cursor paging; each row carries `resolution_seconds` (60 for a 1-minute point; 0 for a final settlement price of 0 or 1). Its 1-minute retention is about 7 days. Whether its price is defined identically to the archived legacy series is unconfirmed; the recorder's quality report compares it with our own recorded mid price. `scripts/archive/archive_clob_history.py` can no longer run and is kept as a record of how the archive was made. Details: `docs/LIVE_RECORDER.md`.

