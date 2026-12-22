# Baselines: what we compare against, and how

*Written 2026-12-14, before the code (`scripts/baselines/`). Section 9 holds the results once run. This is plan step 2. It sets the yardsticks that every Stage 1 information layer and any Stage 2 model must beat.*

---

## 1. What a baseline is for (plain language)

A model that predicts "the price will go up" is only impressive if it beats the simplest sensible prediction. Baselines are those simple predictions. Anything fancy we build later is judged by how much it improves on them, with an honest error bar. Two questions, two families of baselines:

| Question | Target | Why it matters |
|---|---|---|
| **A. Who wins?** | Home win (1), loss (0), tie (0.5) | Tells us how good the market is as a forecaster and how much a rating system or the sportsbook adds or lacks. |
| **B. Where does the price go next?** | Change in the logit of the price over the next 1, 5 or 15 minutes | This is what the world model and any trading idea actually predict. The "do nothing" forecast is a random walk, and it is famously hard to beat. |

---

## 2. Data and the development/holdout split

**Development set (what we may look at and fit on):** the 737 regular-season moneyline markets archived on 2026-12-10: 2024 (272), 2025 (272), 2026 through week 13 (193). Price = 1-minute history of the **home team's** token (`data/archive/clob_1min/`). Outcomes and ratings come from `data/features/nfl_game_features.csv.gz`.

**Forward holdout (frozen, not touched in this step):** every game after the archive, i.e. from the week-14 Thursday game on (kickoff after 2026-12-10), recorded by the live recorder or pulled after the game. **No number computed here may use it.** This rule is declared now, before any baseline has been run.

**Continuity check (done 2026-12-14):** the archived series (legacy endpoint) and the new v2 series agree on the one game where both still exist (DAL-SEA, 188 in-game minutes): 80% of minutes are identical, the median difference is 0, the largest 4 cents. We treat them as the same definition, so baselines built on the archive carry over to the forward games.

---

## 3. Conventions (fixed now, for all baselines)

| Convention | Rule | Why |
|---|---|---|
| Time grid | 1 minute, aligned to the clock (the archive's native cadence; the declared primary cadence). 5- and 15-minute horizons are multiples of it. 10 s is not available in the archive. | Plan, Section 7 |
| Price to logit | Clip price to [0.01, 0.99], then logit = ln(p / (1 - p)). | Prices near 0 or 1 make logits explode; clipping is a fixed, outcome-blind rule. |
| Eligible origin | A forecast origin is used only if its clipped price is in (0.03, 0.97). Conditioning is on the origin only, never on the future price. | Selecting on the future would bias results. |
| Missing minutes | The source omits some minutes. Re-index to the full grid and forward-fill at most 10 minutes; a filled minute is flagged `stale`. Origins and targets that are `stale` are excluded. | Missing minutes are source artifacts, not information; filled values would manufacture zero changes. |
| **Kickoff minute is junk** | The 1-minute point in the minute that contains kickoff is treated as missing (stale) in every grid, before any filling. | Polymarket wipes the order book when a game starts, so the quote-like price in that one minute is meaningless. Evidence (outcome-blind): in the kickoff minute the share of prices within 3 cents of 0.5 jumps from about 7% to 28% and the median confidence (|logit|) falls from 0.64 to 0.51; the minutes just before and after are normal. Found 2026-12-14 (see Section 9). |
| Kickoff price | The last observed (not filled) clean point before the kickoff minute, no older than 10 minutes. Games without one are dropped, and the count is reported. | Uses only data available at kickoff, and skips the junk minute. |
| Phases | *Pre-game*: origins from 6 h before kickoff until `h` minutes before kickoff. *In-game*: origins from kickoff until 195 minutes after, minus `h`. In-game "phase" is wall-clock minutes since kickoff in 30-minute buckets (game clock is not available). | Behaviour is very different pre-game and in-game. |
| Ties | Target 0.5. | The market resolves 50-50 in a tie. |
| Uncertainty | Every difference is reported with a 95% interval from a **game-clustered bootstrap** (10,000 resamples of whole games, fixed seed). Games, not minutes, are the independent units. | Minutes within a game are heavily correlated. |
| Walk-forward | Models with fitted parts are fitted only on **earlier weeks** (expanding window by (season, week)); each test week is scored out of sample. First test week: 2025 week 1 (2024 is training only). 465 test games. Whole games are never split. | Plan, Section 6. |
| Nothing tuned | The only fitted quantities are the ones named below, all fitted inside the walk-forward. No hyperparameter search. | Keeps the baselines honest and few in number. |

---

## 4. Part A: outcome baselines (who wins?)

One row per game; every predictor scored on the **same set of games** (paired).

| ID | Predictor | Fitted? |
|---|---|---|
| A0 | Constant home-win rate | Expanding mean of earlier weeks |
| A1 | **Elo** (`elo_p_home`) | No (constants fixed in `NFL_FEATURES.md`) |
| A2 | **Sportsbook closing moneyline**, vig removed (`book_p_home_ml`) | No |
| A3 | **Polymarket price at kickoff** | No |
| A3-24h, A3-6h, A3-1h | Polymarket price 24 h / 6 h / 1 h before kickoff | No |

Scores: **log loss** (primary), **Brier score**, and for the Polymarket kickoff price a **calibration fit**: outcome regressed on the market logit (slope 1 and intercept 0 is perfectly calibrated; slope below 1 means the favorite is overpriced). The calibration is a diagnostic, not a correction we apply.

Reported differences, **fixed in advance** (no others will be hunted): A0, A1, A2 each minus A3 at kickoff; A3-24h, A3-6h, A3-1h each minus A3 at kickoff. Also a descriptive table of Polymarket log loss at 0, 30, 60, 120 minutes into the game (how fast the market resolves uncertainty).

**What we expect and will check:** the market (A3) beats Elo (A1); the market and the sportsbook (A2) are close; the market improves toward kickoff. If any of these fails, that is a finding to understand before going further, not something to explain away.

---

## 5. Part B: price-movement baselines (where does the price go?)

Target: `delta_h = logit(p at t+h) - logit(p at t)` for h = 1, 5, 15 minutes, every eligible origin t, separately pre-game and in-game.

| ID | Forecast | Fitted? |
|---|---|---|
| B0 | **Martingale, constant volatility.** Mean change 0; spread = one global standard deviation per (horizon, phase) | Standard deviation, walk-forward |
| B1 | **Martingale, learned volatility** (the key baseline). Mean 0; spread depends on in-game 30-minute bucket (pre-game: one bucket) | RMS change per cell, walk-forward; cells with fewer than 500 observations fall back to the phase value |
| B1b | As B1, plus price-level bucket (\|logit\| below 0.5, 0.5 to 1.5, above 1.5) | Same |
| B2 | **Short-memory linear model** (AR/mean-reversion): mean = linear function of the last five 1-minute changes and (current logit minus its trailing 10-minute average); spread as in B1 | Ordinary least squares, walk-forward |

Scores, two kinds because mean and spread are different questions:
- **Mean forecast: squared error.** B0, B1, B1b all predict 0 (identical), so the comparison is **martingale vs B2**: does the recent past predict the next change? Reported as the percent reduction in mean squared error, with a game-clustered interval.
- **Spread forecast: QLIKE loss** = delta²/σ² + ln σ² (the standard loss for volatility forecasts). Compared pairwise: B0 vs B1, B1 vs B1b.

**Known features of the data to keep in mind** (from the audit): the 1-minute series is quote-like with 30-44% zero changes, and changes at 1 minute may show **negative autocorrelation** (a bid-ask bounce effect). If B2 beats the martingale at 1 minute, the likely reading is microstructure noise, not tradable information, and it should fade at 5 and 15 minutes. We report it and state this interpretation up front rather than after seeing the result.

**Reported comparisons, fixed in advance:** for each horizon (3) and phase (2): martingale vs B2 on squared error; B0 vs B1; B1 vs B1b on QLIKE. That is 18 comparisons; all 18 are shown, none removed. With so many, the multiple-testing rule applies: we treat only effects whose interval is far from zero, consistently across horizons, as real.

---

## 6. Power: how small an effect can this data detect?

Reported alongside every comparison: the standard error from the same bootstrap and the **minimum detectable difference** (about 2.8 x SE for 80% power at 5% significance). With 465 test games, small log-loss differences between good forecasters (a thousandth or two) will be undetectable, and the report says so rather than showing noise as a ranking.

---

## 7. Outputs and code

```
scripts/baselines/baselines.py      library: loading, grids, logit, scoring, walk-forward, bootstrap (every function commented)
scripts/baselines/run_baselines.py  the run: writes tables and a JSON summary
tests/test_baselines.py             correctness and leakage tests
data/baselines/*.csv, summary.json  results (git-ignored; reproducible)
```

**Tests planned:** logit clipping and eligibility rule; grid re-indexing and stale flags; kickoff price uses only earlier data; walk-forward training weeks are always strictly earlier than the test week; a deliberately leaky fit (training includes the test week) is detected as implausibly good; scoring functions match hand-computed values; bootstrap resamples whole games and a paired difference of identical predictors is exactly 0; and the holdout games are never loaded.

---

## 8. Recorder findings that shape this step (2026-12-14)

The live recorder captured the 14 games of 12-13 to 12-15 (2.26 million messages, 14 games finalized). Findings, details in `docs/LIVE_RECORDER.md` Section 9:

- **The Mac slept repeatedly despite `caffeinate`** (17 sleep gaps of about 15 minutes, plus connection drops). Trusted order-book coverage during game time is about 92% for the 1 PM slate but only about 36% for the late-afternoon games, 69% for Sunday night and 41% for Monday night. **Spread and depth features are therefore reliable for only about 9 of 14 games**; the forward price series for every game comes from the REST history, which is complete.
- Our rebuilt book agrees with Polymarket's own best quotes in the median game at 99.8%, and the home/away mirror holds (worst deviation 1.5 cents).

---

## 9. Results

*Run 2026-12-14 on the 737 development games (2024, 2025, 2026 weeks 1-13). Code: `scripts/baselines/`; 15 tests pass in `tests/test_baselines.py` (including three deliberate-leak checks: training on the test week, looking ahead in the price lookup, and future-based lag features are each caught). Raw tables: `data/baselines/`.*

### 9.1 A data problem found first: the kickoff minute is junk

The first run showed the Polymarket kickoff price scoring *worse* than the same market's price an hour or a day earlier (log loss 0.636 vs about 0.603), and worse than Elo. A market does not forget information in an hour, so this was treated as a bug until proven otherwise. An outcome-blind look at the price series found the cause: **in the minute that contains kickoff, the share of prices within 3 cents of 0.50 jumps from about 7% to 28%, and median confidence drops from 0.64 to 0.51** (Polymarket wipes the order book at game start). The minutes either side are normal. The fix (Section 3) removes that one minute everywhere. I am stating plainly that the problem was noticed through a bad score, but the remedy was chosen from the structural diagnostic, not by searching for the offset that scores best. All numbers below use the corrected grid; the first (artifact-contaminated) run is not used for anything.

### 9.2 Part A: who wins? (all 737 games, no game dropped)

| Predictor | Log loss | 95% interval | Brier |
|---|---|---|---|
| A0 constant home-win rate | 0.6972 | 0.691 to 0.703 | 0.2513 |
| A1 Elo | 0.6272 | 0.601 to 0.655 | 0.2188 |
| A2 sportsbook closing line | 0.6025 | 0.577 to 0.630 | 0.2072 |
| **A3 Polymarket at kickoff** | **0.6019** | 0.576 to 0.630 | 0.2070 |

(The intervals for single predictors are wide because outcomes are noisy; the **paired differences below are what matter**, and they are much tighter.)

| Comparison (positive = worse than A3) | Difference | 95% interval | Smallest detectable |
|---|---|---|---|
| A0 minus A3 | +0.0954 | 0.069 to 0.121 | 0.037 |
| **A1 Elo minus A3** | **+0.0253** | 0.009 to 0.041 | 0.023 |
| **A2 sportsbook minus A3** | **+0.0007** | -0.002 to 0.003 | 0.004 |
| A3 at 24 h before minus A3 at kickoff | +0.0034 | 0.0001 to 0.0067 | 0.005 |
| A3 at 6 h before minus A3 at kickoff | +0.0036 | 0.0008 to 0.0064 | 0.004 |
| A3 at 1 h before minus A3 at kickoff | +0.0010 | -0.0007 to 0.0026 | 0.002 |

What this says:
1. **The Polymarket kickoff price is as good as the sportsbook closing line** (difference 0.0007, interval spans zero, and the data could detect a gap as small as 0.004). The two agree season by season (2024: 0.585 vs 0.588; 2025: 0.612 vs 0.610; 2026: 0.611 vs 0.613). **There is no sign that the market is mispriced relative to the sportsbooks at kickoff**, so any layer must beat a market that is already as sharp as the best traditional benchmark.
2. **The market clearly beats Elo** by 0.025 (interval excludes zero). Elo captures about three quarters of the way from a constant to the market.
3. **The market gets a little better as kickoff approaches** (24 h and 6 h earlier are slightly worse; 1 h earlier is indistinguishable): information arrives gradually but most is in the price long before kickoff.
4. **Calibration is good**: slope 1.08 (interval 0.88 to 1.31), intercept -0.09 (-0.26 to 0.07); we cannot distinguish it from perfect calibration with this sample.
5. **The market learns during the game**: Polymarket log loss falls from 0.602 at kickoff to 0.569 at 30 minutes, 0.523 at 60 and 0.433 at 120 minutes in.

### 9.3 Part B: where does the price go? (out of sample, 2025 week 1 onward; 430-461 games per cell)

First, how big are the moves, measured in logit units (for scale, one cent at a 50% price is about 0.04):

| | Pre-game | In-game |
|---|---|---|
| 1-minute change, root mean square | 0.007 (97% are exactly zero) | 0.24 (28% zero) |
| 5-minute | 0.013 (92% zero) | 0.55 (9% zero) |
| 15-minute | 0.019 (85% zero) | 0.95 (4% zero) |

**Pre-game prices barely move**: typical moves are far smaller than the 1-cent spread. **In-game moves are large**, 5 to 25 times the spread. All the room for prediction, and all the risk, is in-game.

| Comparison | 1 min pre | 5 min pre | 15 min pre | 1 min in | 5 min in | 15 min in |
|---|---|---|---|---|---|---|
| B2 linear model vs martingale: % reduction in squared error (95% interval) | **+1.4%** (1.0 to 1.8) | **+2.2%** (1.9 to 2.6) | **+2.1%** (1.6 to 2.6) | -0.5% (-0.8 to -0.3) | -0.1% (-0.4 to +0.1) | +0.4% (0.1 to 0.7) |
| Volatility: constant (B0) minus learned by game phase (B1), QLIKE | 0 (one bucket) | 0 | 0 | **+0.67** (0.61 to 0.74) | **+0.68** (0.63 to 0.75) | **+0.59** (0.53 to 0.64) |
| Volatility: phase (B1) minus phase and price level (B1b), QLIKE | +0.095 (0.06 to 0.13) | +0.116 (0.08 to 0.15) | +0.143 (0.10 to 0.18) | +0.009 (0.005 to 0.013) | +0.009 (0.006 to 0.013) | +0.011 (0.005 to 0.016) |

What this says:
1. **In-game, the price is a martingale as far as recent price history can tell.** The linear model does no better than predicting "no change" at 1 and 5 minutes (it is slightly worse at 1 minute) and gains under half a percent at 15 minutes. This is the central result for the world model: **there is no simple mean-reversion or momentum in the recent price to exploit.** Any edge in the mean must come from outside the price series, which is exactly what Stage 1 tests.
2. **Volatility is where the structure is.** Knowing how far into the game we are cuts the volatility-forecast loss by about 0.6 to 0.7 nats per observation, a very large effect (volatility rises sharply as the game goes on). Adding the price level helps a little more, and clearly in pre-game. **The learned-volatility martingale (B1b) is the baseline every later model must beat.**
3. **Pre-game the linear model gains 1.4% to 2.2% of squared error, consistently at all three horizons.** I had said in advance that a gain would probably be microstructure noise that fades with the horizon. The first half held, the second did not: it does not fade. The fitted coefficients are **negative** (a recent upward move tends to be partly undone: coefficient -0.08 on the last one-minute change at 1 minute, -0.24 at 15 minutes), which is a reversal pattern, not momentum, and is what small noisy quote flips around the true price would produce. With 85% to 97% of pre-game changes exactly zero and typical moves of about 0.2 to 0.5 cents, **the effect is statistically clear but economically negligible: it explains 2% of movements that are already smaller than the spread, and could not pay a 1-cent spread.** I do not have a proven cause beyond "quote noise", and do not claim one.
4. **Multiple comparisons:** 18 comparisons were declared and all 18 are shown above. The large effects (learned in-game volatility, 0.6 to 0.7) are nowhere near borderline, and the pre-game linear-model gain points the same way at all three horizons. The one in-game 15-minute linear-model gain (+0.4%, lower bound 0.1%) is the only borderline result and, with 18 comparisons, should not be read as real.

### 9.4 What this changes about the plan

| Finding | Consequence |
|---|---|
| Market equals sportsbook at kickoff | The sportsbook closing line adds nothing to the market as a *prior* at kickoff, so Stage 1 uses the market price as the offset and asks what layers add on top. Whether an in-game sportsbook feed leads Polymarket (lead-lag) is untested by this step. Nothing was bought. |
| Pre-game prices barely move | Predicting pre-game price movement is not worth pursuing; the pre-game question reduces to "does a layer predict the outcome beyond the kickoff price?" (Part A style). |
| In-game martingale holds; volatility is structured | Stage 2's value, if any, is in in-game dynamics and risk (volatility, regimes), not in a simple price predictor. The learned-volatility martingale is the primary yardstick. |
| 465 out-of-sample games for Part B, 737 for Part A | Differences in outcome log loss smaller than about 0.004 (market vs sportsbook) to 0.02 (against Elo-class models) cannot be detected. Stage 1 must plan around this. |

### 9.5 Limits

- Development data only; **the forward holdout (from the week-14 Thursday game on) was not touched.** The numbers here are not a test of anything yet.
- One season of in-game dynamics is mixed with another; the market in 2024 was thinner than in 2026.
- Wall-clock minutes since kickoff stand in for game clock (no play-by-play yet), so "phase" is coarse; commercial breaks and halftime (a long, quiet stretch) are blended into 30-minute buckets.
- Part B counts only minutes with clean, directly observed prices (about 55-60% of in-game minutes survive, because the game becomes decided and prices leave the 0.03 to 0.97 band, and source gaps are excluded).
- The spread forecasts are scored with QLIKE, which treats the data as roughly Gaussian; the heavy zero-inflation means absolute values should not be read too literally, only the comparisons.

