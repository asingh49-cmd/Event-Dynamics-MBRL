# Stage 1 Design: does any information layer add value beyond the market?

*Written 2026-12-21, before any layer has been tested against outcomes. This is the pre-registration: once Section 12 records the freeze, the tests below are run exactly as written, and anything else is labelled exploratory. Section 11 holds the design-time power analysis (synthetic outcomes only).*

---

## 1. The question, in plain language

The market price already reflects what traders know. A layer of information (injuries, head-to-head history, the score, trade flow...) is only valuable if, **after taking the market price as given, it still helps predict what happens**. So every test below asks one thing:

> Fit a small correction on top of the market price using the layer. Does it predict out of sample better than the market price alone, by more than chance and by enough to matter after trading costs?

"Out of sample" always means walk-forward: the correction is fitted on earlier data only and scored on later data, with whole games never split.

## 2. What the baselines told us (and what that does to the design)

| Baseline finding (`docs/BASELINES.md`) | Consequence for Stage 1 |
|---|---|
| Polymarket at kickoff and the sportsbook closing line are indistinguishable (log loss 0.6019 vs 0.6025; difference 0.0007, detectable gap 0.004) | **Pre-game layers can be tested against the sportsbook closing line over 2006-2023 (about 3,600 test games) instead of only 737 Polymarket games, then transferred to Polymarket as a check.** This is the largest power gain available and it is free. |
| Elo is clearly worse than the market (by 0.025) | Team-strength information is already in the price; Elo is included as a *control layer*: a real "add" from Elo would signal a problem with the design, not a discovery. |
| In-game prices are martingales as far as price history tells; volatility is strongly phase-dependent | In-game layers are tested for the **mean** against "no change", and for the **scale** against the learned-volatility baseline (B1b). |
| Pre-game prices move less than the spread | **No pre-game price-movement study.** Pre-game is an outcome-prediction question only. |
| 465 out-of-sample in-game games; smallest detectable in-game gain about 0.4% of squared error | Be honest in advance about what Study M can and cannot find (Section 11.2). |

## 3. Three studies

| Study | Question | Layers | Data window | Target |
|---|---|---|---|---|
| **P (pre-game outcome)** | Beyond the closing line / kickoff price, do pre-game layers predict who wins? | 1 (schedule, environment, QB change), 6 (head-to-head), 7 (game type; strength and record) | 2006-2023 for the test (book-line offset); 2024-2026 week 13 as the transfer check (Polymarket offset); forward holdout last | Home win (ties = 0.5), log loss |
| **M (in-game movement)** | Beyond "no change", do in-game state, trade flow or regime signals predict the next 5 or 15 minutes of price change (mean) or its size (scale)? | 2 (state), 3 (trade flow), 5-lite (volatility regime) | 737 archived games, walk-forward from 2025 week 1 as in the baselines | Logit change over 5 and 15 minutes; squared error (mean), QLIKE (scale) |
| **X (cross-venue)** | Does a sportsbook feed lead Polymarket in-game? | 4 | None available free | **Not testable. Deferred; nothing will be bought.** |

Layer 8 (cross-market consistency) stays removed (moneyline only). Layer 5 (regime) is tested only as a scale/volatility signal inside Study M because the full HMM/BOCPD is a Stage 2 component.

## 4. Study P in detail

**Model.** For game *i* with market logit `m_i` (the offset, never fitted) and a standardized feature vector `z_i` for one layer:

`logit P(home win) = m_i + b · z_i`, with ridge penalty `lambda = 100` on `b` only.

If a layer has no value, `b` shrinks toward 0 and the model collapses to the market. Missing values are set to the training mean (0 after standardizing); weather also gets a "missing" flag. Features are standardized with training-fold statistics only. No hyperparameter is tuned: `lambda = 100` is fixed now; 10 and 1,000 are reported as sensitivity checks.

**Offsets.** *Test:* the vig-free sportsbook closing line (`book_p_home_ml`), games 2006 onward where it exists. *Transfer:* the Polymarket price in the last clean minute before kickoff.

**Walk-forward.** Test seasons 2010 to 2023. For each test season, fit on all earlier seasons (2006 onward), score that season. Seasons are never split.

**Transfer check (frozen).** Fit once on 2006-2023 with the closing-line offset, freeze, and apply to the 737 Polymarket games (2024 to 2026 week 13) using the Polymarket offset. No refitting, no retuning. This tests the assumption that the closing line is a valid stand-in for the market.

**Layer blocks (feature lists fixed now; home minus away where a difference makes sense).**

| Block | Layer | Features |
|---|---|---|
| P1 | 1a Schedule | rest-day difference; home and away short week; home and away post-bye; neutral site |
| P2 | 1b Environment | temperature; wind; dome flag; weather-missing flag |
| P3 | 1c Starting QB | home QB changed since the team's previous game; away QB changed |
| P4 | 6 Head-to-head | shrunk H2H residual; shrunk venue-specific H2H residual |
| P5 | 7a Game type | divisional flag; interconference flag |
| P6 | 7b Strength and record (no Elo) | win % difference; points-differential per game difference; form (last 3, last 5) differences; strength of schedule difference; previous-season win % difference; role (home/away) win % difference |
| Control C0 | Team strength | Elo difference only |
| Combined ALL | All of the above | Sensitivity, not part of the primary family |

All inputs are already leakage-tested (`docs/NFL_FEATURES.md`). The QB-change flags are computed inside the Stage 1 code from each team's *earlier* games only; the current game's starter is known before kickoff (announced), which is the same information the market has.

**Deferred layer-1 inputs (not tested now):** injuries beyond the starting QB, and EPA-based strength, standings stakes. They are listed as "not tested", never as "no value".

## 5. Study M in detail

**Prerequisites (data work, free):** (a) ESPN play-by-play with wall-clock timestamps for the 737 games (feasibility checked on one game, Section 6); (b) the full REST trade list for the 737 games (the audit pulled only a sample). Neither has been downloaded yet. **ESPN's endpoint is unofficial; it needs your approval to use (Section 13).**

**Origins and targets** are exactly those of the baselines (`docs/BASELINES.md`, Section 3): 1-minute grid, kickoff minute removed, in-game origins up to 195 minutes after kickoff, price in 3% to 97%, clean minutes only, horizons **5 and 15 minutes** (1 minute is exploratory only because of tick noise).

**Layers and features (all computed from information stamped at or before the origin):**

| Layer | Features |
|---|---|
| 2 State | score difference; seconds remaining; who has the ball; field position; **gap** = logit of the Stern win probability (Brownian model with the pre-game spread as the expected margin) minus the current market logit |
| 3 Trade flow | signed volume (buys minus sells in home-token terms) over the last 1, 5 and 15 minutes; imbalance ratio; trade count; share of the game's volume so far |
| 5-lite Regime | realized volatility over the last 5 and 15 minutes relative to the B1b scale; recent maximum move |

**Models.** *Mean:* ridge regression of the future change on the layer's features (no intercept, penalty fixed at 100 on standardized features), fitted walk-forward by week exactly as in the baselines, compared with "no change". *Scale:* log-linear model of the volatility with the layer's features added to the B1b cells, fitted by minimizing QLIKE, compared with B1b.

**The timing caveat, and the rule that follows.** In the one game checked, the largest price move around each scoring play came **2 to 3 minutes before** the ESPN timestamp (three scoring plays; preliminary, to be measured properly). So ESPN state is *late* relative to the market: by the time a play is stamped, the price has already moved. Consequences, fixed in advance:
1. **State is used exactly as stamped, with no shift.** A shift estimated from prices would make the "state" partly inferred from the price, which is circular, and it could introduce look-ahead.
2. **Study M cannot ask "does the state beat the market to the news"** (the stamps make that impossible); it asks the narrower, honest question: *given the (late) state, does the gap between the market and the state-implied probability predict where the market goes next?* A positive result there means the market converges toward state-based fair value; a null result means it does not.
3. The measured lag distribution (price jump time minus stamp, over all scoring plays) is reported as a diagnostic in the results, never used to tune features.

## 6. Feasibility notes from probing (2026-12-21)

| Item | Result |
|---|---|
| Closing-line history | 2006: 209 of 256 games; 2007 onward nearly complete. About 5,100 games 2006-2025 |
| ESPN plays endpoint | Free, no key. One game returned 180 plays, each with wall-clock time, period, clock, scores, scoring-play flag, and a reference to ESPN's own win probability. About 0.8 MB per game (about 600 MB for 737 games). The first play in the game had no timestamp. Unofficial and could change, so everything fetched is stored locally once |
| Price vs. ESPN stamp | Largest 1-minute move was 2 to 3 minutes before the stamp for all three scoring plays checked (preliminary) |
| Weather, starting QB | Already in the feature table (weather present for about 65% to 78% of games) |

## 7. Statistics (all fixed now)

- **Per-layer test statistic (Study P): the score test on the walk-forward layer score.** For each test game the layer produces an out-of-sample score `s` (how many log-odds it would add to the market, using only earlier seasons' coefficients). We then test, one-sided, whether `s` carries information the market lacks: `z = sum (y - p_market) * s / sqrt(sum p_market (1 - p_market) s^2)`, which is standard normal if the layer adds nothing. We also report `gamma_hat`, the fitted multiplier on `s` (near 1 means the score was well scaled).
- **Per-layer effect size (Study P):** mean over test games of `logloss(market only) - logloss(market + layer)`, with a game-clustered bootstrap interval. Positive means the layer helps. This, not the z-test, is what `delta_min` is compared with.
- **Why the score test and not the log-loss gain as the test (design change, 2026-12-21).** The first draft used a z-test on the mean log-loss gain. The power analysis (Section 11, synthetic outcomes only) showed it was nearly powerless: a small true effect `b` improves log loss by about `b^2` (second-order), while fitting the coefficients costs a fixed overfitting penalty, so effects under about 0.2 to 0.3 log-odds per standard deviation were almost never detected, including effects big enough to matter for trading. The score test is first-order in the effect and has the correct false-positive rate. The first draft is kept in Section 11 for the record.
- **Per-layer statistic (Study M):** percent reduction in squared error vs. "no change" (mean); mean QLIKE difference vs. B1b (scale).
- **Uncertainty:** game-clustered bootstrap, 10,000 resamples, fixed seed; also a week-clustered version as a sensitivity check.
- **Multiple testing:** each study has a **primary family** tested one-sided (only improvement is of interest) with **Holm adjustment at family-wise 5%**.
  - Study P family (6 tests): P1, P2, P3, P4, P5, P6.
  - Study M mean family (6 tests): {2, 3, 2+3} x {5, 15 minutes}.
  - Study M scale family (6 tests): {2, 3, 5-lite} x {5, 15 minutes}.
  - Everything else (control, combined, sensitivities, exploratory, 1-minute) is reported but excluded from the family and labelled as such.
- **Detected** means: the score test is significant after Holm adjustment.
- **Economically relevant** means: detected, and the estimated gain is at least `delta_min`, and a simple cost backtest is positive (below).
- `delta_min`: **0.0005 log loss** for Study P. Reason: a uniform edge of `e` probability points over the market adds about `2 e^2` to log loss gain at a 50% price; the round-trip cost of trading (one tick, 1 cent, plus the taker fee) is about 1.5 cents, and 2 x 0.015^2 = 0.00045. Edges smaller than that cannot pay for themselves if spread across all games. (Selective trading is allowed in the backtest.) For Study M: a 0.5% reduction in squared error.
- **Equivalence reporting.** Because most layers are expected to be null, each result also states "we can rule out gains larger than X" from the upper bound of the interval. A null with a tight bound is a result, not a failure.

**Cost backtest (only for layers that are detected).** Rule: take the side the corrected probability favors only when it differs from the market by more than a threshold chosen on training data; buy at the kickoff price plus one tick, pay the 2026 taker fee formula (fee = shares x rate x p(1-p), rate read from the audit file); report profit per dollar staked with a game-clustered interval. In-game layers use the next-price entry with the same costs. The 1-second order delay means 10-second signals are not tradable; this is stated, not tested.

## 8. Controls that make the machinery trustworthy

| Control | What it should show | Where |
|---|---|---|
| **Placebo layer** (no true effect) | Score test rejects at about its nominal rate (2% to 9% observed at the 5% level; checked in the tests and in Section 11) | Section 11 and tests |
| **Injected effect** (a known true effect added to synthetic outcomes) | Detected at a rate that matches the power curve | Section 11 |
| **Leak control** (a feature equal to the game's result) | A huge gain. Proves the pipeline can see a real signal and that the metric is not blind | Tests |
| **Shuffled-outcome run** (real features, outcomes permuted across games within season) | Detections at about the false-positive rate | Run with the real study |
| **Elo control (C0)** | No gain; a real gain means the offset is wrong somewhere | Study P |
| **Transfer check** | Same sign and similar size on Polymarket as on the closing line for any detected layer | Study P |

## 9. The holdout's role

The forward holdout (games after 2026-12-09) has about 75 games left in the regular season. That is **too few to detect anything**; its job is an integrity check on any layer that passes: a one-shot application of the frozen dev-set model, judged only on whether it badly contradicts the dev result (sign flip, or a loss worse than the market beyond its interval). It is never used to select or tune anything. Its recorded order-book data (spread, depth) is partial (Mac sleep), which is why order-book features are not part of the primary families.

## 10. The decision rule for Stage 2 (written before seeing results)

| Outcome of Stage 1 | Decision |
|---|---|
| At least one layer is **economically relevant** (detected, at least `delta_min`, positive after costs, same sign on transfer) | Proceed to Stage 2 (the MBRL system), using that layer as its information source and the baselines as yardsticks |
| Layers are detected but **not** economically relevant | Write up as "information exists but is smaller than trading costs". Stage 2 is not justified as a trading system; its remaining value would be as a volatility/risk model, and that is a separate decision for you |
| Nothing is detected | Write up as a negative result with tight bounds ("the market is efficient with respect to these layers at this sample size"). No Stage 2 |

## 11. Power analysis (design time: no real outcomes used)

*(Section 11.1 is filled in by `scripts/stage1/power_study_p.py`; 11.2 is arithmetic from the baseline output.)*

### 11.1 Study P: simulation (400 simulated seasons-sets per cell; synthetic outcomes drawn from the real closing-line offsets and real feature values; 3,630 walk-forward test games, 2010-2023)

An effect of `beta` log-odds per standard deviation of one feature is injected into the home-win probability, and the full walk-forward pipeline is run. "Strict" = the Holm first step, 5%/6 = 0.83% (the hardest level any single test faces in a family of 6).

**What the numbers mean in everyday terms.** `beta` = 0.15 shifts a 50% game by about 3.7 percentage points per standard deviation of the feature; 0.065 is about 1.6 points; 0.30 is about 7.5 points. The "true gain" is the log-loss improvement a perfectly known effect would give.

| Injected effect (log-odds per SD) | True log-loss gain | Score test: power at 5% | Score test: power, strict | Draft log-loss-gain test: power, strict |
|---|---|---|---|---|
| 0.00 (no effect) | 0 | 2.5% to 5.0% (false positives) | 0% to 1.3% | 0% |
| 0.06 | about 0.0003 to 0.0004 | 15% to 29% | 4% to 10% | 0% to 1% |
| 0.10 | about 0.0007 to 0.0011 | 41% to 72% | 18% to 47% | 0% to 4% |
| **0.15** | **about 0.0016 to 0.0025** | **79% to 98%** | **56% to 93%** | 5% to 34% |
| **0.20** | **about 0.0028 to 0.0043** | **97.5% to 100%** | **90% to 100%** | 25% to 74% |
| 0.30 | about 0.006 to 0.0095 | 100% | 100% | 87% to 100% |

(Ranges are across the six blocks; per-block tables are in `data/stage1/power_p.csv` and `data/stage1_power.log`.)

**Smallest effect detected with at least 80% power at the strict level**, score test: **0.15 for P3 (QB), P4 (head-to-head), P5 (game type); 0.20 for P1, P2, P6.** In log-loss terms that is a true gain of about **0.0023 to 0.0041**. The draft log-loss-gain test needed 0.30 for every block (true gain 0.006 to 0.0095); this is why the primary statistic was changed (Section 7).

**Size.** The score test falsely flags a layer in 2.5% to 5.0% of no-effect simulations at the 5% level and in 0% to 1.3% at the strict level (the nominal 0.83%), so it is correctly sized, slightly conservative. The fixed penalty barely matters: power at the strict level changes by only a few points between a penalty of 10, 100 and 1,000, so the pre-registered value of 100 stands.

**What this means in plain terms (the honest limit).**
1. **A layer that moves the home-win probability by about 4 percentage points per standard deviation or more will be found.** That is a fairly large effect for pre-game information the market has had all week.
2. **Effects of 1 to 2 points per standard deviation (a true gain near or below `delta_min`, 0.0005) will mostly be missed** (strict-level power is 18% to 47% at beta 0.10 and 4% to 10% at 0.06). The reassuring flip side: effects that small would, even if known perfectly and applied to every game, only just cover a round-trip trading cost of about 1.5 cents. So the zone we cannot see is also close to the zone that cannot be traded profitably across all games. The gap is not zero, though: **selective trading on rare large signals could pay with a smaller average effect, and this study cannot rule that out.** A null result will be reported as "no layer effect larger than about 0.15 to 0.20 log-odds per SD", never as "no effect".
3. The "strict" columns already include the correction for testing six layers at once.

### 11.2 Study M: what the baselines already tell us

At the baselines' sample (430 to 461 test games per cell) the smallest detectable reduction in squared error at 80% power was **0.37% (1 minute), 0.43% (5 minutes), 0.43% (15 minutes)** in-game. Any layer whose true effect on the mean is smaller than about 0.4% of squared error will usually go undetected. For scale (QLIKE), the smallest detectable difference was about 0.006 to 0.007 against B1b. Study M therefore can find only fairly strong effects; a null from it means "no effect larger than about 0.5%", not "no effect".

## 12. Freeze record

*(filled in when you approve the design: the date and a SHA-256 of this file are recorded in `docs/prereg_hashes.txt`)*

## 13. Decisions that are yours

1. **[ANSWERED 2026-12-21: yes, approved for research use. Data downloaded: 737/737 games, 0 failures.]** **Use ESPN's unofficial play-by-play endpoint** (free, no key, but not a documented API; data would be stored locally and used for research only) for Study M's state layer? Without it, Study M tests only trade flow and regime (layers 3 and 5).
2. **[STILL OPEN. The 2026-12-21 reply was a question about what the 4-point figure means; it is the detection threshold, not an edge threshold. Design NOT frozen.]** **Approve `delta_min`, the 5% family-wise level and the primary families above**, or change them. This is the point of no return for the pre-registration.
3. **[ANSWERED 2026-12-21: the recorder stays on; Mac kept on AC power and awake. Coverage to be re-checked on the next slate.]** **The recorder host** (earlier open question): the forward holdout's order-book data stays partial while the Mac sleeps.

## 14. Order of work

1. Your approval and freeze (Section 12).
2. Study P: run the six primary tests, controls, transfer, cost backtest (about a day of compute at most, all local data).
3. Data pulls for Study M (ESPN plays, REST trades) and a timing diagnostic.
4. Study M.
5. Layer-value table, decision per Section 10, written into the plan.
