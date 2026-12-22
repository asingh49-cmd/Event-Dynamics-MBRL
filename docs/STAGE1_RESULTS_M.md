# Stage 1, Study M results (in-game movement layers)

Run on 2026-12-21 on the 737 development games (forward holdout never loaded), after the design freeze
(`docs/prereg_hashes.txt`). Spec of every implementation choice, written before the code: `docs/STUDY_M_IMPLEMENTATION.md`.
Code: `scripts/stage1/inplay.py`, `run_study_m.py`; post-hoc work: `diagnose_m.py`, `backtest_m.py`.
Raw outputs: `data/stage1/study_m_*.csv` (git-ignored, reproducible; the main run takes about 4 minutes).

## Bottom line

1. **By the frozen rules, one layer is detected: the game-state layer (L2) at the 15-minute horizon** (and L2+3, which is the same
   thing plus flow). It reduces squared error of the 15-minute logit change by 3.7% (95% interval 2.1% to 5.3%, Holm p = 0.0006).
2. **That detection is not evidence of information beyond the market.** A price-only control (no ESPN data at all) reduces squared
   error by 5.8% at 15 minutes, more than the state layer does. Once price is controlled, the state layer adds +0.8 points
   (interval -0.4 to +1.9, p = 0.10). The reduction is mostly the mechanical drift of a logit toward the favorite.
3. **It does not pay.** Trading the signals with realistic costs loses money; no threshold ever had positive net profit on earlier weeks.
4. **Trade flow and the volatility regime show nothing.** Flow is null in both families; the regime layer is null.
5. **Against the Stage 2 rule (design Section 10): not economically relevant.** Detected, but it fails the cost backtest.
   Together with Study P (nothing detected) the Stage 1 outcome is: **no information layer found that beats the market by more than trading costs.**

## Frozen primary results (walk-forward from 2025 week 1: about 430 test games, about 50,000 rows per horizon)

Mean layers: percent reduction in squared error of the logit change versus "no change" (positive = helps).
Holm-adjusted at 5% within the family of 6.

| Layer | Horizon | Reduction | 95% interval (game-clustered) | Holm p | Detected |
|---|---|---|---|---|---|
| L2 state | 5 min | 1.60% | 0.14% to 3.05% | 0.065 | no |
| L3 flow | 5 min | -0.05% | -0.13% to 0.02% | 1.00 | no |
| L2+3 | 5 min | 1.51% | 0.03% to 2.98% | 0.070 | no |
| **L2 state** | **15 min** | **3.70%** | **2.14% to 5.26%** | **0.0006** | **yes** |
| L3 flow | 15 min | -0.10% | -0.31% to 0.11% | 1.00 | no |
| **L2+3** | **15 min** | **3.59%** | **1.99% to 5.19%** | **0.0006** | **yes** |

Scale layers (volatility): QLIKE improvement over the baseline B1b (positive = helps); none detected (smallest Holm p = 0.46).
L2 state 5 min +0.025 (-0.024 to +0.087); 15 min +0.037 (-0.011 to +0.098). L3 flow: -0.004 and +0.001. L5 regime: -0.005 and -0.001.
Week-clustered intervals give the same conclusions (`study_m_results_weekclustered.csv`). Placebo (features shuffled within the week,
30 runs per layer and horizon): 0% to 7% rejections at the 5% level, mean effect about 0, so the machinery does not manufacture detections.

## Why the detection is not what it looks like (post-hoc controls, labelled as such)

The frozen comparison is "no change in the logit". That is not a fair null: even if the *probability* is a fair bet, the logit drifts
toward the favorite, by an amount that depends on the price level and the remaining volatility. The state gap contains the market price, so
the layer can pick this drift up. These controls are NOT in the frozen design; they only interpret its result.

| Model (same folds, same bootstrap) | 5 min | 15 min |
|---|---|---|
| Price-only control (odd polynomials of the market logit, alone and times minutes since kickoff; no ESPN data) | 3.00% | 5.80% |
| L2 state (frozen) | 1.60% | 3.70% |
| gap only | 1.62% | 2.79% |
| state without the gap | 1.05% | 2.99% |
| price-only + L2 | 3.28% | 6.51% |
| price-only + gap | 3.18% | 6.14% |
| **Increment of price-only + L2 over price-only** | +0.29% (-1.2% to +1.8%, p = 0.35) | +0.76% (-0.4% to +1.9%, p = 0.10) |

The price-only model beats the state layer, and adding the state on top of price adds an amount that cannot be told from zero.
(The gap coefficient is positive: the market moves, on average, toward the Stern value, which is also what mean reversion predicts.
But it is not separable from the price-level effect here.)

## Does it pay? (the design's cost backtest, details in the spec Section 6)

Rule: trade when the predicted probability move exceeds a threshold chosen on earlier weeks only; enter one minute after the signal;
cost = 1 cent spread round trip + the market's taker fee. Profit per share, cents, game-clustered 95% intervals.

| Signal | Horizon | Every origin, no threshold: gross | net | With the pre-chosen threshold |
|---|---|---|---|---|
| L2 state (frozen) | 5 min | +0.03 (-0.09 to +0.14) | -1.14 | no trades: no threshold was profitable on earlier weeks |
| L2+3 (frozen) | 5 min | +0.03 (-0.09 to +0.14) | -1.14 | no trades |
| L2 state (frozen) | 15 min | +0.19 (-0.11 to +0.49) | -0.98 | no trades |
| L2+3 (frozen) | 15 min | +0.27 (-0.03 to +0.57) | -0.90 | no trades |
| price-only control | 15 min | -0.17 | -1.34 | 38 non-overlapping trades in 12 games, net -1.6 (-7.4 to +4.5) |

The gross edge is at most a quarter of a cent per share, with intervals that include zero, against a cost of at least one cent. So the
detected layer cannot pay for itself. This is the check that separates a drift in the logit from a drift in the probability.

## Diagnostics and data checks

- **ESPN timing (diagnostic only).** For 4,194 scoring plays with a clear price jump (at least 0.3 logit): the median gap between the
  price jump and the ESPN stamp is -1 minute (25th to 75th percentile: -5 to +1); the price moved before the stamp in 54% of
  plays and within a minute of it in 39%. So ESPN stamps often lag the market, but the lag is smaller and more variable than the 2-3 minutes
  first seen in three plays. State was used exactly as stamped, with no shift, as frozen.
- **Data.** 702 games (5-minute table) and 701 games (15-minute table) of the 737 have eligible in-game rows (the other 35 have none under the baselines' row rules; I did not break down why); 91,903 and 90,097 rows; 129,000 plays of which 951 had no wall-clock stamp (skipped); every game with rows has trades. The home-team vote
  from scoring plays was not clean in 13 games (2%), which can flip the possession sign in those games only (scores are unaffected).
- **Tests.** 9 tests for the features and models (timing, sign conventions, leakage controls, planted-signal recovery; removing the 30-second
  flow lag is caught) and 2 for the backtest; the full suite is 75 tests.

## What this means, and the limits

- Trade flow, the most plausible "new information" layer, shows nothing at 5 or 15 minutes (a precise null: the 15-minute interval is -0.3% to +0.1%).
  Note that it was defined with a 30-second guard to rule out overlap with the price.
- The state-layer test could never ask whether state beats the market to the news (ESPN stamps are late); it asks whether the
  market converges to the state value, and the answer is "not beyond the price-level effect".
- Power: effects below about 0.4% squared error cannot be seen here (design Section 11.2). The test sample is 2025-2026 only (about 430 games).
- The frozen null "no change in the logit" turned out to be a weak baseline. **A better pre-registered baseline for any Stage 2 work is "no change
  in the probability", or the price-only model above.** I recommend adopting it as the Stage 2 yardstick, and logging that as a change.
- Not tested (as in the design): cross-venue information (Study X), order-book features, injuries beyond the starting QB.
