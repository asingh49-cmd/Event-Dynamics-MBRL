# Stage 1 report: does any information layer beat the NFL moneyline market?

*Final write-up of Stage 1, 2026-12-21. Self-contained; details live in the linked documents. All numbers are from the
737 development games (Polymarket NFL moneyline markets, 2024 to the 2026 week-13 cutoff) and the sportsbook closing line for 2006-2023.*

## 1. Summary

**Finding: no information layer we tested beats the market by more than trading costs.**

- **Pre-game (Study P):** none of six layers (schedule/rest, weather, starting-QB change, head-to-head, game type, team strength and record)
  improves on the sportsbook closing line out of sample (3,630 test games, 2010-2023). The smallest uncorrected p-value is 0.47.
  The study can detect effects of about 4 percentage points per standard deviation of a feature (80% power); anything larger is ruled out.
- **In-game (Study M):** trade flow and a volatility-regime layer show nothing at 5 or 15 minutes. The game-state layer is "detected" at 15 minutes
  by the pre-registered rule (3.7% lower squared error, Holm p = 0.0006), **but a price-only control with no game data does better (5.8%), the state adds
  +0.8 points beyond price (95% interval -0.4 to +1.9), and trading it loses about 1 cent per share after costs.** It is price-level drift in
  logit space, not information.
- **Decision (rule fixed before results):** Stage 2 (the model-based RL trading agent) is **not justified as a trading system**. Recommended next step: a
  small volatility/risk model (`docs/VOLATILITY_MODEL_SCOPE.md`).

## 2. Question and approach

The market price already summarizes what traders know, so the question is incremental: *given the market price, does a layer of
information still improve forecasts?* The price is therefore never fitted: it is the offset (pre-game) or the "no change" benchmark (in-game),
and every layer must improve on it **out of sample**, tested walk-forward (fit on earlier seasons or weeks, score the next), never splitting a game, with
game-clustered bootstrap intervals. The design was written and hashed (`docs/prereg_hashes.txt`) before any layer was tested against outcomes
(`docs/STAGE1_DESIGN.md`).

Scope: moneyline only, regular season only, free data only (nothing was purchased; cap was $10). Live trading was never in scope.

## 3. Data

| Source | Use |
|---|---|
| Polymarket 1-minute price history, 737 resolved markets (archived before the endpoint was retired) | in-game prices, Polymarket kickoff price |
| Polymarket REST trade history (identities dropped) | trade-flow layer |
| nflverse schedule, results, sportsbook closing lines (about 5,100 games 2006-2025) | pre-game layers; the closing line as the pre-game market |
| ESPN play-by-play with wall-clock stamps (737 games; unofficial endpoint, approved for research use) | game-state layer |
| Live recorder (running since mid-December 2026) | forward holdout (about 75 regular-season games remain); **not used** in Stage 1 |

The Polymarket kickoff price is statistically indistinguishable from the sportsbook closing line (log loss 0.6019 vs 0.6025;
difference 0.0007, interval -0.002 to 0.003), which justified testing pre-game layers on the longer closing-line history and checking transfer on Polymarket.

## 4. Study P (pre-game): results

Model per layer: logit P(home win) = market logit + b . features, ridge penalty 100 on b only, features standardized on training seasons only.
Primary test: score test on the walk-forward layer score, one-sided, Holm at 5% across the 6 layers.

| Layer | Log-loss gain over market | 95% interval | Holm p |
|---|---|---|---|
| Schedule | -0.00079 | -0.0020 to +0.0004 | 1.00 |
| Environment | -0.00080 | -0.0015 to -0.0001 | 1.00 |
| Starting QB | -0.00031 | -0.0012 to +0.0005 | 1.00 |
| Head-to-head | -0.00016 | -0.0004 to +0.0001 | 1.00 |
| Game type | -0.00060 | -0.0017 to +0.0005 | 1.00 |
| Strength + record | -0.00126 | -0.0024 to -0.0002 | 1.00 |

Controls: the Elo control shows no gain (as it must); unchanged at penalties 10 and 1,000; no layer significant on the 737 Polymarket games
with the Polymarket price as offset. Break-even gain (`delta_min`) is 0.0005: the upper ends of the intervals are at or below it. Details: `docs/STAGE1_RESULTS_P.md`.

## 5. Study M (in-game): results

Walk-forward by week from 2025 week 1 (about 430 test games, 50,000 rows per horizon). Mean layers are scored by percent reduction in squared error of the
logit change versus "no change"; volatility layers by QLIKE versus the baseline B1b.

| Layer (mean) | 5 min | 15 min |
|---|---|---|
| Game state | 1.6% (Holm p 0.065) | **3.7% (Holm p 0.0006, detected)** |
| Trade flow | -0.05% | -0.10% |
| State + flow | 1.5% (p 0.070) | **3.6% (p 0.0006, detected)** |
| *Post-hoc: price-only control, no game data* | *3.0%* | *5.8%* |
| *Post-hoc: state's increment over price-only* | *+0.3% (-1.2 to +1.8)* | *+0.8% (-0.4 to +1.9, p 0.10)* |

No volatility layer (state, flow, regime) is detected (smallest Holm p 0.46). **Cost backtest** (1 cent spread round trip plus the market's taker fee; entry one minute
after the signal; thresholds chosen on earlier weeks only): trading every origin earns a gross +0.03 to +0.27 cents per share (intervals include zero) and
loses 0.9 to 1.1 cents net; with a pre-chosen threshold no signal ever trades because no threshold was profitable on prior weeks.
Placebo runs (features shuffled within the week) reject 0% to 7% of the time. ESPN stamps often trail the price (median gap about 1 minute, wide spread), so the state layer cannot test "does state
beat the market to the news", only whether the market converges to the state value. Details: `docs/STAGE1_RESULTS_M.md`.

## 6. What this does and does not show

**Shows:** over these samples, with these linear layer definitions, there is no average effect larger than about 4 points per standard deviation pre-game, and no in-game effect larger than about 0.4% of squared error
that is separable from price-level drift. The tightest nulls (trade flow in-game; head-to-head, environment and strength pre-game) also rule out
gains at the break-even level.

**Does not show:** that no edge exists. Effects of 2-4 points pre-game, or small selective edges, are in the blind zone. Not tested at all: injuries beyond the starting QB, EPA-based strength,
standings stakes, order-book depth and imbalance (partial recorder coverage), cross-venue lead/lag (no free sportsbook in-play data), non-linear layer forms,
playoffs, spreads and totals. In-game Polymarket data only covers 2024-2026 (about 430 test games), so the in-game study has little power for small effects.

## 7. Deviations and corrections (all disclosed)

1. **Primary statistic changed at design time** from a z-test on log-loss gain to the score test, because a power simulation on synthetic outcomes showed the first was nearly powerless. No real outcome was used for that decision.
2. **The design's shuffled-outcome control is invalid** for the score test (it destroys the market-outcome link). It was run as written and reported; a parametric control (outcomes drawn from the market's own probability) was added and shows correct size (family-wise 3%).
3. **Post-hoc controls** for Study M (price-only models, gap-only, state-without-gap) were added after seeing the main numbers, to interpret the detection; they are labelled post-hoc and changed no frozen decision.
4. **Backtest details** for Study M were fixed after the main numbers were seen (spec Section 6), as the design required a backtest for any detected layer but did not fully specify it.
5. **Kickoff-minute artifact:** Polymarket wipes the order book at kickoff, making that one minute's price junk; found through a bad baseline score, but the fix was chosen from a structural diagnostic, not by searching for the best-scoring offset.
6. **Design file integrity:** `STAGE1_DESIGN.md` Section 12 was left unedited after the freeze so the recorded hash still verifies.
7. **Observed in hindsight:** "no change in the logit" is a weak benchmark; a price-only model beats it by 3-6%. Any later in-game work should use "no change in probability" or the price-only model as the yardstick.

## 8. Decision

By the rule written before results (`docs/STAGE1_DESIGN.md` Section 10), a layer must be detected, at least as large as `delta_min`, positive after costs and consistent on transfer. Study P detected nothing; Study M's
one detection fails the cost test and is explained by price. Therefore: **Stage 2 as a trading system is not built.** A smaller deliverable is scoped in `docs/VOLATILITY_MODEL_SCOPE.md`.
The forward holdout was never used (it is reserved as an integrity check for any future layer that passes).

## 9. Reproduce

```
.venv/bin/python scripts/stage1/run_study_p.py     # about 20 seconds
.venv/bin/python scripts/stage1/run_study_m.py     # about 4 minutes
.venv/bin/python scripts/stage1/diagnose_m.py      # post-hoc controls
.venv/bin/python scripts/stage1/backtest_m.py      # cost backtest
.venv/bin/python -m pytest tests                   # 75 tests
```
Seeds fixed (20261221). Raw inputs are git-ignored under `data/` (the 737-game price archive cannot be re-downloaded: the free history endpoint was retired).
