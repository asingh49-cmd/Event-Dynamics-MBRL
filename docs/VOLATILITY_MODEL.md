# In-game volatility model: results

Run 2026-12-22 on the 737 development games, exactly as specified in `docs/VOLATILITY_MODEL_SCOPE.md` (approved 2026-12-22; hash in `docs/prereg_hashes.txt`).
Code: `scripts/volatility/vol_model.py`, `run_vol_eval.py`; post-hoc `diagnose_vol.py`. 10 tests in `tests/test_vol_model.py` (three deliberate bugs were caught:
training on the test week, Gaussian quantiles in V1, a V0 that ignores the price level). Outputs: `data/volatility/` (git-ignored, reproducible; about 5 minutes).
The forward holdout was **not** touched (see Section 5).

## 1. Bottom line

- **Built:** a forecaster of the distribution of the next 5- and 15-minute price change, in logit and probability units. The selected model is **V2** (smooth log-variance in game time and price level, empirical tail quantiles).
- **It clearly beats the existing baseline B1b** on the volatility-forecast loss: QLIKE better by **0.038 at 5 minutes (95% interval 0.029 to 0.046) and 0.037 at 15 minutes (0.025 to 0.048)**, more than five times the smallest detectable difference (0.007).
- **Overall interval coverage is on target** (80/90/95% intervals contain 79.5/89.8/95.1% of 5-minute outcomes and 79.2/89.6/94.8% of 15-minute outcomes).
- **But two of the four pre-declared success criteria are not met**, so by the rule I wrote in advance this is a measured gap and I stop and ask before building V3: (1) coverage by game-phase and price-level cell misses by more than 5 points in 6 of 108 cell checks, all in the 120-180 minutes after kickoff, and (4) the risk-sizing ratio falls below 0.85 in the 150-180 minute bucket.

## 2. Results (walk-forward from 2025 week 1: 51,069 rows / 431 games at 5 min; 50,135 rows / 430 games at 15 min)

| Model | Horizon | QLIKE (lower is better) | Pinball loss | Coverage 80 / 90 / 95% |
|---|---|---|---|---|
| V0 (baseline B1b, Gaussian) | 5 min | -0.8839 | 0.0857 | 82.1 / 89.9 / 94.2 |
| V1 (+ empirical tail quantiles) | 5 min | -0.8839 | 0.0855 | 79.3 / 89.7 / 95.1 |
| **V2 (smooth scale + empirical tails)** | 5 min | **-0.9217** | **0.0846** | 79.5 / 89.8 / 95.1 |
| V0 | 15 min | 0.2936 | 0.1520 | 78.6 / 89.0 / 94.5 |
| V1 | 15 min | 0.2936 | 0.1520 | 79.1 / 89.6 / 94.9 |
| **V2** | 15 min | **0.2569** | **0.1502** | 79.2 / 89.6 / 94.8 |

Paired improvement of V2 over V0 (game-clustered 95% interval): QLIKE +0.0378 (0.0291 to 0.0463) at 5 minutes and +0.0367 (0.0249 to 0.0483) at 15 minutes;
pinball +0.0012 and +0.0019 logit units (small in absolute terms, intervals above zero). V1 over V0 changes calibration at the 80% level but its
pinball gain (+0.0002 and 0.0000) is far below the 0.007 bar, so V1 did not earn its place on its own; V2 did, on QLIKE.
Coverage is stable across both seasons and does not deteriorate just after scoring plays (80% intervals contain 80.6% / 79.7% within 10 minutes of a stamped score, 5 / 15 minutes).

## 3. The pre-declared criteria

| Criterion | 5 min | 15 min |
|---|---|---|
| 1a. Overall coverage within 2 points of nominal | **met** | **met** |
| 1b. Every (bucket, level) cell with at least 500 rows within 5 points | **not met**: 1 of 54 cell checks fails | **not met**: 5 of 54 fail |
| 2. QLIKE and pinball no worse than the baseline | **met** | **met** |
| 3. (selection rule) V2 beats V1 by at least 0.007 with an interval excluding zero | met on QLIKE (+0.038) | met on QLIKE (+0.037) |
| 4. Risk-sizing ratio between 0.85 and 1.15 in every bucket with at least 500 rows | **not met**: bucket 150-180 min is 0.83 | **not met**: bucket 150-180 min is 0.77 |

**The six failing cells** (every interval excludes the nominal level, so they are real misses, not noise): five in the 150-180 minute bucket and one in the 120-150 minute bucket (at 15 minutes).
For example, at 15 minutes, 150-180 minutes into a game, with a lopsided price (above 82% or below 18%), the 80% interval contains 89.8% of outcomes (too wide), and for a moderate price (62%-82%) only 72.4% (too narrow).

**Risk-sizing check.** A unit position sized by 1/(predicted probability spread) should carry constant risk in every game phase. With constant sizing the realized risk per phase drifts from 0.66 to 2.8 times the average;
with the model it is held to 0.89-1.00 in the first 150 minutes and 0.83 / 0.77 (5 / 15 min) in the 150-180 minute bucket. So the model removes most of the drift but not all of it in the last hour.

## 4. Why the late-game gap exists (post-hoc diagnostic, not part of the criteria)

I tested two explanations (`scripts/volatility/diagnose_vol.py`): that my delta-method conversion to probability units is the culprit, or that the scale forecast itself is off.
- **The scale forecast is fine on average.** In logit units the RMS of the standardized change is 0.98 to 1.05 in every bucket, at both horizons.
- **It is not the delta method.** An exact conversion (integrating the logistic curve over a Gaussian move) gives ratios no better (0.75 to 0.82 in the last bucket).
- **The likely cause is shape, not scale.** Late in a game the same price can be a decided game (nothing moves) or a close one (everything moves): the logit changes are a mixture, far from Gaussian, and the price saturates near 0 and 1, so the
  probability-space spread implied by a single Gaussian scale is too wide. This is consistent with the cell misses (too wide for lopsided prices, too narrow for moderate ones).
  I have **not** tested this explanation directly; it is a hypothesis consistent with the numbers.

## 5. Using it

`vol_model.predict_distribution(model, minutes_since_kickoff, market_logit)` returns the quantiles of the next change and the implied price quantiles. Examples from the saved V2 models (`data/volatility/final_model_h*.pkl`):

| Situation | 5-minute 80% range | 15-minute 80% range |
|---|---|---|
| 30 min in, price 60% | 52% to 67% | 45% to 74% |
| 100 min in, price 70% | 62% to 77% | 52% to 84% |
| 160 min in, price 85% | 67% to 94% | 35% to 98% |

(Late-game ranges are wide and, per Section 3, less reliable.) **Do not read these as trading signals**: they say how far the price may move, not where. The forward-holdout one-shot check is
**held back** until the model is final: running it now and then changing the model would waste it (about 75-100 games, an integrity check only).

## 6. Decision needed (the V3 gate)

The scope said V3 (Student-t or mixture head, regime flag) is built only if V0-V2 leave a measured gap, and you asked that I come back and ask first. This is that gap. Options, with my recommendation:
1. **Stop here and report V2 as is** (calibrated overall and through the first 150 minutes; known to be less reliable in the last hour). Cheapest, and honest about the limit.
2. **Allow a targeted V3 aimed at the late game only** (recommended if you want to close the gap): a two-component mixture (decided / still-live game) for the final hour, defined now, tested on the same walk-forward and criteria. The mixture needs some signal of whether the game is decided; Stage 1 found score/clock state added little overall but this is exactly where it should matter, so it is a fair, narrow test.
3. **Relax criterion 4** to what the model can reach. I advise against this: moving the goalposts after seeing the result.

Limits: 2025-2026 test sample only (about 430 games), heavily overlapping rows (judged by game-clustered intervals), Polymarket NFL moneylines only, and the late-game cells are the thinnest.

## 7. V3 result (the narrow late-game mixture; spec Section 11, approved option 2)

**Verdict, by the rule written in advance: V3 does not earn its place over V2. V2 stays as the final model, and no other model is tried.**

What V3 is: from 120 minutes after kickoff, a two-part "decided / live" mixture whose live-probability depends on how safe the lead is (score and clock from ESPN, as stamped), the price level and game time; V2 everywhere else.
A first run produced NaN forecasts and a degenerate fit (a component collapsing onto exactly-zero price changes); I added a floor of 0.1 on the component scales and discarded that run (logged in the scope doc, Section 11 changelog). The numbers below are from the corrected rerun.

Late-game rows (origins at least 120 minutes after kickoff), improvement of V3 over V2 (positive = V3 better; game-clustered 95% interval; bar for "earns its place": at least +0.007 with an interval above zero):

| Horizon | QLIKE | Pinball | Earns its place? |
|---|---|---|---|
| 5 min | -0.0103 (-0.031 to +0.009) | -0.0006 (-0.0016 to +0.0003) | no: no gain |
| 15 min | **-0.0316 (-0.069 to -0.004)** | **-0.0027 (-0.0048 to -0.0009)** | no: **V3 is significantly worse** |

The control V3p (same mixture, no game state) is indistinguishable from V3 at 5 minutes (V3 minus V3p: -0.006, interval -0.025 to +0.012) and better than V3 at 15 minutes (V3 worse by 0.029). **So the game state, the thing V3 was built to exploit, does not help.**

Criteria for V3 on the full sample:

| | 5 min | 15 min |
|---|---|---|
| 1a overall coverage | met | met |
| 1b cells within 5 points | **met** (0 of 54 fail; worst 4.5 points) | not met (6 of 54 fail, worst 10.2 points; V2: 5 fail) |
| 2 no worse than baseline | met | met |
| 4 sizing ratio 0.85 to 1.15 | **met** (late buckets 0.91 / 0.87 / 0.97) | not met (150-180 min bucket 0.81; V2: 0.77) |

**An honest note on the 5-minute result.** V3 passes all four criteria at 5 minutes while V2 fails two, so it looks like a win on calibration. I am not adopting it, because the pre-declared selection rule also requires that it improve the loss, and it does not: V3's QLIKE is slightly worse than V2's, and the no-state control gets nearly the same calibration. The calibration shift at 5 minutes is small (worst cell 4.5 points versus V2's 6.9) and
fragile (one cell of one horizon). Adopting a model because it clears a threshold it barely meets, when it fails the rule that governs adoption, would be moving the goalposts.

**What this says about the earlier explanation.** In Section 4 I hypothesized that the late-game miscalibration comes from a mixture of decided and live games. A mixture whose weights depend on the lead did not fix it, and
using the lead gave nothing beyond price level and game time. The hypothesis is therefore **not supported** (not refuted either: a different signal of "decided", such as a market-implied one, or ESPN's lag, may matter, but I have not tested that and no further model is part of the approved scope).

**Final state of the deliverable.** V2, with the known limit that interval coverage and risk sizing are less reliable from about 120 minutes after kickoff, mostly at the 15-minute horizon (5 of 54 cell checks off by more than 5 points, all late in the game; sizing ratio 0.77 in the 150-180 minute bucket). Everything else meets the criteria.
Code: `scripts/volatility/run_v3_eval.py`; tables `data/volatility/v3_*.csv`; 18 tests in total in `tests/test_vol_model.py` (V3 mutation checks: state ignored, wrong region, wrong quantile inversion, missing floor, all caught after one vacuous test was fixed).
The forward holdout is still unused: V2 needs only prices, so the one-shot integrity check can be run when you confirm V2 as final.

## 8. Forward-holdout check (V2 confirmed final by you on 2026-12-22; protocol in the scope doc, Section 12, written before the holdout was loaded)

**One shot, run once.** The saved development-fitted V2 (no refit) applied to the 30 finalized forward-holdout games (kickoffs 2026-12-13 to 2026-12-20): 2,153 origins at 5 minutes and 2,090 at 15 minutes.
Judged only on whether it badly contradicts the development result.

| | 5 min | 15 min | Development test (for comparison) |
|---|---|---|---|
| Coverage, 80% interval | 80.4% (76.4 to 83.8) | 77.4% (70.6 to 83.7) | 79.5% / 79.2% |
| Coverage, 90% interval | 90.3% (87.7 to 92.8) | 89.5% (85.4 to 93.0) | 89.8% / 89.6% |
| Coverage, 95% interval | 95.2% (93.2 to 96.9) | 95.1% (91.9 to 97.6) | 95.1% / 94.8% |
| QLIKE, V2 better than V0 by | +0.054 (0.003 to 0.128) | +0.074 (0.010 to 0.159) | +0.038 / +0.037 |
| Risk-sizing ratio (target 1.0) | 0.96 (0.88 to 1.07) | 0.93 (0.82 to 1.05) | 0.93-1.00 first 150 min |

**No contradiction found, on all three pre-declared tests.** Coverage is within the nominal level's interval at every level, V2 beats the baseline (interval above zero at both horizons), and the pooled sizing ratio is inside 0.85 to 1.15.

**What this does and does not show.** It is a consistency check on about 30 games, so the intervals are wide (for example 70.6% to 83.7% for the 15-minute 80% interval) and it cannot rule out the late-game limit from Section 3. It is not an independent confirmation of calibration.
The two points that matter: the model did not break on genuinely new games, and its advantage over the baseline held.

**Disclosures.**
- One finalized game (`nfl-min-ne-2026-12-11`) was excluded because it has no registry entry and therefore no verified kickoff time (the schedule file has no game on that date). The decision was made before the result was computed. The first attempt of the script crashed on that missing entry before producing any number.
- The holdout games have fewer eligible origins per game (about 70 versus about 118 in development), probably because the after-game history from the new endpoint has more gaps (it was already seen to match the old endpoint exactly in only about 80% of minutes). I did not investigate further.
- These 30 games are now used. They must not be used to change the model; games recorded from now on form a fresh holdout.

