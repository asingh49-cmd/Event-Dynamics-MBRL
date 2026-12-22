# Scope: the small version (in-game volatility and risk model)

*Spec written before any code. Status: proposal, waiting for your approval. Nothing here is built.*

## 1. What it is, and what it is not

**Goal.** A documented, validated forecaster of how far the Polymarket NFL moneyline price is likely to move in the next 5 and 15 minutes during a
game, with calibrated uncertainty bands. **Not a trading signal:** it predicts size of moves, not direction (Stage 1 found no direction signal beyond price).

**Why this and not Stage 2.** Stage 1 found no tradable edge, so a trading agent has nothing to exploit. Volatility is the one thing the baselines showed is
very predictable (learned in-game volatility improves QLIKE by 0.59 to 0.68 over a constant forecast), and it is useful without direction: sizing, limits, quote widths.

## 2. What already exists and what Stage 1 told us

| Fact | Source |
|---|---|
| Baseline **B1b**: RMS of the logit change per (phase, 30-minute in-game bucket, price-level bucket), cells with at least 500 rows, walk-forward by week | `docs/BASELINES.md` |
| Learned volatility vs constant: QLIKE gain 0.59 to 0.68 in-game; price level adds only about 0.01 in-game | BASELINES Section 9.3 |
| Adding game state, trade flow or recent-volatility features to B1b did **not** significantly improve it (state +0.025 / +0.037 QLIKE with intervals spanning zero; flow and regime about 0) | `docs/STAGE1_RESULTS_M.md` |
| Smallest QLIKE difference the data can detect: about 0.006 to 0.007 | design Section 11.2 |
| In-game 5-/15-minute change RMS: 0.55 / 0.95 logit; the forecast is on the **logit**, quantiles transform exactly to probability units | BASELINES |

So the open room is **not** more features, which showed nothing. It is (a) the **shape** of the distribution (heavy tails from touchdowns and turnovers; B1b only gives an RMS),
(b) **calibration** of the intervals (never checked), and (c) smoother dependence on game time than 30-minute buckets.

## 3. What it would produce

1. `predict_distribution(minutes_since_kickoff, market_logit, horizon)` returning quantiles (5, 10, 25, 50, 75, 90, 95%) of the next-h-minute change, in logit and probability units.
2. A **calibration report**: do 80/90/95% intervals contain the realized move 80/90/95% of the time, overall and by game phase and price level?
3. A **risk-sizing check**: scale a unit position by 1 / predicted spread; the realized dollar risk per position should be flat across game phases (it is not with constant sizing). This is a variance-stabilization check, **no profit claim**.
4. A short results document and tests.

## 4. Models, in order (stop as soon as the criteria are met)

| ID | Model | Why |
|---|---|---|
| V0 | B1b as is, Gaussian intervals | The existing baseline made into a distribution; the yardstick |
| V1 | B1b scale x **empirical quantiles of the standardized changes** from training weeks | Captures heavy tails with no new parameters |
| V2 | Smooth scale in game time (spline in minutes since kickoff and price level instead of buckets), still V1's empirical quantiles | Removes bucket-edge artifacts |
| V3 (only if V0 to V2 leave a measured gap) | Student-t or mixture head, regime flag (HMM/BOCPD on standardized changes) | Heavier machinery, only if justified |

The GRU world model, planner and offline-RL parts of the original Stage 2 are **out of scope**.

## 5. Data and evaluation (fixed now)

- Same rows as Study M: in-game origins 0 to 195 minutes after kickoff minus horizon, price 3% to 97%, kickoff minute removed, horizons 5 and 15 (1 minute exploratory only).
- Walk-forward by week from 2025 week 1, training only on strictly earlier weeks; game-clustered bootstrap (10,000 resamples, fixed seed).
- The forward holdout stays unused during development; one-shot check on it at the very end (about 75 games, an integrity check only).
- No new data and no cost. Everything is already local.

## 6. Success criteria (written before any run)

1. **Calibration:** overall coverage of the 80%, 90% and 95% intervals within 2 points of nominal; in every phase x level cell with at least 500 rows, within 5 points.
2. **Sharpness:** QLIKE no worse than B1b; the pinball (quantile) loss no worse than V0.
3. **Any added complexity must earn it:** V(k+1) is kept over V(k) only if the paired QLIKE or pinball improvement is at least 0.007 (the detectable difference) with a bootstrap interval excluding zero.
4. **Risk sizing:** the ratio of realized to predicted spread across the 6 game-time buckets stays between 0.85 and 1.15, versus the constant-size baseline's drift.
5. If V0 and V1 already satisfy 1 to 4, **stop**: nothing heavier is built.

## 7. Deliverables and layout

```
scripts/volatility/vol_model.py     models V0-V2, quantile prediction (every function commented)
scripts/volatility/run_vol_eval.py  walk-forward evaluation, calibration, sizing check
tests/test_vol_model.py             no look-ahead (training weeks strictly earlier), quantile monotonicity,
                                    coverage on simulated data, a deliberately leaky fit is caught
docs/VOLATILITY_MODEL.md            results, written after the run
```

## 8. Risks

- **Overlapping origins:** each game contributes about 130 highly autocorrelated rows per horizon; the bootstrap is by game, and calibration is judged by game-clustered intervals, not row counts.
- **Small sample:** about 430 test games; cell-level calibration can only be judged where the cell has enough rows, and thin cells fall back as in the baselines.
- **Volatility changes in a game that a bucket cannot see** (post-touchdown clustering). The state layer did not significantly help, so this may stay unmodeled; calibration by "just after a scoring play" is reported as a diagnostic.
- **Regime shifts across seasons** (fee changes, market structure in 2026); evaluated by season as well as pooled.
- The result describes Polymarket NFL moneylines 2024-2026 only.

## 9. Decisions for you

1. Approve the scope above (V0 to V2, stop-early rule, no GRU, no planner).
2. Horizons 5 and 15 minutes only (recommended), or add 1 and 30.
3. Whether V3 (regime flag, heavy-tail head) is allowed at all if the criteria are not met, or whether you would rather stop and report the gap.

Effort estimate: about two to three working sessions, no data cost.

## 10. Approval record and implementation details (added 2026-12-22, before any code)

**Approved by you on 2026-12-22** as written; hash of the approved text recorded in `docs/prereg_hashes.txt`. Your answers to Section 9: (1) scope approved;
(2) horizons 5 and 15 minutes only; (3) V3 is **not** built unless I come back and ask: if V0 to V2 miss the criteria I stop and report the gap first.
Details below fill gaps in the scope; none changes a criterion.

- **Quantile levels:** 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5% (the 2.5 and 97.5% levels are needed for the 95% interval; Section 3 listed seven levels). Pinball loss is the mean over all nine.
- **Units for Section 6, criterion 3:** the 0.007 improvement is in each metric's own units (QLIKE in nats per row; pinball in logit units).
- **V0:** B1b's cell RMS (bucket x price level, at least 500 rows, falling back to bucket then phase), re-implemented in the new module and **tested to equal** `baselines.fit_predict_week`. Gaussian quantiles with mean 0.
- **V1:** V0's scale times the empirical quantiles of the standardized changes `delta / sigma` over all training rows (strictly earlier weeks).
- **V2:** log-variance additive in two piecewise-linear ("hat") bases, one in minutes since kickoff (knots every 15 minutes, 0 to 195) and one in `|market logit|` (knots 0, 0.5, 1, 1.5, 2, 3, 4), fitted by minimizing QLIKE (convex; Newton steps, ridge 1e-3 for identifiability; the first level knot dropped). Then V1's empirical-quantile step on its standardized changes.
- **Criterion 4 (sizing check):** for each 30-minute game-time bucket with at least 500 test rows, ratio = root mean square of `dP / sigma_P` where `dP` is the realized probability change and `sigma_P = p (1 - p) sigma` (delta method) at the origin. The constant-size comparison is each bucket's realized RMS of `dP` divided by the all-bucket RMS. The criterion is applied to every bucket with at least 500 rows; thinner buckets are shown.
- **Criterion 1 cells:** the baselines' (bucket, level) cells with at least 500 test rows; judged on the point estimate within 5 points, with the game-clustered interval shown.
- **Final model:** fitted on all 737 development games for the `predict_distribution` function and saved locally under `data/volatility/` (git-ignored). The one-shot forward-holdout check is run only after the evaluation is complete and is reported as an integrity check, not tuned on.

### Changelog
- 2026-12-22: Section 10 added (approval, answers to Section 9, implementation details) before any code was written.
- 2026-12-22: model built and evaluated; results in `docs/VOLATILITY_MODEL.md`. Criteria 1b and 4 not met (late game); stopped at the V3 gate as agreed, waiting for your decision. Quantile levels and criterion-4 details as in Section 10.

## 11. V3: the narrow late-game model (approved by you on 2026-12-22, option 2; written before any V3 code)

**Why.** V2 is calibrated overall but misses the pre-declared criteria 1b and 4 in the late game (`docs/VOLATILITY_MODEL.md`). In logit units its scale is right on
average in every bucket, so the problem is the SHAPE of the distribution: the same price can be a decided game (nothing moves) or a live one (everything moves).

**Region.** Origins 120 or more minutes after kickoff (buckets 4, 5 and 6, which contain all six failing cells). "Final hour" in your request is taken to mean this late part of
the game. Outside the region V3 is exactly V2.

**Model.** Inside the region, the next change is a two-component Gaussian scale mixture with mean zero:
`delta ~ pi N(0, (m_live s)^2) + (1 - pi) N(0, (m_dec s)^2)`, where `s` is V2's scale for that row, `m_live >= m_dec > 0` are two fitted constants, and the probability the game is live is
`pi = sigmoid(w0 + w1 u + w2 |x0| + w3 (rel - 150) / 30)`. Here `u = |score difference| / (13.86 sqrt(secs remaining / 3600))` is the lead measured in standard deviations of the rest of the game (Stern's
scale; the larger it is, the more decided the game), `x0` is the market logit and `rel` minutes since kickoff.
Fitted by maximum likelihood with the EM algorithm (ridge 1.0 on w1 to w3; 200 iterations at most; initial `m_live = 1.3`, `m_dec = 0.5`, `w = 0`) on the training rows of the region. These constants are fixed now and are not tuned.
Quantiles come from inverting the mixture's cumulative distribution (bisection). The scale forecast used for QLIKE is the mixture's standard deviation `s sqrt(pi m_live^2 + (1 - pi) m_dec^2)`.

**State input.** ESPN score and clock exactly as stamped at or before the origin (the same rule and code as Study M; no shift). Games with no ESPN data get no lead information (`u = 0`).

**Control (pre-declared).** V3p: the identical mixture with the state term removed (`w1` fixed at 0), so the "decided or live" probability can use only price level and game time.
If V3p does as well as V3, the improvement is not coming from game state and I will say so.

**Criteria.** The same four criteria as Section 6, on the full test sample. Criterion 3 (V3 earns its place over V2: improvement of at least 0.007 in QLIKE or pinball with a game-clustered interval excluding zero)
is judged **on the region's rows**, because V3 equals V2 everywhere else and a full-sample average would dilute a real late-game gain; the full-sample difference is reported too.
Outcomes: V3 earns its place and passes 1 to 4, so V3 becomes the final model; V3 earns its place but still fails a criterion, so that is reported and I stop and ask again; V3 does not earn its place, so V2 stays.
No other model is tried.

**Holdout.** Still unused. The ESPN play-by-play for the holdout games has not been downloaded (the download was limited to the development games), so a one-shot check of V3 needs your go-ahead for that pull.

### Changelog
- 2026-12-22: Section 11 added (V3 definition, controls, criteria) before any V3 code was written.
- 2026-12-22 (Section 11, numerical safeguard, added after the first V3 run and before any result was adopted): the first V3 evaluation produced NaN scale forecasts at 5 minutes and, at 15 minutes, a degenerate fit (decided component scale 0.0155 of V2's, state coefficient 10.2). Cause: price changes are quantized and some are exactly zero, so an unbounded mixture component shrinks onto them and the likelihood blows up (a known mixture-model singularity). Fix: both component multipliers are floored at **0.1** (one value, chosen on tick-size grounds, no search over alternatives) and mixing probabilities are clipped away from 0 and 1. **I had seen that first run's partial 15-minute numbers (V3 worse than V2, late-row QLIKE -0.023) when I chose the fix; that run is discarded and not used for any decision.** Nothing else in Section 11 changed.
- 2026-12-22: V3 evaluated (`docs/VOLATILITY_MODEL.md` Section 7). It does not earn its place over V2 (5 min: no gain; 15 min: significantly worse), so V2 stays final. No other model is tried. Holdout check pending your confirmation of V2.

## 12. Forward-holdout check: protocol (you confirmed V2 as final on 2026-12-22; written before the holdout was loaded)

**Model under test.** V2 exactly as saved (`data/volatility/final_model_h5.pkl`, `final_model_h15.pkl`, fitted on all 737 development games). **No refitting, no tuning.** The baseline for comparison is V0 fitted on the same development rows.

**Data.** The finalized forward-holdout games from the live recorder (`data/live/final/*`, kickoff on or after 2026-12-09, all finalized games at the time of the run). Home-token 1-minute prices only (rows with 60-second resolution; the 0-second settlement rows are dropped). Same eligibility rules and the same kickoff-minute removal as the development rows (`baselines.movement_table`). Origins and targets are price changes; the game result is not used.

**What is reported** (all with game-clustered 95% intervals; the sample is only about 30 games, so intervals will be wide): coverage of the 80, 90 and 95% intervals; QLIKE of V2 versus V0; the pooled risk-sizing ratio (RMS of dP / sigma_P); and the by-bucket sizing ratios (descriptive only).

**What counts as "badly contradicts the development result"** (the only question this check answers):
1. coverage at any level more than 5 points away from nominal **and** the interval excludes the nominal level; or
2. V2 worse than V0 on QLIKE with the interval excluding zero; or
3. the pooled sizing ratio outside 0.85 to 1.15 **and** the interval excluding the range.
Failing none of these means "no contradiction found", which with this sample size is weak evidence, and the document will say so. Contradiction triggers a report and a question to you, **not** a model change.

**One shot.** The check is run once and its output written once. A rerun is allowed only to fix a data-handling bug found without reference to the result, and would be disclosed.
- 2026-12-22: Section 12 (holdout protocol) written before the holdout was loaded; check run once on 30 games: no contradiction (`docs/VOLATILITY_MODEL.md` Section 8). V2 final.
