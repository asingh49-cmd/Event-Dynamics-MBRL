# Study M: implementation choices (written BEFORE the code and before any result)

`docs/STAGE1_DESIGN.md` (frozen) fixes the question, the layers, the models, the families and the statistics.
It leaves some mechanical details open. They are settled here, now, from structure and from outcome-blind checks, so they
cannot be tuned to results. Nothing below changes a frozen choice; where the design is silent this document is the
record. Any later change to this file goes in its own changelog at the bottom.

## 1. Rows (frozen in the design, restated)

In-game origins only, taken from the baselines' `movement_table` unchanged: 1-minute grid, kickoff minute removed,
origins from kickoff to 195 minutes after kickoff minus the horizon, price in 3% to 97%, origin, target and 10 minutes of
history all directly observed. Horizons 5 and 15 minutes. Target: logit change over the horizon. Walk-forward by week from
2025 week 1, training only on strictly earlier weeks (the baselines' rule). The forward holdout is never loaded.

## 2. Features

All features at origin minute `m` (origin time `T = 60 m` seconds) use only information stamped at or before `T`.

**Layer 2, state (ESPN, used exactly as stamped, no shift).** The state is that after the last play whose wall-clock
stamp is at or before `T` (plays ordered by ESPN sequence number; stamps made monotone with a running maximum;
plays with no stamp are skipped). Before the first stamped play the state is 0-0, 3,600 seconds left, no possession.
- `score_diff` = home minus away points.
- `secs_rem` = seconds left in regulation (overtime: the clock in overtime).
- `poss` = +1 if the home team has the ball, -1 if away, 0 if unknown (ESPN `end.team`, else `start.team`).
- `fp` = `poss` x (100 - yards to the offense's end zone) / 100: positive when the home team is near scoring, negative when the away team is.
- `gap` = logit(Stern probability) minus the market logit at `m`. Stern probability = Phi((lead + mu x tau) / (13.86 x sqrt(tau))),
  tau = max(secs_rem, 1) / 3600, lead = score_diff, mu = expected home margin = the sportsbook closing spread from the
  feature table (`book_spread_home`; positive means the home team is favored, checked: correlation 0.994 with the closing-line logit; if the
  spread is missing, mu = 13.86 x Phi^-1 of the closing-line probability, which is what the model implies). 13.86 is Stern's (1994) published standard deviation of an NFL game margin; it is a constant, not fitted.

Home/away team ids on ESPN are recovered by majority vote over scoring plays (the team credited with a play that raises the home
score is the home team). Games where the vote is not unanimous are counted and reported.

**Layer 3, trade flow (REST trades).** Signed volume in home-token terms: BUY of the home token and SELL of the away token
count `+size`; SELL of the home token and BUY of the away token count `-size`. Window ends at `T - 30 s`.
*Why 30 s:* an outcome-blind alignment check (trade price vs 1-minute grid label, 12 games sampled across the 737, no outcomes
used) found trade prices match the grid label of the NEAREST minute best (mean absolute gap 0.0144, versus 0.0173 for the
floor minute, 0.0183 for the ceiling minute), so the price labelled `m` can already include trades up to about 30 s after
`T`. Cutting the window 30 s early rules out any overlap with the price at the origin.
Features: `sv1`, `sv5`, `sv15` (signed volume over the last 1, 5, 15 minutes), `imb15` = `sv15` / total volume over the last 15
minutes (0 if none), `cnt15` = number of trades in the last 15 minutes, `share15` = 15-minute volume / all volume since kickoff.
Signed volumes are transformed as sign(x) x log(1 + |x|) because single trades of tens of thousands of shares would otherwise
dominate a linear model; `cnt15` is log(1 + count). All features are then standardized on the training rows.

**Layer 5-lite, regime (price only).** From the 1-minute grid up to and including the origin: realized volatility over the last
5 and 15 minutes (root mean square of one-minute logit changes) and the largest absolute one-minute change in the last 15
minutes. Used as `log(x + 0.05)`; the 0.05 floor is far below the in-game one-minute RMS (0.24) and keeps zeros finite. For the
scale model each is made relative to the B1b scale by subtracting `log(sigma_1b)` of the row's cell (fold-specific).

## 3. Models

*Mean.* Ridge regression of the target on the layer's standardized features, no intercept, penalty 100 (as in Study P),
fitted on strictly earlier weeks, compared with "no change" (prediction 0). Layers: **2**, **3**, **2+3** (all features of both).
*Scale.* `log sigma^2 = log sigma_1b^2 + theta . z` where `sigma_1b` is the baseline's cell RMS (fold-fitted as in the baselines) and `z`
the standardized layer features, `theta` fitted by minimizing QLIKE with a ridge penalty of 100 on `theta` (Newton steps; the loss
is convex in `theta`). Layers: **2**, **3**, **5-lite**. Because a signed feature cannot predict the SIZE of a move symmetrically,
the scale models use magnitudes: layer 2: `|score_diff|`, `secs_rem`, `|gap|`, yards to the offense's end zone (0 when unknown),
a possession-known flag; layer 3: `|sv1|`, `|sv5|`, `|sv15|` as log-volume (log(1+|x|)), `|imb15|`, `cnt15`, `share15`; layer 5-lite: the three regime features.

## 4. Statistics

- **Mean statistic:** `1 - sum(se_model) / sum(se_nochange)` over all test rows (percent reduction in squared error).
- **Scale statistic:** mean QLIKE of B1b minus mean QLIKE of the model (positive = the layer helps).
- **Uncertainty and p-values:** game-clustered bootstrap, 10,000 resamples, fixed seed. One-sided p = (1 + number of resamples with the
  statistic at or below 0) / 10,001. Week-clustered intervals as a sensitivity check.
- **Families (Holm, 5%):** mean {2, 3, 2+3} x {5, 15 min}; scale {2, 3, 5-lite} x {5, 15 min}. Everything else (the 1-minute horizon,
  the baseline's own B2, sensitivities) is outside the families.
- **Economically relevant (mean only):** detected, reduction at least 0.5%, positive cost backtest (run only if something is detected).
  Scale results are a risk-model value, not an edge (design Section 10, second row).

## 5. Controls and diagnostics

- **Placebo:** each layer's feature rows are permuted among rows of the same (season, week) (train and test alike), so the features are unrelated to the target while keeping week structure; 50 permutations per layer and horizon. Expect about 5% rejections at the 5% level.
- **Leak control (tests):** a feature equal to the target must give an enormous reduction.
- **Timing diagnostic (not used for tuning):** for every scoring play, the minute of the largest absolute one-minute price move within 10 minutes before to 5 minutes after the ESPN stamp, as jump time minus stamp; reported as a distribution (only plays where that move is at least 0.3 logit).
- **Data checks reported:** games with ESPN data, plays without a stamp, non-unanimous home-team votes, trade-file coverage, rows dropped.

## Changelog
- 2026-12-21: created before any Study M code was written or run.

## 6. Addendum (2026-12-21, after the main Study M numbers were seen): post-hoc controls and the cost backtest

**What happened.** The frozen test detected the state layer at 15 minutes (3.7% lower squared error, Holm p = 0.0006). Before
interpreting it, a control was run that is NOT in the frozen design: a price-only model with no ESPN data. It is labelled post-hoc
everywhere and is used only to interpret the result, never to change a frozen decision. Reason for the control: the market's logit
drifts mechanically toward the favorite even when the probability is a fair bet, as a function of the price level and the volatility
left, so "no change in logit" is not a fair null, and the state gap contains the market price.

**Post-hoc diagnostic sets** (`scripts/stage1/diagnose_m.py`): price-only control (odd polynomials of the market logit alone and times
minutes since kickoff), gap only, state without gap, price-only + L2, price-only + gap, and the INCREMENT of the last two over price-only.

**Cost backtest** (the frozen design requires it for any detected layer; details settled here before it was run):
- *Signal:* predicted logit change `mu`; predicted probability change `dp = p(1-p) mu` (delta method), `p` the market price at the origin.
- *Trade:* if `|dp|` exceeds a threshold, buy the YES token (dp > 0) or the NO token (dp < 0). Entry at the price one minute after the origin
  (a signal at minute t cannot be traded at t), exit at the horizon price (t + h). Both must be directly observed prices.
- *Threshold:* chosen each week from {0, 0.5, 1, 1.5, 2, 3, 4 cents} by maximizing net profit per trade on the OUT-OF-SAMPLE predictions of
  strictly earlier weeks (at least 200 trades); if no threshold has positive net profit, or there is no earlier week, that week does not trade.
- *Costs:* one cent round trip for the spread (median spread in the recorded books is 1 cent) plus the taker fee `rate x p(1-p)` per share
  on entry and on exit, with the rate of that market (0 for the 2024 and 2025 markets, 0 to 0.05 for 2026, from the audit file). Gross (zero-cost) profit is reported too.
- *Reported:* mean profit per share in cents with a game-clustered 95% interval, number of trades, for (a) every eligible origin and
  (b) non-overlapping trades only (after a trade, the same game waits h minutes), the more realistic count.
- *Interpretation rule:* a layer is only economically relevant if net profit per share is positive with the interval above zero; a drift in
  logit space that is not a drift in probability space earns nothing, and this test is what separates the two.
