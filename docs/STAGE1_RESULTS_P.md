# Stage 1, Study P results (pre-game layers)

Run on 2026-12-21 with `scripts/stage1/run_study_p.py`, after the design was frozen
(`docs/prereg_hashes.txt`: SHA-256 `d7f39e3a...68bc`, approved by you; the hash of `STAGE1_DESIGN.md` was re-checked
after the run and still matches). `STAGE1_DESIGN.md` Section 12 was deliberately left unedited so the hash stays
verifiable; the freeze record lives in `prereg_hashes.txt` and here. Raw outputs: `data/stage1/study_p_*.csv`
(git-ignored, reproducible: the whole run takes about 20 seconds).

## Bottom line

**None of the six pre-game layers is detected.** No layer improves on the sportsbook closing line out of sample.
This is the expected result for an efficient market, and the design said it was the likely outcome.
Under the decision rule (design Section 10), Study P alone does not justify Stage 2. The in-game Study M is still to run.

## The primary family (3,630 walk-forward test games, 2010-2023; closing line as offset)

Gain = mean log-loss improvement over the market alone (positive = the layer helped). Intervals are 95%,
game-clustered bootstrap, 10,000 resamples. The sign of `z` points the same way as the gain: a negative `z` means the
layer's out-of-sample score was anti-correlated with outcomes beyond the market.

| Layer | Gain | 95% interval | Score-test z | p (one-sided) | Holm-adjusted p | Detected |
|---|---|---|---|---|---|---|
| P1 schedule | -0.00079 | -0.00199 to +0.00039 | -0.14 | 0.555 | 1.00 | no |
| P2 environment | -0.00080 | -0.00149 to -0.00012 | -1.72 | 0.957 | 1.00 | no |
| P3 starting QB | -0.00031 | -0.00116 to +0.00054 | +0.07 | 0.471 | 1.00 | no |
| P4 head-to-head | -0.00016 | -0.00043 to +0.00010 | -0.92 | 0.821 | 1.00 | no |
| P5 game type | -0.00060 | -0.00169 to +0.00051 | -0.01 | 0.502 | 1.00 | no |
| P6 strength + record | -0.00126 | -0.00237 to -0.00018 | -1.27 | 0.898 | 1.00 | no |

The smallest raw p-value is 0.47; nothing is near the Holm threshold of 0.05/6.

**What the intervals say (equivalence reading).** The upper end of each interval is the largest gain still
compatible with the data. For P2, P4 and P6 it is at most +0.00012, for P1 +0.00039, and for P3 and P5 about +0.0005.
`delta_min` is 0.0005, so we can rule out gains at or above the level that could pay trading costs for every layer
(P3 and P5 sit right at the edge). The negative gains are the cost of estimating coefficients on noise, as expected.
This is a statement about the whole average effect of each layer, not about rare selective situations.

**Reminder of what this can and cannot see** (design Section 11): the score test has about 80% power at 4 points per
standard deviation of a feature. A null does not exclude effects of 2-4 points; it excludes anything larger.

## Reported but outside the family

- **Elo control (C0):** gain -0.00006, z = +0.10. As required, no gain: the closing line already contains team
  strength.
- **All layers combined:** gain -0.00356 (interval -0.00598 to -0.00123), z = -0.79. Fitting 25 coefficients on noise
  costs log loss, as expected.
- **Penalty sensitivity (lambda 10 and 1,000):** no layer detected at either value (smallest p is 0.45).
  The conclusion does not depend on the penalty.
- **Week-clustered intervals** (sensitivity) are in `study_p_results.csv` (`gain_lo_week`, `gain_hi_week`).

## Transfer check (frozen fit on 2006-2023, applied to the 737 Polymarket games)

Only meaningful for a detected layer, and nothing was detected, so this is a consistency check. No layer is
significant with the Polymarket price as the offset either (largest z is +1.50 for P2 environment, gain +0.0007, interval
-0.0004 to +0.0018). The same frozen scores give nearly the same gains with the closing line as offset on those
games (for example P2: +0.00066), which supports using the closing line as a stand-in for the Polymarket price.
The coefficient multipliers `gamma_hat` on 737 games are very noisy (standard errors in the multiples) and should
not be read.

## Controls

| Control | Result |
|---|---|
| Parametric null (ADDED; outcomes drawn from the market's own probability, 200 simulations) | Per-layer false-positive rate 1% to 5.5% (nominal 5%); family-wise (Holm) 3%. The score test has the right size. |
| Shuffled outcomes (as written in the design; outcomes permuted within season, 200 simulations) | **Not a valid null for this test (see below).** Rejects 100% of the time for P3 and P6, 97% for P4. |
| Elo control | passes (no gain) |
| Leak control and placebo/injection | already in the test suite and the Section 11 power study |

**The shuffled-outcome control as written in the design is flawed, and I'm reporting it rather than hiding it.**
The score test asks whether a layer explains outcomes *beyond the market*, and it assumes the market is right on
average. Permuting outcomes across games breaks the link between the market price and the outcome, so the market is
now badly miscalibrated by construction; any feature correlated with the market price (strength, QB changes,
head-to-head) then "explains" the permuted outcome through that correlation. The huge rejection rates for P3, P4 and
P6 (strength-related features) and low rates for P2 and P5 (unrelated to price) are exactly that pattern. It is a
property of the control, not a problem in the real run, where the market link is intact. I added the parametric
null, which keeps the market link and makes the layers truly useless, and it behaves correctly. This is a
deviation from the frozen design: the shuffled control was run as written and its outcome is shown above; the
parametric control was added and is labelled as an addition. It does not change any conclusion, since nothing was detected.

## Honest caveats

- Study P tested the six layers in the frozen form only (linear, ridge, one score per layer). A non-linear or
  interacting form was not tested and the design lists it as out of scope.
- The offset is the closing line. It is the strongest version of "the market", so these nulls are demanding.
- Not tested (the design says "not tested", never "no value"): injuries beyond the starting QB, EPA-based
  strength, standings stakes.
- No cost backtest was run because it is defined only for detected layers.
