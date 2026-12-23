# Event-Dynamics-MBRL

**Can anything beat the market on NFL moneyline prediction markets?** I tested it properly, and the answer was no. This repo has the evidence, the code, and a volatility model I built from what I learned.

The project began as a plan for a model-based RL trading agent on Polymarket NFL games. It was built as two stages with a gate between them: first measure whether any information layer predicts price or outcomes *beyond the market*; build the agent only if one does. None did, so the gate stayed shut.

## What I found

| Question | Answer |
|---|---|
| Do pre-game layers (rest, weather, starting-QB change, head-to-head, game type, team strength) improve on the sportsbook closing line? | **No.** 3,630 out-of-sample games, six layers, nothing close (smallest p = 0.47). Rules out effects above about 4 points per standard deviation. |
| Does in-game trade flow or a volatility regime predict the next 5 to 15 minutes? | **No.** |
| Does game state (score, clock, possession) predict where the price goes? | **Detected, but not real.** It cut error by 3.7% at 15 minutes, yet a price-only model with no game data cut it by 5.8%. Trading it earns at most 0.3 cents a share against 1 cent of cost. |
| Is a trading agent justified? | **No** (decision rule fixed before looking). |
| What *is* predictable? | **How much** the price moves, not which way. The resulting volatility model beats the baseline forecast, is calibrated overall, and held up on 30 unseen games. |

The detected-but-fake state result is the instructive one. The standard "no change in logit" benchmark is easy to beat: a fair-bet price drifts mechanically toward the favorite, and the state variable carries the price level. The pre-registered test passed; the control I added afterward explained it away.

## The volatility model

Not a neural network. It is a small, deliberately simple distributional model, because about 430 test games of heavily overlapping minute-by-minute rows cannot support anything bigger. It forecasts the next 5- or 15-minute change in the market's logit price as a full distribution, in three pieces:

- **Scale:** log-variance is a smooth, piecewise-linear function of minutes since kickoff and the price level, fitted by minimizing QLIKE (the standard volatility-forecast loss). This replaces the baseline's coarse 30-minute buckets.
- **Shape:** the empirical quantiles of the standardized moves from earlier weeks, which captures the fat tails from touchdowns and turnovers without assuming a distribution.
- **Output:** nine quantiles from 2.5% to 97.5%, converted exactly to price ranges. For example, 100 minutes in at a 70% price, the 5-minute 80% range is 62% to 77%.

It was built as a ladder: the baseline (V0), then empirical tails (V1), then the smooth scale (V2). A rung is kept only if it beats the one below by a margin fixed in advance, and the ladder stops once the calibration criteria pass. A late-game "decided or live" mixture (V3) was tried and rejected because it did no better. In evaluation it was refit week by week on strictly earlier data. It predicts the size of moves, not their direction, so it is a risk and sizing tool, not a trading signal. Spec: [`docs/VOLATILITY_MODEL_SCOPE.md`](docs/VOLATILITY_MODEL_SCOPE.md).

## Why trust it

- **Pre-registered.** The Stage 1 design was written and hashed (`docs/prereg_hashes.txt`) before any layer touched an outcome.
- **Walk-forward only, clustered bootstrap.** Every score is out of sample, fits use strictly earlier seasons or weeks, and resampling is by whole game.
- **Controls that can fail.** Leak checks, placebos, and mutation tests (the tests deliberately break the code and confirm they catch it). 93 tests.
- **A real holdout.** Games recorded live after the design was frozen, used once, protocol written first.
- **Mistakes are written down.** Wrong first statistic, a flawed control, a discarded run: all disclosed in the docs, not smoothed over.

## Read this first

- [`docs/STAGE1_REPORT.md`](docs/STAGE1_REPORT.md): the Stage 1 write-up, self-contained.
- [`docs/VOLATILITY_MODEL.md`](docs/VOLATILITY_MODEL.md): the volatility model, its limits, and the holdout check.
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md): the plan, every decision and a changelog of every change.

Also in `docs/`: `DATA_AUDIT.md`, `BASELINES.md`, `NFL_FEATURES.md`, `STAGE1_DESIGN.md`, `STAGE1_RESULTS_P.md`, `STAGE1_RESULTS_M.md`, `STUDY_M_IMPLEMENTATION.md`, `VOLATILITY_MODEL_SCOPE.md`, `LIVE_RECORDER.md`.

## Layout

```
scripts/data_audit, archive, nfl_features   what the data contains; 1-minute price archive; leakage-tested NFL features
scripts/recorder                            live WebSocket recorder (order book, trades) for the forward holdout
scripts/baselines                           outcome and price-movement baselines
scripts/stage1                              the pre-registered study, controls, cost backtest
scripts/volatility                          distributional volatility model and its evaluation
docs/  tests/                               specs written before code; results; 93 tests
```

## Run it

Python 3.9+; needs `requests pandas numpy pytest websockets`.

```
python3 -m venv .venv && .venv/bin/pip install requests pandas numpy pytest websockets
.venv/bin/python -m pytest tests -q                         # leakage and correctness tests
.venv/bin/python scripts/stage1/run_study_p.py              # pre-game study (about 20 s)
.venv/bin/python scripts/stage1/run_study_m.py              # in-game study (about 4 min)
.venv/bin/python scripts/volatility/run_vol_eval.py         # volatility model (about 5 min)
bash scripts/recorder/run_recorder.sh                       # live recorder (keep the machine awake)
```

Data lives in `data/` and is git-ignored. The 1-minute price archive behind the in-game results (737 games) cannot be re-downloaded because Polymarket retired the free history endpoint, so the in-game scripts need that archive on disk. Rebuild what you can with `scripts/data_audit/audit.py`, `scripts/archive/archive_clob_history.py` and `scripts/nfl_features/build_tables.py`.

## Limits

Polymarket NFL moneylines only, 2024 to 2026 (about 430 in-game test games), linear layer models, regular season. Effects of 2 to 4 points per standard deviation are in the blind zone, and several layers were never tested (injuries beyond the starting QB, order-book depth, cross-venue lead-lag). A null here means "nothing larger than this", not "no edge exists". The volatility model is least reliable from about 120 minutes after kickoff. Live trading was never in scope.
