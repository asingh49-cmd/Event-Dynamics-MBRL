# Event-Dynamics-MBRL
Ensemble World Model for Prediction Markets

NFL moneyline markets on Polymarket: does any information layer predict price movement or outcomes beyond the market, and if so can a model-based RL system use it? Research project; live trading is a possible later expansion.

## Where to read
- `docs/PROJECT_PLAN.md`: goal, design, decisions, build order, glossary and a changelog of every update. **Start here.**
- `docs/DATA_AUDIT.md`: what Polymarket and free NFL data actually contain (coverage, price data, costs, caveats).
- `docs/NFL_FEATURES.md`: the historical NFL feature table (spec, data dictionary, test results).
- `docs/STAGE1_DESIGN.md`: the pre-registered Stage 1 design (which information layers are tested, how, and what would count as a result).
- `docs/STAGE1_RESULTS_P.md`: Study P results (pre-game layers). No layer detected.
- `docs/STUDY_M_IMPLEMENTATION.md` and `docs/STAGE1_RESULTS_M.md`: Study M (in-game layers) spec and results.
- `docs/STAGE1_REPORT.md`: **the Stage 1 write-up (start here for results).** Conclusion: no information layer beats the market after costs.
- `docs/VOLATILITY_MODEL_SCOPE.md` and `docs/VOLATILITY_MODEL.md`: the small in-game volatility/risk model: approved scope and results.
- `docs/BASELINES.md`: the baselines (outcome and price-movement), how they are scored, and their results.
- `docs/LIVE_RECORDER.md`: the live recorder (order book, trades, price series for the forward holdout): design, data layout, how to run and check it.

## Reproduce
```
python3 -m venv .venv && .venv/bin/pip install requests pandas pytest websockets
.venv/bin/python scripts/data_audit/audit.py            # data audit (read-only, public APIs)
.venv/bin/python scripts/archive/archive_clob_history.py  # archive 1-minute price history
.venv/bin/python scripts/nfl_features/build_tables.py      # build NFL feature table
.venv/bin/python -m pytest tests/ -q                       # leakage and correctness tests
bash scripts/recorder/run_recorder.sh                       # live recorder (keep the Mac awake and plugged in)
.venv/bin/python scripts/recorder/record_live.py --status   # is the recorder alive?
.venv/bin/python scripts/recorder/build_price_series.py     # raw messages -> price series (10 s, 1 min, 5 min)
.venv/bin/python scripts/baselines/run_baselines.py         # baselines on the development data (several minutes)
.venv/bin/python scripts/stage1/run_study_p.py              # Stage 1 Study P on the frozen design (about 20 seconds)
.venv/bin/python scripts/stage1/run_study_m.py              # Stage 1 Study M (about 4 minutes)
.venv/bin/python scripts/stage1/diagnose_m.py               # post-hoc price-only control for Study M
.venv/bin/python scripts/stage1/backtest_m.py               # Study M cost backtest
.venv/bin/python scripts/volatility/run_vol_eval.py         # volatility model evaluation (about 5 minutes)
.venv/bin/python scripts/volatility/run_v3_eval.py          # late-game V3 evaluation (about 10 minutes)
.venv/bin/python scripts/volatility/run_vol_holdout.py       # one-shot holdout check of the final model (already used once; do not tune on it)
```
Large data lives in `data/` (git-ignored).
