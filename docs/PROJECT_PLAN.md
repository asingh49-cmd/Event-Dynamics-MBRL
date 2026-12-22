# Project Plan: Event-Dynamics-MBRL

Living reference document. Updated before code is written, so you can always see **what** we are building, **why**, and **what we have decided**.

**Status:** **Stage 1 is complete and negative.** The design was approved and frozen on 2026-12-21; Study P (pre-game) detected nothing; Study M (in-game) detected only price-level drift that does not pay after costs. Final write-up: `docs/STAGE1_REPORT.md`. By the rule fixed in advance, **Stage 2 as a trading system is not justified and is not being built.** The small volatility/risk model was approved, built and evaluated (`docs/VOLATILITY_MODEL.md`): it beats the baseline and is calibrated overall, but misses two criteria in the last game hour; a narrow late-game extension (V3) was tried and did not help, so V2 is the final model; the one-shot forward-holdout check on 30 games found no contradiction. **All planned work is complete.** Recorder still running for the forward holdout (unused so far). Scope is moneyline only. (Last updated: 2026-12-22)

---

## 1. Goal and scope

Polymarket lists binary markets on NFL games (e.g. "Will Team A win?"). The price is a probability between 0 and 1. We want to know:

1. **Is there any information that predicts these prices' future movement or the game outcome better than the market already does?**
2. **If so, can we build a model-based reinforcement learning (MBRL) system that uses it, and evaluate it honestly?**

**Primary deliverable: a research result** (a rigorous, reproducible study with honest uncertainty). **Live trading is a possible later expansion, not a current goal.** What that means in practice:

- We do build: the data recorder, realistic cost assumptions in backtests, and a clean interface between "model" and "policy", so live trading could be added later.
- We do not build now: order execution, account/wallet handling, risk limits for real money, or low-latency infrastructure.
- Because the output is research, a **null result is a valid outcome** and is reported as such.

**Scope (confirmed):**
- **Markets:** **moneyline only.** Spreads were dropped on 2026-12-09 because the audit showed too little spread data (Section 5). Totals (over/under) and player props are also out of scope.
- **Games:** **regular season only** for now. Playoffs are deferred.
- **Budget:** hard cap of **$10** on any paid data. Nothing is purchased without asking you first (Section 8).

## 2. Two-stage structure

| Stage | What it is | Output | Gate to next stage |
|---|---|---|---|
| **Stage 1: Information-layer study** | Measure how much each information layer adds *beyond* the market price | A ranked table of layers with effect sizes and confidence intervals | At least one layer shows out-of-sample edge larger than trading costs at its horizon |
| **Stage 2: MBRL system** | Ensemble world model + planning/policy using only the layers that survived Stage 1 | Backtested (and later paper-traded) policy vs. baselines | n/a |

If Stage 1 finds nothing, we stop before building Stage 2 and write that up.

## 3. Data sources

### Polymarket
- **Gamma API**: market metadata, resolution, event grouping.
*(Verified by the data audit on 2026-12-09. Full details in `docs/DATA_AUDIT.md`.)*
- **Trade-by-trade fills (Data API v2, `/v2/trades`)**: complete (summed sizes equal reported volume in all 169 sampled markets) and available back to 2024. **This is the durable source**; prices can be rebuilt from it at any cadence. The old v1 endpoint has been shut down.
- **CLOB price history**: one point per minute, 98-100% of in-game minutes covered, but it is **not** the last-trade price (it matches the last trade within one tick only 7-11% of the time; exact definition unconfirmed) and 30-44% of its 1-minute changes are zero. The legacy CLOB endpoint still serves 1-minute data back to 2024, but the new v2 endpoint keeps 1-minute data for only about 7 days (5-minute about 60 days, 30-minute about 90 days). **Update 2026-12-12: the legacy path HAS been retired (HTTP 410); the replacement is `data-api.polymarket.com/v2/prices-history`, which keeps 1-minute data about 7 days. Mitigated: the 1-minute history of all 737 resolved regular-season moneyline markets was archived on 2026-12-10** (about 50 MB compressed, in the git-ignored `data/archive/clob_1min/`; see `docs/DATA_AUDIT.md`, Section 13). Games still to be played are covered by the live recorder (step 0b).
- **Order-book history is not available.** To get spread/depth features we must record the WebSocket ourselves, starting now, so we also build a clean forward holdout (rest of the 2026 regular season).
- **Coverage (verified):** regular-season moneyline markets exist for all 272 games in each of 2024 and 2025 and for 224 of 272 so far in 2026 (193 resolved, 31 open). **Spread markets: none in 2024, sparse in 2025 (median 4 lines per game), full ladders in 2026 (median 17 lines per game).** 737 resolved moneyline games in total, 252 of them divisional.

### NFL (free)
- **nflverse** (`nflreadpy` / `nfl_data_py`): play-by-play from 1999, schedules with results and betting lines, weather, injuries, rosters, depth charts, team division/conference assignments.
- Used to: pretrain game dynamics on 20+ seasons, build team-strength, record and matchup features (Section 4), and fine-tune on Polymarket.
- **Known issues:** no clean wall-clock timestamps per play (aligning plays to market ticks is real work); columns such as `wp` come from models fit on all seasons, including our test games, so they are leaky and must not be used as-is. Division realignments (e.g. 2002) mean division membership must be looked up *per season*.

### Data windows (confirmed)

Different parts of the project have access to different amounts of history, so we use two windows plus a forward holdout:

| Window | Years | Used for |
|---|---|---|
| **A: NFL-only history** | Ratings burn-in from 1999; features and pretraining from **2002 onward** (2002 is when the current 8-division structure began, so division and conference flags are consistent) | Team ratings, records, H2H, home/away history, pretraining the game-dynamics part of the model |
| **B: Polymarket window** | Verified by the audit: regular-season **moneyline** markets for 2024 (272 games), 2025 (272) and 2026 to date (193 resolved) |
| **C: Forward holdout** | Remaining 2026 regular-season games (weeks 14-18) that we record live | A final untouched test set, never used for tuning |

Rules:
- **Window B uses Window A's features**, always computed from games strictly before each target game's kickoff.
- Window A data older than Window B is allowed *only* for non-market features. It can never leak market prices because none exist there.
- Records and ratings must account for the NFL's schedule change (17 games since 2021, 16 before) and bye weeks, so "games played" is always an explicit feature.

### Sportsbooks
Free and paid options are laid out in Section 8.

## 4. Information layers (the things Stage 1 tests)

Each layer is added on top of the market price, one at a time and then cumulatively.

| # | Layer | Examples |
|---|---|---|
| 1 | Pregame fundamentals | Sportsbook lines (devigged), injuries, weather, rest days |
| 2 | In-game state | Score, clock, possession, field position, analytic win probability (Stern's Brownian model) |
| 3 | Market microstructure | Volume, order-flow imbalance, spread, recent volatility |
| 4 | Cross-venue | Sportsbook odds vs. Polymarket (lead-lag). Needs sportsbook data (Section 8) |
| 5 | Regime signals | HMM state and BOCPD changepoint probability (on model residuals, Section 9) |
| 6 | **Historical / H2H** | Prior meetings between the two teams, home/away aware (4.6) |
| 7 | **Matchup context** | Conference/divisional game, strength and record of each team, standings stakes (4.7) |
| 8 | ~~Cross-market consistency~~ | **Removed 2026-12-09.** It needs a spread market. It can return if spreads are ever added back (4.8) |

### 4.6 Historical and head-to-head (H2H) layer

**What it is.** How these two specific teams have played each other, and how each performs in its home/away role, built only from games played *before* kickoff.

**Candidate features**
- **Team strength baseline.** The control: H2H only matters if it adds something *after* team strength and home field are accounted for (strength features are defined in 4.7).
- **Home-field advantage.** A league-wide venue term, optionally team-specific. All matchup features are computed from the home team's and away team's perspective separately. **Neutral-site games** (international games, Super Bowl) get a neutral flag instead of a home/away label.
- **H2H residual.** In prior meetings, the actual margin minus the margin the ratings predicted. A persistent positive residual would mean "Team A outperforms expectation against Team B." More meaningful than raw H2H win/loss, which mostly restates team strength.
- **Venue-specific H2H.** The same residual restricted to games where the same team was at home (or away).
- **Recency weighting.** Exponential decay so a 2016 meeting counts far less than last season's.
- **Continuity flags.** Same head coach and starting QB as in the prior meetings. H2H is likely meaningless when both have turned over.
- **Meeting count.** Number of prior meetings in the window (feeds the shrinkage below).
- **Travel/schedule context.** Time-zone change, short week, bye week.
- **Historical market bias (separate hypothesis).** Has the market systematically over- or under-priced a given team or situation (e.g. primetime, popular teams) in past data?

**How we handle its weaknesses**
- **Small samples.** Two teams meet about once a year (twice if divisional). We use **shrinkage** (empirical-Bayes / hierarchical): the H2H effect is pulled strongly toward zero unless the evidence is consistent.
- **Honest prior.** Published sports-analytics work generally finds H2H adds little once team strength and home field are controlled. We treat it as a **hypothesis to test**. A null result is expected and acceptable.
- **No leakage.** Features use only games strictly before the target game's kickoff. Ratings use an expanding window and never see the game being predicted.

### 4.7 Matchup context: conference/divisional status, strength and record

**Game-type flags** (looked up per season, since divisions realign):
- **Divisional game:** both teams in the same division (they play twice a year; high familiarity).
- **Conference game, non-divisional:** same conference (AFC/NFC), different division.
- **Interconference game:** AFC vs. NFC.
- **Game type:** **regular season only for now.** Playoff games are excluded from training and evaluation (stakes, neutral sites and no divisional/home logic for the Super Bowl make them a different problem). We may still record playoff markets live in case we add them later.

**Strength and record of each team, entering the game** (all as of kickoff, never including the game itself):

| Feature | Notes |
|---|---|
| Overall record (W-L-T) and win % | Early-season records are mostly noise (see below) |
| Home record and away record | Role-specific record for the venue in this game |
| Divisional record and conference record | Interacts with the game-type flags above |
| Points for/against, point differential per game | Simple and robust |
| Rating (Elo-style or margin-based) | Main strength measure; includes the rating's uncertainty |
| EPA/play offense and defense (nflverse, prior games only) | More informative than record, still pre-kickoff |
| Strength of schedule so far | Context for the record |
| Recent form (last 3-5 games) | Short window, noisy; tested as an add-on |
| Standings stakes | Seed, clinched/eliminated status, "must-win" proxies; late-season resting of starters is a known effect |
| Rest, bye week, short week | Schedule context |

**Handling early-season noise.** A 1-0 record in week 2 says almost nothing. Ratings start each season from the prior season's rating regressed toward the league mean, and records are used with a weight that grows with games played. Rating uncertainty is passed to the model as a feature.

**How it is tested.** Compare "market + team strength" against "market + team strength + game-type flags + record/standings features", and report the incremental value on out-of-sample loss. Divisional and conference flags are also tested as interactions (e.g. does H2H matter more in divisional games where teams meet twice a year?).

### 4.8 Cross-market consistency (removed)

This layer compared moneyline and spread prices on the same game, since together they imply a margin distribution. **It is removed because the study is moneyline only.** The idea is kept here in case spreads are added back later.

## 5. Market in scope: moneyline only

**Decision (yours, 2026-12-09):** use the moneyline only, because there is not enough spread data. The audit (`docs/DATA_AUDIT.md`) found no spread markets in 2024, almost no in-game spread trading in 2025 (median 10 trades per game), and no exact Polymarket contract for about 26% of games whose sportsbook line is a whole number.

**What the moneyline market is.** One market per game. Its price is the probability that a team wins. It resolves when the game ends, and a tie settles 50-50 (2 ties in the 737 resolved games). All 737 resolved outcomes were checked against nflverse results and match.

**Conventions (decided now so they are fixed before any modeling):**
- **Which price we model:** the **home team's win probability**. The away team's price is approximately its complement (exact in the median minute; up to about 8 cents off in the single worst minute of 25 checked games, so treat the home series as the source of truth). The audit confirmed each market's first-listed outcome can be mapped to home or away using the nflverse schedule.
- **Statistical unit:** one game is one cluster. All resampling and significance tests resample whole games or weeks, never individual ticks.
- **Ties:** excluded from final-outcome label analyses (2 games). Price-based targets are unaffected until the resolution point.
- **Sample available (audit):** 737 resolved regular-season games, of which about 715 have at least 100 in-game trades, and 252 are divisional. 2025-2026 are dense (median 1,100+ in-game trades); 2024 is thinner (median 254).

**Parked: notes if spreads are ever revisited.**
- The standard spread would be the Polymarket line closest to the nflverse closing spread, not the highest-volume line (volume uses hindsight and disagrees with the sportsbook line in 29% of games).
- Polymarket lists only half-point lines; whole-number sportsbook lines have no exact match.
- Spread data exists only for 2025 (sparse, pregame-only in practice) and 2026 (full ladders). The API `line` field is unsigned in 2025, so the sign must be read from the question text.

## 6. Stage 1 method (how we measure a layer's value)

1. **Market as baseline.** Use the market's logit price as a fixed offset, so each layer is fit only on what the market missed.
2. **Targets.**
   - *Final outcome* (home team win or loss): a few hundred labels, so low power. Secondary check.
   - *Future logit price change at horizons*: **1 min, 5 min, 15 min, and to resolution** (primary). 10-30 second horizons are exploratory only (see Section 7: microstructure noise, and not realistically tradable without a fast feed). Many more observations, but clustered by game, so effective sample size is still modest.
3. **Simple models first.** Regularized linear and gradient-boosted models. If a layer only helps a deep network, treat it with suspicion.
4. **Validation.** Walk-forward folds, purged and embargoed by game and week; hyperparameter tuning nested inside the folds; scalers fit per fold.
5. **Significance.** Paired comparison with a game- or week-clustered bootstrap (or Diebold-Mariano). **Power analysis first**, so we know the smallest detectable edge before looking at results.
6. **Multiple testing.** Hypotheses are written down before running. We log how many layer/horizon/model/market-type combinations we tried and report adjusted results.
7. **Tradability.** Compare every effect size against spread and fees at that horizon. Statistical edge smaller than costs is reported as "not tradable".

## 7. Sampling cadence (open question 2, expanded)

**The trade-off.** Finer sampling gives more rows but not proportionally more information.

| Cadence | Rows per live game (~3 h) | Pros | Cons |
|---|---|---|---|
| Tick / per trade | Thousands, irregular | Maximum information | Dominated by bid-ask bounce and 1-cent tick noise; irregular spacing |
| 10 s | ~1,100 | Captures reactions to individual plays | Mostly noise in thin books; hard to link to plays (see below) |
| 1 min | ~180 | Clean enough to model; matches the "reaction to a play or drive" scale | Misses the fastest reactions |
| 5 min | ~36 | Very clean, low noise | Few rows; averages over several plays |
| Event time (one step per play) | ~150-200 | Matches how the game actually evolves; handles timeouts/halftime | Needs accurate play timestamps (we may not have them) |

**Why finer is not automatically better here**
- **Price noise.** Prices move in 1-cent ticks, which are large in logit terms near 0 and 1. Trade-based prices bounce between bid and ask. At 10 s in a thin in-game book, much of the "movement" is this bounce, not information.
- **Alignment error.** nflverse plays do not carry clean wall-clock times, and TV/stream delay varies. Linking a price move to a specific play at sub-minute precision is mostly illusory without a separate timestamped feed (which we'd have to record ourselves going forward).
- **Tradability.** Anything under about a minute is likely competing against faster participants and is not realistic for us to capture.

**Plan: test multiple cadences (confirmed)**
1. **Store raw trades** and recorded book updates, so cadence is a downstream choice and can be changed without re-collecting.
2. **Build one 10 s base grid** (volume-weighted price, forward-filled between trades, with a "stale" indicator and the time since last trade as features). Coarser grids are *derived* from it, so every cadence sees exactly the same underlying data.
3. **Cadences compared:** 10 s, 1 min and 5 min. Event-time (one step per play) is added later only if we get a play-timestamp source we trust.
4. **The cadence comparison experiment** (so the comparison is fair):
   - **Same games, same walk-forward folds, same models** for every cadence.
   - **The prediction target does not change with cadence.** We always predict the same wall-clock horizons (1, 5, 15 min and to resolution). Cadence only changes how finely the *inputs* are sampled. Otherwise a finer cadence would appear to "win" just because it predicts an easier, shorter target.
   - **Metric:** out-of-sample loss per cadence per horizon, with game-clustered confidence intervals, plus the paired difference between cadences.
5. **Avoiding a hidden form of cherry-picking.** Trying several cadences and reporting the best one is a multiple-testing problem. So:
   - **1 min is the primary cadence, declared in advance** from the audit's data-density numbers only (no outcome results were looked at). The headline Stage 1 results use it.
   - **5 min and 10 s are sensitivity checks**, reported in full whether they look better or worse. 5 min matters most for 2024, where 1-min bins are only 62% occupied.
   - If a different cadence is used in Stage 2, it is chosen using training/validation folds only, never the final test data or the forward holdout.
6. **10 s and 30 s horizons** stay exploratory (microstructure noise, and not realistically tradable for us).
7. **Pregame period** is sampled more coarsely (e.g. 5-15 min) since it is far less eventful.

What the comparison tells us: whether information at finer resolution actually improves prediction, or whether it is just noise. A "no benefit below 1 min" finding is itself a useful result.

**Audit evidence (2026-12-09, 40 sampled games per season).** Share of time bins in the 3.25 hours after kickoff that contain at least one trade:

| Market | Median in-game trades | 10 s bins | 1 min bins | 5 min bins |
|---|---|---|---|---|
| Moneyline 2024 | 254 | 21% | 62% | 94% |
| Moneyline 2025 | 1,148 | 51% | 90% | 99.7% |
| Moneyline 2026 | 1,225 | 49% | 88% | 98% |
| *Standard spread 2025 / 2026 (reference only; spreads are out of scope)* | *10 / 121* | *1% / 8%* | *6% / 32%* | *22% / 71%* |

What this settles: **1 min is well supported for moneyline in 2025-26 and marginal in 2024** (62% occupied; the 5 min sensitivity check matters most there), and **10 s is only meaningful for busy games** and stays exploratory. (Spreads would have needed 5 min, which was one of the reasons they were dropped.) Typical moneyline moves are about 0.4-1.0 cents per minute and about 3 cents per 5 minutes; the effective price tick is 1 cent in the mid-range.

**Kickoff-minute artifact (found 2026-12-14):** Polymarket wipes the order book when a game starts, so the quote-like 1-minute price in the minute containing kickoff is junk (see `docs/BASELINES.md`, Section 3); every grid drops that minute.

**Two price sources.** The base grid is built from **trades** (durable, complete). The CLOB 1-minute history is a second, quote-like series available only while the legacy endpoint lives; it is archived and used as a cross-check, not as the sole source.

## 8. Sportsbook data plan (open question 3, expanded)

**What sportsbook data is for**
1. **Pregame prior:** the (devigged) closing line, the best single estimate of a game's pregame probability and margin. Feeds layer 1.
2. **Line movement:** open-to-close movement shows where information entered the market.
3. **Lead-lag test (layer 4):** does Polymarket move after sportsbooks? This needs *timestamped* odds, ideally during the game.

**Tiers**

| Tier | Source | Gives us | Cost | Use |
|---|---|---|---|---|
| 0 | nflverse schedule data (`spread_line`, `total_line`, moneylines) | Closing lines for every game since ~1999 | Free | Pregame prior and team-strength controls. *Verify which book it reflects and how complete it is.* |
| 0 | Free archives of historical closing odds | Closing lines from specific books (e.g. Pinnacle) | Free, quality varies | Cross-check Tier 0. *Verify before trusting.* |
| 1 | Odds-aggregator APIs with historical snapshots (e.g. The Odds API) | Multi-book odds at snapshot intervals, line movement | Paid, modest (*verify current pricing and snapshot frequency*) | Line movement; coarse lead-lag at snapshot resolution |
| 2 | Professional data feeds (e.g. Sportradar, SportsDataIO) | In-game odds and play-level feeds with timestamps | Paid, expensive | Fine-grained lead-lag, play timestamps; mainly relevant for live trading |

**Confirmed decisions (2026-12-09)**
- **Historical data: free sources only** (Tier 0: nflverse closing lines and free archives).
- **Recent and live Polymarket data: Polymarket's public APIs.** These are free to read. *Verify rate limits in the audit.* Note this gives us Polymarket prices, not sportsbook prices. It is the source for the market side of the study, and for the forward recording of games still to be played this season.
- **Budget cap: $10 total** for any paid data, and **nothing is bought without asking you first.** In practice that rules out the professional feeds (Tier 2) and likely most of Tier 1. A very small one-off Tier 1 purchase might fit, but only if the audit shows it would unlock the cross-venue test, and only after your explicit approval.
- **Consequence:** unless a sub-$10 option turns up, layer 4 (cross-venue lead-lag at fine resolution) is not tested. We report that limitation openly and test the other seven layers.

**Original recommendation (kept for reference; the confirmed decisions above take precedence where they differ)**
1. **Start at Tier 0 only.** It is free and covers the pregame prior and team-strength controls, which is enough to build and test layers 1, 6 and 7.
2. **Defer all paid data until after the data audit and the free-layer results.** The audit tells us how many Polymarket games exist, and we only need sportsbook history over *that same window* (1-2 seasons), which keeps any purchase small.
3. **Consider Tier 1 only for the cross-venue layer (4)**, and only if the audit shows Polymarket's in-game price history is dense enough to make a lead-lag test meaningful. Check terms of service and redistribution rules before buying.
4. **Tier 2 is out of scope for the research result.** It becomes relevant only if we pursue live trading.
5. **Forward recording:** from now to the end of the season, we can record a sportsbook feed ourselves alongside the Polymarket recorder, creating a matched dataset for the lead-lag test at low cost, if Tier 1 pricing allows.

**Consequence if we skip paid data:** layer 4 (cross-venue) cannot be tested at fine resolution. The other seven layers are unaffected, and the result is reported with that limitation stated.

## 9. Stage 2 design (only if Stage 1 passes)

> **Stage 1 did not pass (2026-12-21), so this design is on hold.** Retained as a record. Only a reduced volatility/risk model is proposed (`docs/VOLATILITY_MODEL_SCOPE.md`).

- **World model:** ensemble of GRUs predicting next-step change in logit price. Heavy-tailed/mixture output head for jumps (touchdowns, turnovers). Variance depends on time remaining. Possibly an RSSM-style latent so predictions can be multimodal.
- **Drift control:** train on multi-step open-loop rollouts; re-anchor to real observations (receding horizon).
- **Short learned rollouts + rules-based terminal:** learned model for the near term; Stern's Brownian model plus late-game rules (kneel-downs, possessions remaining) for the end of the game.
- **Regime detection:** HMM and BOCPD run on the world model's standardized residuals, so they flag surprises the model cannot explain and not every touchdown. Forward-filtered probabilities only (no smoothing). Used to widen uncertainty or flatten positions.
- **Offline-RL safety:** uncertainty-penalized rewards (MOPO/MOReL style) using ensemble disagreement.
- **Bootstrapping:** (a) ensemble diversity via game-level resampling; (b) backtest confidence intervals via clustered bootstrap. Never resample individual ticks.
- **Policy:** MPC/CEM planning first (simpler), learned policy only if planning shows signal.
- **MDP definition (to be finalized):** state includes game state, market state, inventory and cash; actions are side and size buckets; reward is per-step mark-to-market PnL minus costs.

## 10. Baselines

Martingale/random walk in logit space with learned volatility (the key one); OU/AR in logit space; Stern's Brownian win probability; one-step LightGBM; nflfastR in-game win probability; "market + team strength + home field" (the control for layers 6 and 7); policy baselines (never trade, buy-and-hold, fade-large-moves); model-free offline RL (IQL/CQL).

## 11. Key risks

1. **Tiny data.** A few hundred games vs. many model components. Mitigation: Stage 1 gate, NFL pretraining, simple models first, ablations.
2. **Market efficiency.** The market may already contain every layer. Expect pregame layers (including H2H, records and divisional flags) to add little.
3. **Execution realism.** Spread, depth, latency and adverse selection against faster participants. Backtests assume crossing the spread.
4. **Leakage.** Resolution snaps to 0/1 after the game ends, post-hoc volume filters, leaky `wp` columns, same-week correlation, records or ratings that accidentally include the target game.
5. **Too many hypotheses.** Seven layers x horizons x cadences is still a lot of comparisons. Mitigated by pre-registration and adjustment.
6. **~~Spread data is thin~~ (resolved by scope change).** Spreads were dropped on 2026-12-09, so this no longer limits the study. The remaining sample limit is the moneyline game count (737 resolved games).
7. **Price-history retention (audit).** The convenient 1-minute history is served only through a legacy endpoint that may be retired, and the new endpoint keeps 1-minute data for about a week. **Mitigated for completed games** (archived 2026-12-10). **The legacy endpoint was retired on or before 2026-12-12 (the archive finished just in time).** For future games the live recorder (step 0b) captures the order book itself and pulls the v2 1-minute history after each game closes (must happen within about a week). The archive script no longer works and is kept only as a record.
8. **Non-stationary costs (audit).** No fees in 2024-2025 markets; in 2026 the taker-fee rate changed within the season (0.05, 0, 0.03, 0.05). Any trading-cost analysis must use per-market fee data, and results from the fee-free seasons do not carry over directly.
9. **Access/legal (only if live trading is pursued).** Confirm platform access and fee schedule for your jurisdiction.

## 12. Planned build order

| # | Step | Deliverable | Status |
|---|---|---|---|
| 0 | Data audit | Count of NFL moneyline/standard-spread markets, price granularity, spread-line structure, reconstruction feasibility | **Done 2026-12-09.** Report: `docs/DATA_AUDIT.md` |
| 0a | Archive 1-minute price history | Legacy CLOB 1-minute history for all 737 resolved regular-season moneyline markets, from market creation to 8 hours after kickoff | **Done 2026-12-10.** 14.6 million rows, 0 failures, checksums recorded in `data/archive/clob_1min/manifest.json` |
| 0b | Live recorder | Recorder for the forward holdout: raw WebSocket order-book and trade messages, a replay script that builds the price series at 10 s / 1 min / 5 min, and an automatic after-game pull of trades, 1-minute history and the result | **Built 2026-12-12 and running.** Spec, data layout, operation and results: `docs/LIVE_RECORDER.md`. 19 tests pass. **Needs an always-awake machine** |
| 1 | NFL historical tables | 6,495-row feature table (2002-2026 regular season): Elo ratings, records and form, division/conference flags, rest, head-to-head with home/away split and shrinkage, sportsbook prior columns; 12 leakage and correctness tests | **Done 2026-12-12.** Spec and results: `docs/NFL_FEATURES.md`. EPA, full playoff-clinch logic and travel features deferred |
| 2 | Baselines | Outcome baselines (constant, Elo, sportsbook close, Polymarket at kickoff and earlier) and price-movement baselines (martingale with constant and learned volatility, short-memory linear model), 3 horizons x 2 phases, walk-forward, game-clustered bootstrap | **Done 2026-12-14.** Spec and results: `docs/BASELINES.md`. 15 tests. Development data only; forward holdout untouched |
| 3 | Stage 1 study | Layer-value table with CIs and power analysis | **Done 2026-12-21, negative.** Reports: `docs/STAGE1_REPORT.md` (summary), `STAGE1_RESULTS_P.md`, `STAGE1_RESULTS_M.md` |
| 4 | Go/no-go decision | Written conclusion in this doc | **Done 2026-12-21: no-go for Stage 2 as a trading system** (decision log, Section 13) |
| 5+ | Stage 2 components | Only if gate passes | **Not built** (gate failed). Proposed instead: small volatility/risk model, `docs/VOLATILITY_MODEL_SCOPE.md`, awaiting approval |

### Step 0 spec: the data audit (written before the code; **now completed, see `docs/DATA_AUDIT.md`**)

**Purpose.** Find out what data actually exists before designing anything that depends on it. It answers the "to verify" items scattered through this document.

**What it does (read-only, no trading, no accounts, no money):**
1. Calls Polymarket's public APIs to list NFL **moneyline** and **spread** markets, and for each game identifies the standard spread using the rules in Section 5.
2. For each market, checks whether price history exists and at what granularity, and how many trades exist to rebuild prices from.
3. Counts usable regular-season games per season (usable = both markets present, enough price points during the game, resolved).
4. Checks the nflverse free data: schedule coverage, closing lines present, team/division fields, and whether game start times are reliable.
5. Tests whether Polymarket games can be matched to nflverse games (team names, dates).
6. Checks API rate limits so the recorder can be designed safely.

**What it produces.**
- A short report saved in `docs/` (counts by season, coverage gaps, which spread-selection rule was used, rate limits, anything surprising).
- Small summary tables, not a large data download. The audit does not download full histories.
- Updates to this document: every "to verify" item gets resolved, and the answers go in the decision log.

**What it does not do.** No data modeling, no feature building, no purchases, no authenticated or wallet access. Everything is public, free, and read-only.

**Why this comes first.** The number of usable games sets the statistical power of the whole study (Section 6), and several design choices (cadence, spread rule, whether layer 4 is possible) depend on what the audit finds.

## 13. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-09 | Use logit-space modeling | Probabilities are bounded; logit is unbounded |
| 2026-12-09 | Use GRU-family ensemble with short learned rollouts + rules-based terminal | Compact state; limits compounding drift |
| 2026-12-09 | Run HMM/BOCPD on model residuals, not raw price | Otherwise every scoring play triggers a changepoint |
| 2026-12-09 | Walk-forward validation purged by game/week | Prevent leakage; same-week games are correlated |
| 2026-12-09 | Add Stage 1 information-layer study before MBRL | Cheaper, lower variance, tells us whether Stage 2 is worthwhile |
| 2026-12-09 | Add historical/H2H layer with home/away split, shrinkage, and team-strength control | Test whether matchup history adds value beyond ratings |
| 2026-12-09 | Add conference/divisional flags and team strength/record layer | Familiarity and stakes differ by game type; records need early-season handling |
| 2026-12-09 | Markets in scope: moneyline and spread only | User decision; totals/props deferred |
| 2026-12-09 | Primary goal is a research result; live trading is a later possible expansion | User decision; avoids building execution infrastructure prematurely |
| 2026-12-09 | Store raw trades; 10 s base grid; Stage 1 horizons of 1/5/15 min and to resolution | Noise and alignment limits make finer cadence mostly illusory |
| 2026-12-09 | Start with free sportsbook data (Tier 0); defer paid data until after audit | Keeps cost low; only the cross-venue layer needs paid data |
| 2026-12-09 | Add moneyline/spread consistency layer | Two markets on one game jointly imply a margin distribution |
| 2026-12-09 | Test multiple cadences (10 s, 1 min, 5 min) with 1 min pre-declared as primary; target horizons fixed regardless of cadence | Lets us measure whether fine resolution helps, without cherry-picking or an easier-target artifact |
| 2026-12-09 | Standard (main) spread only; no alternate spreads | User decision; most liquid, has a direct sportsbook counterpart, keeps one market per game |
| 2026-12-09 | Regular season only | User decision; playoffs have different stakes and neutral sites |
| 2026-12-09 | Free sources for historical data; Polymarket public APIs for recent/live market data | User decision; costs nothing |
| 2026-12-09 | $10 hard cap on paid data, nothing purchased without asking | User decision; layer 4 likely untestable at fine resolution |
| 2026-12-09 | Use older NFL seasons (2002+, burn-in from 1999) for non-market features; Polymarket window for market-based tests; forward holdout from live recording | User decision; maximizes data without leaking market information |
| 2026-12-09 | Define the standard spread as the Polymarket line closest to the nflverse closing spread; drop the highest-volume rule | Audit: volume disagrees with the sportsbook line in 29% of games and uses hindsight; closing line is free and covers every game |
| 2026-12-09 | Spread study limited to 2025-2026; in-game spread analysis effectively 2026 only | Audit: no spread markets in 2024; 2025 spreads have a median of 10 in-game trades |
| 2026-12-09 | Primary cadence per market type: 1 min for moneyline, 5 min for standard spread (proposed, set from data density only; confirm in Section 14) | Audit: moneyline 1-min bins 88-90% occupied in 2025-26 but only 32% for spreads in 2026 (5-min: 71%) |
| 2026-12-09 | Price series built from trades (durable); CLOB 1-minute history archived as a secondary series | Audit: trades complete back to 2024; 1-minute history depends on a legacy endpoint and is not last-trade based |
| 2026-12-09 | Treat trading costs as time-varying; read the fee schedule per market | Audit: no fees in 2024-25, taker fee 0 to 0.05 varying within 2026 |
| 2026-12-09 | Read the spread sign from the question text, not the API `line` field | Audit: `line` is unsigned in 2025 and signed in 2026 |
| 2026-12-09 | **Moneyline only; spreads dropped** (supersedes the earlier "moneyline and standard spread" and "standard spread only" decisions and the spread-related audit decisions above) | User decision: not enough spread data (none in 2024, almost no in-game trading in 2025, no exact contract for ~26% of games) |
| 2026-12-09 | Remove the moneyline/spread consistency layer (layer 8) | It requires a spread market |
| 2026-12-09 | Primary cadence: 1 min for all Stage 1 work; 5 min and 10 s as sensitivity checks (supersedes the per-market cadence row above) | With only moneyline, the audit's density numbers support 1 min in 2025-26; 2024 is checked at 5 min |
| 2026-12-09 | Model the home team's win probability; away price is its complement; one game is one cluster; ties excluded from label analyses | Fixes conventions before any modeling so they cannot drift to fit results |
| 2026-12-10 | Archive the legacy 1-minute history for all resolved moneyline games, full market life, home-team token only | User approval; endpoint is legacy and retention is limited. The away series is approximately (not exactly) the complement |
| 2026-12-10 | Treat missing 1-minute points as source gaps: forward-fill downstream and flag as stale | The API omits 2-8 minute stretches in some games (for example about 42 missing minutes in one 3.25-hour game); these minutes are not in the source |
| 2026-12-12 | Build the NFL feature table one calendar date at a time (features first, then that day's results) | No team plays twice on a date and all state is per team, so same-day games cannot influence each other; proven by tests |
| 2026-12-12 | Elo constants fixed from the published method (K 20, home advantage 65, reversion 1/3, expansion 1300) and not tuned; head-to-head half-life 4 years, shrinkage constant 3 | Keeps every constant independent of the Polymarket window and of the outcomes we will test |
| 2026-12-12 | Keep sportsbook closing-line information in separate `book_` columns | Lets a model include or exclude the market prior deliberately; the market is the benchmark to beat |
| 2026-12-12 | Defer EPA/play-by-play strength, full playoff-clinch logic and travel features | Large download and extra complexity; Elo plus points is the baseline strength first |
| 2026-12-12 | Leave Elo's slightly high home-field advantage uncorrected | Observed over-prediction of home wins by about 2-4 points mid-range (2002-2023); correcting it would be tuning, so any change must be fitted on pre-test seasons only |
| 2026-12-12 | The live recorder is also the price series for forward games: it stores raw WebSocket messages, and a replay script derives the series at any cadence | Your decision. Raw storage means a processing mistake can always be fixed later, and the order book (spread, depth) is available only this way |
| 2026-12-12 | Record both outcome tokens of each game, from 4 hours before kickoff until the market closes; derive the home series from the home token | Costs little, lets us verify the home/away mirror, and survives any home/away labelling error |
| 2026-12-12 | Price definition for the recorded series: mid of best bid and best ask on the home token, with last trade, spread and depth kept alongside | Symmetric and robust to a single odd trade; the study can compare mid against last trade |
| 2026-12-12 | Switch after-game 1-minute history to the v2 endpoint (legacy retired, HTTP 410) and drop trader identity from stored trades | The old endpoint is gone; wallet addresses and display names are other people's data we do not need |
| 2026-12-12 | A book snapshot is timestamped with our receive time, not its internal timestamp | The internal time is the last change, possibly hours old for a quiet market; using it would invent rows we never observed |
| 2026-12-14 | **Forward holdout declared: every game after the 2026-12-10 archive** (kickoff on or after 2026-12-09, in practice from the week-14 Thursday game). The development set is the 737 archived games. The loader refuses holdout games, and a test checks it | Declared before any baseline was run, so nothing recorded from now on can have influenced a design choice |
| 2026-12-14 | Baseline conventions fixed in advance: clip prices to 1%-99% before the logit; forecast origins only in 3%-97%; forward-fill at most 10 minutes and exclude filled minutes; walk-forward by week from 2025 week 1; game-clustered bootstrap; 18 Part B comparisons all reported | Prevents tuning to results and makes the number of tests explicit |
| 2026-12-14 | **Treat the minute containing kickoff as missing in every price grid** | Outcome-blind diagnostic: the book wipe at game start makes that minute's quote-like price junk (share near 0.5 rises from 7% to 28%). Found because a first run showed the kickoff price scoring worse than earlier prices; the fix was chosen from the structural diagnostic, not by searching for the best offset |
| 2026-12-14 | Use the learned-volatility martingale (B1b) as the primary price-movement yardstick | In-game, the linear model adds nothing over "no change", while phase-dependent volatility is a large effect (QLIKE gain about 0.6) |
| 2026-12-14 | Do not pursue pre-game price-movement prediction | Pre-game moves are 0.2-0.5 cents typically, below the 1-cent spread; the small pre-game linear-model gain (about 2% of squared error) is economically negligible |
| 2026-12-14 | Compare archived and v2 history series: treated as the same definition | On the one game where both exist, 80% of in-game minutes are identical and the largest gap is 4 cents |
| 2026-12-21 | **Test pre-game layers against the sportsbook closing line over 2006-2023 (about 3,600 test games), then transfer-check on Polymarket** | The baselines showed the closing line and the Polymarket kickoff price are indistinguishable; this multiplies the sample by about 5 and costs nothing |
| 2026-12-21 | Stage 1 has three studies: P (pre-game outcome), M (in-game movement), X (cross-venue, not testable, deferred). No pre-game price-movement study | Pre-game price moves are smaller than the spread (baselines) |
| 2026-12-21 | Fixed design choices: ridge penalty 100 with the market logit as an unfitted offset; one-sided tests, Holm correction at 5% within each family of 6; delta_min 0.0005 log loss (Study P) and 0.5% squared error (Study M) | Pre-registered so nothing is tuned to results; delta_min is the gain that could pay a round-trip cost of about 1.5 cents if spread across all games |
| 2026-12-21 | ESPN state is used exactly as timestamped, with no shift | ESPN stamps appear to lag the price by 2-3 minutes (3 plays in one game, preliminary); a price-derived shift would be circular |
| 2026-12-21 | **Study P's primary test is the score test on the walk-forward layer score; log-loss gain is the reported effect size** (changed from a z-test on log-loss gain during design) | Design-time power analysis on synthetic outcomes: the gain test needed about 7.5 points per SD to reach 80% power; the score test needs about 4 points, with correct size. No real outcomes were used to decide this |
| 2026-12-21 | Stage 2 decision rule written in advance: proceed only if a layer is detected, at least delta_min, positive after costs, and consistent on transfer | Prevents deciding after seeing results |
| 2026-12-21 | **ESPN's unofficial play-by-play endpoint approved for research use (your decision); recorder stays on** | Gives Study M its state layer; data stored locally only, no traders' identities stored. Nothing paid for |
| 2026-12-21 | **Stage 1 design approved and frozen (your decision)**; hash in `docs/prereg_hashes.txt` | Section 12 of the design left unedited so the hash stays verifiable |
| 2026-12-21 | **Study P result: no layer detected** (`docs/STAGE1_RESULTS_P.md`) | Smallest raw p 0.47; gains at or below delta_min; Elo control null as required; unchanged at lambda 10 and 1,000 |
| 2026-12-21 | The design's shuffled-outcome control is invalid for the score test; an added parametric null shows correct size (family-wise 3%) | Permuting outcomes breaks the market-outcome link; reported openly as a deviation from the frozen design, no conclusion depends on it |
| 2026-12-21 | Study M implementation choices fixed in `docs/STUDY_M_IMPLEMENTATION.md` before any code: 30-second guard on trade flow, signed-log volume, magnitude features for scale models, Stern constant 13.86 | Outcome-blind alignment check showed the price labelled minute m can include trades up to 30 s after it |
| 2026-12-21 | **Study M result: state layer detected at 15 min by the frozen rule (3.7% squared-error reduction, Holm p 0.0006), but not economically relevant** (`docs/STAGE1_RESULTS_M.md`) | A post-hoc price-only control reduces error more (5.8%); the state adds +0.8 points (p 0.10) over it; the cost backtest has no profitable threshold (gross edge at most 0.3 cents against 1 cent of cost) |
| 2026-12-21 | Trade flow and volatility-regime layers: not detected at 5 or 15 minutes | Flow reduction -0.1% to -0.05%; regime QLIKE gain about 0 |
| 2026-12-21 | **Stage 2 is not justified as a trading system** (design Section 10, row 2): no layer is detected AND beats costs. Open for your decision: what to do with the volatility/risk-model value | Study P null; Study M detection is price-level drift, unprofitable |
| 2026-12-21 | Recommended (not yet adopted): use "no change in probability" or a price-only model as the in-game yardstick instead of "no change in logit" | The logit null can be beaten by price alone (3% to 6% squared error), which would flatter any layer |
| 2026-12-21 | **Stage 1 written up as a negative result** (`docs/STAGE1_REPORT.md`); Stage 2 trading agent not built. You chose: write up Stage 1 and scope the small version | The pre-agreed rule; a reward model would not help (the reward, profit minus costs, is known exactly and the inputs hold no edge) |
| 2026-12-21 | Small volatility/risk model scoped (V0-V2, stop-early rule, calibration and sizing-check criteria written before code); awaiting your approval | `docs/VOLATILITY_MODEL_SCOPE.md` |
| 2026-12-22 | **Volatility model scope approved by you** (horizons 5 and 15 only; V3 only after asking) | Hash in `docs/prereg_hashes.txt` |
| 2026-12-22 | **Volatility model built and evaluated** (`docs/VOLATILITY_MODEL.md`): V2 selected; QLIKE +0.037/+0.038 over the baseline; overall coverage on target; criteria 1b (cells) and 4 (sizing) not met in the last game hour | Stopped at the V3 gate; the logit-space scale is calibrated in every bucket, the gap is shape (decided vs live games) in the late game |
| 2026-12-22 | **V3 (narrow late-game mixture) approved by you (option 2), built, evaluated: does not earn its place over V2; V2 is final** | 5 min: no loss gain; 15 min: significantly worse (late QLIKE -0.032); state adds nothing over the no-state control. A first run was discarded after a numerical collapse; component floor 0.1 added and logged |
| 2026-12-22 | **V2 confirmed as the final volatility model by you; one-shot forward-holdout check run: no contradiction** (30 games; coverage 80/90/95% on target, beats the baseline, sizing ratio 0.93-0.96) | Protocol written and hashed before loading; one game excluded for lack of a verified kickoff; the 30 holdout games are now used and cannot inform changes |

## 14. Questions

### Resolved (2026-12-09)

| Question | Answer | Where it landed |
|---|---|---|
| Sampling cadence | Test multiple cadences, 1 min as pre-declared primary | Section 7 |
| Paid sportsbook data | Free for history; Polymarket public APIs for recent/live; $10 cap, ask before buying | Sections 3, 8 |
| Spread market structure | Standard spread only, no alternates | Section 5 |
| Budget | Under $10 is fine | Section 8 |
| Playoffs | Regular season only for now | Sections 1, 4.7 |
| Time window | Older NFL seasons for non-market parts, plus the Polymarket window | Section 3 |
| Spreads | **Dropped; moneyline only** (decided after the audit showed thin spread data) | Sections 1, 5 |
| Whole-number sportsbook lines | Moot, since spreads are dropped | Section 5 |
| Per-market cadence | Moot; 1 min primary for moneyline, 5 min and 10 s as sensitivity | Section 7 |
| Spread scope | Dropped | Section 5 |
| Archive the 1-minute price history | **Approved and completed 2026-12-10** | Section 12, `docs/DATA_AUDIT.md` Section 13 |

### Answered by the data audit (2026-12-09)

| Question | Answer |
|---|---|
| How does Polymarket mark the main spread? | It doesn't. We use the line closest to the nflverse closing spread (Section 5) |
| Does the main line change during the week? | Contracts have fixed lines; which one is "main" follows the sportsbook line, so we use the closing line |
| How are pushes settled? | Moot: only half-point lines are listed. A tie goes to the underdog side on spreads and 50-50 on moneyline |
| How dense is in-game trade data? | Section 7 table: strong for 2025-26 moneyline, weak for spreads |
| Is a sub-$10 sportsbook data option worth it? | Not assessed; nothing in the audit changes the free-data plan |

### Open: needs your decision

None at the moment.

## 15. Glossary

- **Logit:** log(p / (1-p)). Maps a probability in (0,1) to the whole real line.
- **Martingale:** a price whose best forecast of the future is the current price.
- **Walk-forward validation:** train on the past, test on the next block, roll forward. Never trains on future data.
- **Purge/embargo:** drop training data near the test boundary so correlated samples can't leak across.
- **BOCPD:** Bayesian online changepoint detection. Estimates the probability a structural break just happened.
- **HMM:** hidden Markov model. Infers a hidden regime (e.g. high/low volatility) from observations.
- **MBRL:** model-based reinforcement learning. Learn a model of the world, then plan or train a policy inside it.
- **Offline RL:** learning a policy from logged data without interacting with the real market.
- **Devig:** remove the sportsbook's margin from odds to get fair probabilities.
- **Shrinkage:** pulling noisy estimates toward a baseline (here, zero H2H effect) in proportion to how little data supports them.
- **Elo:** a rating system that updates team strength after each game.
- **Spread / cover:** a team "covers" if it wins by more than the line (or loses by less than the line when it is the underdog).
- **Push:** the result lands exactly on a whole-number line, so neither side wins.
- **Divisional / conference game:** same division / same conference (AFC or NFC). Interconference means AFC vs. NFC.
- **Microstructure noise:** price movement caused by the mechanics of trading (bid-ask bounce, tick size) rather than new information.
- **Lead-lag:** one market's price consistently moves before another's.
- **Standard (main) spread:** the primary point spread for a game, as opposed to alternate spreads at other margins.
- **Cadence:** how often the price series is sampled (e.g. every 10 s or every minute).
- **Horizon:** how far ahead a prediction looks (e.g. 5 minutes ahead). Independent of cadence.
- **Forward holdout:** data recorded live after the study design is fixed and never used for tuning.

## 16. Changelog

Every edit to this document, newest first.

| Date | Change |
|---|---|
| 2026-12-22 | **Ran the one-shot holdout check of V2** (`scripts/volatility/run_vol_holdout.py`; protocol Section 12 of the scope doc, hashed before the run). No contradiction on all three tests. One game excluded (no verified kickoff); first run crashed on it before any result. Volatility model work is complete. |
| 2026-12-22 | **Built and evaluated V3** (spec Section 11 written first; `run_v3_eval.py`; 8 new tests, 18 in the volatility file; mutation checks incl. one vacuous test found and fixed). V3 does not earn its place; V2 stays final. One discarded first run (numerical collapse) disclosed. Holdout untouched. |
| 2026-12-22 | **Built and evaluated the volatility model** (`scripts/volatility/`, `docs/VOLATILITY_MODEL.md`, 10 tests with three mutation checks). Approval record and implementation details added to the scope (Section 10). Post-hoc sizing diagnostic. Waiting for your decision on V3. Holdout untouched. |
| 2026-12-21 | **Wrote the Stage 1 report** (`docs/STAGE1_REPORT.md`) and **scoped the small volatility model** (`docs/VOLATILITY_MODEL_SCOPE.md`). Marked steps 3 and 4 done, step 5+ not built, put Section 9 on hold, rewrote the status line. No code changed. |
| 2026-12-21 | **Built and ran Study M** (`scripts/stage1/inplay.py`, `run_study_m.py`, post-hoc `diagnose_m.py` and `backtest_m.py`; spec `docs/STUDY_M_IMPLEMENTATION.md`; results `docs/STAGE1_RESULTS_M.md`; 11 new tests, suite 75 passing). State layer detected at 15 minutes by the frozen rule but explained by price-level drift and unprofitable after costs; flow and regime null. Stage 1 conclusion: no information layer beats the market by more than costs. |
| 2026-12-21 | **Froze the Stage 1 design (your approval) and ran Study P** (`scripts/stage1/run_study_p.py`, 3 new tests, results in `docs/STAGE1_RESULTS_P.md`). No pre-game layer is detected; step 3 is half done (Study M still to run). Found that the design's shuffled-outcome control is invalid for the score test and added a parametric null. |
| 2026-12-21 | **Downloaded Study M's data** (`scripts/stage1/fetch_inplay_data.py`): ESPN play-by-play for all 737 development games (26 MB) and the full REST trade history (77 MB, trader identity columns dropped), 0 failures, about 31 minutes, nothing paid for. Recorded your ESPN approval and the recorder decision (Section 13). Stage 1 design is written but **not frozen**: waiting for your approval of the design (question 2 in `docs/STAGE1_DESIGN.md` Section 13). |
| 2026-12-21 | **Wrote the Stage 1 design / pre-registration** (`docs/STAGE1_DESIGN.md`): three studies, fixed feature blocks, statistics, decision rule for Stage 2, controls. Built and tested the Study P machinery (`scripts/stage1/`, 14 tests, including deliberate-break checks) and ran a design-time power analysis on synthetic outcomes (no real layer-versus-outcome result has been looked at). **The power analysis showed the first-draft test statistic (z-test on log-loss gain) was nearly powerless, so the primary statistic was changed to a score test on the walk-forward layer score;** with it, layers of about 4 percentage points per standard deviation or more are detectable (false-positive rate 2.5%-5%). Probed the data: closing line available from 2006; ESPN offers free play-by-play with wall-clock stamps that appear to lag the price by 2-3 minutes. Recorder still running (3.9 million messages, 29 more games finalized, 34 sleep gaps). Step 3 marked designed, awaiting your approval. |
| 2026-12-14 | **Built and ran the baselines** (`scripts/baselines/`, spec and results in `docs/BASELINES.md`; 15 tests including three deliberate-leak checks). Key results: Polymarket at kickoff matches the sportsbook closing line (log loss 0.6019 vs 0.6025) and beats Elo by 0.025; in-game prices are a martingale with strongly phase-dependent volatility; pre-game prices barely move. Found and fixed a data artifact (kickoff-minute book wipe). Declared the forward holdout. Reviewed the recorder's first real slate (14 games, all finalized; the Mac slept repeatedly so order-book coverage is full for only about 9 of 14 games; trade-message format verified; one self-check bug fixed). Step 2 marked done; six decision-log rows added. |
| 2026-12-12 | **Built the live recorder** (`scripts/recorder/`, spec and results in `docs/LIVE_RECORDER.md`): raw WebSocket capture with automatic discovery, reconnect and sleep detection; a replay script that builds the price series; an automatic after-game pull; 19 tests. Found that the legacy 1-minute history endpoint was retired (HTTP 410) two days after our archive and migrated to the v2 endpoint. Step 0b marked done; risk 7 and the data-source note updated; five decision-log rows added. Recorder started at 22:56 CST on 2026-12-12, idle until the 2026-12-13 early games. |
| 2026-12-12 | **Built the historical NFL tables** (`scripts/nfl_features/`, spec and results in `docs/NFL_FEATURES.md`): 6,495 games x 100 columns, 12 passing leakage/correctness tests including a check that deliberately leaky code is caught. Step 1 marked done; four decision-log rows added. Elo beats a constant but trails the sportsbook closing line (log loss 0.632 vs 0.610 on 2002-2023), so the market is the benchmark. |
| 2026-12-10 | **Archived the 1-minute price history** (`scripts/archive/archive_clob_history.py`): 737 markets, 14.6 million rows, checksummed. Marked step 0a done, updated the retention risk, noted the complement approximation (Sections 3, 5, 11, 12, 14), added two decision-log rows. Fixed a timestamp-parsing bug in `scripts/data_audit/audit.py` and tightened its request timeouts. Found and documented a machine-sleep problem that stalls background jobs. |
| 2026-12-09 | **Dropped spreads (your decision): moneyline only.** Rewrote Section 5 as a moneyline-only section with fixed modeling conventions; removed layer 8 (Section 4); simplified cadence to 1 min primary with 5 min and 10 s sensitivity (Section 7); updated Sections 1, 3, 6, 8, 11; added four decision-log rows and marked the earlier spread rows as superseded; closed three open questions and kept one (archive) in Section 14. The audit report and its spread findings are kept unchanged as a record. |
| 2026-12-09 | **Ran the data audit** (`scripts/data_audit/audit.py`, report `docs/DATA_AUDIT.md`). Updated: verified Polymarket coverage and price-data facts (Section 3); standard-spread rule changed to closing-line-based (Section 5); per-market primary cadence and density evidence (Section 7); three new risks (Section 11); step 0 marked done and step 0a added (Section 12); six new decision-log rows (Section 13); audit answers and four new open decisions (Section 14). No modeling code has been written. |
| 2026-12-09 | Applied your answers: multiple-cadence experiment design (Section 7); standard-spread-only rule and how "standard" is identified (Section 5); free-historical plus Polymarket-API plan and $10 cap (Section 8); regular season only (Sections 1, 4.7); data windows A/B/C (Section 3); data-audit spec (Section 12); resolved vs. still-open questions (Section 14); six new decision-log rows (Section 13); new glossary terms; this changelog. |
| 2026-12-09 | Added conference/divisional flags, team strength and record (4.7); moneyline/spread scope and cross-market consistency layer (4.8, 5); sampling-cadence analysis (7); sportsbook data tiers (8); clarified research-result goal with live trading as a later possibility (1). Restructured the whole document. |
| 2026-12-09 | Added the historical/head-to-head layer with home/away handling and shrinkage (4.6). |
| 2026-12-09 | Created the document: two-stage structure, data sources, baselines, risks, build order, glossary. |
