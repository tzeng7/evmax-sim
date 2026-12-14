# NFL projection system — scope (2026-10-09)

**Goal.** One NFL projection engine that predicts, for every game, (a) the
final-score distribution (margin, total, win probability, exact-score PMF) and
(b) player stat-line distributions (pass/rush/receiving yards, receptions, TDs),
with the two internally consistent. It is a platform feature judged on
accuracy, not on betting EV. EV uses are a later, optional layer.

**Recommendation.** Build it in four gated phases (§7). Phase 1 is the game
model; it reuses most of the existing NFL stack and has a clear accuracy bar.
The player model follows and shares one per-game Monte Carlo with the game
model, so receivers' yards sum to the QB's passing yards and touchdowns agree
with points in every simulation.

## 1. What "good" looks like

Benchmarks computed from nflverse `games.parquet` (regular season) and our own
Kalshi archive, plus published model results.

| Target | Naive baseline | Our quick prototype | Best non-market public models | Vegas close | Phase gate |
|---|---|---|---|---|---|
| Margin MAE (2020–25) | 10.98 (home +1.5) | 10.30 (points-only ridge ratings, walk-forward) | ESPN FPI 10.04–10.07, Sagarin 10.07–10.18, Massey 10.22–10.25 (2024–25) | 9.76 | ≤ 10.15 |
| Total MAE (2020–25) | 10.98 (league mean) | 10.68 | best systems ≈ 10.4–10.5 (2025, labels ambiguous) | 10.30 | ≤ 10.55 |
| Straight-up winners | — | — | FPI/Elo ≈ 64–66% | 66.4% | within 2pp of close |
| Receiving-yards MAE (2026 Wks 1–5) | — | 22.4 (EWMA recency) | — | Kalshi ladder mean 21.9 | within 3% of Kalshi |
| Rushing-yards MAE | — | 18.8 | — | 17.4 | within 3% of Kalshi |
| Receptions MAE | — | 1.68 | — | 1.64 | within 3% of Kalshi |

- Non-market models trail the closing line by 0.3–0.5 points of margin MAE.
  Only market-blended models (nfelo blends ~65% market) tie the close. A pure
  model at ~10.0 is a strong product.
- Single games are mostly noise. The market's own receiving-yards projection
  explains only ~31% of variance (RMSE 29.2 vs SD 35.0). Report quantiles, not
  just point projections.
- Our prototype adds no information beyond the close (incremental slope ≈ 0).
  The accuracy target is independent of beating the market.

## 2. What evmax already has

| Piece | Location | Reuse |
|---|---|---|
| Opponent-adjusted team EPA/SR ratings (one-pass) | `evmax/agents/models/nfl_efficiency_agent.py`, `scripts/seed_nfl_efficiency.py` | Inputs. Margin scale is ~1.7× too wide (`EPA_MARGIN_PTS` 64 vs OLS 37–43); P(win) only. |
| Ridge EPA solver, EP table, preseason-prior ramp | `evmax/agents/models/_cfb_efficiency.py` | Template for the NFL rating solve (better than the NFL one-pass mean subtraction). |
| QB Elo + depth-chart starters | `nfl_qb_elo_agent.py`, `evmax/clients/nfl_depth_charts.py` | QB layer; starter resolution (QB only). |
| Key-number margin PMF | `evmax/models_ml/spread_pmf.py`, `data/models/nfl_margin_pmf.json` | Converts any projected margin into exact P(margin = k). |
| Total distribution | `evmax/models_ml/total_distribution.py` | Normal σ=14 around Pinnacle — replace with the model. |
| Prop distributions | `evmax/ev/prop_pricing.py` (`distribution_from_mean`) | Gamma yards (θ 25.3/15.3), NegBin receptions (k=5) — calibration starting point. |
| Prop dispersion fit + Kalshi-settlement grading | `scripts/fit_nfl_prop_dispersion.py` | Player-model calibration harness. |
| nflverse weekly stats / rosters / schedules cache | `evmax/clients/nfl_props_cache.py` | Data layer seed; the old usage model was deleted in `edb3d7b` (recoverable). |
| Schedules: lines, rest, roof, temp, wind, referee | nflverse `games.parquet` | Present but unused by any model. |
| Injury feed with NFL position weights | `evmax/agents/intelligence/injury_agent.py` | Inactive/questionable status input. |
| Walk-forward harnesses | `scripts/backtest_nfl_efficiency.py` (leak fixes), `backtest_nfl_sr_margin.py`, `evmax/backtest/metrics.py` | Patterns; none measures margin/total MAE vs the close yet. |
| Projection storage + CLI | `evmax/cli/commands/project.py`, `data/projections.db` | Game table shape fits; needs a player table and fixes (below). |

**NBA precedent** (`evmax project`, Mar 29 – May 1 2026, dormant): game-level
team scores only. Lessons:
- **Backtest before launch.** It shipped with no walk-forward evaluation, and its total model lost to the book (MAE 15.1 vs 13.9, +3.5 bias).
- **Sign conventions.** Stored book spreads were the favorite's line, not the home handicap, so grading is wrong whenever the away team is favored.
- **Team lookup.** One date's rows all fell back to default ratings (lookup failure).
- **Alternate rungs.** `"::spread" in eid` would now pick up alternate rungs.

Fix all four in the NFL build: shared team lookup, an explicit home-handicap convention with tests, and a main-line-only filter.

## 3. Elements of a good game model

**Team strength.**
- Opponent-adjusted offense and defense EPA/play plus success rate, from a ridge solve with home-field advantage (HFA). Garbage time is removed.
- Offense is weighted more than defense, because it is more predictive (nfelo weights offense 1.6×).
- Recency decay within the season. About ⅓ regression toward the mean between seasons (538, Glickman & Stern state-space).

**Preseason prior.**
- FPI, 538 and nfelo all seed preseason ratings from market win totals and fade them as games accrue. 538 gave the win totals 2× the weight of last season's ratings.
- Source: Kalshi lists season win markets (`KXNFLWINS-*`). We don't archive them, but Kalshi's public candle history gives point-in-time preseason prices (backfill as with the ladder study).
- Template: the NCAAF FPI-prior ramp.

**QB layer.**
- Each QB gets his own rating; the team is rated as base + QB.
- Price the actual starter, from the depth chart plus the injury report.
- Starter-to-backup gap: about 6–10 points for elite QBs, 0–2 for average ones.
- 538's per-game QB VALUE formula is a documented starting point. Our `nfl_qb_elo` already works this way.

**Situational terms.**

| Factor | Size | Status |
|---|---|---|
| Home-field advantage | ≈1.5–1.7 pts (prototype fit 1.68; recent ≈1.5) | Halved in divisional games |
| West-to-east travel, early kickoff | ≈2 pts (nfelo) | Use |
| Unfamiliar surface | ≈1 pt | Use |
| Bye | ≈0 since 2011 | Drop |
| Rest | Fully priced by the close (rest-advantage residuals −0.24 to −0.03 ± 0.55) | Feature only, no edge |
| Divisional | Fully priced (−0.21 ± 0.32) | Feature only, no edge |

**Totals.** Model each team's points as drives × points per drive, not as a scaled margin.
- **Drives** come from pace (neutral seconds per play ranges 29–34.5) and the run/pass mix (pass rate over expected).
- **Points per drive** comes from offense vs. defense efficiency, red-zone TD rate and turnover rate.
- **Weather is the one factor the market under-prices.** Since 2010, closed-roof games beat the closing total by **+1.34 ± 0.39 points**; 0–5 mph wind +1.26 ± 0.56; 10–20 mph −0.8 to −1.3. Caveat: nflverse wind is recorded at the game, so live use needs a forecast.
- **Skip referees.** Crew effects are indistinguishable from noise.

**Score distribution.**
- NFL scores are discrete and lumpy: a margin of 3 occurs in 14.7% of games, 7 in 8.7%. Totals have no strong key numbers.
- A Poisson points model misses game dynamics. A state-dependent scoring process fits real scores better (Moyer et al., WSC 2024; Baker & McHale, IJF 2013).
- v1: project team points from the rating model, then map the margin through the existing key-number PMF. v2: a drive simulator (§5).
- Spread and total errors are uncorrelated (corr 0.02), so they can be modeled separately at first.

## 4. Elements of a good player model

**Volume.** Team plays × pass/run split, conditioned on the game model's script (spread, total).
- Errors here dominate: one practitioner found team volume "way off for roughly half the league," and share errors compound it.
- Run/pass ratio correlates only 0.15 game to game, so condition on the spread rather than chasing script.

**Shares.** These are stable and should drive the projection.

| Metric | Stability (year-over-year correlation) |
|---|---|
| Target share | 0.55–0.71 |
| Targets per game | 0.66 |
| Air-yards share | 0.53 |
| RB carries per game | 0.65 |

- Use shrunk rolling shares, blended with last season and filtered by depth-chart role and snap share.
- Renormalize when a player is inactive. Vacated-target studies are weak, so validate the reallocation rather than assuming it.
- Free in-season route data does not exist (FTN participation is released after the postseason). Snaps on dropbacks are the proxy.

**Efficiency.** This is mostly noise, so shrink it hard.

| Metric | Stability (year-over-year correlation) |
|---|---|
| Yards per target | 0.22 |
| Yards per carry | 0.16 |
| TD per target | 0.12 |

- Stabilization points: about 350 routes for yards per route run, 188 for receptions per route.
- Prior: `ffopportunity` expected yards (XGBoost on nflverse play-by-play, CC-BY-SA).
- Never use raw yards per target or raw TD rate.

**Touchdowns.** Team TD expectation (from points) × red-zone and goal-line share. Yards-to-TD conversion barely persists (r ≈ 0.04).

**Distribution.**
- Negative binomial targets → binomial catches → gamma per-catch yards, with a zero mass.
- Calibrate the coefficient of variation by projection bucket on held-out weeks. The Gamma family shipped in #373 is the starting point.
- Report the median as well as the mean: yardage is right-skewed, and books price at the median.

**Data (free, nflverse).**
- Play-by-play from 1999 (cp/cpoe/xyac from 2006), parsed about 15 minutes after each game.
- Weekly player stats, PFR snaps (2012+), FTN charting (2022+, about 48 hours after each game).
- Depth charts (daily from 2025), injuries (2009+), Next Gen Stats (2016+), and schedules with closing lines and weather.
- Paid only: PFF routes and yards per route run.

## 5. Unified simulation

**Recommended v1: top-down hybrid Monte Carlo.** About 10k simulations per game, vectorized numpy, under a second per game. Per simulation:
1. Draw team plays and pass rate from the game model's script distribution.
2. Draw each team's scoring efficiency, with one shared game-level latent factor.
3. Allocate targets and carries with a Dirichlet-multinomial over shrunk shares.
4. Draw per-touch yards.
5. Derive TDs, then points (TD×6 + XP + FG×3).

The sum identities then hold by construction. Correlation emerges from the shared volume and script. Check it against empirical stacks (QB–WR1 strongest; QB vs. the opposing defense negative).

**v2 (research): drive simulator.**
- State: down/distance/field position/clock/score.
- Drive outcomes from an expected-points (EP) style model, play choice from an `xpass`-style model.
- This captures game script for totals and correlations. Public precedents are partial: Goldner 2012 Markov drives, NFLSimulatoR (resamples nflfastR plays, no clock or players), nflWAR EP/WP components.
- No maintained Python simulator with player attribution exists.

**Not recommended:** a full play-by-play player simulator first. The commercial ones (Stokastic, SportsLine, Huddle) publish no validation. Huddle's whitepaper confirms only the shape: player projections feed a per-sport Monte Carlo, which also prices same-game parlays.

## 6. Evaluation

- **Walk-forward:** 2019–2025 with weekly refits on point-in-time data; 2025 is the holdout.
- **Leak lessons to reuse:**
  - ESPN dates are UTC while PBP dates are ET (`_state_cutoff`).
  - Depth charts are daily only from 2025 and weekly before.
- **Game metrics:**
  - Margin and total MAE/RMSE vs the nflverse close.
  - Brier and log loss for winners.
  - Continuous ranked probability score (CRPS) of the score distribution.
  - Key-number calibration.
  - Incremental slope vs the close (for any later EV use).
- **Player metrics:**
  - MAE/RMSE/CRPS vs actual.
  - Quantile coverage (PIT, the probability integral transform).
  - Comparison to the Kalshi ladder mean / Pinnacle median (2026 only).
  - Exact consistency assertions in every simulation.
  - Grade on Kalshi settlement where `actual_value` is NULL (zero-stat games).
- **Joint distribution:** energy and variogram scores. Check against empirical teammate correlations.

## 7. Phased plan

| Phase | Scope | Gate | Rough effort (estimate) |
|---|---|---|---|
| 1. Game model | Data layer with local nflverse cache; ridge EPA/SR team ratings; QB layer; HFA/travel/surface/weather; team points via drives × points per drive; margin/total/win prob/score PMF; walk-forward harness | 2020–25 walk-forward margin MAE ≤ 10.15 and total MAE ≤ 10.55; win Brier ≤ the current NFL blend | ~1 week |
| 2. Player model | Volume/share/efficiency, TDs, injury reallocation, Monte Carlo consistency; calibration | Player MAE within 3% of the Kalshi mean (2026); quantile coverage within ±3pp; identities exact | 1–2 weeks |
| 3. Product | `projections.db` player table; `evmax project nfl --week`; dashboard tab; Discord weekly post; scheduled weekly run plus Sunday-inactives refresh; resolve/track | Clean live weeks with tracked accuracy | 3–5 days |
| 4. Optional | Drive simulator; market-blend display mode (≈ the close); EV hooks: feed player means into `prop_pricing` as a model input (the `baseball_props` pattern), shadow-only, judged by the incremental-information test | Per-feature | open |

## Phase 1 results (2026-10-09) — game model shipped

Package `evmax/nfl_projections/` (data, team_games, ratings, game_model, live),
harness `scripts/backtest_nfl_game_projections.py`, CLI `evmax project nfl`,
tests `tests/test_nfl_projections.py`. Built with the self-improve loop: one
change per iteration, signal `dev_score = margin MAE + total MAE` (walk-forward
2019-24), 2025 held out, each kept change reviewed for leakage/gaming.

| Iteration | Dev score | Holdout 2025 margin / total | Verdict |
|---|---|---|---|
| B0 points-only ridge ratings | 21.134 | 10.327 / 10.785 | baseline |
| H1 EPA + SR ratings, walk-forward OLS combiner | 21.041 | 10.280 / 10.638 | kept (~2/3 of the gain is recalibrating the points rating) |
| H3 dome + wind | 20.983 | 10.280 / 10.536 | kept (the gain is wind; dome alone hurts) |
| H4 starting-QB layer | 20.899 | 10.122 / 10.582 | kept (gain in starter-changed games, t −2.05) |
| H6 separate home-field feature | 20.891 | 10.169 / 10.575 | reverted (below noise) |
| H7 offseason not counted as rating decay | **20.741** | **10.002 / 10.464** | kept (Weeks 1-4 margin 10.44 → 10.03, t −3.1) |

**Gate (2020-25): margin MAE 10.132 (≤ 10.15 ✓; Vegas 9.764), total MAE
10.488 (≤ 10.55 ✓; Vegas 10.283)**, Brier 0.222, straight-up 64.0%. On par with
ESPN FPI (10.04-10.07) without any market input.

Known residuals / next levers:
- Total bias +0.4-0.5 pts (2025 holdout).
- Week 14-18 margin gap to Vegas (0.52), probably rested starters and motivation.
- Live wind uses the league median until a forecast feed exists; the backtest used recorded wind (sd-3-mph noise keeps 94% of the gain).
- Live starters come from the nflverse schedule's projected QB.
- Untested levers: pace/drives totals, travel, surface.

## Phase 2 results (2026-10-09) — player model v1

Modules:
- `evmax/nfl_projections/player_games.py`: official nflverse weekly stats joined with PFR snap counts, so players who played and recorded nothing are explicit zeros.
- `player_model.py`: team volume × usage share × shrunk efficiency, with team volume conditioned on the game model's script. It reports the median plus 10th/90th percentiles.
- `live.py::project_week_players`: active roster = played in the team's last 3 games, minus Out/Doubtful on the injury report, plus the schedule's starting QB.

CLI: `evmax project nfl --players [--team KC]`. Harness: `scripts/backtest_nfl_player_projections.py`. Tests: `tests/test_nfl_player_projections.py`.

Signal: `dev_score` = mean over receiving yards, receptions, rushing yards and passing yards of MAE_model / MAE_naive (last-8-games mean). Walk-forward 2019-24, 2025 held out, every kept change reviewed.

| Iteration | Dev score | Verdict |
|---|---|---|
| Baseline: volume × share × efficiency (means) | 0.96937 | — |
| P2 starter's share of team attempts × starts-only yards/attempt | 0.96488 | kept (passing better in all 7 seasons, t −5.8) |
| P1 renormalize shares over the realized "played" roster | 0.95801 | **rejected** — half the gain was a constant shrink; the rest leaked realized participation (garbage-time backups); absent-starter games got worse |
| P3 report medians (Gamma yardage / NegBin receptions, dispersion fit per cutoff) | 0.94872 | kept (beats a dev-fitted constant shrink in all 7 seasons) |
| P4 usage-dependent empirical median ratio | 0.94754 | reverted (below noise) |
| P5 usage-share prior 3 → 0.5 pseudo-games | 0.92988 | kept (fixed tier bias: stars −8.4 → +1.2 yds; monotone in the prior) |
| P6 team volume conditioned on the game model's margin/total | 0.92669 | kept (teams projected to score more throw more; better in 6/6 seasons) |
| P7 pre-game injury report: teammates absorb 60% of a ruled-out WR/TE/RB's modeled share | 0.92459 | kept (see below) |
| P7b key ruled-out players and multipliers by team (reviewer fix) | **0.92456** | kept (correctness, neutral) |

**Final, holdout 2025 (MAE ratio vs naive):**

| Stat | Ratio | MAE |
|---|---|---|
| Receiving yards | 0.917 | 19.0 |
| Receptions | 0.930 | 1.44 |
| Rushing yards | 0.930 | 19.3 |
| Passing yards | 0.888 | 58.0 |

**Ranges.** Empirical usage-dependent quantile curves are used for yardage, because the Gamma lower tail was too thin (23% below p10). Coverage, dev/holdout:

| Stat | Below p10 | At or below p90 |
|---|---|---|
| Receiving yards | 5.7 / 8.2% | 90.3 / 90.7% |
| Rushing yards | 8.1 / 8.7% | 90.3 / 89.5% |
| Passing yards | 11.7 / 10.5% | 89.8 / 92.2% |

The low receiving-yards share below p10 comes from exact-zero ties.

**Kalshi gate (2026 Weeks 1-5, the same 536 / 242 market-covered player-games, best of median/mean on each side): NOT met.**

| Stat | Kalshi MAE | Model MAE | Gap (gate ≤ 3%) |
|---|---|---|---|
| Receiving yards | 21.66 | 22.46 | +3.7% |
| Receptions | 1.586 | 1.646 | +3.8% |
| Rushing yards | 16.90 | 17.98 | +6.4% |

Early-season, high-usage players are where the market's information (depth charts, injuries, role changes) shows.

**Next levers**, ranked:
1. Retry the P1 idea on the real pre-game injury report rather than the realized played roster. nflverse injuries go back to 2009, so it can be backtested.
2. Depth-chart role changes (daily snapshots from 2025).
3. Rushing: split QB scrambles from designed runs, and the goal-line role.
4. TD projections.
5. Opponent-adjusted efficiency.
6. The joint Monte Carlo, so receivers' yards sum to the QB's passing yards. Not built yet: v1 projects each player independently.

## Phase 2 follow-up (2026-10-10) — injury-report redistribution

**Mechanism.** The basketball prop rule already existed: `InjuryReportAgent.get_out_players` and `compute_prop_injury_boost` (`evmax/agents/intelligence/injury_agent.py`). It treats Out and Doubtful players as not playing and gives 60% of their usage to teammates. That rule uses a fixed share per tier, was never backtested, and only finds NBA players' teams. P7 reuses the rule with two changes:
- The freed usage is the out player's own modeled target and carry share. QBs free nothing, because their usage moves with the starter.
- The 60% default was tested rather than assumed: 0.3 / 0.6 / 1.0 give 0.92487 / 0.92459 / 0.92636, so 0.6 sits near the optimum without being tuned.

Code: `player_model.out_players`, `recent_team_players`, `injury_share_multipliers` and `project_players(share_mult=...)`. Only the pre-game nflverse report is read, plus the players from the team's last 3 games. Who actually played is never used, which avoids P1's leak.

**Evidence** (dev 2019-24, rows whose projection changed):

| Stat | Mean \|error\| change | Game-clustered t | Seasons better |
|---|---|---|---|
| Receiving yards | −0.139 | −3.6 | 6/6 |
| Rushing yards | −0.263 | −3.8 | 6/6 |
| Receptions | −0.030 | −1.2 | not established |

**Placebos (reviewer).** Both are worse than baseline, so the gain comes from the report itself:
- The same boosts given to the wrong teams: 0.9307–0.9311.
- Random unlisted teammates marked out: 0.9275–0.9279.

**Holdout 2025:** 0.91616 → 0.91574 (regression check only).

**Kalshi gap.** It barely moved: receiving yards +3.6%, receptions +3.9%, rushing yards +6.2% (was +3.7 / +3.8 / +6.4). Injuries were not the main source of the gap.

**Live.** The live path also drops players that the ESPN injury feed (`InjuryReportAgent`, the scanner's source) lists as out. Names are matched within the team via `nfl_depth_charts.normalize_person`; an ambiguous name matches nobody. This gives the Sunday-morning run game-day downgrades that the nflverse report does not have yet.

## Phase 3 results (2026-10-10) — product

| Piece | Where |
|---|---|
| Storage | `evmax/nfl_projections/store.py`: `nfl_game_projections` + `nfl_player_projections` in `data/projections.db` (`$EVMAX_PROJ_DB` overrides). A row is upserted until its kickoff, then frozen. Players ruled out before kickoff are deleted. Explicit line convention: `market_home_margin` = nflverse `spread_line` = expected HOME margin. |
| Grading | `store.resolve`: scores + the closing consensus line for games. For players, official stats are graded only once both stat lines and snap counts are out; `played = 0` marks a player who did not play. |
| Tracking | `store.accuracy` / `evmax project nfl-track`: margin/total MAE next to the closing line's, winner %, player MAE, bias, and p10/p90 coverage. |
| Run | `evmax/nfl_projections/pipeline.py` / `evmax project nfl-run [--post]` (grade → project → store → post). `evmax project nfl [--players] --log` stores ad hoc. |
| Dashboard | **Projections** tab, NFL sector (`frontend/src/components/ProjectionsPage.tsx`, engine `evmax/projections/nfl.py`): stored weeks via `GET /api/projections/nfl/stored?season&week`, live runs via `POST /api/projections/nfl/run` (options: season, week, players, ESPN injuries, refresh, store), and a per-game joint simulation via `POST /api/projections/nfl/game`. The older read-only `GET /api/nfl-projections?season&week&team` remains. |
| Discord | `discord_bot.embeds.nfl_projection_embeds`: posted by `nfl-run --post` and by the `/nfl [week] [season] [team]` slash command |
| Schedule | `nfl-projections-weekly` (Tue 09:00 PT, posts), `nfl-projections-friday-refresh` (Fri 14:30), `nfl-projections-sunday-refresh` (Sun 08:45, posts). See `docs/scheduled-tasks/nfl-projections.md`. |

## Phase 4 (2026-10-10) — EV hook rejected; the rest deferred

**Incremental-information test.** On the 2026 Weeks 1-5 Kalshi-covered player-games (536 receiving / 242 rushing, clustered by game), regress (actual − Kalshi) on (model − Kalshi):

| Stat | Slope on medians (z) | Slope on means (z) |
|---|---|---|
| Receiving yards | +0.15 (+0.8) | +0.09 (+0.5) |
| Receptions | +0.19 (+1.7) | +0.08 (+0.5) |
| Rushing yards | −0.11 (−0.6) | −0.15 (−0.8) |

Mixing 10–50% of the model into the Kalshi number never lowers MAE by more than 0.002 (receptions), and usually raises it. The model carries no information the market lacks, so feeding player means into `prop_pricing` is **not** wired; it would add noise to the shadow lane.

Revisit only with a new information source the market may price slowly, such as minute-level reaction to injury news (`project_nfl_props_edge_research`).

**Not built:** a market-blend display (it equals the market, which the dashboard already shows next to the model).

## Phase 4 builds (2026-10-10) — touchdowns, joint simulation, drive simulator

### Touchdown projections (`td_model.py` + `player_model`)

**Mechanism.**
1. Each carry and target is bucketed by field position (1–2, 3–5, 6–10, 11–20, 21+ yards from the goal line).
2. The league TD rate per bucket, computed point-in-time over the fit window, turns a player's touches into expected TDs (xTD).
3. A player's share of his team's rushing and receiving xTD is recency-weighted and shrunk toward his position's mean. It is blended 75/25 with his actual TD share.
4. Team rushing and receiving TDs are two new team volume stats. Each uses an opponent-adjusted rating plus the game script.
5. Counts are Poisson. The outputs are P(anytime TD) and P(2+). The starting QB's passing TDs = team receiving TDs × his share of team pass attempts.

Play-by-play TD totals equal the official totals: 6,299 rushing and 11,163 receiving for 2013–2026.

**Harness:** `scripts/backtest_nfl_td_projections.py`. The signal `td_dev_score` is the mean of two log-loss ratios (anytime TD, passing TDs) against a usage baseline:
- anytime TD: last-8 touches per game × the position's TD rate per touch;
- passing TDs: attempts per start × the league TD rate per attempt.

The first version compared against last-8 TD counts. The reviewer showed that comparator lost even to a position constant, so it overstated skill. The keep rule, declared before further iterations, is a paired game-clustered bootstrap z ≤ −2 and a win in at least 5 of 6 dev seasons.

| Step | td_dev_score | Verdict |
|---|---|---|
| TD0 xTD share, against the strawman baseline | 0.95107 | superseded |
| TD0 against the usage baseline | 0.99000 | baseline (anytime 1.0006, passing 0.979) |
| TD1 weaker xTD-share prior | — | rejected (below noise) |
| TD4 move an out player's xTD by xTD share (reviewer) | 0.98999 | kept, neutral |
| TD2 blend 25% actual TD share | 0.98830 | kept (z −5.5, 6/6 seasons) |
| TD5 shrink xTD share toward the player's usage share, not the position mean | **0.98544** | kept (z −7.7, 6/6 seasons) |
| TD6 position-specific bucket TD rates (50 pseudo-touches), on top of TD5 | 0.98455 | rejected (dev z −3.0, 6/6; holdout 2025 +0.83/1000, 2026 +0.02) |
| TD7 QB-only rushing TD rates per bucket (50 pseudo-touches), on top of TD5 | **0.98516** | kept (dev −0.28 to −0.30/1000, z −3.8 to −4.3, 5/6 + a 2019 tie; 2025 −0.16 to −0.19, 2026 −0.13, both n.s. and holdout-informed) |

**Holdout 2025:** anytime 0.9939 (0.9870 after TD5), passing 0.9787. Calibration is within 1–3pp per bucket, except the sparse buckets above 50% (n=158 and 15).

**Field position helps.** The reviewer ablated the buckets. With bucketing, holdout log loss improves by 3.4/1000 (z −2.5), and the bucketed model is better in 6 of 7 seasons.

**Against Kalshi `KXNFLTD` 1+** (1,231 player-games in 2026 Weeks 1-5, mid price one hour before kickoff, Kalshi's official results):

| Source | Log loss | Brier |
|---|---|---|
| Market | 0.4346 | 0.1373 |
| Model | 0.4485 | 0.1420 |

The model is worse (game-clustered z +3.05). A 10% logit blend gains 0.0003. Touchdowns are a product, not an EV input.

**Role bias and TD5 (2026-12-13).** Bucket calibration hid a stable role bias. Actual ÷ projected TDs over 2019–25: starting QB 1.45, WR1 1.15, RB1 1.09, TE1 1.13, backup RBs 0.70, backup QBs 0.52. Two causes:
1. Each player's xTD share was shrunk toward his position's mean share. The mean mixes starters and backups, so it pulled starters down and backups up.
2. Bucket TD rates are pooled across positions. Within a bucket, a QB carry scores 1.29× the pooled rate and an RB target 0.71×.

TD5 fixes cause 1. The prior is now the player's own carry or target share × his position's xTD share per unit of usage share (`PlayerModelConfig.td_share_prior="usage"`). Anytime log loss: dev −2.80/1000 (z −7.7, 6/6 seasons), holdout 2025 −3.43 (z −3.8), 2026 Weeks 1–14 −3.63 (z −3.5). After TD5: RB2+ 0.79, WR1 1.06, TE1 1.05.

TD6 (per-position rates, cause 2) helped on dev but not on 2025 or 2026; it stays off (`td_rate_prior_touches=None`). TD7 keeps only the QB rushing part (`qb_rush_rate_prior_touches=50`): QB carries inside the 2 are often sneaks. The starting-QB gap remains (1.44 after TD5): the projected xTD share runs 0.133 vs a realized 0.154, and QBs convert xTD into TDs at about 1.3×.

Against Kalshi `KXNFLTD` 1+ for 2026 Weeks 1–13 (130 games, 2,553 player-games, mid price at T−60), TD5 barely moves the gap: 0.4504 → 0.4502 vs the market's 0.4345 (z +5.2). Kalshi lists mostly starters, where the QB gap matters and TD5 changes little.

**Scheme features (2026-12-13).** Where the gap to Kalshi sits, 2026 Weeks 1–13: giving the model Kalshi's team-level TD total closes 3.0 of the 15.7/1000 gap; giving it Kalshi's split among teammates closes 9.2. So the gap is mostly in the split. Within a team the model sits lowest vs Kalshi on starting QBs (−0.26 log λ) and highest on backup RBs (+0.25). Tests (anytime log loss vs TD5; + = worse; keep rule as above):

| Feature | Dev 2019–24 | 2025 | 2026 | Verdict |
|---|---|---|---|---|
| Defense vs position: opponent's TDs allowed to QB/RB/WR/TE (rush and rec) vs projected, shrunk, split re-scaled per team | −0.01 to +0.79 (best k=10) | −0.07 to +0.64 | +0.52 to +1.50 | rejected |
| Same, from opportunity (realized xTD share vs projected share) | +0.94 to +1.68, worse 6/6 | +0.30 to +0.70 | +0.43 to +0.97 | rejected |
| Offense by position (the team's own TD or xTD residuals by position) | +0.02 to +2.27 | +0.04 to +1.36 | +0.84 to +2.07 | rejected |
| Player TD residual (his TDs over projected, shrunk) | +3.3 to +10.1 | +4.7 to +10.6 | +2.8 to +8.7 | rejected |
| QB TD shares from starts only | −0.10 (z −1.2, 3/6) | −0.23 | +0.51 | rejected |
| TD7 QB-only rushing rates | −0.28 to −0.30 (z −3.8 to −4.3; 2019 a tie) | −0.16 to −0.19 | −0.13 | kept |
| Coverage F1: defense man rate × position (walk-forward Poisson coefficient), receiving TDs re-split | +0.09 (z +1.6, 1/6) | +0.00 | — | rejected |
| Coverage F1-RZ: defense red-zone man rate × position | −0.26 (z −1.8, 5/6) | −0.28 (z −1.0) | — | rejected (misses z ≤ −2) |
| Coverage F2: receiver's target share vs man and vs zone, mixed at the defense's man rate | +0.03 (z +0.7, 1/6) | +0.04 | — | rejected |
| Coverage F2-RZ: same, defense red-zone man rate | +0.25 (z +2.6, 1/6) | +0.07 | — | rejected |

TD7 is the QB-rushing subset of the rejected TD6, chosen after TD6 failed on 2025/2026 and after a diagnostic over those seasons, so for TD7 2025/2026 show only "not worse" (z −0.9 and −0.6), not a confirmed gain. The gain sits on QB rows (dev −2.45/1000, 2025–26 −2.09), 2020 is the largest dev season. Its real out-of-sample check is 2026 Weeks 15+ and 2027. Opponent and offense tendencies by position are too weak to estimate from past games: every estimate added noise. The one real scheme effect is the QB sneak: starting QBs in the lowest-rushing quartile scored 2.0× their projected rushing TDs (1.2–1.6× in the others). TD7 moves starting-QB actual ÷ projected from 1.44 to 1.36; the rest is in the projected share (0.133 vs a realized 0.154), not conversion. Against Kalshi TD7 gains 0.14/1000 (gap +15.5, z +5.2). Kalshi does not lead on recent usage (correlation of its within-team gap with last-game opportunity 0.11, last-3 0.02; recent usage does not predict outcomes beyond the model), so its edge on the split is most likely news (inactives, roles). Coverage and personnel data (nflverse participation) end at 2025, so they cannot feed a 2026 model; FTN charting (2022+, with `is_qb_sneak`) does reach 2026 and is the one in-season scheme source left untested.

The coverage rows use nflverse participation (NGS) man/zone labels, which exist from 2018 (93–100% of pass plays) to 2025; 2018 is warm-up, and the league man rate jumps in 2023–24 (41–48% vs ~33%, a labelling change), so every rate is relative to the window's league mean (half-life 120 days, defenses shrunk with 150 plays, 40 red-zone plays). Coverage cannot be scored on 2026: no play-level labels exist for it. F1-RZ's coefficients keep their signs in every walk-forward fit (RB +1.0 to +1.8, WR −0.3 to −0.9 per unit of red-zone man rate above league: backs leak out against man near the goal line), but the gain is 0.26/1000, about 2% of the Kalshi gap, and live red-zone man rates are not in any free 2026 source (Sharp Football publishes season man/zone rates per team only). Run concepts (zone vs gap) have no free play-level history at all (PFF, SIS and Fantasy Points chart them; PFF's terms restrict betting and model use).

**Product.** The CLI TD column; the dashboard "Anytime TD" column and sort; the Discord TD table. The values are stored with an additive migration, then graded and tracked (Brier).

### Joint game simulation (`simulate.py`, `evmax project nfl-sim --team KC`)

**Per simulated game:**
1. Team targets and carries: Poisson × a Gamma game factor.
2. Shares: a Dirichlet-multinomial draw around the projected shares, with an "other" slot.
3. Catches are binomial; yards are per-catch Gamma and per-carry Normal, scaled by a shared team efficiency factor.
4. TDs are split by xTD share.
5. The QB's passing yards = the sum of his receivers' yards, and his passing TDs = the team's receiving TDs, in every simulation.

Parameters are fitted by method of moments on past seasons (`fit_sim_params`).

**Validation on the 2025 holdout** (`scripts/eval_nfl_joint_sim.py`, parameters fitted on 2019-24):

| Check | Result |
|---|---|
| Median MAE, simulation vs per-player model | receiving yards 18.94 vs 19.00, rushing yards 19.12 vs 19.22, passing yards 58.05 vs 57.99 |
| Sum identity | exact in every simulation |
| Correlation QB ~ WR1 | simulated +0.55 vs realized +0.46 ± 0.07 (slightly too strong) |
| Correlation WR1 ~ WR2 | +0.03 vs +0.05 |
| Correlation QB ~ RB1 | 0.00 vs −0.05 |
| Passing range | 13% of results below p10: the range inherits the model's +7-yard holdout passing bias |

The CLI shows stacks: P(QB and receiver both clear their medians) next to the product of the separate probabilities (about 32–35% vs 25%).

### Drive simulator (`drive_model.py`) — H8 rejected as a game-model feature

**Mechanism:**
- Drives start in four field-position zones.
- League outcome rates come per zone (TD, FG, defensive TD, safety, punt, turnover, downs, missed FG, end of half).
- Team TD-over-expected and FG-over-expected per drive are opponent-adjusted ridge ratings. Pace is a rating on drives per team-game.
- Next-drive start zones depend on the previous outcome; after a defensive TD the offense receives again.

`game_model.drive_points` gives the deterministic per-game mean of 2,000 simulations. It is available as the `drive` combiner feature, which is off by default.

**Evaluation, dev 2019-24** (`scripts/backtest_nfl_drive_sim.py`, 1,599 games):

| Model | Margin MAE | Total MAE | Sum |
|---|---|---|---|
| Drive simulator alone | 10.262 | 10.948 | 21.210 |
| Game model | 10.192 | 10.549 | 20.741 |
| Game model + drive feature | 10.191 | 10.556 | 20.746 |
| Closing line | 9.843 | 10.352 | 20.195 |

Adding the feature changes the dev score by +0.005, which is noise. It is not better in a majority of seasons. The ridge ratings already carry what the drive structure knows. The simulator stays as a tool (score distributions, standalone evaluation), not as a default input.

## Model picks (2026-10-10) — pick layer + graded record

Module `evmax/nfl_projections/picks.py`. CLI: `evmax project nfl` (picks shown), `nfl-run` / `nfl --log` (recorded), `nfl-record` (record). Backtest: `scripts/backtest_nfl_model_picks.py`. Tests: `tests/test_nfl_picks.py`.

**What it does.** Each game gets a pick against the nflverse consensus line, the way public model pages show one:
- **Spread:** the side the model prefers. Edge = points of disagreement.
- **Total:** over/under on the model's MEDIAN total (`TOTAL_MEDIAN_SHIFT` = −0.9). The game model projects the mean; totals are right-skewed and lines sit near the median, so mean-based picks took the over 64% of the time.
- **Check flags:** big edge (5+), starting-QB change (|delta| > 0.05 EPA/dropback), Week 14+. These are where the model most often misses news.
- **No cover probability.** The model's own P(cover) at the line is overconfident: picks rated 62–73% covered 49–51% (2011–25).

**Record.** `nfl_picks` in projections.db (beside the `store.py` tables) keeps each game's FIRST pre-kickoff pick and the line it was made against, and never re-prices it — unlike the projections, which are rewritten until kickoff. `evmax project nfl-run` (the scheduled Tuesday run sets the pick, the Friday/Sunday refreshes cannot move it) and `evmax project nfl --log` record picks; `nfl-resolve` / `nfl-run` grade them through `pipeline.resolve_pending`. `nfl-record` shows the record, graded twice: at the published line (how public pages grade) and at the close. It also reports how far the line moved toward the pick.

**Dashboard (2026-10-10).** The Projections tab's NFL games show the pick as the row's Outcome: the spread side and over/under with edges in points, check flags as badges, and W/L once graded (tooltip: the result at the close). The stored view shows the recorded (frozen) pick; a stored game without one gets a pick made against its last stored line, graded but marked not recorded. A Run shows the pick against the current line. The season summary adds the pick record (`NflProjectionEngine._pick_record_lines`). The shared row carries it as `game_row(pick=...)` / `base.pick_payload`, so another engine can add picks without UI changes.

**Stake sizing (2026-10-11).** Each pick carries a calibrated win probability: logistic `sigmoid(a + b·min(edge, 8))` fit on the 2011–25 picks graded at the close, then shrunk per coefficient by the positive-part James–Stein factor `max(0, 1 − 1/z²)` so noise sizes nothing (`scripts/backtest_nfl_model_picks.py --calibration`). Raw spread fit: b +0.0097 (z +0.5) → shrunk to a flat 50%. Raw total fit: b +0.024 (z +1.1) → 50.8% at an 8-pt edge. Stake = `picks.stake_fraction`: Kelly fraction (default ½) × full Kelly at the chosen price, capped at 5% (evmax's per-bet cap). Prices are a −110 book or a ~50¢ exchange contract plus that venue's fee (`picks.price_presets`, from `evmax/fees.py`). So the stake is $0 at −110 and at Kalshi taker/maker for nearly every pick; before 2026-10-19 only the Polymarket US maker rebate (−0.0125, flat) made a 50% pick +EV; since then it is tiered by maker volume and our Tier 1 earns none, so a 50% pick is 0 EV at every venue. The dashboard computes stakes client-side from a bankroll / price / Kelly bar (remembered per browser) and sizes only games not yet kicked off. The CLI equivalent is `evmax project nfl --bankroll 1000 [--odds -110] [--kelly 0.5]`. The model's own P(cover) is never used (62–73% rated, ~50% realized).

**Backtest (walk-forward, 2011–25, combiner from 2010; 2020–25 margin MAE 10.128 ≈ shipped 10.132).**

| Spread picks | Record | Win % |
|---|---|---|
| vs the close, all seasons | 1917-1901 | 50.2% |
| vs ESPN opening line (2014–16, late 2023–25) | 732-730 | 50.1% |
| Weeks 1–4 vs the close | 480-448 | 51.7% |
| Weeks 1–4 vs the opener | 166-142 | 53.9% (z +0.5 vs 52.4%) |
| No check flag vs the close | 1155-1105 | 51.1% |

- No season, week window or edge size beats 52.4% at the close.
- **The opener moved toward the pick 699 times vs 492 (+0.40 pts).** The model anticipates line moves; it does not beat the closing number.
- O/U vs the close: 49.8% with the median total (48% overs) vs 49.7% with the mean (64% overs).
- ESPN carries opening lines only for 2014–16 ("Opening" provider) and from late 2023 (ESPN BET, then DraftKings). Pre-2014 and 2017 to mid-2023 have none.

**2026 Weeks 1–4 (64 games), spread picks:** 36-28 vs Pinnacle's Tuesday-noon line, 34-30 vs DraftKings' opener, 30-31 vs the close (Week 1 5-11, Week 2 8-8, Week 3 11-5, Week 4 12-4 vs Tuesday). On the 32 Weeks 3–4 games two public model pages graded, ours went 23-9 vs Tuesday (Sasser 21-11, Sam 26-6); our model correlates 0.95 with Sasser's.

**Feature tests run for this (all rejected or below the keep rule):** snap-weighted injury report (margin −0.028 dev, t −1.5; the market already moves 0.5–0.7 pts per starter out), pass/rush split ratings and style/strength interactions (null), a draft-round QB prior (QB-change games −0.13, t −1.9, but driven by 2024–25; all games −0.007).

## Live roster and simulation fixes (2026-10-10)

Trigger: the 2026 Week 5 SF @ SEA simulated box score listed Jadarian Price (on injured reserve) and its numbers looked low. Three defects, fixed and measured below.

**1. Reserve-list players leaked into the expected roster.** The live roster is the team's last-3-games players minus the week's injury report (Out/Doubtful) and the ESPN feed. A player moved to injured reserve drops off the injury report (Price: Out in Week 4, absent in Week 5), and the ESPN path could not catch him: the league feed keeps only recently updated entries, and the scanner's `InjuryReportAgent` drops "Injured Reserve" (no win-probability weight) and decays any Out older than 14 days. Demarcus Robinson (SF, IR since Week 3) and KhaDarel Hodge (cut) leaked the same way.

- Fix: nflverse weekly rosters (`data.ensure_rosters` / `load_rosters`, `player_model.roster_unavailable`). A recent player plays only if his week's status is ACT (INA = game-day inactive counts on the week's own roster). Validation that the status is pre-game: 99.97% of 2016–26 skill players who played a week are ACT on that week's roster.
- The ESPN feed is now read raw (`live.parse_espn_injuries`), not through the scanner agent.
- **Redistribution of their usage was rejected** (`PlayerModelConfig.roster_out_redistribution`, default off). `scripts/backtest_nfl_player_projections.py --holdout`: dev_score 0.92456 → 0.93185 (reserve-only 0.92846, practice squad / released only 0.92989); holdout receiving MAE 19.00 → 19.18, rushing 19.22 → 19.52. Departing players are mostly replaced by signings with no recent games. They are dropped from the roster; their usage stays unassigned. Known cost: SEA Week 5, Emanuel Wilson's rushing median is 33 vs Kalshi's ~63 with Price and Charbonnet out. A position-aware rule (a back's carries to the backs) is the untested next step. ESPN Out/Doubtful still redistribute (the injury report's rule); its reserve statuses only drop.

**2. Stale starting QB.** The order was override > nflverse schedule > last start. The schedule kept Drew Lock as SEA's starter for Weeks 3–5 while Sam Darnold started. New order (`live.pick_starter`): override > the nflverse depth chart's highest QB not ruled out (injury report, weekly roster, ESPN) > last start > schedule, with one exception: a depth-chart QB1 listed Questionable who did not start the team's last game yields to that game's starter (a QB returning from injury stays first on the chart before he is cleared — CHI Week 5, Caleb Williams vs Tyson Bagent). `scripts/eval_nfl_starter_sources.py`, team-games of Weeks 2+, pre-game information only (the chart before game day, no game-day inactive list — a first version of this eval read the inactive list and overstated the plain depth rule's 2025 accuracy at 99.2%):

| Rule | 2025 all | 2025 changed starter | 2026 all | 2026 changed |
|---|---|---|---|---|
| Shipped (depth chart + Questionable exception) | 98.4% | 86.4% (n 59) | 99.0% | 90.0% (n 10) |
| Depth chart, no exception | 97.1% | 86.4% | 99.0% | 90.0% |
| Depth, unless schedule and last start agree | 98.2% | 84.7% | 96.9% | 70.0% |
| Schedule first (old) | 98.4%* | 94.9%* | 94.9% | 70.0% |
| Last start | 93.4% | 42.4% | 94.9% | 50.0% |

\* Completed seasons' schedule QB columns appear to be backfilled with the actual starter (2020–23 agree 99.8–100%), so only 2026 is a fair comparison for the schedule. Seasons ≤ 2024 have one weekly depth chart, which named the starter less often than the last start (92% vs 95–96% in a first run), so only the 2025+ dated snapshots are used. Backup QBs are dropped from the roster once the starter is known.

**3. The simulation diluted every player on a live roster.** `simulate_team` splits team volume by shares that are each player's share *in games he played*. The validated evaluation fed it only players who played; live it got everyone from the last 3 games. Before fixes 1–2, 2025 live rosters held 13.8 players per team (19% did not play), share sums 1.12 targets / 1.15 carries, and simulated medians ran 9–13% below the per-player model. Fixes 1–2 alone bring the live roster to 11.9 skill players (8.7% do not play), share sums 1.04 / 1.02 — the who-played roster's 1.03 / 1.02.

- Fix: a participation draw. `player_model.PARTICIPATION` gives P(plays) by (games played of the team's last 3, played the team's last game, Questionable). `scripts/fit_nfl_participation.py` fits it on 2019–24 pre-game rosters (`player_model.pregame_rosters`, skill positions, starting QB excluded; n 36,168); 2025 holdout mean 0.905 predicted vs 0.902 played, every probability bin within 3.5 pp, Brier 0.070 vs 0.089 for a constant. Each simulation draws who plays and splits shares among them; a player's line is over the simulations he plays in.
- `scripts/eval_nfl_joint_sim.py --roster live [--no-participation]` (results above or below the simulated median; ideal 50%):

| 2025 holdout (2024 confirmation) | Who played | Live, no participation | Live, participation |
|---|---|---|---|
| Receiving: actual > sim median | 48.4% (50.8%) | 50.1% (51.7%) | 47.4% (49.7%) |
| Rushing: actual > sim median | 49.3% (50.3%) | 51.3% (51.9%) | 49.4% (49.8%) |
| Receiving median MAE | 18.95 (19.36) | 19.05 (19.57) | 19.04 (19.52) |
| Rushing median MAE | 19.12 (19.74) | 19.67 (20.42) | 19.60 (20.28) |
| Anytime TD Brier | 0.1583 (0.1594) | 0.1626 (0.1628) | 0.1621 (0.1623) |
| QB ~ WR1, simulated (realized 0.46 / 0.45) | 0.545 (0.542) | 0.546 (0.542) | 0.511 (0.502) |

Participation improves every median MAE, the TD Brier and the QB–WR1 correlation in both seasons; receiving medians overshoot slightly in 2025 (47.4%). 2024 is a confirmation, not a clean holdout: the participation table was fitted on 2019–24. (The first table shipped in this change was fitted on a population that included offensive linemen and under-predicted skill players by 2–7 pp; an independent review caught it, and `played_last` was also mislabelled across teams after a bye — both fixed before these numbers.)

**Display.** Simulated cells show the mean as a sub-line ("avg 95"); a player below a 90% chance to play is labelled; each team ends with a Team total row (players not listed included; receiving yards = the QB's passing yards). Medians are right for props but add up to less than the team total.

## 8. Risks and limits

- **The market stays more accurate.** Display the model's tracked accuracy honestly.
- **Data limits.** No free in-season routes; early-season nflverse 404s (the cache already tolerates them); weekly reseed and staleness guards are required at season boundaries.
- **Player single-game noise caps any model.** Receiving-yards MAE about 20+ even for the market.
- **Effort estimates are rough** and assume reuse of the components in §2.

## Sources

- Benchmarks: [ThePredictionTracker NFL results](https://www.thepredictiontracker.com/nflresults.php?year=25); [nfelo model performance](https://nfeloapp.com/games/nfl-model-performance/); [nfelo market regression](https://nfeloapp.com/analysis/using-market-regression-to-improve-prediction-accuracy-in-the-nfl).
- Methodology: [ESPN FPI guide](https://africa.espn.com/blog/statsinfo/post/_/id/123048/a-guide-to-nfl-fpi); [nfelo](https://github.com/greerreNFL/nfelo); [nfelo HFA tracker](https://www.nfeloapp.com/tools/nfl-home-field-advantage-hfa-tracker/); [Inpredictable](https://inpredictable.com/p/methodology.html); [Lopez & Bliss 2024 (bye)](https://arxiv.org/abs/2408.10867); [Benz, Bliss & Lopez 2024 (HFA)](https://arxiv.org/abs/2401.16392); [Smith et al. 2013 (travel)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3825451); [Baker & McHale 2013](https://salford-repository.worktribe.com/output/1432547/forecasting-exact-scores-in-national-football-league-games); [Moyer et al. WSC 2024](https://informs-sim.org/wsc24papers/con253.pdf).
- Player modeling: [4for4 WR stability](https://www.4for4.com/2023/preseason/most-predictable-wide-receiver-stats); [Football Perspective per-route rates](https://www.footballperspective.com/yards-per-route-run-yards-per-target-and-targets-per-route-run/); [ffopportunity](https://github.com/ffverse/ffopportunity); [Ben Gretch, projection lessons](https://bengretch.substack.com/p/biggest-lessons-learned-about-all); [The Analyst projections](https://theanalyst.com/articles/explaining-the-analysts-weekly-nfl-fantasy-football-projections); [Sharp Football, game flow](https://www.sharpfootballanalysis.com/analysis/we-might-not-be-as-good-at-predicting-game-flow-as-we-think/amp/).
- Simulation: [NFLSimulatoR](https://ar5iv.labs.arxiv.org/html/2102.01846); [Goldner 2012](https://ideas.repec.org/a/bpj/jqsprt/v8y2012i1n9.html); [nflWAR](https://arxiv.org/abs/1802.00998); [fastrmodels](https://cran.case.edu/web/packages/fastrmodels/refman/fastrmodels.html); [Huddle player props overview](https://huddle.tech/wp-content/uploads/2024/02/Technical-Overview-of-Huddles-Player-Props-1.pdf); [scoringRules multivariate scores](https://rdrr.io/cran/scoringRules/man/scores_sample_multiv.html).
- Data: [nflreadr data schedule](https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html); [participation](https://nflreadr.nflverse.com/reference/load_participation.html); [injuries](https://nflreadr.nflverse.com/reference/load_injuries.html).
