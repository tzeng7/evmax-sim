# Model-only betting test: NCAAB possession sim vs the market price

Question (owner, 2026-12-08): if we bet our own simulation's probability against
the market whenever the market price is cheaper, with a confidence level on the
gap, do we make money?

## Pre-registration (written 2026-12-08, before any result was read)

**Sector.** NCAAB men's, ESPN D1 box-score cache (`data/backtest/college_efficiency/mens`).

**Seasons.** 2023-24 = TRAIN (used only to estimate the model's error σ).
2024-25 and 2025-26 = HOLDOUT, scored once.

**Model.** The production `ncaab_possession_sim` code path
(`simulate_matchup_vectorized`, shared shrinkage `SHRINK_K=6`, `MIN_GAMES=4`,
10,000 simulations, possessions clip [55, 90], `PTS_STD=1.10`), standalone, with
no sharp blend. The state is point-in-time: it is re-solved every 7 days from
this season's games, and a game uses the newest seed whose cutoff is at least
1 day before the game date. The home-court edge applies on neutral-site games, as
in live. Context only: the analytic `ncaab_efficiency` Φ(margin/10.5) probability.

**Market.** ESPN odds documents (`data/backtest/line_history/_cache/ncaab/odds`).
The first non-live provider row with American moneylines for both teams at both
open and close is used. Devig = power method (the production default).
Data-quality drops: overround outside [0.0, 0.12], or a devigged home-probability
change from open to close greater than 0.30 (a mis-signed or swapped line).

**Entry.** OPEN (primary: the model's known value is predicting line moves) and
CLOSE (secondary).

**Pricing.**
- KALSHI-EQUIVALENT (primary): buy the side at its devigged market probability
  plus the Kalshi taker fee `0.07·p·(1−p)`. This ignores the bid-ask spread and
  cent rounding, so it is optimistic for the bettor.
- RETAIL: buy at the posted American odds (vig included).

**Rules.** At most one bet per game: the side with the larger edge,
edge = p_model(side) − breakeven price(side).
- Edge thresholds: edge > 0, ≥ 2, 4, 6, 8, 10 pp.
- Confidence gate: bet when P(true p > breakeven) ≥ c under true p ~ N(p_model, σ²),
  that is, edge ≥ z_c·σ, for c ∈ {0.80, 0.90, 0.95}. σ = SD(p_model − p_close_devig)
  on TRAIN games. That SD contains market error too, so it is a slight
  over-estimate of the model's own error. That makes the gate conservative.

**Primary rule.** Confidence gate c = 0.90, OPEN entry, KALSHI-EQUIVALENT pricing.

**Metrics.** Flat $1 stake. ROI = profit / stake. 95% CI by bootstrap over game
dates (2,000 resamples). Also: hit rate vs mean model probability on the bets
taken (overconfidence), and CLV of OPEN entries = side's devigged close
probability − entry price, in pp.

**Verdict (primary rule, HOLDOUT pooled).**
- SUPPORTED: ROI 95% CI lower bound > 0, ROI > 0 in each holdout season, and ≥ 200 bets.
- REFUTED: ROI 95% CI upper bound < 0.
- INCONCLUSIVE: otherwise.

Every other rule is context and cannot change the verdict.

Script: `scripts/backtest_ncaab_model_only_betting.py` (read-only, caches only).

## Results (run 2026-12-08)

Sample: 4,517 TRAIN games; 9,422 HOLDOUT games (2024-25: 4,719; 2025-26: 4,703).
σ (SD of sim − devigged close, TRAIN) = 9.25pp.

**Verdict (primary rule): INCONCLUSIVE.** Conf 0.90, OPEN, Kalshi-equivalent:
1,187 bets, ROI −0.9%, 95% CI [−19.0%, +21.3%], 2024-25 +5.5% / 2025-26 −7.8%.

### Holdout Brier

| Probability | Brier | vs close, per 1000 |
|---|---|---|
| Possession sim | 0.19363 | +9.95 |
| Efficiency Φ | 0.19301 | +9.33 |
| Open (devig) | 0.18497 | +1.30 |
| Close (devig) | 0.18368 | 0 |

Blend `w·close + (1−w)·sim`: Brier falls monotonically as w rises to 1.0
(0.85 → 0.18394, 0.95 → 0.18372, 1.0 → 0.18368). On this data the best weight on the model is zero.

### Betting rules (holdout, OPEN entry, Kalshi-equivalent price)

| Rule | Bets | ROI | 95% CI | Hit | Model p | Price | CLV (net of fee) |
|---|---|---|---|---|---|---|---|
| edge > 0 | 8,152 | −6.5% | [−11.6, −1.1] | 33.7% | 41.6% | 34.9% | −1.34pp |
| edge ≥ 4pp | 5,078 | −10.3% | [−17.9, −2.5] | 27.9% | 39.6% | 30.0% | −1.27pp |
| edge ≥ 8pp | 2,618 | −9.3% | [−20.4, +3.8] | 24.5% | 39.6% | 26.5% | −1.16pp |
| conf 0.80 | 2,716 | −10.2% | [−21.3, +2.5] | 24.4% | 39.5% | 26.6% | −1.18pp |
| conf 0.90 (primary) | 1,187 | −0.9% | [−19.0, +21.3] | 24.3% | 42.2% | 25.1% | −1.08pp |
| conf 0.95 | 593 | +5.5% | [−23.4, +37.9] | 21.9% | 44.0% | 23.3% | −1.08pp |

At retail prices every rule loses 9–19% (most CIs below zero). The full
open/close × Kalshi/retail grid is in the script output.

### Why

1. **The model is under-confident.** Mean |p − 0.5| is 0.176 for the sim vs 0.216
   for the market. The sim rates 80–90% favorites at 84% (market 90%, realized 90%),
   and 10–20% underdogs at 16% (market 8%, realized 5%). Almost every "edge" is an
   underdog: mean bet price 23–35%.
2. **Disagreements resolve toward the market.** Where the sim is 11–21pp above
   the close, realized − close is −1.1 to −1.3pp (SE 1.3–1.8). Where it is
   11–19pp below, realized − close is +0.1 / −0.4pp. The market price is
   calibrated, and the model's disagreement carries no outcome information.
3. **The hit rate equals the price, not the model.** For edge > 0, the model says
   41.6%, the price is 34.9%, and the bets win 33.7%.
4. **The confidence gate selects longshots.** A larger required gap selects cheaper
   contracts. Their payoff variance makes the CIs ±20–30pp, so the positive point
   estimates at conf 0.90/0.95 are noise (the two seasons flip sign).
5. **CLV is about zero before fees.** The open-entry CLV of −1.1 to −1.3pp includes the
   Kalshi fee (~1.5pp at a 25–35c price), so gross CLV is about +0.2 to +0.4pp. This is
   consistent with the weak open→close slope (b ≈ +0.03,
   `scripts/backtest_ncaab_open_close_slope.py`).

### Limits

- Retail moneylines (mostly ESPN BET), not Kalshi asks. The Kalshi-equivalent
  price ignores the spread, so it flatters the bettor.
- One model (the production NCAAB sim). Other sectors are not tested here, though
  the earlier walk-forward results (tennis, NFL, MLS) point the same way.
- Re-solving the PIT state is weekly with a 1-day lag, as in live.
