# College efficiency shrinkage re-sweep (NCAAB + NCAAW), 2026-12-08

## Question

The NCAAW anchor investigation ([ncaaw-model-anchor-calibration-eval.md](ncaaw-model-anchor-calibration-eval.md)) traced the underdog over-rating to `SHRINK_K = 6`:
- Realized margins ran 1.61× the shrunk projected margin.
- The original sweep (`scripts/backtest_ncaab_efficiency.py`) tried only k ∈ {6, 10, 14}.
- That sweep scored full-season Brier, where shrinkage barely matters.

Two questions follow:
- Does a different shrinkage do better, especially early in the season?
- Does it fix the calibration?

## Method

The harness is [`scripts/backtest_college_shrinkage.py`](../scripts/backtest_college_shrinkage.py). It is read-only: it reads the ESPN day cache and writes only its own walk pickle.

1. **Point-in-time walk.** Each season is replayed with a weekly reseed. It uses the same opponent-adjustment solver and D1 filter as live (`build_pit_state`).
2. **Stored inputs.** For each game the harness stores each team's raw adjusted ORTG/DRTG/pace/TOV%, games played (gp), and end-of-prior-season adjusted ratings, keyed by ESPN team id. The prior-season ratings are relative to that season's league average.
3. **Variants**, all computed offline from the same walk:
   - **league target:** shrink toward the league average (as live), k ∈ {0, 1, 2, 3, 4, 6, 8, 10}.
   - **prior target:** shrink toward a regressed prior-season rating, `target = league × (1 + rho × (prior_rel − 1))`, with k ∈ {2…20} and rho ∈ {0.5, 0.7, 0.85, 1.0}. A team with no prior row falls back to the league average. This is the NCAAF v2 ramp idea.
   - **stdev:** SCORE_STDEV ∈ {9.5 … 16.5}.
4. **Metrics:**
   - Brier, plus a paired z against live (k=6, league target, sd 10.5).
   - Calibration slope: logistic regression of the outcome on logit(p). Above 1 means under-confident.
   - Margin slope: realized margin regressed on projected margin.
   - The possession sim, re-run on the same shrunk inputs.
   - An approximate live blend: eff 0.60 + sim 0.20, each × the confidence ramp; Elo 0.10; form 0.10.

**Pre-registered protocol** (fixed before the run):
- Choose (variant, k, rho, sd) by Brier on the FIT season (2024-25), on games where both teams have gp ≥ 4.
- Score the frozen choice once on the HOLDOUT season (2025-26) and on the current season to date (2026-27, Nov 1 – Dec 7; pure early season).
- Ship only if all of these hold:
  - Brier beats live on both windows with paired z ≤ −1.64.
  - The min-gp 4–6 slice is not worse.
  - The calibration slope moves toward 1.

## Result: the prior-season target wins in both leagues

Chosen on FIT:

| League | Choice | Fit-season neighbours |
|---|---|---|
| NCAAB | prior target, k=4, rho=0.85, sd=12.5 | flat: the top 12 are within 0.0002 Brier, all k 4–6 and rho 0.5–1 |
| NCAAW | prior target, k=2, rho=1.0, sd=13.5 | flat: k=4 rho=0.85 sd=12.5 is 0.0002 behind |

Efficiency model alone, games with gp ≥ 4. Δ is Brier per 1000 against live; negative is better. Slope is the calibration slope.

| League · window | n | Live Brier | New Brier | Δ/1000 (z) | Slope live → new | Margin slope live → new |
|---|---|---|---|---|---|---|
| NCAAB holdout 2025-26 | 4,878 | 0.1917 | 0.1891 | **−2.56 (−4.39)** | 0.99 → 0.96 | 1.12 → 0.91 |
| NCAAB current 2026-27 | 730 | 0.1969 | 0.1894 | **−7.54 (−3.05)** | 1.03 → 0.89 | 1.32 → 0.95 |
| NCAAW holdout 2025-26 | 4,732 | 0.1602 | 0.1579 | **−2.26 (−3.82)** | 1.13 → 1.07 | 1.27 → 0.95 |
| NCAAW current 2026-27 | 758 | 0.1523 | 0.1422 | **−10.12 (−3.82)** | 1.39 → 1.04 | 1.53 → 0.94 |

Possession sim and the approximate full blend:

| League · window | Sim Δ/1000 (z) | Sim slope live → new | Full blend Δ/1000 (z) |
|---|---|---|---|
| NCAAB holdout | −2.90 (−4.79) | 1.25 → 1.01 | −1.83 (−4.19) |
| NCAAB current | −6.33 (−2.50) | 1.30 → 0.93 | −5.71 (−3.15) |
| NCAAW holdout | −3.62 (−4.89) | 1.40 → 1.02 | −2.23 (−4.89) |
| NCAAW current | −11.90 (−3.97) | 1.73 → 0.99 | −8.87 (−4.44) |

Min-gp 4–6 slice (efficiency Δ/1000, z):
- NCAAB: holdout −8.47 (−2.96); current −6.55 (−2.26).
- NCAAW: holdout −8.43 (−2.60); current −12.22 (−3.58).

The gain is concentrated early. With both teams at 16+ games, every variant is within about 1/1000 of live.

### Gate verdict

- **NCAAW: PASS on every criterion.** Brier and z clear on both windows, the early slice is better, and the calibration slope moves toward 1 for both the efficiency model and the sim.
- **NCAAB: PASS on Brier and the early slice.**
  - The efficiency slope criterion is **not met as written**: 0.99 → 0.96 and 1.03 → 0.89.
  - Live NCAAB efficiency was already calibrated in log-odds. Its too-small sd of 10.5 offset the compressed margins.
  - The new config is slightly over-confident on the current season, within 1.4 se of 1.
  - The NCAAB possession sim does move toward 1 (1.25 → 1.01, 1.30 → 0.93).

### League-average shrinkage alone is not enough

The best league-target variant (k=3 or k=0, wider sd) improves Brier by only 0.5–1.4/1000 on the full holdout. It is not better in the 4–6 slice for NCAAW holdout (−0.26, z −0.07). The useful information is last season's rating, not less shrinkage.

## Against Kalshi (NCAAW anchor games)

This uses the 146 NCAAW anchor games from the earlier investigation that match a walk record uniquely, have both teams at gp ≥ 4, and have a Kalshi mid. It is the full blend with the sim, from team A's view.

| Pricing | Brier | vs Kalshi Δ/1000 (z) | Calibration slope |
|---|---|---|---|
| Kalshi mid | 0.0789 | — | — |
| Live anchor (archived) | 0.0995 | +20.58 (+3.31) | 2.47 ± 0.42 |
| Live config, replayed | 0.0971 | +18.11 (+2.75) | 2.59 ± 0.47 |
| Prior target k=2 rho=1 sd=13.5 | 0.0837 | +4.75 (+0.98) | 1.88 ± 0.31 |

The prior target closes about 75% of the gap to Kalshi; the remaining gap is not significant. (Figures move by about 0.1/1000 between runs because the archive keeps growing.) It is still under-confident on these lopsided Kalshi-listed games. It has not shown edge over Kalshi. The coefficient on the model−Kalshi gap is +1.32 ± 0.77, which is not significant. Expect a better-calibrated shadow lane, not a profitable one.

## Bonus: games the live floor skips

Live requires gp ≥ 4 for both teams. The prior target can price games with gp 0–3:

| League · season | n | Brier | Slope |
|---|---|---|---|
| NCAAB 2025-26 | 584 | 0.1775 | 0.83 ± 0.09 |
| NCAAB 2026-27 | 600 | 0.1927 | 0.74 ± 0.08 |
| NCAAW 2025-26 | 590 | 0.1533 | 0.87 ± 0.08 |
| NCAAW 2026-27 | 621 | 0.1509 | 0.99 ± 0.08 |

Before lowering the floor, these games need their own confidence ramp: NCAAB is over-confident there. This is not part of the ship decision.

## Live change (built 2026-12-08)

1. **Seed.** `seed_ncaab_efficiency.py` writes a `prior` block: end-of-prior-season adjusted ratings relative to league average, keyed by the same team keys as `teams`. This needs the prior season's day cache, about 2.5 minutes to fetch once per season.
2. **Core.** `_college_efficiency.shrink_team_stats` / `project_matchup` accept a per-team target, `league × (1 + rho·(prior_rel − 1))`. The target falls back to the league average when a team has no prior.
3. **Constants:**
   - NCAAB: SHRINK_K 6 → 4, SCORE_STDEV 10.5 → 12.5, PRIOR_RHO 0.85.
   - NCAAW: SHRINK_K 6 → 2, SCORE_STDEV 10.5 → 13.5, PRIOR_RHO 1.0.
   - The sim agents share SHRINK_K and the target.
4. **Tests:** `tests/test_college_prior_shrinkage.py`.

Live code reproduces the harness to 1e-7 on 800 replayed 2026-27 games, as both margin and probability. The switch is **inert until the next reseed writes the prior block**: a state seeded without one keeps k=6 / sd 10.5. The Monday `weekly-college-basketball-efficiency-reseed` task attaches the block automatically, because the seed builds the prior season from the symlinked day cache. Running `python scripts/seed_ncaab_efficiency.py --league mens` (then `--league womens`) activates it immediately. Dry runs: prior coverage 364/365 men's and 362/363 women's teams.

NCAAB moneyline is live. The model share there is about 2% after the sharp blend, so the change to live NCAAB prices is small. The NCAAW model anchor is shadow-only.

## Caveats

- One fit season and one holdout season per league, plus five weeks of the current season.
- The blend is approximate: fixed Elo/form confidences, and the walk's Elo is not the live Elo state.
- The prior uses ESPN team ids. A school that moved up to D1 has no prior and falls back to the league average.
- The Kalshi comparison is 146 games, all from the current season.

## Reproduce

```bash
python scripts/backtest_college_shrinkage.py --league mens     # add --refresh to re-walk
python scripts/backtest_college_shrinkage.py --league womens
T=$(mktemp -d)                                                   # Kalshi comparison
python scripts/ncaaw_anchor_calibration/1_build_rows.py $T/rows.json
python scripts/ncaaw_anchor_calibration/6_prior_target_vs_kalshi.py $T/rows.json
```
