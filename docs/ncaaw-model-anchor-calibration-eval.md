# NCAAW model-anchor moneyline: why it overrates underdogs (2026-12-08)

## Question

The canonical eval (`evaluation.run_eval`, the dashboard Eval tab) for `ncaaw` showed the model-anchored moneyline shadow lane at
−30.6% ROI net of fees over 190 games. On those rows the model said 33.6%, the
teams won 22.5% and Kalshi priced them at 24.2%. Is this a model bias or only the
EV gate selecting noise?

## Answer

It is a model bias, and the EV gate then amplifies it.

1. The blend is under-confident on every game, not only the logged ones. The
   point-in-time model-anchor price is archived for every Kalshi NCAAW game
   (`archived_sharp_odds`, `book='evmax_model'`). On 642 resolved games the
   model's underdog was rated 28.3% and won 23.2% (+5.0pp). Calibration slope
   (logit(win) on logit(model)) = **1.60, se 0.14**; 1.0 is calibrated, >1 is
   too compressed toward 50%.
2. The cause is the efficiency shrinkage. `SHRINK_K = 6` shrinks each team's
   ratings toward the LEAGUE AVERAGE by `k/(gp+k)`. Live games so far have 4–8
   games played, so the ratings are shrunk by 40–60%. Realized margin = 1.61 ×
   the shrunk predicted margin (se 0.06); with no shrinkage it is 0.84×. The
   compression is worst at 4–6 games played (slope 1.78) and eases with games
   (1.38 at 8+). Elo is roughly calibrated (slope 0.92). The blend is more
   compressed than the efficiency model alone (1.60 vs 1.27).
3. The EV gate picks the worst of it. When the model rated its underdog >10pp
   above Kalshi (72 games), the model said 28.7%, Kalshi 12.6%, and the underdog
   won 6.9%.
4. A fix corrects calibration but does NOT create edge. Walk-forward (each day
   scored by a Platt fit on earlier days only, 468 games): raw blend Brier
   0.1640; Platt-calibrated blend 0.1607; un-shrunk efficiency margin + Platt
   0.1594 (best). Against Kalshi on the same games (n=208) every variant is
   still worse (+10.4 to +16.6 Brier/1000, z +1.9 to +3.3), and none adds
   information beyond the Kalshi price (coefficient on model−Kalshi between
   −0.49 and −0.10, se ≈ 0.3).

## Same root cause in NCAAB

`docs/model-only-betting-eval.md` (same day) found the NCAAB possession sim
rating big underdogs at 16% vs 5% realized. NCAAB and NCAAW share the
`_college_efficiency` shrinkage and both ship `SHRINK_K = 6`. That K was swept
on FULL-SEASON Brier (`scripts/backtest_ncaab_efficiency.py`), where most games
have gp ≫ 6 and the shrinkage barely matters; the early season, where it
dominates, was never scored on its own.

## What this means

- The NCAAW model-anchor "EV" is calibration error, not edge. The lane is
  shadow with Kelly 0 and hidden from the play list, so no money is at risk.
- Shrinking toward the league average is the wrong prior for college
  basketball, where team strength varies hugely and persists across seasons.
  The candidate fixes, best first: (a) shrink toward a regressed prior-season
  rating (the NCAAF v2 ramp); (b) a much smaller K with a re-fitted
  SCORE_STDEV (realized residual SD is ~14 vs the 10.5 shipped); (c) a Platt
  layer on the blend. Any of them must be validated in the walk-forward harness
  with an early-season slice and a calibration-slope check, for both leagues.
- Expected gain is calibration (~4–5 Brier/1000 on NCAAW), not profit: Kalshi
  NCAAW prices are better than any variant tested.

## Caveats

- One partial season (Nov 17 – Dec 8), 642 games; 291 have a usable Kalshi
  price (two-sided book, spread ≤ 15c, snapshot within 3h of the model).
- Component probabilities are rebuilt from git-committed state (efficiency:
  7 weekly reseeds; Elo: 24 versions), using the newest version committed
  strictly before the game day. Commit time can precede the moment main
  picked the state up, so a few games may have been priced on the prior state.
- The possession sim and form are not rebuilt; the blend-vs-efficiency
  comparison uses the archived blended probability.
- The 145 neutral-site games still get the home edge on team A (as live does).

## Reproduce

Read-only against `data/archive.db`, the ESPN day cache and git history:

```bash
D=scripts/ncaaw_anchor_calibration; T=$(mktemp -d)
uv run python $D/1_build_rows.py $T/rows.json
uv run python $D/3_calibration_vs_kalshi.py $T/rows.json
uv run python $D/2_components.py $T/rows.json $T/comp.json
uv run python $D/4_component_slopes.py $T/comp.json
uv run python $D/5_walkforward_fixes.py $T/comp.json
```
