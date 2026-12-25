# Model-information report: does a model's disagreement with Pinnacle help?

2026-12-11. Code: `evmax/agents/cleanup/model_information.py`, CLI
`scripts/model_information_report.py`, tests `tests/test_model_information.py`.

## Question

Pinnacle is the better forecaster overall, so the blend leans on it (sharp
weight 0.85 plus the favourite–longshot re-blend leaves the models about 2% of
the price). If the price equals Pinnacle's, the models add nothing. A model can
still add value when PART of its disagreement with Pinnacle is information
Pinnacle does not have yet. Until now each sector's model weight was a judgment
call. This report measures that part per sector and per model, so the weight
can come from data.

## Method

All probabilities are on Pinnacle's outcome a. `d = logit(p_model) − logit(p_ref)`.

1. **Outcome test.** Logistic regression `logit P(a) = logit(p_ref) + b·d`
   (offset, one free parameter). `b` is the model's weight in logit space:
   the blend `logit(p*) = (1 − b)·logit(p_ref) + b·logit(p_model)` is the
   best combination. Fitted against Pinnacle at the forecast moment (`ref`)
   and against Pinnacle's last pre-start price (`close`).
2. **Out of sample.** Games are split into 5 contiguous date blocks. `b` is
   fitted on all earlier blocks and the b-blend is scored on the next block
   (block 1 only trains). Reported as the Brier change vs `p_ref` per 1000
   games.
3. **Line-move test.** `logit(p_close) − logit(p_ref) = a·d` (least squares
   through the origin). `a > 0`: Pinnacle later moves toward the model, so an
   entry at the forecast moment on the model's side beats the close.

Every standard error is clustered by game date.

### Pre-registered verdicts (fixed before any result was read)

| Test | Verdict | Rule |
|---|---|---|
| outcome | INFORMATION | b > 0, t ≥ 2, AND out-of-sample Brier change < 0 with z ≤ −1.64 |
| outcome | HARMFUL | b < 0, t ≤ −2 |
| outcome | UNDERPOWERED | fewer than 100 games with a result |
| outcome | NO_INFORMATION | otherwise |
| line move | CLV_SHAPED | a > 0, t ≥ 3 (the NCAAB open→close threshold) |
| line move | AGAINST | a < 0, t ≤ −3 |
| line move | UNDERPOWERED / NO_SIGNAL | fewer than 100 games / otherwise |

Recommended model weight = b clipped to [0, 1] when the outcome verdict is
INFORMATION, otherwise 0 (Pinnacle alone).

## Sources

- **live** (all sectors, from 2026-12-11): every scan now archives the models'
  own probability per game (`archived_model_forecasts` in archive.db, written
  by `DataArchiver.archive_model_forecasts` from
  `BlendedPrediction.model_prob_*` — the model side after the sector
  calibration curve, before any sharp blending), plus each model's own
  probability (`per_model`). The reference is the Pinnacle price the SAME scan
  saw; by default each game's FIRST pre-start forecast is used. Results come
  from ESPN through the production resolver (`_match_espn`), cached under
  `data/cache/model_information/`. These are exactly the production models, so
  there is no harness-vs-live gap.
- **harness**: a walk-forward dump; the reference is Pinnacle's opener (first
  pre-start archived snapshot). Readers for `scripts/backtest_nba_stack.py`
  results and `scripts/backtest_nfl_efficiency.py --dump-preds`, plus a
  generic `{date, home, away, p_home, home_won}` JSON.

```bash
python scripts/model_information_report.py live -s nba,ncaab,ncaaf,nfl,nhl,soccer --since 2026-12-11
python scripts/model_information_report.py live -s nba --model efficiency,elo
python scripts/model_information_report.py harness -s nba --since 2026-10-19 \
    --forecasts data/backtest/nba_stack/results_2627_every3.json --format nba_stack \
    --model live_full,elo,form,efficiency,possession_sim,shot_quality,matchup
```

## First results (2026-27 season to 2026-12-10, harness, reference = Pinnacle opener)

### NBA (318 games; `backtest_nba_stack.py --score-seasons 2627`)

| Model | b vs opener [t] | OOS ΔBrier/1000 [z] | b vs close [t] | line move a [t] | mean gap | Verdict |
|---|---|---|---|---|---|---|
| model blend (live weights) | −0.06 [−0.2] | +5.67 [+1.6] | −0.01 [−0.1] | +0.03 [+1.7] | 9.5pp | NO_INFORMATION / NO_SIGNAL |
| elo | −0.66 [−2.4] | −3.19 [−1.2] | −0.61 [−1.8] | +0.10 [+3.6] | 8.3pp | HARMFUL / CLV_SHAPED |
| form | −0.02 [−0.1] | +3.49 [+1.1] | +0.00 [+0.0] | +0.04 [+2.3] | 11.4pp | NO_INFORMATION / NO_SIGNAL |
| efficiency | +0.01 [+0.1] | +0.44 [+1.2] | +0.06 [+0.4] | −0.03 [−3.4] | 12.9pp | NO_INFORMATION / AGAINST |
| possession_sim | +0.11 [+0.5] | +0.60 [+1.3] | +0.15 [+0.7] | −0.00 [−0.1] | 10.6pp | NO_INFORMATION / NO_SIGNAL |
| shot_quality | +0.14 [+0.9] | +4.56 [+2.2] | +0.14 [+0.9] | +0.04 [+2.5] | 16.9pp | NO_INFORMATION / NO_SIGNAL |
| matchup | −0.06 [−0.3] | +0.72 [+0.6] | +0.03 [+0.1] | −0.01 [−0.8] | 9.2pp | NO_INFORMATION / NO_SIGNAL |

Recommended NBA model weight: 0 for every model. The NBA disagreement with
Pinnacle (about 10pp per game) is noise. Elo shows a pattern worth knowing:
Pinnacle's line moves TOWARD Elo after the opener (a +0.10, t 3.6), but the
results go AGAINST Elo (b −0.66, t −2.4). That is the signature of a
results-based rating that agrees with what the betting public believes: the
market moves toward it and the truth does not. CLV alone would have called
Elo an edge; it is not.

### NFL (194 games; `backtest_nfl_efficiency.py --seasons 2627 --dump-preds`)

| Model | b vs opener [t] | OOS ΔBrier/1000 [z] | b vs close [t] | line move a [t] | mean gap | Verdict |
|---|---|---|---|---|---|---|
| model blend (live weights, fixed) | +0.43 [+1.2] | +5.24 [+0.6] | +0.22 [+0.8] | +0.04 [+1.3] | 7.7pp | NO_INFORMATION / NO_SIGNAL |
| elo | +0.14 [+0.5] | +8.72 [+1.8] | +0.04 [+0.2] | +0.03 [+1.2] | 13.2pp | NO_INFORMATION / NO_SIGNAL |
| form | +0.08 [+0.4] | +4.59 [+1.8] | +0.02 [+0.1] | +0.01 [+0.4] | 10.4pp | NO_INFORMATION / NO_SIGNAL |
| nfl_efficiency | +0.21 [+0.7] | +6.04 [+1.0] | +0.08 [+0.4] | +0.03 [+1.0] | 9.2pp | NO_INFORMATION / NO_SIGNAL |
| nfl_qb_elo (depth starter) | +0.39 [+1.0] | +11.62 [+0.8] | +0.23 [+0.8] | +0.02 [+0.5] | 8.1pp | NO_INFORMATION / NO_SIGNAL |

The NFL point estimates are positive but one season is too small to tell:
the blend's b of 0.43 has a standard error of about 0.36, so any weight from
0 to about 1 fits the data, and the out-of-sample blend is worse than
Pinnacle (b fitted on the first few weeks is noisy). Re-run with the live
source once a full season is archived.

## Caveats

- Harness references are Pinnacle's OPENER; the harness model state is cut
  before the game date, which may include results the opener did not have
  (or miss ones it did). The live source avoids this: same-scan reference.
- The NFL blend uses fixed live weights; production also scales each model
  by its confidence.
- NCAAB, NCAAF, NHL and soccer have no harness reader yet; they accrue through
  the live source from 2026-12-11. NCAAB plays ~40 games a day, so it should
  pass 100 resolved games within a week; NFL needs most of a season.
- The line-move test needs no results, so it works for every sector the
  scan covers, including tennis and esports (no ESPN results).
