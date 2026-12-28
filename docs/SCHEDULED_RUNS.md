# Scheduled Runs

Inventory of everything that runs on a schedule for evmax. Since the
2026-06-28 crontab teardown (`crontab -r`; backups in `/tmp/evmax-cron*`),
local scheduling lives in exactly **two places** — there is no user crontab, and
the claude.ai cloud routines this doc used to describe have been superseded
by local scheduled tasks (see History below). A third, remote kind — GitHub
Actions `schedule:` workflows — is listed under *GitHub Actions scheduled
workflows* below:

1. **Claude Code scheduled tasks** (`~/.claude/scheduled-tasks/<task-id>/SKILL.md`)
   — run only while the Claude desktop app is open; missed runs fire on next
   launch. Manage via the app or the `scheduled-tasks` MCP tools.
2. **launchd** (`~/Library/LaunchAgents/com.evmax.*.plist`) — robust,
   app-independent, for the always-up watchers.

All times America/Los_Angeles. Each task carries a small random jitter.

**PR-within-the-run policy:** any scheduled run that creates code changes and commits
(today: `weekly-drift-audit` and `biweekly-model-improve-graph` — every other task is
forbidden from editing code) must finish the job inside the same run: work off the **live
remote tip** (`origin/main`) in an **isolated git worktree**, `git push` the branch, then
`gh pr create` with explicit `--title`/`--body` (a bare `gh pr create` prompts interactively
and hangs a headless run). If `gh pr create` fails, the push already preserved the work — the
run reports the branch + compare URL so the PR can be opened manually. Commits must never end
a run stranded local-only.

**Auto-merge / auto-fix-CI policy (2026-09-05):** the old blanket "no scheduled run ever
merges its own PR" is replaced by a split keyed on what the PR contains, both implemented in
`scripts/sched_worktree.py`:

- **State PRs (the rolling `bot/model-state` branch) auto-merge on green CI.** The state
  tasks pass `ship --merge-when-green`: after the push + PR, the helper polls
  `gh pr checks` (its own `--ci-timeout`, never `gh`'s blocking `--watch`) and squash-merges
  (`--delete-branch`) ONLY when every check passes. A red/pending/error CI leaves the PR open
  and never fails the ship — the next run rebuilds from `origin/main` and retries. The merge
  is gated on the helper's own poll because `main` has no branch protection / required checks,
  so a bare `gh pr merge --auto` would land *before* CI ran. Regenerated JSON is idempotent
  and the test suite does not read the committed state (conftest isolates writes to tmp), so
  these PRs are effectively always green — auto-merge just stops the rolling PR from piling up.
- **Code PRs (`weekly-drift-audit`, `biweekly-model-improve-graph`) stay human-reviewed** and
  do NOT auto-merge. But a code task gets **one auto-fix pass** on red CI: after `ship`, the
  run calls `sched_worktree.py watch-ci --branch <dated-branch>` (exit 0=pass / 1=fail /
  2=pending / 3=error-none); on `fail` it pulls the failing check's logs, makes ONE fix commit,
  re-pushes and re-watches, then stops — merged-when-green is deliberately NOT done here, the
  PR is left for review whether the fix turned CI green or not.

### Git isolation for state/code-altering tasks (`scripts/sched_worktree.py`)

Several tasks mutate git-tracked artifacts — model-state tasks rewrite
`data/models/*.json` / `data/model_config.json`; the two code tasks edit `evmax/` + docs.
They all run against the **one shared checkout** at `/Users/ktzeng/Projects/evmax`. Two
failure modes used to follow, and this is how they are now prevented:

1. **Working-tree collision.** A checkout has one checked-out branch and one working tree.
   When two tasks overlapped, task A's `git switch main` / `git pull` yanked the tree out
   from under task B mid-run, silently discarding uncommitted state (the 2026-07-21
   collision; the 2026-08-20 pre-commit stash-timeout loss).
2. **Un-mergeable PRs.** The state artifacts are whole-file regenerated JSON — two PRs that
   both rewrite `elo_state.json` cannot three-way-merge, and each branched off a possibly
   stale *local* main. Concurrent PRs deadlock on branch-protection "require up-to-date"
   → reads as "won't pass CI/CD". (The CI test job itself does not fail on a JSON reseed;
   the block is PR *mergeability*.)

**The fix** is `scripts/sched_worktree.py`, called by every state/code task instead of
switching branches in the shared checkout:

- `open` — `git fetch origin`, then create an **isolated worktree** whose branch is cut from
  `origin/main` (the live remote tip), never local main. Worktrees share the object store
  (cheap) but have independent working trees + HEADs, so parallel runs can never fight over
  one checked-out branch. Prints the worktree path.
- `ship` — stage **only** the owned files (never `git add -A`), commit (`--no-verify` by
  default so a slow pre-commit stash cannot swallow another task's tree; `--run-hooks` for
  code tasks), push, ensure exactly one open PR, remove the worktree.
- **Concurrent state runs (2026-11-11 fix).** On 2026-11-09 a delayed wake fired four Monday
  state tasks within minutes. They shared one path (`/tmp/evmax-sched/bot-model-state`) and
  one local branch: each `open` force-removed the previous run's tree, and the college
  basketball run's `git worktree add` exited 128. Now the default path is unique per run
  (`/tmp/evmax-sched/<branch>-<timestamp>-<pid>`), a `--rolling` worktree is on a detached
  HEAD (`ship` pushes `HEAD:refs/heads/<branch>`), and the push lease is the remote SHA the
  run saw at `open`. Worktrees share one ref store, so the old bare `--force-with-lease`
  let a second concurrent shipper silently overwrite the first's push. `open` also retries
  `git fetch` and prints git's own error when `worktree add` fails.

**State tasks pass `--rolling`:** they all accumulate onto ONE long-lived branch
(`bot/model-state`) so there is only ever a single open state PR. Each task owns a **disjoint**
set of files and the branch is always re-anchored to `origin/main`, so a merged PR leaves the
branch clean (next run rebuilds from live main) and an unmerged PR is preserved (the new
task's owned files are added on top). Regenerated state is idempotent, so on any rebase
trouble the safe fallback is to re-anchor to `origin/main` and let the seed script reproduce
the current-truth file. **Code tasks omit `--rolling`** → a fresh dated branch off
`origin/main` each run (their diffs are real code that must pass review + CI on its own).

**Target state** (reached only for the converted tasks in the table above): the shared checkout
**stays permanently on a clean `main`** — all work happens in worktrees — so no task ever runs
`git switch` / `git reset --hard` / `git checkout -- .` / `git clean` there. `git reset --hard`,
`git checkout -- .`, `git restore .` and `git clean` are forbidden in the shared checkout for
EVERY task, converted or not (the 2026-07-21 data loss). Canonical shape a converted task's
SYNC/SHIP steps reduce to:

```bash
REPO=/Users/ktzeng/Projects/evmax
# STEP 0 — SYNC: refresh the helper from the live remote (safe on clean main),
# then open an isolated worktree on origin/main. No branch switch, no reset.
git -C "$REPO" pull --ff-only --quiet          # keeps scripts/sched_worktree.py current
WT=$(python "$REPO/scripts/sched_worktree.py" open --rolling \
        --branch bot/model-state --print-path)
cd "$WT"
# ... run this task's seed scripts here; they rewrite ONLY this task's owned files in $WT ...

# STEP N — SHIP: stage only the owned files, single rolling PR, remove worktree.
python "$REPO/scripts/sched_worktree.py" ship --rolling \
    --branch bot/model-state --worktree "$WT" \
    --title "chore(models): <what was reseeded>" \
    --body  "Automated reseed." \
    -- data/models/<owned-file-a>.json data/models/<owned-file-b>.json
```

**Rollout status — PARTIAL (audited 2026-09-07; the `open`/`ship` half is still outstanding).**
The helper + its tests are merged (PR #259), so the old "do NOT flip a task config before merge"
caveat no longer applies — any task may call it today. What actually shipped, per task:

| Task | `open`/`ship` (worktree) | `watch-ci` (CI gate) |
|---|---|---|
| `weekly-ncaaf-efficiency-reseed` | ✅ `--rolling` — the reference conversion | via `ship --merge-when-green` |
| `weekly-college-basketball-efficiency-reseed` | ✅ `--rolling` | via `ship --merge-when-green` |
| `november-thursday-college-basketball-efficiency-reseed` | ✅ `--rolling` | via `ship --merge-when-green` |
| `weekly-seasonal-model-reseed` | ❌ still to convert | ✅ |
| `weekly-tennis-surface-elo-refresh` | ❌ still to convert | ✅ |
| `weekly-model-calibration` | ❌ still to convert | ✅ |
| `daily-resolve-and-model-update` | ❌ still to convert | ✅ |
| `daily-evening-resolve` | ❌ still to convert | ✅ |
| `weekly-drift-audit` | ❌ still to convert | ✅ |
| `biweekly-model-improve-graph` | ✅ converted 2026-12-08 (the graph's implementer opens a dated `model-improve/<sector>-<kind>-<date>` worktree; `ship` / `discard`) | ✅ (in the graph JS) |
| `weekly-clv-backfill` | ➖ N/A — writes only gitignored DBs (predictions.db / archive.db); no git artifact to ship, so the worktree/rolling-PR pattern does not apply | ➖ N/A (no PR) |

The six unconverted tasks still base a dated branch **by content inside the shared checkout**
(`git switch main && git pull --ff-only`, then branch) rather than in an isolated worktree. That
keeps them exposed to failure mode 1 above whenever two of them overlap — the worktree conversion
is what closes it, and it is a deliberate, larger follow-up, not an oversight. Until it lands, the
"the shared checkout stays permanently on a clean `main`" paragraph above describes the TARGET
state, not today's. Any NEW state/code task should be written on the `open`/`ship` shape from the
start.

---

## Claude scheduled tasks

### Daily

| Task | Local time | What it does |
|---|---|---|
| `daily-resolve-and-model-update` | 07:32 | `evmax update scores` + `cleanup resolve --date YESTERDAY` + `archive resolve --date YESTERDAY` — feeds ESPN finals into Elo/Form/Poisson/xG state and resolves outcomes |
| `ev-scan-light-midday` | 07:04 | Light scan #1 (10:04 ET): tonight's full US slate is listed AND sharp-anchored by now (Kalshi lists ~24h out, Pinnacle posts T-17–24h). Spec: `docs/scheduled-tasks/ev-scan-light.md` |
| `ev-scan-light-afternoon` | 13:04 | Light scan #2 (16:04 ET): T-3h re-scan for the 19:00 ET wave — MLB lineups post, injuries land, stale morning edges re-checked |
| `ev-scan-light-evening` | 15:34 | Light scan #3 (18:34 ET): T-0.5–2h from the main slate — the only entry window with demonstrated +CLV; these are the rows the fresh-close CLV gates score |
| `ev-scan-nfl-sunday-early` | Sun 09:15 (NFL season only, 09-04→02-15; self-skips otherwise) | Same light-scan body, added 2026-09-02: NFL 1pm-ET Sunday games kick at 10:00 PT, so their T-1h pick window (09:00–09:45 PT) fell between the 07:04 and 13:04 scans. The 4:25pm-ET wave is covered at 13:04 (T-21m). Spec: `docs/scheduled-tasks/ev-scan-light.md`. NOTE (2026-09-06 correction): the earlier claim that the 15:34 PT scan covers SNF/MNF/TNF is WRONG — 15:34 PT is ~T-1h45m to a 17:20 PT prime-time kickoff, outside the T-60..T-10 pick window. The prime-time waves are covered by `ev-scan-nfl-primetime` below. |
| `ev-scan-nfl-primetime` | Thu+Sun+Mon 16:50 (NFL season only, 09-04→02-15; self-skips otherwise) | Added 2026-09-06: the T-30 pick window for TNF (Thu 17:20 PT / 20:20 ET), SNF (Sun 17:20 PT), and MNF (Mon 17:15 PT) — the only entry timing with demonstrated +CLV. Same light-scan body; push on any LIVE play EV≥5%. Spec: `docs/scheduled-tasks/ev-scan-light.md` |
| `ev-scan-nfl-sunday-late` | Sun 12:45 (NFL season only, 09-04→02-15; self-skips otherwise) | Added 2026-09-06: the T-20 pick window for the 4:05pm-ET (13:05 PT) Sunday late-afternoon wave. Distinct from the 13:04 `ev-scan-light-afternoon` firing, which lands at T-21m for the 4:25pm-ET games only. Same light-scan body. Spec: `docs/scheduled-tasks/ev-scan-light.md` |
| `daily-evening-resolve` | 23:06 | `evmax cleanup resolve --date TODAY` + `cleanup show --date TODAY` — day's P/L |
| `prune-stale-open-positions` | 11:00–23:00, every 2h (`0 11,13,15,17,19,21,23 * * *`) | `evmax cleanup prune-stale --lookahead 12 --once`. Superseded by the launchd agent `com.evmax.prune-stale`, which runs the same command at the same hours without a model session. This task stays enabled only until the owner cutover (steps in the launchd agents section), then it is DISABLED, not deleted. Never run both. The launchd row describes what the command does |

The three `ev-scan-light-*` tasks are the **2026-07-19 replacement** for the removed 90-min pair
(`ev-scan-90min-on-hour`/`half-hour`, removed 2026-07-18): 3×/day, evening-weighted, enough
shadow-sample volume for the sector promotion gates without the old churn. They share one spec
(`docs/scheduled-tasks/ev-scan-light.md`) and are **forbidden from editing code** (the
PR-within-the-run policy covers only the two audit tasks). **Activated 2026-07-19** after the
soccer sharp-only guard (MIN_NONSHARP_MODELS, PR #117) merged — a scheduled scan running before
that guard would have logged sharp-passthrough MLS rows as live plays 3×/day. `daily-morning-scan`/
`daily-updated-scan` remain disabled below (their functionality is now covered by the light scans).

### Weekly

| Task | Local time | What it does |
|---|---|---|
| `weekly-seasonal-model-reseed` | Mon 07:04 | Season-aware reseed of the manual-seed states: WNBA efficiency (May–Oct), NFL efficiency + QB Elo (Sep–Feb), MLB pitcher_v2 (xERA+bullpen+FIP, Mar–Nov), UFC Glicko-2 ratings (weekly, no offseason), NHL xG (Sep–Jun). NCAAF was carved out into its own task on 2026-09-03 (next row) so each state file has exactly one owner |
| `weekly-ncaaf-efficiency-reseed` | Mon 07:10 (Aug–Jan; self-skips otherwise) | `python scripts/seed_ncaaf_efficiency.py` — opponent-adjusted EPA/play + regressed preseason prior from ESPN play-by-play, refreshed after each Saturday slate (Sunday's late games are final by then). **First task on the `sched_worktree.py` pattern:** `open --rolling` an isolated worktree off `origin/main`, symlink the shared checkout's gitignored `data/cache/cfb_espn` into it (per-worktree cache path; ~900 prior-season summaries would otherwise refetch), run the seed, then `ship --rolling` ONLY `data/models/ncaaf_efficiency_state.json` onto the single `bot/model-state` PR. Ship gate: `fetched_at` == run date, `seasons_used` == current season, and — once games have been played — `gp>0` for the teams that played; a state failing the gate is reported, never shipped (the 2026-09-03 Week-1 bug produced a "fresh" state with `gp==0` for all 138 teams) |
| `weekly-college-basketball-efficiency-reseed` | Mon 07:20 (Nov–Apr; self-skips otherwise) | `python scripts/seed_ncaab_efficiency.py --league mens` then `--league womens` — opponent-adjusted ORTG/DRTG from the ESPN D1 scoreboard+summary day cache (`data/backtest/college_efficiency`, symlinked into the worktree). Same `sched_worktree.py open/ship --rolling` shape as the NCAAF task, owning ONLY `ncaab_efficiency_state.json` + `ncaaw_efficiency_state.json`. Per-league ship gate: `fetched_at` == run date, `source_season` == current start-year season, solver converged, `gp>0` for teams that played, team count ~360–370; a failing league is not shipped. The seed aborts without writing on empty data. **In-season D1 universe = ESPN's D1 team list** (`groups=50` teams endpoint), not the 8-appearance filter, which is empty until ~mid-December (the 2026-11-05 abort); the appearance filter (week-scaled) is the fallback. **Day files carry a `complete` flag** — a day fetched on or before itself, with a pending game, or with an unparsed box score is refetched next run (the 2026-11-02 08:17 run had frozen opening night, 182 men's finals, as a 2-game file). Gate (c) compares against HEAD only when HEAD is the same season. Since 2026-12-08 each seed also builds the PRIOR season from the cache and attaches `prior_rel` per team + `prior_season` (the agents' prior-season shrinkage target; docs/college-shrinkage-resweep.md) — expect `prior_teams` ≈ team count; a missing prior block is not fatal (agents fall back to k=6 / sd 10.5) but should be noted. Added 2026-10-18 (previously NCAAB/W had NO reseed task: the guard would have darkened the efficiency stack all season) |
| `november-thursday-college-basketball-efficiency-reseed` | Thu 07:20 (November only; cron `20 7 * 11 4`, self-skips otherwise) | Mid-week companion of the Monday task: identical seed commands, owned files and per-league ship gate. Most D1 teams reach the efficiency agents' `MIN_GAMES=4` in the second week of November, so a Thursday reseed starts efficiency + possession-sim pricing ~4 days before the next Monday run. One reseed a week is enough after November. Added 2026-11-02 |
| `weekly-tennis-surface-elo-refresh` | Mon 07:15 | Refreshes ALL six tennis models from Tennis Abstract: surface Elo (leaderboards) + serve/return, advanced, form, h2h, ranking_trend (matchmx) |
| `weekly-drift-audit` | Mon 07:56 | This audit — doc↔code drift, SAFE fixes on a branch + PR (spec: `.claude/commands/drift-audit.md`) |
| `weekly-model-calibration` | Mon 08:07 | `cleanup metrics --weeks 4` + `cleanup adjust` (sharp_weight auto-tune, bounded 0.40–0.95) + shadow metrics review (reports promotion readiness, never promotes) |
| `weekly-calibration-tripwire` | — | **FOLDED 2026-09-05** into `evmax cleanup integrity --weekly` (check `calibration`), which the Monday-morning firing of the `com.evmax.integrity` launchd agent runs. Task deleted |
| `weekly-wnba-listings-robustness-check` | — | **FOLDED 2026-09-05** into `evmax cleanup integrity --weekly` (check `gates`, `GATE_WATCHES` entry for WNBA spread lay anchored-entry; PROMOTE-READY board groups are reported the same way). Task deleted |
| `biweekly-model-improve-graph` | Mon + Thu 08:51 | Runs the versioned model-improve Workflow graph: value-audit gap → ONE model-side change → walk-forward + integrity/signal gates → PR or revert. Propose-only, never merges (graph: `.claude/workflows/model-improve.js`; ledger: `.claude/improvement-ledger.jsonl`). Since 2026-11-11 the graph also runs `evmax cleanup improve-triggers --json` (LIVE sharp-passthrough lanes, configured models missing/gated, NULL-CLV close capture, per-price-bucket miscalibration beyond sharp). Those triggers are SHADOW-ONLY by default: the run reports them as `shadow_queue` and acts only on value-audit gaps. Enable them per run with `Workflow {name: "model-improve", args: {triggers: ["model_coverage", …]}}`; `args.dry_run: true` stops after Observe and returns the queue. A coverage/data fix is judged on rows priced / CLV coverage, never Brier. **Since 2026-12-08 the graph runs on context-loaded specialists:** Observe is one deterministic script (`scripts/model_improve_context.py`: value audit + triggers + recent ledger + per-sector state stamps); `improve-diagnostician` classifies each queued finding's root cause (code_bug / model_gap / miscalibration vs by_design / self_healing / operational / data_gap); only a cause the trigger allows goes on, routed in JS to `improve-model-specialist` or `improve-data-specialist` (both, as a panel, when the diagnosis is not high-confidence); the change is built UNCOMMITTED in an isolated `sched_worktree.py open` worktree, measured by `improve-measurer` (origin/main vs worktree), shipped with `ship` or thrown away with `discard` — the shared checkout's branch and tree are never touched. Every diagnosis and attempt is written to the ledger with a lane `fingerprint`; a lane diagnosed not-fixable or reverted cools down 14 days unless its finding value moves >25%. The result also reports `near_misses` and `sensor_health` (`starved` = every value-audit sector `insufficient`) |
| `weekly-nfl-props-shadow-metrics` | Mon 08:30 (NFL season) | MODEL-9 NFL prop shadow-validation readout — Brier/ROI split by price bucket over the `nfl_props` shadow rows. Produces no PR and promotes nothing; the first meaningful readout is after Week 3 (~2026-09-28), since `nfl_props` is `status: blocked` until the 2026 shadow sample clears. **`nfl_props` is `disabled` since 2026-10-18**, so no new rows are logged and this readout has nothing new to report (still enabled; pausing it is the owner's call) |
| `weekly-wnba-total-anchored-backfill-check` | Mon 09:01 | Watches the WNBA total over/under anchored-entry backfill sample for a PROMOTE or KILL verdict (read-only) |
| `weekly-clv-backfill` | Mon 10:06 | The two CLV backfills no other schedule covers, run in the MAIN checkout (DB-only, no git/PR): (1) `scripts/backfill_outcome_closes.py` — fills `ev_outcomes.pinnacle_close_prob` for resolved outcomes whose `ev_predictions` partner was pruned (the inner-join blind spot `backfill_clv` cannot reach; 467 orphaned rows pending at creation, 2026-09-20), ALL sectors; (2) `scripts/backfill_kalshi_candles.py --sector nfl` — reconstructs NFL spread/total Kalshi candle trails for the anchored-entry CLV lens. Deliberately NOT here: the core `backfill_clv` (runs after every `cleanup resolve`) and WNBA candles (owned by `weekly-wnba-total-anchored-backfill-check`). Spec: `docs/scheduled-tasks/weekly-clv-backfill.md` |
| `weekly-opportunity-scout` | Wed 09:00 | Runs `/opportunities` Discovery with no arguments (`.claude/commands/opportunities.md`): context snapshot → git baseline → `opportunity-scout` Workflow graph → `scripts/opportunity_ledger.py ingest`. Discovery only: never builds, never flips a mode, never edits live state; ledger output under `docs/opportunities/` is left uncommitted in the shared checkout. Building a brief stays a manual `/opportunities build <id>` |
| `nfl-projections-weekly` | Tue 09:00 (NFL season; self-skips otherwise) | Standalone NFL projection engine: `evmax project nfl-run --post` grades last week's stored projections, projects + stores the coming week (games + players, injury-aware) in the gitignored `data/projections.db`, posts it to Discord; then `nfl-track`. MAIN checkout, no git. Spec: `docs/scheduled-tasks/nfl-projections.md` |
| `nfl-projections-friday-refresh` | Fri 14:30 (NFL season) | `evmax project nfl-run --no-resolve` after the final injury reports; rows freeze at kickoff, ruled-out players are removed. No post. Same spec |
| `nfl-projections-sunday-refresh` | Sun 08:45 (NFL season) | `evmax project nfl-run --no-resolve --post` with game-day ESPN injury downgrades before the 1pm ET kickoffs. Same spec |

**NHL `nhl_xg` reseed — scheduled (owner: `weekly-seasonal-model-reseed`).** The task's NHL block
(Sep–Jun) runs `python scripts/seed_nhl_xg.py` and stages `data/models/nhl_xg_state.json` only when its
ship gate passes: `fetched_at` == run date, a 32-team `prior` block, and — once MoneyPuck publishes the
new season (`mode` == `in_season`) — 32 `teams` with `gp>0`. Before the opener MoneyPuck 404s and the
seed writes a PRIOR-ONLY state (expected); any other fetch failure aborts WITHOUT writing, so a failed run
never regresses the state. First in-season ship: 2026-11-16 (#458). Without this reseed the model would
price every team off last season all year.

### One-time (fires once, then self-expires)

| Task | Fires | What it does |
|---|---|---|
| `nfl-week1-seed-verify-2026-09-14` | Mon 2026-09-14 08:00 (**fired**; now `enabled: false`) | Verifies the NFL model states actually ingested 2026 Week-1 PBP (`seasons_used` contains 2026, `gp>0`) after the first in-season `weekly-seasonal-model-reseed`, then reports NFL spread CLV per side (`cleanup shadow clv nfl -m spread --side lay|take`) toward lifting `spread`/`total` off `shadow_market_types`. Read-only |
| `ncaaf-nfl-2week-checkup-2026-10-09` | Fri 2026-10-09 09:00 (**fired**; now `enabled: false`) | Read-only NCAAF + NFL capability checkup against the 2026-09-25 baseline: coverage/match rate, model firing, resolution, CLV/promotion lanes (spreads judged per side, gate counts games), the NFL moneyline live lane, and the favorite–longshot lens (`cleanup shadow clv-prices`). Also reports whether the orphaned FLB PRs #303/#304 have landed on main. Recommends actions; never promotes, reseeds, or commits |
| `tennis-minor-clv-readout` | Wed 2027-01-06 09:00 | Four-week readout of the `tennis_minor` shadow lane (added 2026-12-09, PR #532): runs `evmax cleanup eval -s tennis_minor --venue kalshi` and reports CLV net of fees with its game-clustered interval. Positive with an interval above zero → recommend wiring boxing / Saudi Pro League / UECL as shadow lanes; flat or negative → leave them unbuilt; under ~30 games → wait. Read-only: never changes a mode, edits `categories.yaml` or commits |
| `kalshi-reward-renewal-check` | Sat 2027-01-02 09:00 | Read-only check whether Kalshi renewed its Liquidity Incentive Program past 2027-01-01: active/upcoming program counts, official terms, one verdict (RENEWED / ENDED / UNCLEAR). Places no orders, changes nothing |

### Disabled (kept for reference)

| Task | Status |
|---|---|
| `daily-morning-scan` | Disabled 2026-07-02 (fixed 01:01 scan → the `ev-scan-90min-*` pair) — **task DELETED 2026-09-05** in the zombie-task cleanup; deregistered, SKILL.md folder left on disk |
| `daily-updated-scan` | Disabled 2026-07-02 (fixed 09:05 re-scan → the `ev-scan-90min-*` pair) — **task DELETED 2026-09-05**, same cleanup |
| `ev-scan-90min-on-hour` + `ev-scan-90min-half-hour` | Removed (confirmed by user 2026-07-18) — was the rolling ~90-min `evmax agents scan` + PushNotification pair that replaced the two fixed daily scans above. Automated scanning did NOT stop with them: the three `ev-scan-light-*` tasks (plus the three NFL-season waves) took it over on 2026-07-19, see the note under Daily |
| `weekly-nba-props-shadow-metrics` | Disabled 2026-07-01 per user request — **task DELETED 2026-09-05**, same cleanup; re-create it if `nba_props` promotion tracking resumes |
| `baseball-spread-lay-gate-check` | **Task DELETED 2026-09-05**, same cleanup (the gate readout is covered by `cleanup integrity --weekly`) |
| `weekly-value-audit` | Disabled 2026-08-03 — SUPERSEDED by `biweekly-model-improve-graph` (the versioned Workflow graph subsumes the audit → one-change → gate → PR loop). Paused rather than deleted so it can be restored if the graph is rolled back; `.claude/commands/value-audit.md` is still the spec the graph's audit stage reads |
| `weekly-tennis-rankings-refresh` | Deprecated 2026-06-27 (Sackmann repos offline); ranking_trend now rides the Mon tennis task. Task DELETED — deregistered and its `~/.claude/scheduled-tasks/` folder removed (confirmed gone 2026-08-03) |

---

## launchd agents

| Agent | Cadence | What it does |
|---|---|---|
| `com.evmax.watch-closes` | `StartInterval` 300 s → `--once` per firing | `evmax cleanup watch-closes --lookahead 40 --once` — near-tip Kalshi + Pinnacle close capture so placed-bet CLV has a genuine post-entry anchor. `--lookahead` bumped 30 → 40 on 2026-07-12 so the T-30 close-target window has qualifying snapshots (`get_kalshi_close_price` selects the latest snapshot at or before tipoff−30min). Converted from an always-up loop 2026-07-05: launchd coalesces firings missed during sleep into one run on wake |
| `com.evmax.watch-listings` | `StartCalendarInterval` Minute=0 (hourly) → `--once` per firing | `evmax cleanup watch-listings --once --log-entries --entry-sectors wnba,baseball,nfl` — LISTING→scan window capture (all game sectors, spread+total ladders): Kalshi + PolyUS snapshots + order-book depth + as-of Pinnacle anchor in `archive.db`; `--log-entries` also logs qualifying anchored entries to `predictions.db` as shadow rows. Logs: `logs/launchd.watch-listings.{out,err}`. Converted from an always-up `--interval 3600` loop 2026-07-05: the in-process sleep froze across lid-close/forced sleep (1–17 sweeps/day vs 24 in archive.db), while calendar firings coalesce on wake. Each firing is a fresh process, so code changes are picked up automatically (no `launchctl kickstart` needed) and the cross-loop AsyncLimiter RuntimeWarning is gone. `caffeinate -i` is now per-invocation only |
| `com.evmax.watch-novig` | `StartInterval` 300 s → `--once` per firing | `evmax cleanup watch-novig --once` — polls the Novig order books that are due (5 min inside 2 h of the start, 15 min inside 24 h, hourly beyond), follows logged Novig picks to their start, writes `data/novig/latest_<sector>.json` (read by the scan) and `archive.db`. Public routes, no account. Logs: `logs/launchd.watch-novig.{out,err}`. Template: `docs/launchd/com.evmax.watch-novig.plist` (PR #541) |
| `com.evmax.nfl-inactives-probe` | `StartInterval` 600 s | `evmax project nfl-inactives-probe` — RECORD-ONLY: from 150 min before to 30 min after an NFL kickoff it snapshots nflverse INA rows + the ESPN injury feed into `projections.db` (`nfl_inactives_probe*`); outside that window it only checks the schedule. Changes no projection. Read with `--report --season S --week N`. Template: `docs/launchd/com.evmax.nfl-inactives-probe.plist` (PR #443) |
| `com.evmax.integrity` | `StartCalendarInterval` 06:45 + 20:30 daily (Monday 06:45 adds `--weekly`) | `evmax cleanup integrity --check-pinnacle --notify` — the ONE consolidated read-only integrity sweep + ONE alert (worst severity). Daily checks: resolve/scan cadence (plus scan-schedule slots: each daily light-scan slot needs a scan cycle within 90 min), seed-state stamp age, in-play/absurd-EV live rows, a model newly missing from a sector's blend (diagnostics AND model_sources fire-rate), fetched-but-matched-zero sectors (reads the `scan_sector_stats` ledger every persisted scan writes), resolution backlog, Kalshi close-capture coverage + archive snapshot age, LIVE-DEGRADING CLV, live sharp-passthrough, live drawdown, non-zero `com.evmax.*` launchd exits. `--weekly` adds calibration-bias verdicts, promotion-gate clearances and the per-sector devig-method recommendation (info severity) — `WEEKLY_CHECKS = ("calibration", "gates", "devig")` in `evmax/agents/cleanup/integrity.py`; `devig` landed with PR #280 and surfaces the one-tap `evmax cleanup devig promote <sector>` when a non-power method clears the gate. Template: `docs/launchd/com.evmax.integrity.plist` (install steps in its comment). Replaces `com.evmax.heartbeat` (09:00/21:00) and `com.evmax.clv-monitor` (09:20), both retired 2026-09-05 — `evmax cleanup heartbeat` / `clv-monitor` remain as standalone aliases |
| `com.evmax.prune-stale` | `StartCalendarInterval` 11:00, 13:00, … 23:00 (every 2h) → `--once` per firing; active once the owner has done the cutover below | `evmax cleanup prune-stale --lookahead 12 --once` — re-prices every un-picked LIVE candidate (`placed=0`) against the current venue ask + a fresh Pinnacle re-blend (the same engine `agents pick --live` uses) and VOIDs (`void_reason='stale_reverted'`) any whose edge reverted below the flag threshold, so the dashboard "Open Positions" list + `cleanup show` stop showing phantom edges the live line already erased. Un-voids its own rows on a bounce-back (hysteresis). Fail-safe: never voids on a missing/empty-book quote or an in-play game, and only touches `placed=0` live rows. Writes only the gitignored `predictions.db`. Logs: `logs/launchd.prune-stale.{out,err}`; a crashed run (non-zero exit) shows up in the `launchd` check of `cleanup integrity`. Template: `docs/launchd/com.evmax.prune-stale.plist` |
| `com.evmax.nba-resolve` | — | STOPPED (plist renamed `.plist.disabled`) — was a no-op in the NBA offseason |
| `com.evmax.discord-bot` | `KeepAlive` (always-up; template only, NOT installed by default) | `evmax discord run` — the Discord slash-command gateway bot (`/scan /plays /settled /status /nfl`). Long-lived, so the template (`docs/launchd/com.evmax.discord-bot.plist`) uses `KeepAlive` + `ThrottleInterval` 30 and no `caffeinate`; restart with `launchctl kickstart -k` after code changes. The scan FEED (every cycle's play table posted to `DISCORD_CHANNEL_ID`) needs no service — it posts over REST from whichever process ran the scan (CLI, the `ev-scan-light-*` tasks, the dashboard). Setup + install steps: docs/DISCORD_BOT.md |

**`prune-stale` cutover (owner step).** Exactly one scheduler may run `prune-stale`: the
Claude task `prune-stale-open-positions` before the cutover, `com.evmax.prune-stale` after it.
`launchctl print gui/$(id -u)/com.evmax.prune-stale` succeeds only when the launchd agent is
loaded. Do all three steps between two scheduled hours, so the two never fire together:

1. Bootstrap the plist (from the repo root, on an up-to-date `main`):
   `cp docs/launchd/com.evmax.prune-stale.plist ~/Library/LaunchAgents/ && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.evmax.prune-stale.plist`
2. Run it once with `launchctl kickstart gui/$(id -u)/com.evmax.prune-stale` and confirm one good
   entry: `logs/launchd.prune-stale.out` ends with a "No stale candidates to prune" line or a
   void table, `logs/launchd.prune-stale.err` has no traceback, and `launchctl print` shows
   `last exit code = 0`.
3. DISABLE (do not delete) the Claude task `prune-stale-open-positions`.

If step 2 fails, `launchctl bootout gui/$(id -u)/com.evmax.prune-stale`, remove the copied plist
and leave the Claude task enabled. To roll back later, do the same and re-enable the task.

---

## GitHub Actions scheduled workflows

These run on GitHub's runners (cron in UTC), independent of this machine. Both are
network canaries kept OUT of `ci.yml` so they never gate a PR; on drift they fail and
open/update a GitHub issue (the only alert channel). A fetch/parse failure is
INCONCLUSIVE (a warning, not a fee alarm).

| Workflow | Cadence | What it does |
|---|---|---|
| `kalshi-fee-watch` (`.github/workflows/kalshi-fee-watch.yml`) | Mon 13:17 UTC (`17 13 * * 1`) + manual dispatch | Fetches Kalshi's fee-schedule PDF and diffs coefficients + effective date + text hash vs `data/kalshi_fee_schedule.snapshot.json` and the `evmax/fees.py` constants. Added in PR #176 |
| `polymarket-us-fee-watch` (`.github/workflows/polymarket-us-fee-watch.yml`) | Mon 13:23 UTC (`23 13 * * 1`) + manual dispatch | `scripts/check_polymarket_us_fees.py` — diffs docs.polymarket.us/fees (thetas, effective date, rounding, fee-by-price table) and every scanned league's per-market `feeCoefficient` vs `data/polymarket_us_fee_schedule.snapshot.json` and `evmax/fees.py`. Added in PR #355 after the 2026-10-01 taker change (0.06 → 0.0695) went unflagged |

---

## Still manual by design

- `scripts/wnba_offseason_regress.py` — needs a human-reviewed roster YAML; run once before each WNBA season opener.
- All shadow → live promotions (`evmax cleanup shadow promote <category>`) — a human decision, never automated.

---

## History

- **2026-12-05** the integrity `cadence` check gained a scan-SCHEDULE test
  (`heartbeat._scan_schedule_issues`, `EXPECTED_SCAN_SLOTS` = the three
  `ev-scan-light-*` start times above). Each slot whose window closed in the last 24h needs
  a scan cycle in the `scan_sector_stats` ledger between 15 min before and 90 min after the
  slot, else one `scan_schedule` warning lists the missed slots. The old check passed on
  one scan a day. **Keep `EXPECTED_SCAN_SLOTS` in step with the Daily table when a light
  scan is rescheduled.** Motivating gap: no scan cycle on 12-01, 12-02 or 12-04, and only
  19:48 catch-up runs on 12-05. Cause (task run history + `pmset -g log`), NOT in the repo:
  Claude scheduled tasks need the Mac fully awake with the app running. 12-01 08:09 →
  12-03 08:28 the Mac slept on battery with only maintenance DarkWakes. launchd agents still
  fired hourly during those wakes; the Claude tasks recorded `start_failed: page` and then
  `sign_in_required`. 12-04 00:00 the battery was at 3%, the power log stops at 02:15, and
  nothing ran (launchd included) until the Mac was woken on power at 12-05 19:46. Every
  overdue task then fired at once, which is why each day's three scans ran at 19:48.
  Keep the Mac on power with sleep prevented, or accept the gap.
- **2026-09-14** (weekly drift audit) the `com.evmax.integrity` row's `--weekly` description was
  completed: the sweep gained a third weekly check, `devig`, in PR #280
  (`WEEKLY_CHECKS = ("calibration", "gates", "devig")`), which surfaces the one-tap
  `evmax cleanup devig promote <sector>` when a non-power devig method clears its gate. Task
  inventory re-verified against the live registry — all 19 registered tasks match this doc at the
  documented cadence, and no documented job lacks a backing task, so no task rows changed. Full
  report: `docs/drift-audits/2026-09-14.md`.

- **2026-09-07** (weekly drift audit) three ENABLED tasks were missing from this doc and are
  now listed: `ev-scan-nfl-sunday-late` (Sun 12:45), `weekly-nfl-props-shadow-metrics` (Mon 08:30)
  and the one-time `nfl-week1-seed-verify-2026-09-14`, which gets its own "One-time" section.
  Four corrections: the `sched_worktree.py` **Rollout status is now recorded as PARTIAL** with a
  per-task table — the helper is merged (PR #259) and every task adopted `watch-ci`, but only
  `weekly-ncaaf-efficiency-reseed` runs the `open`/`ship` worktree shape; the other seven still
  branch inside the shared checkout, so the "all work happens in worktrees" paragraph is marked as
  the target state rather than today's; `daily-morning-scan`,
  `daily-updated-scan` and `weekly-nba-props-shadow-metrics` are labelled DELETED rather than
  merely disabled, matching the 2026-09-05 History entry below and the live task registry (the
  fourth zombie, `baseball-spread-lay-gate-check`, gained a row); the "no automated scan currently
  runs" clause on the `ev-scan-90min-*` row was removed as false since 2026-07-19; and the
  `prune-stale` unmerged-feature-branch caveat was replaced with its merge ref (PR #177).
  Full report: `docs/drift-audits/2026-09-07.md`.

- **2026-09-05** operational tripwires CONSOLIDATED into `evmax cleanup integrity`
  (`evmax/agents/cleanup/integrity.py`): the launchd `heartbeat` + `clv-monitor` agents and
  the Claude tasks `weekly-calibration-tripwire` + `weekly-wnba-listings-robustness-check`
  were four schedules, four notifier calls and four docs rows for what is one question
  ("is the pipeline lying to me?"). One agent (`com.evmax.integrity`, 06:45 + 20:30, Monday
  morning adds `--weekly`) now runs every read-only check and pushes ONE alert. Added
  checks that the 2026-08/09 incidents were missing: in-play / absurd-EV live rows (the
  Brentford +35% row logged 10 min after kickoff), a model newly missing from a sector's
  blend (the `ncaaf_efficiency_v2` empty-state and the tennis_surface stale-stamp gating),
  fetched-but-matched-zero sectors via the new `scan_sector_stats` ledger (Kalshi
  pagination / UCL code map / tennis title format all looked like an off-season),
  resolution backlog, close-capture coverage, live sharp-passthrough, live drawdown,
  launchd exit codes. The four zombie disabled tasks (`daily-morning-scan`,
  `daily-updated-scan`, `weekly-nba-props-shadow-metrics`, `baseball-spread-lay-gate-check`)
  were deleted at the same time; `weekly-value-audit` stays paused (deliberate rollback
  path for the model-improve graph).

- **2026-09-03** `weekly-ncaaf-efficiency-reseed` created (Mon 07:10 PT, Aug–Jan) and the
  NCAAF block removed from `weekly-seasonal-model-reseed`, so `ncaaf_efficiency_state.json`
  has exactly one owner. Trigger: the state on `main` was still the 2026-08-24 pre-season
  seed (`gp==0` for all 138 teams, `seasons_used [2025]`) after Week 0 + the Week-1 Thursday
  games had been played — the seasonal task's 08-31 run never landed an NCAAF PR, and even a
  successful run would have written `gp==0` everywhere: the seed derived the in-season FBS
  universe from COMPLETED games with a ≥6-appearance filter, empty until ~week 6 (fixed the
  same day — universe now comes from the full schedule — together with a guard for ESPN
  placeholder events with no `competitions`, which aborted the day walk). The new task is
  the first one on the `scripts/sched_worktree.py` isolated-worktree + rolling `bot/model-state`
  PR shape and carries an explicit ship gate (`gp>0` for teams that played, `fetched_at`
  advanced).
- **2026-08-28** the three `ev-scan-light-*` tasks switched from a hardcoded
  `--bankroll 500` to `--bankroll-venue kalshi --bankroll 500`: they now size
  Kelly against the **live Kalshi balance** (cash + open-position value, `GET
  /portfolio/balance`), with the `--bankroll 500` retained only as the
  fail-soft fallback if the authenticated balance call fails. `--bankroll-venue
  kalshi` also scopes live plays to Kalshi; PolyUS was effectively unfunded
  ($0.73 vs Kalshi $1,575.96 at the time), so the scoping is intended and
  PolyUS rows simply log as shadow. Shared spec updated
  (`docs/scheduled-tasks/ev-scan-light.md`); the SKILL.md prompts for
  `ev-scan-light-{midday,afternoon,evening}` were updated via the
  `scheduled-tasks` MCP tools.
- **2026-08-08** `evmax cleanup prune-stale` added — dynamic stale-candidate pruner (voids
  un-picked live candidates whose edge reverted below the flag threshold; un-voids on recovery).
  Scheduled as the Claude task `prune-stale-open-positions` (every 2h, 11:00–23:00 PT, listed under
  Daily above) rather than a launchd agent — it only writes the gitignored `predictions.db`, so it
  needs no always-up daemon, just the periodic CLI run. Merged to `main` in PR #177
  (`00b060d`), so the task is live — the shared checkout it runs from carries the command.
  Preview any time with `evmax cleanup prune-stale --once --dry-run`.
- **2026-08-03** (weekly drift audit) three enabled tasks were missing from this doc and are
  now listed: `weekly-calibration-tripwire`, `biweekly-model-improve-graph`, and
  `weekly-wnba-total-anchored-backfill-check`. `weekly-value-audit` moved to Disabled (superseded
  by the model-improve graph, so the PR-within-the-run policy now names that graph instead), the
  `weekly-tennis-rankings-refresh` row was corrected (the task folder is gone, not merely
  disabled), `weekly-seasonal-model-reseed` gained the NCAAF EPA reseed it has covered since
  2026-08-01, and `daily-close-lines-capture` was annotated as a structural no-op.
- **≤ 2026-06** this doc described claude.ai cloud routines (`mlb-fip-reseed`,
  `mlb-calibration-refit`, `Weekly Model Calibration`, `nightly-nba-proj`,
  tennis shadow validation, one-shots). Their duties were absorbed by the
  local tasks above (calibration/reseed/resolve automated locally 2026-06-10).
  If any cloud routine is still enabled at <https://claude.ai/code/routines>,
  it is redundant — disable/delete it there (that page is not manageable from
  the CLI).
- **2026-06-28** user crontab fully removed. The `*/5 watch-closes --once`
  cron line was a duplicate of the launchd agent and was dropped; the 1am scan
  cron had been silently broken (no `cd` into the repo).
- **2026-07-01** `com.evmax.watch-listings` launchd agent added (hourly,
  all-sector defaults from PR #65); `weekly-nba-props-shadow-metrics` disabled.
- **2026-07-02** the two fixed daily scans (`daily-morning-scan` 01:01 and
  `daily-updated-scan` 09:05) were disabled and replaced by two interleaved
  3-hourly tasks — `ev-scan-90min-on-hour` (`:00` on 0/3/6/9/12/15/18/21) and
  `ev-scan-90min-half-hour` (`:30` on 1/4/7/10/13/16/19/22) — for a rolling
  ~90-min `evmax agents scan` + PushNotification cadence through the day instead
  of two fixed morning runs.
- **2026-07-18** `ev-scan-90min-on-hour`/`ev-scan-90min-half-hour` removed (confirmed
  intentional by user during the weekly drift audit — the SKILL.md folders were left on
  disk but deregistered from the scheduler). No automated `evmax agents scan` currently
  runs; the two fixed scans they replaced remain disabled.
- **2026-07-05** both watchers converted from KeepAlive always-up loops
  (`caffeinate -i` + in-process `time.sleep`) to launchd-driven `--once`
  firings (`StartCalendarInterval` hourly for watch-listings, `StartInterval`
  300 s for watch-closes). The old loops froze across lid-close/forced sleep
  — `caffeinate -i` only blocks *idle* sleep — so archive.db showed 1–17
  listing sweeps/day instead of 24, starving the WNBA spread lay-side CLV
  gate of listing-window density. launchd coalesces sleep-missed firings
  into one run at wake, and each sweep being a fresh process also fixed the
  recurring AsyncLimiter cross-event-loop RuntimeWarning.
- **2026-08-07** `daily-close-lines-capture` retired (scheduled task deleted)
  and the underlying `evmax cleanup close-lines` CLI command removed. The
  command was a permanent no-op: it queried `ev_outcomes WHERE outcome IS NULL
  AND pinnacle_close_prob IS NULL`, but the only path that INSERTs an
  `ev_outcomes` row is `_write_outcome` (resolver.py), always called with a
  concrete `outcome`. `ev_outcomes` is a resolution table — a row exists only
  after a market resolves — so the pre-tipoff query matched 0 rows and the
  task printed "No unresolved markets without closing lines" every day
  (verified 0-match on 2026-07-19/07-30/08-01/08-03, and 0 of 3946 rows on
  08-07). `ev_outcomes.pinnacle_close_prob` is already populated from genuine
  near-tip data by `watch-closes` (`com.evmax.watch-closes`, near-tip Pinnacle
  write) and `backfill_clv` (`resolver.py`, post-resolution write), so no
  close capture was lost. A repoint to `ev_predictions` was rejected: the
  08:04 slot would snapshot a stale morning line, not a close, and moving it
  near tip would duplicate `watch-closes`.
