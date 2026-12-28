# Season-Start Runbook — bringing a sector back online for +EV scanning

What has to be true, checked, and re-seeded before evmax can find +EV plays in a
sector whose season is (re)starting. Written 2026-07-08; the upcoming boundary
dates are for the 2026-27 cycle. Per-sector windows come from `season_window`
in [`data/categories.yaml`](../data/categories.yaml) — that file stays the
single source of truth for modes/models/resolvers; this doc is the *operational*
companion for the season boundary.

---

## 1. What happens automatically at a season boundary

Understand this first — most of the machinery self-heals, and the checklist
below is only the part that doesn't.

| Mechanism | Behavior at season start | Where |
|---|---|---|
| **`season_window` scan gate** | The coordinator drops out-of-season sectors from default scans and auto-reopens them on the window's start date. No action needed to resume scanning (explicit `--sectors` bypasses the gate year-round). | `evmax/categories.py::is_in_season`, consumed by the coordinator |
| **Elo staleness guard** | `EloModelAgent` returns `None` when the sector's `last_updated` is > `STALE_DAYS=60` older than the game's event date. A sector whose state carries the stamp (NHL, NCAAB/W) opens the season with Elo **gated out** — it re-enters the blend only after the first resolves refresh `last_updated`, then fires with end-of-last-season ratings unless the sector is regressed (§5). **NFL and NBA have no stamp**, so their Elo fires from opening night — which is why both are regressed before the opener. | `evmax/agents/models/elo_agent.py:226` |
| **Form staleness guard** | Same 60-day rule against each team's most recent record. Form silently skips opening week and re-enters as fresh results accumulate. This is self-healing by design — no action needed. | `evmax/agents/models/form_agent.py:52` |
| **Resolve-time model auto-update** | The daily `daily-resolve-and-model-update` scheduled task (07:32) runs `evmax update scores` + `cleanup resolve`, feeding completed ESPN scores into Elo/Form/Poisson state for the game sectors and shot stats into the xG agent for soccer/worldcup. This is the self-heal path that un-gates Elo/Form after the first few game days. | `evmax/agents/cleanup/model_updater.py` |
| **NBA stat models self-refresh** | `efficiency` / `shot_quality` / `matchup` / `possession_sim` fetch current-season `LeagueDashTeamStats` from `nba_api` at scan time (with an ESPN-driven freshness check and a circuit breaker). The season label follows the date (`nba_season_label`, rolls over Jul 1); each state is stamped with its season and a state for another season — or an unstamped one — never prices a game, even when the refetch fails. Until 2026-10-13 every fetch hard-coded `"2025-26"`. All four need 4 games per team (`MIN_GAMES = 4`; 20 until 2026-10-25, 10 until 2026-11-01 / 2026-11-06), so they abstain for about the first week. No manual seed exists or is needed for NBA. | `evmax/clients/nba_season.py`, `evmax/agents/models/_nba_freshness.py` |
| **Source-season staleness guards (NFL, WNBA)** | `nfl_state_is_stale_for_today` / `state_is_stale_for_today` blank `nfl_efficiency`, `nfl_qb_elo`, `wnba_efficiency`, `wnba_possession_sim` whenever the seeded state's season is behind the active season — a frozen prior-season seed cannot silently fire. NHL's `nhl_xg` (since 2026-09-22) instead demotes a last-season block to its regressed PRIOR (gp=0, confidence 0.70) rather than blanking. | `nfl_efficiency_agent.py:141`, `wnba_efficiency_agent.py:118` |
| **`weekly-seasonal-model-reseed` task** | Monday 07:04, season-aware: WNBA efficiency (May–Oct), NFL efficiency + QB Elo (Sep–Feb), MLB pitcher_v2 (Mar–Nov), UFC Glicko-2 ratings (weekly, no offseason), NHL xG (Sep–Jun). NCAAF efficiency has its **own** task since 2026-09-03 — `weekly-ncaaf-efficiency-reseed`, Monday 07:10, Aug–Jan, isolated-worktree + rolling `bot/model-state` PR. NCAAB/W have their own `weekly-college-basketball-efficiency-reseed` (Mon 07:20, Nov–Apr, 2026-10-18); Soccer is **not** in any reseed task. | `~/.claude/scheduled-tasks/weekly-seasonal-model-reseed/SKILL.md`, [`docs/SCHEDULED_RUNS.md`](SCHEDULED_RUNS.md) |

**Net effect of the guards:** for roughly the first week of any restarted
season, the blend degrades toward sharp-passthrough (Pinnacle devig at
`sharp_weight`). That is intended — it's strictly better than firing frozen
ratings — but it means *opening-week "edges" are mostly Kalshi-vs-Pinnacle arb,
not model edge*. Treat them accordingly (the tennis full-blend gate exists for
exactly this failure mode; other sectors have no equivalent gate — see Gaps).

---

## 2. Universal pre-season checklist (every sector, ~2 weeks before opening day)

1. **Verify Kalshi series tickers are live.** Kalshi retires/renames series
   between seasons and new ones are invisible until `SECTOR_SERIES_MAP`
   (`evmax/clients/kalshi.py`) is edited by hand.
   ```bash
   python3 scripts/check_kalshi_series.py --probe   # exit 1 on STALE tickers; NEW = missed opportunity
   ```
2. **Verify Polymarket US league slugs** for the 8 sectors in
   `POLYMARKET_US_LEAGUE_MAP` (`evmax/clients/polymarket_us.py`) — same drift
   risk, no checker script exists yet (see Gaps).
3. **Update alias maps for team churn** in `evmax/sectors/aliases/<sector>.yaml`:
   expansion teams, relocations, promoted/relegated clubs, renamed franchises.
   An unmapped name fails canonical-key matching and silently drops the game
   from the pool (fuzzy fallback at threshold 88 catches some, not all).
4. **Confirm Pinnacle league coverage.** `PinnacleGuestClient` fetches by
   sport/league; a league id that changed over the summer yields zero sharp
   anchors and therefore zero computable EV — and nothing downstream can tell
   that apart from an off-season. This is not hypothetical: the 2026-09-02
   NFL audit found NFL re-cut 258 → 889 and UCL 2186 → 2627.
   ```bash
   python3 scripts/check_pinnacle_leagues.py [-s nfl,nba]   # exit 1 on STALE ids; prints the replacement
   ```
   Also remember the measured posting windows (memory: Pinnacle posts
   ~T-17–24h for US majors) — early-listed Kalshi markets are unanchored
   noise until Pinnacle posts.
5. **Run the sector's seed scripts** (per-sector section below) and sanity-check
   the state file's season stamp.
6. **Decide the mode.** Anything with a new model, new market type, or a full
   offseason of roster churn should open in `shadow` (edit
   `data/categories.yaml`) and promote via
   `evmax cleanup shadow promote <category>` only after the standard gate
   (≥30 clean resolved rows, CLV ≥ 0). Judge laddered markets (spread/total)
   on `evmax cleanup shadow clv <sector> -m spread --side lay`, never pooled
   Brier.
7. **Re-enable any season-parked scheduled tasks** (e.g.
   `weekly-nba-props-shadow-metrics`, disabled 2026-07-01, flagged in
   SCHEDULED_RUNS.md for re-enable when NBA restarts).
8. **First week: watch, don't trust.** Run `evmax cleanup shadow show` /
   `cleanup show` daily for matching/devig errors, and expect thin
   `model_sources` until the guards release.

---

## 3. Per-sector checklists (2026-27 boundary order)

### Soccer (club) — European seasons restart ~mid-August 2026 · `live`

The sector never leaves season (no `season_window`; MLS bridges the summer), so
Elo/Form state stays warm. The season boundary work is **team churn**, not
staleness:

- [ ] Add promoted clubs (EPL, La Liga, Bundesliga, Serie A, Ligue 1
      promotions) to `evmax/sectors/aliases/soccer.yaml`.
- [ ] Promoted clubs have no Elo/Poisson/xG history → they enter at defaults
      with near-zero confidence. Optionally backfill their second-division
      results via `python scripts/seed_espn.py --sectors soccer` (ESPN
      coverage of lower divisions is spotty; if unseeded they just ride the
      sharp anchor for their first ~10 matches — acceptable).
- [ ] xG state (`soccer_xg_state.json`) self-heals via resolve-time
      `record_match`; verify it's flowing after week 1: new teams should have
      entries. One-off backfill: `python scripts/seed_soccer_xg.py --since <date>`.
- [ ] Confirm `KXEPLGAME` etc. tickers via `check_kalshi_series.py` (Kalshi
      has re-cut soccer series before).

### NFL — kickoff ~Sep 10, 2026 (window opens 09-04) · `live`

**Have:** `seed_nfl_efficiency.py`, `seed_nfl_qb_elo.py`, the Sep–Feb block of
`weekly-seasonal-model-reseed`, `nfl_state_is_stale_for_today` guard,
`season_window` auto-reopen.

- [x] **Pinnacle league id** — 2026: 258 → 889 (fixed 2026-09-02; the stale
      id returned zero matchups). Re-run `check_pinnacle_leagues.py -s nfl`
      each August.
- [ ] **Manually run both seeds the week of kickoff** — don't rely on the
      Monday task alone. Until 2026 PBP exists in `nflreadpy`, the seeds write
      `seasons_used` maxing at 2025 and the staleness guard keeps
      `nfl_efficiency`/`nfl_qb_elo` blanked, so **Week 1 runs on generic Elo +
      sharp** (Form stale, both NFL models guarded; `elo_state['nfl']` has no
      `last_updated` stamp so the 60d guard does not apply to it — which is
      exactly why the offseason regression below matters). That's by design;
      just know the first real model-informed week is Week 2, after the first
      Monday reseed ingests Week 1 PBP:
      ```bash
      uv run python scripts/seed_nfl_efficiency.py
      uv run python scripts/seed_nfl_qb_elo.py     # also refreshes current_starters
      ```
      **2026-09-06 seed hardening:** both seeds now load PBP season-by-season
      and SKIP an unpublished season (nflverse posts the current year's parquet
      ~Week 1) instead of hard-failing, and `seed_nfl_efficiency.py` derives
      `seasons_used` from the seasons ACTUALLY loaded (it previously wrote the
      requested list, which could unblank the model on stale data). After the
      Mon 09-14 run, verify `seasons_used` really contains 2026 AND team `gp>0`
      before trusting the unblank.
- [x] **Zero NFL rows ever persisted — fixed 2026-09-06.** Every scheduled scan
      passes `--date TODAY`; NFL games are Thu/Sun/Mon, so the single-day persist
      window dropped 100% of NFL gaps AFTER the ledger counted them (164–241
      gaps/scan, 0 rows). `nfl`/`ncaaf` now declare `scan_horizon_days: 7` and
      `persist_window` widens the persist range to the upcoming week. Confirm the
      07:04 scan writes NFL rows the day after this merges.
- [x] **QB starters are pre-game now** (2026-09-03): `nfl_qb_elo` reads the
      nflverse depth chart (minus ESPN-Out/IR QBs) before every NFL ensemble
      run, so offseason moves and mid-week scratches are priced the week they
      happen — `current_starters` (last game's passer) is only the fallback.
      Spot-check the `nfl_pregame_starters_loaded` log line on the first scan
      of each week (it lists `changed_vs_last_game`).
- [x] **Spread + total open in `shadow_market_types`** (2026-09-03): both are
      sharp-only for NFL (no model prices them) and the sector has no betting
      history here. Promote per side via `cleanup shadow clv nfl -m spread
      --side lay|take` once n≥30 with CLV≥0; never pooled.
- [ ] Alias check for any franchise rename/relocation.
- [x] **Offseason Elo regression** (built + applied 2026-09-02): generic Elo
      (0.20 weight) carried raw February ratings into September. Now
      `python scripts/offseason_regress.py --sector nfl --drop afc,nfc` shrinks
      every team ⅓ toward 1500 (keep=0.667 — swept, not copied: see §5) and
      drops the Pro Bowl `afc`/`nfc` keys from elo + form state. Run it once
      per offseason after the Super Bowl state is final. `nfl_qb_elo` and
      `nfl_efficiency` don't need it (weekly full re-walk-forward / built-in
      season decay).
- [ ] Do **not** re-attempt the backtest-rejected levers (QB-Elo MOV,
      form-weight redistribution — form stays 0.30; see the NFL blend audit
      memory) without new evidence.

### NFL props — same window · `disabled` since 2026-10-18, `status: blocked`

> The fee-net audit disabled this category (see the `nfl_props` notes in
> `data/categories.yaml`). The checklist below is the record of the shadow run;
> its open items apply only if the category is re-enabled.

This is the biggest "produce" item of the fall (MODEL-9). Re-opened
`disabled → shadow` on 2026-09-02 so the shadow clock starts Week 1:

- [x] **Kalshi series are real** (`KXNFLPASSYDS/RSHYDS/RECYDS/ANYTD/PASSTDS/REC`,
      fixed 2026-04; 396 open Week-1 markets on 2026-09-02).
- [x] **Pinnacle prop prices** come off the bulk `/sports/15/markets/straight`
      index (2026-09-02): the per-special endpoint is geo-blocked from the US,
      which had silently zeroed every props sector. `Total Receptions` /
      `Total Touchdown Passes` labels were added to the parser the same day
      (44/44 Week-1 specials priced).
- [x] **Feature parquets self-heal**: `nfl_props_cache` downloads the nflverse
      parquets on its first stale/missing refresh and now skips a season whose
      weekly-stats file is not published yet (2026's 404s until Week 1 is
      played) instead of failing the whole refresh — no scheduled
      `fetch_nfl_features.py` run is needed for the scan path (the script
      remains the backtest's bulk fetch).
- [ ] Accumulate 3–4 weeks of shadow rows against pre-game prices, then apply
      the props promotion gate (predict-37%/Brier — see
      `project_props_validation_gate` memory). QB-only v1; NO-side ROI +79% in
      backtest is *not* a promotion basis on its own.
- [ ] Respect the nba_props lesson: gate out the cheap-longshot bucket before
      any live flip.

### NHL — opener Tue 2026-09-29 (84-game season, 32 teams) · `shadow`

**Have (2026-09-22 readiness PR):** alias map, `nhl_xg` prior ramp +
staleness guard, prior-only opening-night seed, calibrated Elo in the blend.

- [x] **Alias map** — `evmax/sectors/aliases/nhl.yaml` (was missing: Kalshi
      ticker codes incl. the 2-letter `LA`/`NJ`/`SJ`/`TB` never matched
      Pinnacle full names, so NHL matched 0 markets and logged zero rows).
      Canonical = lowercased full name, except the DOT-FREE `st louis blues`
      (Pinnacle event keys strip dots). Archive replay (Mar–Jun 2026, current
      parser + engine): ML 0/236 → 182/236, spread 0/480 → 368/480, total
      0/896 → 405/896; every remaining ML/spread miss has no archived
      Pinnacle record for that game. Utah is **Utah Mammoth** for 2026-27.
- [x] **Opening-night seed** — `python scripts/seed_nhl_xg.py` (season
      rolls over on 1 Sep). MoneyPuck 404s the new season before its first
      game, so the seed writes a PRIOR-ONLY state: empty `teams` + a `prior`
      block of regressed 2025-26 rates. Committed 2026-09-22.
- [x] **Prior ramp + staleness guard** — each rate is
      `(gp·in_season + 20·(lg + 0.7·(prior − lg)))/(gp + 20)`; confidence
      0.70 until min(gp) ≥ 50. A state whose in-season block is last season
      is used ONLY as the regressed prior; two-plus seasons stale → None.
- [x] **Blend** — `nhl_xg 0.30 · elo 0.15 · form 0` (walk-forward: model-side
      Brier +5.7/1000 fit 2014–21, +5.6 confirm 2022–24, +1.6 holdout 2025,
      +16.4 first six weeks). NHL Elo is NOT regressed (keep=1.0).
- [x] **Reseed weekly from the first Monday after the opener** (Oct–Jun):
      `python scripts/seed_nhl_xg.py`. Verify `mode` flips to `in_season`,
      `teams` has 32 entries with `gp>0`, and `fetched_at` advanced.
      Scheduled: the NHL block of `weekly-seasonal-model-reseed` (Sep–Jun, see
      [`docs/SCHEDULED_RUNS.md`](SCHEDULED_RUNS.md)).
- [ ] **Opening night runs `nhl_xg` + sharp only.** Elo's `last_updated` is
      2026-04-17 (no NHL game has been fed since), so the 60-day Elo guard gates it
      out until the first regular-season results are fed by the resolve hook
      (preseason games are dropped from the feed). Expected; do not
      hand-stamp `last_updated`.
- [ ] NHL totals do not reach EV (`total_distribution` has no `nhl` σ/floor,
      so `is_game_total` drops every hockey total); spreads price only the
      ±1.5 puck line. Both are deliberate until validated separately.
- [ ] Promotion: still shadow — `evmax cleanup shadow promote nhl` once
      n≥30 clean resolved rows with CLV ≥ 0.

### NBA — opening night Tue Oct 20, 2026 · `live`

**Have:** a self-maintaining stat stack — efficiency/shot_quality/matchup/
possession_sim auto-fetch current-season stats from `nba_api`; playoff-blend
helper handles season-type transitions; Elo/Form self-heal via resolves.

Done 2026-10-13 (prep audit):
- [x] **Season rollover.** Every NBA fetch hard-coded `season="2025-26"`, and
      the live scan had already refetched full 2025-26 stats on 2026-10-12
      (gp 82–105). From the opener all four stat models — plus the
      possession-sim blend on live NBA spreads/totals and the projections
      tab — would have priced 2026-27 games off last season at full
      confidence. Fixed: fetches follow `nba_season_label()`, states carry a
      `season` stamp, another season's state never prices.
- [x] **Elo regression** — keep 0.50 applied (§5), plus six orphan
      full-name keys and the All-Star sides (`stars`/`stripes`/`world`)
      dropped from elo + form.
- [x] Kalshi `KXNBAGAME`/`KXNBASPREAD`/`KXNBATOTAL` live; Pinnacle league 487
      OK (78 matchups); PolyUS slug `nba`; 30 teams, no renames.
- [x] Preseason is not a live risk: Kalshi lists preseason ladders, but
      Pinnacle posts no preseason games, so nothing matches; the resolve feed
      drops ESPN `season.type == 1`.

Opening weeks — what to expect and check:
- [ ] **Week 1 runs on Elo + Form + sharp.** All four stat models need 4 games
      per team (`MIN_GAMES = 4` in `efficiency_agent.py`, `shot_quality_agent.py`
      and `matchup_agent.py`; lowered from 20 → 10 → 4 between 2026-10-25 and
      2026-11-06), so the full blend fires from about the second week, and Form
      is stale-gated until the first results are fed. NBA blends at sharp_weight
      0.85 with the FLB re-blend like every sector (≈2% model share; it was 0.70
      with no FLB, ≈30%, until 2026-12-09), and in week 1 that small share is
      Elo (+Form). Expect `model_sources` without
      `efficiency`/`possession_sim` until then; NBA spreads/totals price
      sharp-only (no sim blend) over the same window.
- [ ] Before Oct 20 the `nba_api` regular-season query returns 0 rows, so
      every scan logs `efficiency_fetch_failed` and trips the 10-min breaker.
      Expected. After the first games, confirm a scan writes
      `efficiency_state.json` with `"season": "2026-27"`.
- [ ] Re-enable `weekly-nba-props-shadow-metrics` only if `nba_props` leaves
      `disabled` (Pinnacle prop geo-block; long-shot-bias root cause still
      open — do not promote on a hot month).

### NCAAB / NCAAW — Nov 1, 2026 · NCAAB `live` (moneyline only), NCAAW `shadow` since 2026-11-16

The highest roster-churn sectors (transfer portal turns over half a rotation).
Both run the opponent-adjusted efficiency stack (2026-07-11), reseeded by
`weekly-college-basketball-efficiency-reseed` (Mon, plus Thursdays in November):

- [ ] Reseed Elo/Form/Poisson from ESPN before opening week:
      `python scripts/seed_espn.py --sectors ncaab,ncaaw` (despite the
      script's stale docstring, it covers both). This mostly refreshes
      `last_updated` and team coverage — ratings still encode last season's
      rosters.
- [x] **NCAAB offseason Elo regression — swept and REJECTED 2026-10-18**
      (`scripts/backtest_ncaab_elo_regression.py`; keep=0.75 failed the holdout,
      PR #406). Elo is 0.10 of the NCAAB blend, not the dominant model.
- [x] NCAAW Elo is calibrated (K=35 / HOME_ADVANTAGE_ELO=80, 2026-07-11) at
      weight 0.10. Pinnacle posts no women's games before March, so the sector
      runs on the soft-book / model anchor, shadow only.
- [ ] Conference realignment → alias updates (schools change names/leagues
      constantly; run one scan early and grep logs for match failures).
- [ ] Verify `KXNCAABGAME` / `KXNCAAWBGAME`-family tickers.

### Already mid-season (no action from this runbook)

WNBA, MLB (+ `baseball_props`), tennis (year-round, Tuesday TA refresh task),
worldcup (window closes 07-19 — after the final, its shadow record feeds the
promote/park decision), esports (year-round, sharp-only). The **WNBA playbook**
(`wnba_offseason_regress.py` + `seed_wnba_efficiency.py --year` + the
`state_is_stale_for_today` guard) is the reference implementation the gaps
below generalize from — its offseason-gap incident (+24pp chalk bias, May
2026) is the canonical example of what this runbook prevents.

---

## 4. What we need to produce (gap list, ranked)

1. **NHL reseed block** — ✅ DONE. The guard, prior ramp, alias map and seed
   shipped 2026-09-22; `weekly-seasonal-model-reseed` runs `seed_nhl_xg.py`
   weekly (first in-season ship 2026-11-16, see [`docs/SCHEDULED_RUNS.md`](SCHEDULED_RUNS.md)).
2. **NFL props MODEL-9 unblock** — CLOSED: the shadow run started Week 1 and the
   category was `disabled` on 2026-10-18. Original item: real series tickers in
   `SECTOR_SERIES_MAP`, a scheduled home for `fetch_nfl_features.py`
   (weekly, Sep–Feb), then the shadow-validation clock starts. Without the
   ticker fix the category fetches nothing at all.
3. **Generalized offseason Elo regression** — ✅ DONE as
   `scripts/offseason_regress.py` (NFL 0.667, NBA 0.50, NHL 1.0; NCAAB swept and
   rejected, WNBA keeps its own script). See section 5 for the full per-sector verdict —
   it is NOT needed everywhere. Original item: generalize `wnba_offseason_regress.py` into
   `scripts/offseason_regress.py --sector <s> [--moves <yaml>]` — shrinkage
   toward 1500 with a per-sector coefficient; the roster-move YAML stays
   optional and human-reviewed. Keep it manual-by-design like WNBA's.
4. **NCAAW Elo calibration** — ✅ DONE 2026-07-11 (K=35 / HOME_ADVANTAGE_ELO=80).
5. **Polymarket US league-slug checker** — `check_kalshi_series.py` equivalent
   for `POLYMARKET_US_LEAGUE_MAP`; both venues share the season-boundary drift
   risk (matters more once the venue promotion gate clears).
6. **Season-open sharp-passthrough visibility** (nice-to-have): during the
   guard window most sectors' `model_sources` shrink to `[sharp]`. Tennis
   demotes those rows to shadow via `REQUIRED_BLEND_MODELS`; other sectors
   just show inflated "edges". Even a `Models` column glance-check in the scan
   table, or a warning when `model_sources == ['sharp']` in a normally
   multi-model sector, would prevent opening-week overbetting.

## 5. Offseason Elo regression — per-sector verdict

Not every sector needs it. Two code facts frame the decision:

- **The agent-side machinery is already general.** `EloModelAgent` carries a
  `season_games` counter (reset by an offseason regression) and a 538-style
  `EARLY_K_BOOST` that amplifies K while post-regression games accumulate —
  and the comment at `elo_agent.py:72` explicitly says NBA/NFL would benefit
  but must not be enabled "until you also wire its offseason script to reset
  `season_games`". The build is a generalization of
  `scripts/wnba_offseason_regress.py`, not new model code.
- **Exposure varies enormously with the effective ensemble weight.** A sector
  where Elo is 10% of the blend barely notices un-regressed ratings; a sector
  where it's the dominant model gets the full WNBA-style chalk bias.

| Sector | Effective Elo weight | Verdict |
|---|---|---|
| **NCAAB** | 0.10 (since the 2026-07-11 efficiency stack) | **NO — swept and REJECTED 2026-10-18** (`scripts/backtest_ncaab_elo_regression.py`, PR #406): the point winner keep=0.75 failed the 2025-26 holdout. `offseason_regress.py` has no `ncaab` default. The earlier "strongest case" verdict assumed Elo was ~58% of the blend. |
| **NFL** | 0.20 (generic elo only) | ✅ **SHIPPED 2026-09-02** — `scripts/offseason_regress.py --sector nfl` with keep=0.667 (exactly 538's ⅓-toward-mean), swept by `scripts/backtest_nfl_elo_regression.py` (walk-forward 2015–2025 on the production update: opening-6-weeks Brier 0.2307 vs 0.2372 unregressed on the 2019–23 rank window, +6.9/1000 on 2024 confirm, +13.0/1000 on the untouched 2025 holdout; full-season also improved). Early-K boost swept on top and REJECTED (every variant worse) → no `EARLY_K_BOOST` entry. `nfl_qb_elo` / `nfl_efficiency` don't need it. |
| Baseball | 0.25 | Include in the script, defer the run — K=6 over 162 games self-corrects fast, the sector is shadow, and the next boundary is March 2027. |
| **NBA** | 0.10 in the override, but **most of the model side for weeks 1–5**: the four stat models needed 20 games/team at the time (now 4) and abstain, Form is stale-gated, and NBA Elo has no `last_updated` stamp so it fires from opening night | ✅ **SHIPPED 2026-10-13** — keep=0.50 via `scripts/offseason_regress.py --sector nba`, swept by `scripts/backtest_nba_elo_regression.py` (ESPN 2017-18 → 2025-26, production update, rest on / H2H off as live; opening window = either team < 20 games). Interior plateau 0.45–0.50: RANK 2018–23 −7.06/1000 (z −3.85, better in all 6 seasons), CONFIRM 2024 −9.76, HOLDOUT 2025 −9.25 (z −1.91), holdout full season −3.64 (z −2.55). The "marginal" verdict assumed the stat stack is present; it is absent exactly when the regression matters. Early-K boost worse → no `EARLY_K_BOOST`. Full-season gains too, so the NBA Elo scale is likely over-dispersed in-season as well (not addressed here). |
| Soccer (club) | 0.15 | **NO.** Subtlety: the staleness guard never trips (MLS keeps the sector's `last_updated` fresh through the European summer), so August ratings do fire un-regressed — but club soccer has the highest year-over-year squad persistence of any sport (ClubElo doesn't regress between seasons at all). The real August work is promoted-club aliases. |
| NHL | 0.15 (since 2026-09-22) | **NO — swept.** Point-in-time walk-forward: inside the blend, keep 0.75 was worse than keep 1.0 on rank/confirm. `SECTOR_DEFAULT_KEEP["nhl"] = 1.0`; use `offseason_regress.py --sector nhl --prune-only` to drop stale keys only. |
| NCAAW | 0.10 (since 2026-07-11) | Not swept; low exposure at this weight. |
| Tennis, esports, worldcup | — | **NO** — per-player tennis Elo is reseeded weekly from Tennis Abstract; esports is sharp-only; worldcup is seeded from scratch each cycle. |
| WNBA | 0.15 | ✅ Already has it (`wnba_offseason_regress.py` + roster-move YAML + `EARLY_K_BOOST`). The template. |

**Implementation rules (house policy applies):**

1. Do NOT copy WNBA's 35% coefficient blind. Sweep the coefficient per sector
   via walk-forward replay — predict each of the last few seasons' opening
   ~6 weeks with vs. without regression, keep on Brier, one change per
   iteration. Priors: NFL ≈ ⅓ (538), NBA ≈ 25%, NCAAB likely *higher* than
   WNBA's 35% given portal churn.
2. Only add an `EARLY_K_BOOST` entry for a sector once its regression actually
   resets `season_games` — exactly as the `elo_agent.py` comment warns
   (boosting without the reset just amplifies late-season noise).
3. Roster-move deltas stay optional and human-reviewed (the YAML pattern);
   pure shrinkage is the automated part.

## 6. Season-start inventory (quick reference)

| Sector | Next start | Mode | Seed script(s) | Scheduled reseed | Staleness guard | Offseason Elo regression |
|---|---|---|---|---|---|---|
| soccer | ~Aug 15 | live | `seed_espn.py`, `seed_soccer_xg.py` (backfill only) | resolve-time auto | elo/form 60d (rarely trips — year-round) | n/a (no offseason) |
| nfl | Sep 4 window | live | `seed_nfl_efficiency.py`, `seed_nfl_qb_elo.py` | ✅ weekly task (Sep–Feb) | ✅ source-season + elo/form 60d | ✅ `offseason_regress.py --sector nfl` (keep=0.667, §5) |
| nfl_props | Sep 4 window | disabled (blocked) | cache self-downloads nflverse parquets (`fetch_nfl_features.py` = backtest bulk fetch) | n/a (auto on refresh) | n/a (cache) | n/a |
| ncaaf | Aug 23 window (Week 0 ~Aug 29, Week 1 Labor Day weekend) | live (ML) | `seed_ncaaf_efficiency.py` (weekly), `seed_ncaaf_elo.py` (one-time warm seed) | ✅ `weekly-ncaaf-efficiency-reseed` (Mon 07:10, Aug–Jan) — ship gate: `gp>0` for teams that played + `fetched_at` advanced | ✅ `state_is_stale_for_today` (source_season) + elo/form 60d | ✅ `seed_ncaaf_elo.py --regress` at warm seed |
| nhl | Sep 29 (2026-27 opener) | shadow | `seed_nhl_xg.py` (prior-only until MoneyPuck publishes the season) | ✅ `weekly-seasonal-model-reseed` (Sep–Jun) | ✅ `season_start_year` guard → prior-only + elo/form 60d | ✅ swept: keep=1.0 (no regression); `--prune-only` for stale keys |
| nba | Oct 20 (2026-27) | live | none needed (nba_api self-fetch, season-stamped) | auto at scan time | ✅ season stamp (`nba_season_label`) + freshness helper; form 60d (elo has no stamp) | ✅ `offseason_regress.py --sector nba` (keep=0.50, §5) |
| ncaab | Nov 1 window | live (ML) | `seed_ncaab_efficiency.py --league mens`, `seed_espn.py --sectors ncaab` | ✅ `weekly-college-basketball-efficiency-reseed` (Nov–Apr) | ✅ source-season + elo/form 60d | ❌ swept, rejected (§5) |
| ncaaw | Nov 1 window | shadow | `seed_ncaab_efficiency.py --league womens`, `seed_espn.py --sectors ncaaw` | ✅ `weekly-college-basketball-efficiency-reseed` (Nov–Apr) | ✅ source-season + elo/form 60d | ❌ none |
| wnba | May (template) | live (ML) | `seed_wnba_efficiency.py --year` | ✅ weekly task (May–Oct) | ✅ source_season | ✅ `wnba_offseason_regress.py` |
