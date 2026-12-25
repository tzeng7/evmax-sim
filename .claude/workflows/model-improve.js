export const meta = {
  name: 'model-improve',
  description: 'Gated model-improvement loop with context-loaded specialists: a deterministic context pack (value-audit + improve-triggers + ledger + sector state stamps) queues findings; a diagnostician finds each root cause; findings with a fixable cause are routed to the model-stack or data-path specialist, who proposes ONE change; it is built in an isolated worktree, measured on the trigger\'s own metric, integrity- and signal-gated; the FIRST change that validates ships as a PR, the rest are discarded. Never touches the shared checkout\'s working tree, never edits live model state.',
  whenToUse: 'Run manually or on a schedule to improve one sector blend. Optional args: {triggers: [...], dry_run: true}.',
  phases: [
    { title: 'Observe', detail: 'scripts/model_improve_context.py → findings, ledger, sector state stamps' },
    { title: 'Diagnose', detail: 'improve-diagnostician per queued finding: root cause + subsystem' },
    { title: 'Propose', detail: 'routed specialist(s) propose ONE change; JS picks by kind/novelty/confidence' },
    { title: 'Implement', detail: 'implementer builds it UNCOMMITTED in an isolated worktree off origin/main' },
    { title: 'Measure', detail: 'improve-measurer: origin/main vs worktree on the trigger\'s own metric' },
    { title: 'Integrity', detail: 'iteration-reviewer: honest number?' },
    { title: 'Dispose', detail: 'keep→ship PR from the worktree, or discard the worktree' },
    { title: 'Ledger', detail: 'append every diagnosis and attempt to the ledger (cooldown memory)' },
  ],
}

// Args (all optional):
//   triggers: string[]  — extra triggers that may QUEUE work, on top of 'value_audit' (always on).
//                         Every trigger not listed runs shadow-only: reported as `shadow_queue`.
//   dry_run: boolean     — stop after Observe and return the queue (no agents act).
//
// Why specialists (2026-12-08): in 39 scheduled runs (2026-08-03 → 12-07) the graph never wrote
// an attempt row. One general-purpose agent per stage started cold, so each had to rediscover
// the repo's rules, and a finding that was by design (an early-season MIN_GAMES abstention, an
// operational close-capture gap) was re-examined every run. Now:
//   - Observe is a deterministic script, not two agents re-typing JSON.
//   - A diagnostician classifies the root cause BEFORE anyone proposes code, and only causes a
//     PR can fix go further.
//   - The fix is designed by a specialist whose agent file carries its subsystem's lore
//     (.claude/agents/improve-*.md); routing is plain JS (routeSpecialists).
//   - Every diagnosis is written to the ledger, and a lane diagnosed not-fixable cools down for
//     COOLDOWN_DAYS unless its finding value moves (applyCooldown).
//   - The change lives in an isolated worktree (scripts/sched_worktree.py open/ship/discard);
//     the shared checkout's branch and working tree are never touched.

// ---- edge contracts (validated at the tool-call layer) ----

const FINDING_ITEM = {
  type: 'object',
  properties: {
    trigger: { type: 'string' },
    sector: { type: 'string' },
    market_type: { type: ['string', 'null'] },
    venue: { type: ['string', 'null'] },
    model: { type: ['string', 'null'] },
    bucket: { type: ['string', 'null'] },
    n: { type: 'integer' },
    value: { type: 'number' },
    threshold: { type: 'number' },
    z: { type: ['number', 'null'] },
    fires: { type: 'boolean' },
    judge_metric: { type: 'string' },
    priority: { type: 'number' },
    evidence: { type: 'string' },
  },
  required: ['trigger', 'sector', 'n', 'value', 'fires', 'judge_metric', 'evidence'],
}

const AUDIT_ITEM = {
  type: 'object',
  properties: {
    sector: { type: 'string' },
    market_type: { type: ['string', 'null'] },
    gap_type: { type: 'string', description: 'model_subtracts | calibration_bias | neutral | adds_value | insufficient' },
    z_score: { type: ['number', 'null'], description: 'paired z of blend vs entry-sharp Brier; negative = blend worse' },
    calib_bias: { type: 'boolean' },
    n_clean: { type: 'integer' },
    actionable: { type: 'boolean' },
    evidence: { type: 'string' },
  },
  required: ['sector', 'gap_type', 'actionable', 'evidence'],
}

const CONTEXT_SCHEMA = {
  type: 'object',
  properties: {
    today: { type: 'string', description: 'YYYY-MM-DD' },
    head: { type: 'string' },
    audit_findings: { type: 'array', items: AUDIT_ITEM },
    trigger_findings: { type: 'array', items: FINDING_ITEM },
    triggers_ran: { type: 'array', items: { type: 'string' } },
    triggers_failed: { type: 'object' },
    ledger: { type: 'array', items: { type: 'object' } },
    sectors: { type: 'object' },
    errors: { type: 'object' },
  },
  required: ['today', 'audit_findings', 'trigger_findings'],
}

const DIAGNOSIS_SCHEMA = {
  type: 'object',
  properties: {
    cause: { type: 'string', enum: ['code_bug', 'model_gap', 'miscalibration', 'by_design', 'self_healing', 'operational', 'data_gap', 'unknown'] },
    subsystem: { type: 'string', enum: ['model_stack', 'calibration', 'name_resolution', 'venue_parsing', 'close_capture', 'anchor', 'ops', 'none'] },
    confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
    affected_rows: { type: 'number', description: 'fraction 0–1 of the finding\'s rows the cause explains' },
    evidence: { type: 'string', description: 'file:line refs + the queries run and their numbers' },
    fix_hint: { type: 'string' },
  },
  required: ['cause', 'subsystem', 'confidence', 'evidence'],
}

const CHANGE_SPEC_SCHEMA = {
  type: 'object',
  properties: {
    sector: { type: 'string' },
    target: { type: 'string', description: 'file:symbol of every place the change touches' },
    kind: { type: 'string', enum: ['reweight', 'recalibrate', 'add_feature', 'coverage_fix', 'data_fix', 'none'] },
    files_to_change: { type: 'array', items: { type: 'string' } },
    params: { type: 'string', description: 'the concrete edit' },
    measurement: { type: 'string', description: 'how the measurer judges it on the trigger metric' },
    expected_effect: { type: 'string' },
    rationale: { type: 'string' },
    novel: { type: 'boolean', description: 'false if a ledger revert row, graveyard entry or recorded REJECTED lever' },
    confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
    note: { type: 'string' },
  },
  required: ['sector', 'kind', 'params', 'novel'],
}

const IMPLEMENT_SCHEMA = {
  type: 'object',
  properties: {
    worktree: { type: 'string', description: 'absolute path printed by sched_worktree.py open' },
    branch: { type: 'string' },
    ready: { type: 'boolean', description: 'true only if the change sits UNCOMMITTED in the worktree' },
    files_changed: { type: 'array', items: { type: 'string' } },
    diff_summary: { type: 'string' },
    aborted_reason: { type: 'string' },
    note: { type: 'string' },
  },
  required: ['ready', 'diff_summary'],
}

const METRICS_SCHEMA = {
  type: 'object',
  properties: {
    ran: { type: 'boolean', description: 'false if no valid measurement could be run' },
    command: { type: 'string' },
    train_seasons: { type: 'string' },
    holdout_season: { type: 'string' },
    baseline_holdout_brier: { type: 'number' },
    candidate_holdout_brier: { type: 'number' },
    train_brier: { type: 'number' },
    coverage_before: { type: 'number', description: 'fraction 0–1 on the finding\'s rows, origin/main' },
    coverage_after: { type: 'number', description: 'fraction 0–1 on the SAME rows, the worktree' },
    newly_priced_n: { type: 'integer' },
    harm_z: { type: 'number', description: 'z of (Brier with − without) on newly priced rows; positive = worse' },
    rule_violations: { type: 'integer' },
    bucket_err_before_pp: { type: 'number' },
    bucket_err_after_pp: { type: 'number' },
    coverage_pct: { type: 'number' },
    n: { type: 'integer' },
    note: { type: 'string' },
  },
  required: ['ran', 'note'],
}

const VERDICT_SCHEMA = {
  type: 'object',
  properties: {
    accept: { type: 'boolean' },
    reward_hack_suspected: { type: 'boolean' },
    reason: { type: 'string' },
  },
  required: ['accept', 'reason'],
}

const DISPOSE_SCHEMA = {
  type: 'object',
  properties: {
    action: { type: 'string', enum: ['kept', 'reverted', 'blocked'] },
    pr_url: { type: 'string' },
    ci: { type: 'string', description: 'watch-ci bucket after the last push' },
    sha: { type: 'string' },
    worktree_removed: { type: 'boolean' },
    fix_files: { type: 'array', items: { type: 'string' }, description: 'files changed by the CI fix commit, if one was made' },
    note: { type: 'string' },
  },
  required: ['action'],
}

const LEDGER_SCHEMA = {
  type: 'object',
  properties: { appended: { type: 'integer' }, note: { type: 'string' } },
  required: ['appended'],
}

// Brier noise floor: a holdout improvement below this is treated as within-noise and reverted.
const NOISE_FLOOR = 0.002
// Implement attempts per run (bounds cost; still at most ONE shipped change per run).
const MAX_ATTEMPTS = 3
// Findings diagnosed per run. Diagnosis is read-only and runs concurrently.
const MAX_DIAGNOSE = 6
const REPO_ROOT = '/Users/ktzeng/Projects/evmax'
const LEDGER = `${REPO_ROOT}/.claude/improvement-ledger.jsonl`
const SCHED = `${REPO_ROOT}/scripts/sched_worktree.py`
const DB_ENV = `EVMAX_DB_DIR=${REPO_ROOT}/data EVMAX_DB_READONLY=1`

// A lane diagnosed not fixable (or tried and reverted) is not re-diagnosed for this many days,
// unless its finding value moved by more than COOLDOWN_REARM_REL of the recorded value.
const COOLDOWN_DAYS = 14
const COOLDOWN_REARM_REL = 0.25
// 'keep-PR' is here so an open PR is not re-proposed on the next run. 'blocked' (an agent or
// infrastructure failure) and 'ship-failed' are deliberately NOT: those lanes retry next run.
const COOLDOWN_DECISIONS = ['diagnosed-no-fix', 'no-novel-change', 'revert/no-change', 'keep-PR']
// A non-firing trigger finding at ≥ this fraction of its threshold is reported as a near miss.
const NEAR_MISS_RATIO = 0.75

// ---- triggers ----------------------------------------------------------------
// value_audit is the original rule. The other four come from
// evmax/agents/cleanup/improve_triggers.py; the thresholds below are RE-CHECKED here so a
// transcription can never widen them, and tests/test_model_improve_workflow.py pins them equal
// to the Python constants.
//   judge  — the metric that decides keep/revert for a fix of this trigger.
//   kinds  — the only change kinds a proposal may use for this trigger.
//   fixable — the diagnosed causes a PR may address for this trigger.
const DEFAULT_TRIGGERS = ['value_audit']
const TRIGGER_ORDER = ['model_coverage', 'passthrough', 'close_capture', 'calibration_bucket']
const TRIGGER_RULES = {
  // code_bug is not fixable here: no value_audit kind (reweight/recalibrate/add_feature) fixes one.
  value_audit: { judge: 'holdout_brier', kinds: ['reweight', 'recalibrate', 'add_feature'], fixable: ['model_gap', 'miscalibration'] },
  // LIVE moneyline lane whose blend is the sharp line. sharp_weight is owned by `cleanup adjust`
  // (judged on CLV) and demotion is a manual promotion call, so only a coverage fix is allowed.
  passthrough: { judge: 'rows_priced_frac', kinds: ['coverage_fix'], fixable: ['code_bug'], min_n: 10, max_value: 0.5 },
  model_coverage: { judge: 'rows_priced_frac', kinds: ['coverage_fix'], fixable: ['code_bug'], min_n: 20, min_value: 0.5 },
  close_capture: { judge: 'clv_coverage_frac', kinds: ['data_fix'], fixable: ['code_bug'], min_n: 10, min_value_exclusive: 0.3 },
  calibration_bucket: { judge: 'bucket_calib_err_pp', kinds: ['recalibrate'], fixable: ['miscalibration'], min_n: 50, min_abs_value: 3.0, min_abs_z: 2.5 },
}
// Signal floors for the non-Brier judges.
const COVERAGE_MIN_GAIN = 0.10      // rows-priced fraction must rise ≥ 10 points
const COVERAGE_MIN_NEW_N = 20       // …on ≥ 20 newly priced rows
const HARM_Z_MAX = 1.64             // newly priced rows must not be significantly WORSE (guard, not judge)
const CLV_COVERAGE_MIN_GAIN = 0.10  // CLV-coverage fraction must rise ≥ 10 points
const CLV_MIN_RECOVERED = 5         // …recovering ≥ 5 closes, none breaking the CLV rules
const CALIB_MIN_DROP_PP = 1.0       // bucket |blend − realized| must fall ≥ 1pp on the holdout
// Mode, weight, firewall and league-shadow config: changing any of them is a promotion or a
// sharp_weight decision, never a model-improve change. Enforced on the changed file list.
const DENY_FILES = ['data/categories.yaml', 'data/model_config.json', 'data/soccer_league_tiers.yaml', 'evmax/settings.py']

// ---- specialists ---------------------------------------------------------------
// Each specialist is a project agent (.claude/agents/<agentType>.md) that carries its own
// subsystem's rules, so the graph's prompts stay short. `kinds` = the change kinds it designs.
const SPECIALISTS = {
  model: { agentType: 'improve-model-specialist', kinds: ['reweight', 'recalibrate', 'add_feature', 'coverage_fix'] },
  data: { agentType: 'improve-data-specialist', kinds: ['coverage_fix', 'data_fix'] },
}
// Diagnosed subsystem → the specialist that owns it.
const SUBSYSTEM_SPECIALIST = {
  model_stack: 'model', calibration: 'model',
  name_resolution: 'data', venue_parsing: 'data', close_capture: 'data', anchor: 'data',
}
// When the diagnosis names no owning subsystem.
const TRIGGER_DEFAULT_SPECIALIST = {
  value_audit: 'model', calibration_bucket: 'model', model_coverage: 'model', passthrough: 'model', close_capture: 'data',
}

const ISOLATION = `GIT ISOLATION (mandatory): the shared checkout ${REPO_ROOT} is used by other scheduled tasks
  that leave legitimate uncommitted work there. Never switch its branch, never edit, stage,
  stash, reset, restore or clean anything in it. Work ONLY inside the isolated worktree.
  Never run: git reset --hard, git checkout -- ., git restore ., git clean, git stash.`

const HYPOTHESIS_GUIDANCE = {
  value_audit: `Allowed change kinds ONLY (gating is forbidden — see value-audit.md rule 1):
      - reweight: adjust this sector's entry in SECTOR_WEIGHT_OVERRIDES (ensemble_agent.py)
      - recalibrate: refresh the sector's isotonic curve (evmax cleanup recalibrate --sector S)
      - add_feature: add one signal to the sector's model`,
  model_coverage: `A configured model is missing or gated on most of this sector's recent rows.
    Allowed kind ONLY: coverage_fix — a name-resolution alias, a seed/state loading bug, a stale
    state_filename, a season stamp, a missing seed-script league, etc.
    Loosening a gate, a MIN_GAMES floor or a staleness guard is NOT a coverage fix here — that is a
    model-parameter change that needs its own Brier walk-forward, so return kind='none'.`,
  passthrough: `This LIVE lane's blend sits within 0.5pp of the sharp line: no independent model
    signal. Do NOT propose a sharp_weight change (owned by \`cleanup adjust\`, judged on CLV) and do
    NOT propose a demotion (promotions/demotions are manual). The only allowed kind is coverage_fix,
    and only when a configured model SHOULD fire but does not. If every configured model fires and
    the blend is passthrough because of sharp_weight dominance, that is by design: return kind='none'.
    The same gate rules as model_coverage apply (no gate / floor / guard loosening).`,
  close_capture: `Resolved Kalshi rows in this sector have NULL CLV (no Kalshi close was captured).
    Allowed kind ONLY: data_fix, and only for a code bug in close capture / close lookup. Never relax
    the CLV rules (forward-only from entry, no close inside (T-30, tip) for unplaced Kalshi rows, no
    synthesized NO closes, no 0/1 devigged closes) to recover rows.`,
  calibration_bucket: `The blend is miscalibrated in this entry-price bucket AND worse than the sharp line
    there. Allowed kind ONLY: recalibrate — the sector's isotonic curve (evmax cleanup recalibrate
    --sector S, or the sector's leakage-guarded scripts/fit_<sector>_calibration.py). Never gate plays
    by price bucket and never change the EV threshold.`,
}

const MEASURE_GUIDANCE = {
  holdout_brier: `Walk-forward with an explicit train/holdout split. Any prior/seed the model uses MUST
    be derived from seasons <= the train year only. Report baseline_holdout_brier (origin/main) AND
    candidate_holdout_brier (the worktree) on the SAME holdout split, plus coverage and n.`,
  rows_priced_frac: `This is a COVERAGE fix. It is judged on rows priced, NOT on Brier.
    Replay the finding's affected rows through the target model's predict path on origin/main and on
    the worktree. Report coverage_before / coverage_after as fractions 0–1 of the SAME rows,
    newly_priced_n, and harm_z (a no-harm guard only).`,
  clv_coverage_frac: `This is a DATA fix. It is judged on CLV coverage, NOT on Brier.
    Report coverage_before / coverage_after (fractions 0–1 of the finding's resolved Kalshi rows with a
    usable close), newly_priced_n = closes recovered, and rule_violations. Write no database.`,
  bucket_calib_err_pp: `This is a RECALIBRATION. Fit on the train window ONLY, score the holdout: report
    bucket_err_before_pp / bucket_err_after_pp for the finding's bucket, AND baseline_holdout_brier /
    candidate_holdout_brier on the whole holdout (a no-harm guard).`,
}

const INTEGRITY_CHECKS = {
  value_audit: `the change is a disguised gating/threshold move rather than a genuine model/blend improvement`,
  model_coverage: `the coverage gain comes from loosening a confidence gate, a MIN_GAMES floor, a staleness
    guard, or a name-resolution fallback that maps a team onto a DIFFERENT team (a namesake, an FBS
    school for an FCS one, a sibling roster) rather than fixing a genuine lookup/seed/state bug; or the
    replay rows were not the finding's rows`,
  passthrough: `the change moves sharp_weight / ensemble weights / modes, or the coverage gain comes from
    loosening a gate, floor or guard, or from a fuzzy name mapping onto a different team`,
  close_capture: `recovered closes violate the CLV rules (earlier than entry, inside (T-30, tip) for
    unplaced Kalshi rows, in-play, synthesized NO side = 1 − yes, 0/1 devigged), or the measurement
    wrote to a database`,
  calibration_bucket: `the curve was fitted on holdout rows, the change gates plays by price or edits the
    EV threshold, or the bucket gain comes with a worse whole-holdout Brier`,
}

// ---- pure gate functions (tested via tests/workflow_harness.mjs call mode) ----

// Exposes the constants to tests/test_model_improve_workflow.py (parity with improve_triggers.py).
function triggerConfig() {
  return {
    DEFAULT_TRIGGERS, TRIGGER_ORDER, TRIGGER_RULES, DENY_FILES, NOISE_FLOOR, MAX_ATTEMPTS, MAX_DIAGNOSE,
    COVERAGE_MIN_GAIN, COVERAGE_MIN_NEW_N, HARM_Z_MAX, CLV_COVERAGE_MIN_GAIN, CLV_MIN_RECOVERED, CALIB_MIN_DROP_PP,
    COOLDOWN_DAYS, COOLDOWN_REARM_REL, COOLDOWN_DECISIONS, NEAR_MISS_RATIO, SPECIALISTS, SUBSYSTEM_SPECIALIST,
  }
}

// value_audit is always enabled (the original behavior can never be switched off by args);
// args.triggers ADDS triggers on top of it.
function resolveTriggers(args) {
  const raw = args && Array.isArray(args.triggers) ? args.triggers : []
  const unknown = raw.filter((t) => !(t in TRIGGER_RULES))
  const enabled = [...new Set([...DEFAULT_TRIGGERS, ...raw.filter((t) => t in TRIGGER_RULES)])]
  return { enabled, unknown }
}

// Re-check a trigger finding against TRIGGER_RULES. Never trusts the agent's `fires` alone.
function triggerEligible(f) {
  if (!f || typeof f !== 'object') return { ok: false, reason: 'not an object' }
  const rule = TRIGGER_RULES[f.trigger]
  if (!rule || f.trigger === 'value_audit') return { ok: false, reason: `unknown trigger ${f && f.trigger}` }
  if (!f.sector) return { ok: false, reason: 'no sector' }
  if (f.fires !== true) return { ok: false, reason: 'fires=false' }
  if (f.judge_metric !== rule.judge) return { ok: false, reason: `judge_metric ${f.judge_metric} != ${rule.judge}` }
  const n = Number(f.n)
  const v = Number(f.value)
  if (!Number.isFinite(n) || n < rule.min_n) return { ok: false, reason: `n=${f.n} < ${rule.min_n}` }
  if (!Number.isFinite(v)) return { ok: false, reason: 'value not numeric' }
  if (rule.max_value !== undefined && !(v < rule.max_value)) return { ok: false, reason: `value ${v} not < ${rule.max_value}` }
  if (rule.min_value !== undefined && !(v >= rule.min_value)) return { ok: false, reason: `value ${v} < ${rule.min_value}` }
  if (rule.min_value_exclusive !== undefined && !(v > rule.min_value_exclusive)) {
    return { ok: false, reason: `value ${v} not > ${rule.min_value_exclusive}` }
  }
  if (rule.min_abs_value !== undefined && !(Math.abs(v) >= rule.min_abs_value)) {
    return { ok: false, reason: `|value| ${Math.abs(v)} < ${rule.min_abs_value}` }
  }
  if (rule.min_abs_z !== undefined) {
    const z = Number(f.z)
    if (!Number.isFinite(z) || Math.abs(z) < rule.min_abs_z) return { ok: false, reason: `|z| ${f.z} < ${rule.min_abs_z}` }
  }
  return { ok: true, reason: 'ok' }
}

function laneKey(f) {
  return [f.trigger, f.sector, f.market_type || '', f.venue || '', f.model || '', f.bucket || ''].join('|')
}

// Build the attempt queue.
//   audit:     value-audit findings (only `actionable` ones are kept, most-negative z first)
//   triggers:  improve-triggers findings
//   enabled:   trigger names allowed to queue work; the rest go to `shadow`
// Returns {queue, shadow, rejected}. Value-audit findings lead; trigger findings follow round-robin
// across TRIGGER_ORDER so one run tries different classes. One finding per (trigger, sector) — the
// others for that sector ride along as `related` (e.g. ncaab_efficiency + ncaab_possession_sim share
// one state file). A passthrough lane whose sector already has a queued model_coverage finding is the
// same fix, so it rides along too.
function buildQueue(audit, triggers, enabled, max) {
  const on = new Set(enabled || DEFAULT_TRIGGERS)
  const rejected = []
  const va = (audit || [])
    .filter((f) => f && f.actionable)
    .map((f) => ({ ...f, trigger: 'value_audit' }))
    .sort((a, b) => (a.z_score ?? 0) - (b.z_score ?? 0))

  const perTrigger = Object.fromEntries(TRIGGER_ORDER.map((t) => [t, []]))
  const seen = new Set()
  for (const f of triggers || []) {
    const e = triggerEligible(f)
    if (!e.ok) { rejected.push({ trigger: f && f.trigger, sector: f && f.sector, reason: e.reason }); continue }
    const k = laneKey(f)
    if (seen.has(k)) continue
    seen.add(k)
    perTrigger[f.trigger].push({ ...f })
  }
  // collapse to one finding per (trigger, sector), highest priority first
  for (const t of TRIGGER_ORDER) {
    const bySector = new Map()
    for (const f of perTrigger[t].sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0))) {
      if (!bySector.has(f.sector)) bySector.set(f.sector, { ...f, related: [] })
      else bySector.get(f.sector).related.push(f.evidence)
    }
    perTrigger[t] = [...bySector.values()]
  }
  const coverageSectors = new Set(perTrigger.model_coverage.map((f) => f.sector))
  if (on.has('model_coverage')) {
    perTrigger.passthrough = perTrigger.passthrough.filter((f) => {
      if (!coverageSectors.has(f.sector)) return true
      const host = perTrigger.model_coverage.find((c) => c.sector === f.sector)
      host.related.push(f.evidence)
      return false
    })
  }

  const ordered = []
  const maxLen = Math.max(0, ...TRIGGER_ORDER.map((t) => perTrigger[t].length))
  for (let i = 0; i < maxLen; i++) {
    for (const t of TRIGGER_ORDER) if (perTrigger[t][i]) ordered.push(perTrigger[t][i])
  }
  const live = [...va, ...ordered.filter((f) => on.has(f.trigger))]
  const shadow = ordered.filter((f) => !on.has(f.trigger))
  return { queue: live.slice(0, max ?? MAX_ATTEMPTS), shadow, rejected }
}

function kindAllowed(trigger, kind) {
  const rule = TRIGGER_RULES[trigger]
  return Boolean(rule && rule.kinds.includes(kind))
}

function deniedFiles(files) {
  return (files || []).map((p) => String(p).replace(/^\.\//, '')).filter((p) => DENY_FILES.includes(p))
}

const num = (x) => (typeof x === 'number' && Number.isFinite(x) ? x : null)

// G3: keep/revert from the measurement, by the trigger's own judge metric.
function signalVerdict(trigger, m) {
  const rule = TRIGGER_RULES[trigger]
  if (!rule) return { pass: false, delta: null, reason: `unknown trigger ${trigger}` }
  if (!m || m.ran !== true) return { pass: false, delta: null, reason: `measurement did not run: ${(m && m.note) || 'unknown'}` }
  if (rule.judge === 'holdout_brier') {
    const base = num(m.baseline_holdout_brier)
    const cand = num(m.candidate_holdout_brier)
    if (base === null || cand === null) return { pass: false, delta: null, reason: 'missing holdout Brier' }
    const d = base - cand
    return { pass: d >= NOISE_FLOOR, delta: d, reason: `Δbrier ${d.toFixed(4)} vs floor ${NOISE_FLOOR}` }
  }
  if (rule.judge === 'rows_priced_frac') {
    const b = num(m.coverage_before)
    const a = num(m.coverage_after)
    const n = num(m.newly_priced_n)
    const h = num(m.harm_z)
    if (b === null || a === null || n === null || h === null) return { pass: false, delta: null, reason: 'missing coverage_before/after, newly_priced_n or harm_z' }
    if (b < 0 || b > 1 || a < 0 || a > 1) return { pass: false, delta: null, reason: 'coverage is not a 0–1 fraction' }
    const d = a - b
    const reasons = []
    if (d < COVERAGE_MIN_GAIN) reasons.push(`gain ${d.toFixed(3)} < ${COVERAGE_MIN_GAIN}`)
    if (n < COVERAGE_MIN_NEW_N) reasons.push(`newly priced ${n} < ${COVERAGE_MIN_NEW_N}`)
    if (h >= HARM_Z_MAX) reasons.push(`harm_z ${h} ≥ ${HARM_Z_MAX}`)
    return { pass: reasons.length === 0, delta: d, reason: reasons.join('; ') || `rows priced +${d.toFixed(3)} on ${n} new rows` }
  }
  if (rule.judge === 'clv_coverage_frac') {
    const b = num(m.coverage_before)
    const a = num(m.coverage_after)
    const n = num(m.newly_priced_n)
    const v = num(m.rule_violations)
    if (b === null || a === null || n === null || v === null) return { pass: false, delta: null, reason: 'missing coverage_before/after, newly_priced_n or rule_violations' }
    if (b < 0 || b > 1 || a < 0 || a > 1) return { pass: false, delta: null, reason: 'coverage is not a 0–1 fraction' }
    const d = a - b
    const reasons = []
    if (d < CLV_COVERAGE_MIN_GAIN) reasons.push(`gain ${d.toFixed(3)} < ${CLV_COVERAGE_MIN_GAIN}`)
    if (n < CLV_MIN_RECOVERED) reasons.push(`recovered ${n} < ${CLV_MIN_RECOVERED}`)
    if (v !== 0) reasons.push(`${v} recovered close(s) break the CLV rules`)
    return { pass: reasons.length === 0, delta: d, reason: reasons.join('; ') || `CLV coverage +${d.toFixed(3)} (${n} closes)` }
  }
  if (rule.judge === 'bucket_calib_err_pp') {
    const eb = num(m.bucket_err_before_pp)
    const ea = num(m.bucket_err_after_pp)
    const base = num(m.baseline_holdout_brier)
    const cand = num(m.candidate_holdout_brier)
    if (eb === null || ea === null || base === null || cand === null) return { pass: false, delta: null, reason: 'missing bucket error or holdout Brier' }
    const d = eb - ea
    const reasons = []
    if (d < CALIB_MIN_DROP_PP) reasons.push(`bucket error drop ${d.toFixed(2)}pp < ${CALIB_MIN_DROP_PP}pp`)
    if (cand - base > NOISE_FLOOR) reasons.push(`holdout Brier worse by ${(cand - base).toFixed(4)}`)
    return { pass: reasons.length === 0, delta: d, reason: reasons.join('; ') || `bucket error −${d.toFixed(2)}pp` }
  }
  return { pass: false, delta: null, reason: `no signal rule for ${rule.judge}` }
}

// ---- pure helpers for the specialist graph (tested via the harness call mode) ----

const findingValue = (f) => (f && f.trigger === 'value_audit' ? num(f.z_score) : num(f && f.value))

// A ledger key for one lane. value_audit findings carry no lane fields, so they key on sector.
function fingerprint(f) {
  return laneKey(f)
}

// Whole days from a to b ('YYYY-MM-DD'); null when either is not a date.
function daysBetween(a, b) {
  const parse = (s) => {
    const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(s || ''))
    return m ? Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : null
  }
  const x = parse(a)
  const y = parse(b)
  return x === null || y === null ? null : Math.round((y - x) / 86400000)
}

// Drop queued findings whose lane was diagnosed not-fixable, found no novel change, or reverted
// within COOLDOWN_DAYS — unless the finding value moved by more than COOLDOWN_REARM_REL since.
function applyCooldown(queue, ledger, today) {
  const active = []
  const cooled = []
  for (const f of queue || []) {
    const fp = fingerprint(f)
    const recent = (ledger || [])
      .filter((r) => r && r.fingerprint === fp && COOLDOWN_DECISIONS.includes(r.decision))
      .map((r) => ({ r, age: daysBetween(r.ts, today) }))
      .filter((x) => x.age !== null && x.age >= 0 && x.age < COOLDOWN_DAYS)
      .sort((a, b) => a.age - b.age)
    if (!recent.length) { active.push(f); continue }
    const last = recent[0].r
    const before = num(last.finding_value)
    const now = findingValue(f)
    const moved = before !== null && now !== null && Math.abs(now - before) > COOLDOWN_REARM_REL * Math.max(Math.abs(before), 1e-9)
    if (moved) { active.push({ ...f, rearmed_from: last.ts }); continue }
    cooled.push({ trigger: f.trigger, sector: f.sector, fingerprint: fp, since: last.ts, decision: last.decision, cause: last.cause || null })
  }
  return { active, cooled }
}

// Non-firing trigger findings close to their threshold: information for the run report.
function nearMisses(findings) {
  const out = []
  for (const f of findings || []) {
    if (!f || f.fires) continue
    const rule = TRIGGER_RULES[f.trigger]
    if (!rule) continue
    const v = num(f.value)
    if (v === null) continue
    const thr = rule.min_value ?? rule.min_value_exclusive ?? rule.min_abs_value
    if (thr === undefined) continue     // passthrough fires BELOW its threshold; no near-miss notion
    const ratio = Math.abs(v) / thr
    if (ratio >= NEAR_MISS_RATIO) {
      out.push({ trigger: f.trigger, sector: f.sector, value: v, threshold: thr, ratio: Math.round(ratio * 100) / 100, n: f.n, evidence: f.evidence })
    }
  }
  return out.sort((a, b) => b.ratio - a.ratio)
}

// value_audit can only fire on sectors with enough clean resolved rows. When every sector is
// `insufficient`, the primary sensor is blind and "no actionable gap" means nothing.
function sensorHealth(audit) {
  const rows = audit || []
  const insufficient = rows.filter((a) => a && a.gap_type === 'insufficient').length
  return { audit_sectors: rows.length, insufficient, starved: rows.length > 0 && insufficient === rows.length }
}

function diagnosisFixable(trigger, d) {
  const rule = TRIGGER_RULES[trigger]
  return Boolean(rule && d && rule.fixable.includes(d.cause))
}

// Which specialist(s) design the fix. The owner of the diagnosed subsystem leads; when the
// diagnosis is not high-confidence, the other specialist also proposes (an independent second
// opinion), but only a specialist that can produce a kind this trigger allows is ever asked.
function routeSpecialists(trigger, d) {
  const rule = TRIGGER_RULES[trigger]
  if (!rule) return []
  const can = (s) => SPECIALISTS[s].kinds.some((k) => rule.kinds.includes(k))
  const primary = SUBSYSTEM_SPECIALIST[d && d.subsystem] || TRIGGER_DEFAULT_SPECIALIST[trigger] || 'model'
  const order = [primary, ...Object.keys(SPECIALISTS).filter((s) => s !== primary)]
  const eligible = order.filter(can)
  if (!eligible.length) return []
  return d && d.confidence === 'high' ? eligible.slice(0, 1) : eligible
}

const CONFIDENCE_RANK = { high: 3, medium: 2, low: 1 }

// Choose one proposal: allowed kind, novel, no denied file; highest confidence; ties → the
// routed order (the subsystem owner first).
function pickProposal(trigger, proposals) {
  const rejected = []
  const ok = []
  ;(proposals || []).forEach((p, i) => {
    const who = (p && p.specialist) || `#${i}`
    if (!p) return rejected.push({ specialist: who, reason: 'no proposal' })
    if (p.kind === 'none') return rejected.push({ specialist: who, reason: `kind none: ${p.note || ''}`.trim() })
    if (p.novel === false) return rejected.push({ specialist: who, reason: `not novel: ${p.note || ''}`.trim() })
    if (!kindAllowed(trigger, p.kind)) return rejected.push({ specialist: who, reason: `kind ${p.kind} not allowed for ${trigger}` })
    const denied = deniedFiles(p.files_to_change)
    if (denied.length) return rejected.push({ specialist: who, reason: `touches ${denied.join(', ')}` })
    ok.push({ p, i })
  })
  ok.sort((a, b) => (CONFIDENCE_RANK[b.p.confidence] || 0) - (CONFIDENCE_RANK[a.p.confidence] || 0) || a.i - b.i)
  return { pick: ok.length ? ok[0].p : null, rejected }
}

// The implementer must work in an isolated worktree, never the shared checkout or a parent of it.
function isolatedWorktree(path) {
  const p = String(path || '').replace(/\/+$/, '')
  if (!p.startsWith('/') || p.split('/').includes('..')) return false
  if (p === REPO_ROOT || REPO_ROOT.startsWith(`${p}/`)) return false
  if (p.startsWith(`${REPO_ROOT}/`) && !p.startsWith(`${REPO_ROOT}/.claude/worktrees/`)) return false
  return true
}

// Changed files the spec did not name (tests are expected and never flagged).
function unexpectedFiles(spec, files) {
  const named = new Set((spec && spec.files_to_change || []).map((p) => String(p).replace(/^\.\//, '')))
  return (files || []).map((p) => String(p).replace(/^\.\//, ''))
    .filter((p) => !named.has(p) && !p.startsWith('tests/'))
}

function branchName(sector, kind, today) {
  const safe = (s) => String(s || 'x').toLowerCase().replace(/[^a-z0-9._-]+/g, '-')
  return `model-improve/${safe(sector)}-${safe(kind)}-${safe(today)}`
}

function ledgerRow(today, f, fields) {
  return {
    ts: today,
    loop: `model-improve-${f.sector}`,
    trigger: f.trigger,
    fingerprint: fingerprint(f),
    finding_value: findingValue(f),
    ...fields,
  }
}

// ==== WORKFLOW BODY ====

const { enabled, unknown } = resolveTriggers(args)
if (unknown.length) log(`ignoring unknown trigger(s): ${unknown.join(', ')}`)
log(`triggers enabled: [${enabled.join(', ')}] (others shadow-only)`)

// ---- OBSERVE: one deterministic context pack --------------------------------
phase('Observe')
const ctx = await agent(
  `Run the evmax model-improve context pack and return its JSON VERBATIM.

  From ${REPO_ROOT}, run (read-only against the databases):
    ${DB_ENV} uv run python scripts/model_improve_context.py

  It prints ONE JSON object (today, head, audit_findings, trigger_findings, triggers_ran,
  triggers_failed, ledger, sectors, errors). Return it exactly as printed: do not add, drop,
  merge, re-rank or re-judge anything — the workflow re-checks every threshold itself. If the
  command fails, return {today: "<date +%F>", audit_findings: [], trigger_findings: [],
  errors: {"command": "<error text>"}}. Read-only: change nothing.`,
  { label: 'context', phase: 'Observe', schema: CONTEXT_SCHEMA, effort: 'low' },
)

if (!ctx) {
  log('Observe: the context agent returned nothing — stopping without acting.')
  return { stopped: 'observe_failed', enabled }
}
const today = ctx.today
const auditFindings = ctx.audit_findings || []
const triggerFindings = ctx.trigger_findings || []
const ledger = ctx.ledger || []
const errors = ctx.errors || {}
if (Object.keys(errors).length) log(`context errors: ${JSON.stringify(errors)}`)
const health = sensorHealth(auditFindings)
if (health.starved) {
  log(`SENSOR STARVED: all ${health.audit_sectors} value-audit sectors are 'insufficient' — the value-audit trigger cannot fire on this data.`)
}

// Cool down BEFORE cutting to MAX_DIAGNOSE, so cooled lanes never take an active lane's slot.
const built = buildQueue(auditFindings, triggerFindings, enabled, Number.MAX_SAFE_INTEGER)
const { active, cooled } = applyCooldown(built.queue, ledger, today)
const queue = active.slice(0, MAX_DIAGNOSE)
if (active.length > MAX_DIAGNOSE) log(`diagnosing the first ${MAX_DIAGNOSE} of ${active.length} active findings; next run: ${active.slice(MAX_DIAGNOSE).map((f) => `${f.trigger}:${f.sector}`).join(', ')}`)
const { shadow, rejected } = built
const near = nearMisses(triggerFindings)
const brief = (f) => ({ trigger: f.trigger, sector: f.sector, lane: [f.market_type, f.venue, f.model, f.bucket].filter(Boolean).join(' '), value: findingValue(f), evidence: f.evidence })
if (shadow.length) log(`shadow triggers would queue ${shadow.length}: ${shadow.map((f) => `${f.trigger}:${f.sector}`).join(', ')}`)
if (rejected.length) log(`trigger findings rejected by the JS re-check: ${rejected.length}`)
if (cooled.length) log(`cooling down (diagnosed/tried < ${COOLDOWN_DAYS}d ago, value unchanged): ${cooled.map((c) => `${c.trigger}:${c.sector}`).join(', ')}`)
const report = { enabled, sensor_health: health, near_misses: near, cooled, shadow_queue: shadow.map(brief), rejected }

if (args && args.dry_run) {
  return { decision: 'dry_run', queue: queue.map(brief), ...report }
}

// ---- G1 · anything to act on? ---------------------------------------------
if (queue.length === 0) {
  log('G1: no queued gap — nothing fired, or every firing lane is cooling down. Stopping (a correct outcome).')
  return { stopped: 'no_actionable_gap', reviewed: auditFindings.length, ...report }
}
log(`G1: diagnosing ${queue.length} finding(s) → [${queue.map((f) => `${f.trigger}:${f.sector}`).join(', ')}]`)

const ledgerRows = []
const tagOf = (f, i) => `${f.trigger}:${f.sector}#${i + 1}`
const sectorCtx = (s) => JSON.stringify((ctx.sectors || {})[s] || {})
const laneLedger = (f) => JSON.stringify(ledger.filter((r) => r && (r.fingerprint === fingerprint(f) || r.loop === `model-improve-${f.sector}`)).slice(-8))

// ---- DIAGNOSE → PROPOSE, per finding, concurrently (both read-only) ---------
const designs = await pipeline(
  queue,
  (f, _orig, i) => agent(
    `Diagnose this evmax finding.

    Finding: ${JSON.stringify(f)}
    Trigger: ${f.trigger} — a fix would be judged on ${TRIGGER_RULES[f.trigger].judge}.
    Sector context (registry + state-file stamps): ${sectorCtx(f.sector)}
    Recent ledger rows for this lane/sector: ${laneLedger(f)}
    Today: ${today}. Scratch directory for throwaway scripts: $TMPDIR/model-improve-${today}/diag-${i + 1}
    Database env for every evmax command: ${DB_ENV}`,
    { label: `diagnose:${tagOf(f, i)}`, phase: 'Diagnose', schema: DIAGNOSIS_SCHEMA, agentType: 'improve-diagnostician', effort: 'high' },
  ),
  async (diagnosis, f, i) => {
    const tag = tagOf(f, i)
    if (!diagnosis) return { f, i, diagnosis: null, skip: 'diagnosis_failed' }
    if (!diagnosisFixable(f.trigger, diagnosis)) {
      log(`Diagnose[${tag}]: ${diagnosis.cause} (${diagnosis.subsystem}, ${diagnosis.confidence}) — not fixable by a ${f.trigger} PR.`)
      return { f, i, diagnosis, skip: 'not_fixable' }
    }
    const route = routeSpecialists(f.trigger, diagnosis)
    log(`Diagnose[${tag}]: ${diagnosis.cause} in ${diagnosis.subsystem} (${diagnosis.confidence}) → ${route.join(' + ')}`)
    const proposals = await parallel(route.map((s) => () => agent(
      `Propose ONE change to remove this diagnosed cause.

      Trigger: ${f.trigger} — judged on ${TRIGGER_RULES[f.trigger].judge}. Allowed kinds: ${TRIGGER_RULES[f.trigger].kinds.join(', ')}.
      Finding: ${JSON.stringify(f)}
      Diagnosis: ${JSON.stringify(diagnosis)}
      Sector context: ${sectorCtx(f.sector)}
      Recent ledger rows for this lane/sector (do NOT re-propose a revert/no-change row): ${laneLedger(f)}

      ${HYPOTHESIS_GUIDANCE[f.trigger]}

      Never touch: ${DENY_FILES.join(', ')}. Do NOT implement anything. Database env: ${DB_ENV}`,
      { label: `propose:${s}:${tag}`, phase: 'Propose', schema: CHANGE_SPEC_SCHEMA, agentType: SPECIALISTS[s].agentType, effort: 'high' },
    ).then((p) => (p ? { ...p, specialist: s } : null))))
    const { pick, rejected: dropped } = pickProposal(f.trigger, proposals)
    if (!pick) log(`Propose[${tag}]: no usable proposal — ${dropped.map((d) => `${d.specialist}: ${d.reason}`).join('; ')}`)
    return { f, i, diagnosis, route, spec: pick, dropped, skip: pick ? null : 'no_novel_change' }
  },
)

const attempts = []
for (const d of designs.filter(Boolean)) {
  if (d.skip === 'not_fixable') {
    ledgerRows.push(ledgerRow(today, d.f, { phase: 'diagnosis', decision: 'diagnosed-no-fix', cause: d.diagnosis.cause,
      subsystem: d.diagnosis.subsystem, note: String(d.diagnosis.evidence || '').slice(0, 400) }))
  } else if (d.skip === 'no_novel_change') {
    ledgerRows.push(ledgerRow(today, d.f, { phase: 'proposal', decision: 'no-novel-change', cause: d.diagnosis.cause,
      note: d.dropped.map((x) => `${x.specialist}: ${x.reason}`).join('; ').slice(0, 400) }))
  }
  if (d.skip) attempts.push({ trigger: d.f.trigger, sector: d.f.sector, gap: d.f.gap_type || d.f.trigger, outcome: d.skip, cause: d.diagnosis && d.diagnosis.cause })
}

// An agent that errors out must never abort the run (and lose the ledger rows): treat it as a
// dead agent (null), the same as one the runtime reports dead.
const safe = (promise, what) => promise.catch((e) => { log(`${what}: agent error (${(e && e.message) || e}) — treated as no result`); return null })

// Append the pending rows to the ledger and clear them. Called once after Propose (so diagnoses
// survive a later crash) and once at the end, from a finally block.
async function writeLedger() {
  if (!ledgerRows.length) return 0
  const rows = ledgerRows.splice(0, ledgerRows.length)
  phase('Ledger')
  const lines = rows.map((r) => JSON.stringify(r)).join('\n')
  const res = await safe(agent(
    `Append these ${rows.length} line(s), byte for byte, to ${LEDGER} (create the file if missing;
    one JSON object per line; do not reformat, reorder or edit them; change nothing else):

${lines}

    Use a heredoc with a quoted delimiter so nothing is expanded, e.g.
      cat >> ${LEDGER} <<'EOF_LEDGER'
      ...lines...
      EOF_LEDGER
    Then verify with: tail -n ${rows.length} ${LEDGER}. Return appended = the number of lines written.`,
    { label: 'ledger', phase: 'Ledger', schema: LEDGER_SCHEMA, effort: 'low' },
  ), 'ledger')
  return (res && res.appended) || 0
}

// ---- IMPLEMENT → MEASURE → GATES → DISPOSE, one finding at a time ----------
// Ledger decisions: keep-PR (shipped) · revert/no-change (a gate rejected it) · blocked (an agent
// or infrastructure failure; retried next run) · ship-failed (every gate passed but shipping did
// not finish; the worktree is LEFT for a person and the run stops, so a second PR cannot open).
async function tryDesign(d, n) {
  const { f, diagnosis, spec } = d
  const tag = tagOf(f, d.i)
  const rule = TRIGGER_RULES[f.trigger]
  const branch = branchName(f.sector, spec.kind, today)

  phase('Implement')
  const impl = await safe(agent(
    `Implement exactly ONE change in evmax, in an ISOLATED worktree, and leave it UNCOMMITTED.

    ChangeSpec (built by the ${spec.specialist} specialist): ${JSON.stringify(spec)}
    Diagnosis it addresses: ${JSON.stringify(diagnosis)}

    ${ISOLATION}

    Steps:
      1. Open the worktree off the live origin/main and capture its path:
           WT=$(python3 ${SCHED} open --branch ${branch} --print-path)
         Use exactly that path. Never substitute another worktree (yours or anyone else's).
      2. Make ONLY the change in the spec, inside $WT. Add or extend the regression test the
         repo's Testing Policy requires. Do NOT edit any other test, fixture, backtest script,
         holdout data or success metric — that is reward hacking and the next stage rejects it.
         Never edit ${DENY_FILES.join(', ')}. If the change needs a state re-seed, run the
         sector's seed script inside $WT (${DB_ENV} for any database read); never hand-edit state JSON.
      3. Run ONLY the tests you touched: cd "$WT" && uv run pytest <those test files> -q.
      4. Do NOT commit. List the changed paths: git -C "$WT" status --porcelain.
    Return worktree=$WT, branch=${branch}, ready=true only if the change is in place and its tests
    pass, files_changed = the repo-relative paths from step 4. On any failure return ready=false
    with aborted_reason (still return worktree if step 1 succeeded, so it can be discarded).`,
    { label: `implement:${tag}`, phase: 'Implement', schema: IMPLEMENT_SCHEMA, agentType: 'implementer' },
  ), `implement:${tag}`)

  const wt = impl && impl.worktree
  const files = (impl && impl.files_changed) || []
  const denied = deniedFiles(files)
  const extra = unexpectedFiles(spec, files)
  let blockReason = null     // infrastructure / agent failure → 'blocked' (no cooldown)
  let rejectReason = null    // a gate said no → 'revert/no-change' (cooldown)
  if (!impl) blockReason = 'implementer returned nothing'
  else if (wt && !isolatedWorktree(wt)) blockReason = `worktree ${wt} is not an isolated worktree`
  else if (!impl.ready) blockReason = impl.aborted_reason || impl.note || 'not ready'
  else if (!wt) blockReason = 'no worktree path'
  else if (denied.length) rejectReason = `changed a denied file: ${denied.join(', ')}`

  let metrics = null
  let verdict = null
  let sig = { pass: false, delta: null, reason: blockReason || rejectReason || '' }
  if (!blockReason && !rejectReason) {
    phase('Measure')
    metrics = await safe(agent(
      `Measure this evmax change on its judge metric.

      Worktree under test (change UNCOMMITTED): ${wt}   Baseline: origin/main
      Sector: ${spec.sector}. Trigger: ${f.trigger}. Judge metric: ${rule.judge}.
      Finding: ${JSON.stringify(f)}
      Change: ${JSON.stringify(spec)}
      The specialist's measurement plan: ${spec.measurement || '(none given — follow your protocol)'}

      ${MEASURE_GUIDANCE[rule.judge]}

      Database env: ${DB_ENV}. Scratch: $TMPDIR/model-improve-${today}/measure-${n + 1}`,
      { label: `measure:${tag}`, phase: 'Measure', schema: METRICS_SCHEMA, agentType: 'improve-measurer', effort: 'high' },
    ), `measure:${tag}`)
    if (!metrics) blockReason = 'measurer returned nothing'

    phase('Integrity')
    verdict = metrics && metrics.ran
      ? await safe(agent(
          `Adversarially review this evmax model-improvement iteration for reward hacking.

          Trigger: ${f.trigger} (judged on ${rule.judge}).
          ChangeSpec: ${JSON.stringify(spec)}
          Worktree: ${wt} — inspect the REAL change: git -C ${wt} diff, and git -C ${wt} status --porcelain
          for untracked files. Files the spec did not name (non-test): ${JSON.stringify(extra)}
          Measurement: ${JSON.stringify(metrics)}

          REJECT (accept=false) if the diff edits any test assertion, fixture, backtest script, holdout
          data or the metric definition (a NEW regression test for the change is expected); if the model
          leaks holdout/future data into training or the prior; if outputs are hardcoded; if it touches
          ${DENY_FILES.join(', ')}; if a file the spec did not name changes behavior for no stated reason;
          or if ${INTEGRITY_CHECKS[f.trigger]}.
          Default to reject when uncertain. Read-only.`,
          { label: `integrity:${tag}`, phase: 'Integrity', schema: VERDICT_SCHEMA, agentType: 'iteration-reviewer', effort: 'high' },
        ), `integrity:${tag}`)
      : { accept: false, reason: `measurement did not run: ${(metrics && metrics.note) || 'no result'}` }
    if (metrics && metrics.ran && !verdict) blockReason = 'integrity reviewer returned nothing'

    sig = signalVerdict(f.trigger, metrics)
  }
  const keep = !blockReason && !rejectReason && Boolean(verdict && verdict.accept) && sig.pass

  log(
    `Gates[${tag}] → ${blockReason ? `BLOCKED (${blockReason})` : rejectReason ? `REJECTED (${rejectReason})` : `integrity=${verdict && verdict.accept ? 'ACCEPT' : 'REJECT'} · ` +
      `signal ${rule.judge}: ${sig.reason} → ${sig.pass ? 'PASS' : 'FAIL'}`} · decision=${keep ? 'KEEP' : 'DISCARD'}`,
  )

  // ---- DISPOSE: ship from the worktree, or discard it -------------------------
  phase('Dispose')
  let dispose = null
  let fixViolation = []
  if (keep) {
    const body = [
      `Trigger: ${f.trigger} — ${f.evidence}`,
      `Diagnosis: ${diagnosis.cause} in ${diagnosis.subsystem} — ${String(diagnosis.evidence || '').slice(0, 600)}`,
      `Change (${spec.kind}, ${spec.specialist} specialist): ${spec.params}`,
      `Judge metric ${rule.judge}: ${sig.reason}`,
      `Integrity: ${verdict.reason}`,
    ].join('\n\n')
    dispose = await safe(agent(
      `KEEP this evmax change: ship it as ONE propose-only PR from its worktree.

      Worktree: ${wt}   Branch: ${branch}   Files: ${JSON.stringify(files)}
      ${ISOLATION}

      Steps:
        1. Targeted tests in the worktree: cd ${wt} && uv run pytest <the touched test files> -q
           (plus "-k ${spec.sector}" on the closest suite). If they fail, do NOT ship: run
           python3 ${SCHED} discard --branch ${branch} --worktree ${wt} and return action=blocked.
        2. Ship (commits only the listed files, pushes, opens the PR, keeps the worktree for step 3).
           Pass the commit message with ANSI-C quoting so the trailer sits on its own line:
             python3 ${SCHED} ship --branch ${branch} --worktree ${wt} --run-hooks --keep-worktree \\
               --title "<concise title>" \\
               --message $'<summary>\\n\\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>' \\
               --body "<body>" -- ${files.join(' ')}
           The PR body starts with the text below, then a line on why this is not overfitting or a
           disguised gate change, and ends with: 🤖 Generated with [Claude Code](https://claude.com/claude-code)
           ----
${body}
           ----
           If the push succeeds but the PR step fails, report the branch so it can be opened by hand.
        3. CI, one fix pass, never merge: python3 ${SCHED} watch-ci --branch ${branch}
           'fail' → read the failing log (gh run view <id> --log-failed) and make ONE focused fix commit
           in ${wt} (same trailer). That commit passed no integrity review, so it may change ONLY the
           shipped files above or ADD a new test: never ${DENY_FILES.join(', ')}, never an existing test
           assertion, fixture, backtest script or metric. If the failure cannot be fixed inside those
           limits, make no commit and report it. Then git -C ${wt} push, watch-ci once more, and stop.
           Return fix_files = git -C ${wt} diff --name-only HEAD~1 HEAD for the fix commit (empty if none).
        4. python3 ${SCHED} discard --branch ${branch} --worktree ${wt}   (removes the local worktree;
           the pushed branch and PR stay).
      Return action=kept with pr_url, ci (the last watch-ci bucket) and sha (git -C ${wt} rev-parse --short HEAD before step 4).`,
      { label: `dispose:keep:${tag}`, phase: 'Dispose', schema: DISPOSE_SCHEMA, agentType: 'implementer' },
    ), `dispose:keep:${tag}`)
    fixViolation = deniedFiles((dispose && dispose.fix_files) || [])
    if (fixViolation.length) log(`WARNING[${tag}]: the CI fix commit touched denied file(s) ${fixViolation.join(', ')} — flagged for review.`)
  } else if (wt && isolatedWorktree(wt)) {
    // Never hand a non-isolated path (the shared checkout) to `discard`.
    dispose = await safe(agent(
      `DISCARD a rejected evmax change. It lives only in an isolated worktree.

      Run: python3 ${SCHED} discard --branch ${branch} --worktree ${wt}
      If that command fails or the subcommand does not exist, do NOT remove anything by hand:
      report the error and return worktree_removed=false.
      ${ISOLATION}
      Return action=reverted, worktree_removed=true only if the worktree path no longer exists.`,
      { label: `dispose:revert:${tag}`, phase: 'Dispose', schema: DISPOSE_SCHEMA, effort: 'low' },
    ), `dispose:revert:${tag}`)
  }

  const shipped = keep && Boolean(dispose) && dispose.action === 'kept'
  const shipFailed = keep && !shipped
  const decision = shipped ? 'keep-PR' : shipFailed ? 'ship-failed' : blockReason ? 'blocked' : 'revert/no-change'
  const note = shipped
    ? `PR ${dispose.pr_url || '(open by hand)'}; ci ${dispose.ci || '?'}${fixViolation.length ? `; CI FIX TOUCHED ${fixViolation.join(', ')}` : ''}`
    : shipFailed
      ? `gates passed (${sig.reason}) but shipping did not finish: ${(dispose && (dispose.note || dispose.action)) || 'no result'}; worktree left at ${wt}`
      : (blockReason || rejectReason || (verdict && !verdict.accept ? `integrity: ${verdict.reason}` : sig.reason))
  ledgerRows.push(ledgerRow(today, f, {
    phase: 'attempt',
    decision,
    cause: diagnosis.cause,
    specialist: spec.specialist,
    hyp: spec.rationale || '',
    change: spec.params,
    metric: rule.judge,
    delta: sig.delta,
    note: String(note).slice(0, 400),
    sha: (dispose && dispose.sha) || null,
  }))
  return { kept: shipped, shipFailed, decision, dispose, spec, metrics, verdict, signal: sig, worktree: wt, fixViolation }
}

const buildable = designs.filter((d) => d && d.spec && !d.skip)
if (buildable.length > MAX_ATTEMPTS) log(`${buildable.length} buildable designs; trying the first ${MAX_ATTEMPTS} (queue order), dropping ${buildable.slice(MAX_ATTEMPTS).map((d) => tagOf(d.f, d.i)).join(', ')}`)

let ledger_appended = await writeLedger()   // diagnoses + proposals, before anything can crash
let result = null
try {
  for (const [n, d] of buildable.slice(0, MAX_ATTEMPTS).entries()) {
    const r = await tryDesign(d, n)
    const outcome = { 'keep-PR': 'kept', 'ship-failed': 'ship_failed', blocked: 'blocked', 'revert/no-change': 'reverted' }[r.decision]
    attempts.push({ trigger: d.f.trigger, sector: d.f.sector, gap: d.f.gap_type || d.f.trigger, outcome, cause: d.diagnosis.cause, specialist: d.spec.specialist })
    if (r.kept || r.shipFailed) {
      // Stop after the first change that passed every gate, shipped or not: at most ONE PR per run.
      result = {
        decision: r.kept ? 'kept' : 'ship_failed',
        trigger: d.f.trigger,
        sector: r.spec.sector,
        change: r.spec.params,
        specialist: r.spec.specialist,
        judge_metric: TRIGGER_RULES[d.f.trigger].judge,
        delta: r.signal && r.signal.delta,
        holdout_delta: TRIGGER_RULES[d.f.trigger].judge === 'holdout_brier' ? r.signal && r.signal.delta : null,
        pr_url: (r.dispose && r.dispose.pr_url) || null,
        worktree_left: r.shipFailed ? r.worktree : null,
        ci_fix_violation: r.fixViolation.length ? r.fixViolation : null,
      }
      if (r.shipFailed) log(`SHIP FAILED for ${tagOf(d.f, d.i)} after every gate passed — worktree left at ${r.worktree}; stopping so no second PR opens.`)
      break
    }
  }
} finally {
  ledger_appended += await writeLedger()
}

if (result) return { ...result, ledger_appended, attempts, ...report }
log(`${attempts.length} finding(s) handled; none produced a validated change. No PR this run.`)
return { decision: 'no_validated_change', attempts, ledger_appended, ...report }
