export interface Summary {
  total_bets: number
  wins: number
  losses: number
  win_rate: number
  total_pnl: number
  roi_pct: number
  avg_ev: number
  total_staked: number
}

export interface ProfitPoint {
  date: string
  daily: number
  cumulative: number
}

export interface SectorRow {
  sector: string
  bets: number
  wins: number
  win_rate: number
  pnl: number
  roi_pct: number
}

export interface Category {
  key: string
  display_name: string
  mode: string
}

export interface Bet {
  id: number
  scan_date: string
  event_date: string
  tip_time?: string | null  // UTC ISO start time; null/absent = unknown
  sector: string
  event_title: string
  yes_team: string
  market_type: string
  display_label?: string
  kalshi_yes_price: number
  blended_true_prob: number
  sharp_true_prob?: number
  ev_pct: number
  kelly_fraction: number
  bankroll_used: number
  model_sources: string
  placed: number
  placed_stake?: number
  placed_price?: number
  market_id: string
  line?: number
  volume_usd?: number
  outcome?: number
  status?: 'upcoming' | 'in_progress'
  venue?: string
  maker_fill?: number  // 1 = placed as a maker fill (P&L uses the maker fee)
}

export interface ScanGap {
  event_title: string
  yes_team: string
  market_type: string
  display_label?: string
  line: number | string | null
  sector: string
  // Soccer only: canonical league key (epl/ucl/mls/...) and its display name.
  // null for single-league sectors, so the UI shows a league badge only for soccer.
  league?: string | null
  league_display?: string | null
  kalshi_price: number
  true_prob: number
  // Devigged sharp line (Pinnacle) before the models are blended in. true_prob
  // minus this is the models' pull. Absent on rows from earlier scans.
  sharp_true_prob?: number | null
  ev_pct: number
  kelly_pct: number
  kelly_fraction: number
  // Pre-zero Kelly of a row a shadow gate zeroed; the would-be stake. Display only.
  shadow_kelly_fraction?: number | null
  stake: number
  model_sources: string
  // Why-not diagnostics: fired/gated(note)/missing per sector-configured model.
  model_diagnostics?: {
    fired?: Record<string, { conf?: number; n?: number }>
    gated?: Record<string, { conf?: number; note?: string }>
    missing?: string[]
  } | null
  sharp_only?: boolean
  market_id: string
  event_date: string
  tip_time?: string | null  // UTC ISO start time; null = unknown
  volume: number
  mode?: string
  venue?: string
  // Fundability cap (GAP 2): true when this venue's summed stakes were scaled
  // down to its deployable cash, with that cash figure. The stake is the capped
  // (fundable) amount; the note explains why it is smaller than raw Kelly.
  cash_capped?: boolean
  cash_cap_usd?: number
  // Maker execution (net of the maker fee, not the taker fee):
  maker_ev_pct?: number | null      // EV % if opened as a resting limit order
  maker_only?: boolean              // clears the EV floor ONLY as a maker
  maker_limit_price?: number | null // ceiling: max price (prob 0-1) still +EV as a maker
  maker_bid_price?: number | null   // actionable: the price (prob 0-1) to REST the buy at
  maker_bid_ev_pct?: number | null  // EV % if the resting order fills at maker_bid_price
  maker_bid_kelly_fraction?: number | null // Kelly fraction sized at that fill (suggested stake)
  // Best-execution alternative (GAP 3): when the same bet is also +EV on the
  // OTHER venue, this row is the better book and these carry the alternative so
  // you can still line-shop. null when the bet is quoted on only one venue.
  alt_venue?: string | null
  alt_venue_price?: number | null   // the other venue's YES ask (prob 0-1)
  alt_venue_ev_pct?: number | null  // the other venue's EV %
  // Full venue option set (best-execution winner first) when the same bet is
  // quoted on more than one venue. Each entry is a full ScanGap for one venue,
  // so the Venue cell renders a dropdown and selecting a venue swaps the row's
  // price / EV / maker fields / stake / market_id. Absent (or length 1) means a
  // single-venue bet — no dropdown. Nested legs have venue_options undefined.
  venue_options?: ScanGap[] | null
}

export interface ScanResult {
  gaps: ScanGap[]
  markets_fetched: number
  markets_matched: number
  sectors: string[]
  portfolio_results?: { portfolio_id: string; portfolio_name: string; gaps_logged: number }[]
  // The bankroll Kelly was actually sized against, plus where it came from.
  // bankroll_source is "manual", "live:{venue}", or "manual_fallback" (a venue
  // was requested but its live balance was unavailable). Present when the scan
  // was asked to size against a venue balance (bankroll_venue).
  bankroll?: number
  bankroll_source?: string
}

// venue -> live total-wealth USD (cash + open positions), or null when the
// venue has no credentials / the fetch failed. Returned by GET /api/balance.
export type VenueBalances = Record<string, number | null>

export interface Portfolio {
  id: string
  name: string
  sectors: string[]
  initial_bankroll: number
  current_bankroll: number
  kelly_fraction: number
  scenario: string
  active: boolean
  total_bets: number
  open_bets: number
  settled_bets: number
  wins: number
  losses: number
  win_rate: number
  total_pnl: number
  total_staked: number
  roi_pct: number
  avg_ev: number
}

export interface PortfolioDetail extends Portfolio {
  bets: PortfolioBet[]
}

export interface PortfolioBet {
  id: number
  portfolio_id: string
  market_id: string
  scan_date: string
  event_date: string
  sector: string
  yes_team: string
  market_type: string
  event_title: string
  display_label: string
  kalshi_yes_price: number
  blended_true_prob: number
  ev_pct: number
  kelly_fraction: number
  stake: number
  bankroll_at_scan: number
  line: number | null
  volume_usd: number
  model_sources: string
  outcome: number | null
  pnl: number | null
}

export interface PortfolioScanResult {
  portfolios_scanned: number
  markets_fetched: number
  markets_matched: number
  results: { portfolio_id: string; portfolio_name: string; gaps_logged: number }[]
}

export interface SectorMetricRow {
  sector: string
  bets: number
  win_rate: number
  pnl: number
  roi_pct: number
  avg_ev_pct: number | null
  avg_clv_pct: number | null
  clv_n: number
  brier_model: number
  brier_sharp: number
}

export interface MetricsResult {
  weeks: number
  brier_model: number
  brier_sharp: number
  n: number
  win_rate: number
  calibration: { bucket: string; n: number; predicted: number; actual: number }[]
  sectors?: SectorMetricRow[]
  error?: string
}

export interface ArbLeg {
  venue: string
  market_id: string
  side: string
  outcome: string
  ask: number
  fee: number
  volume_usd: number
}

export interface ArbRow {
  sector: string
  event_title: string
  event_date: string | null
  market_desc: string
  legs: ArbLeg[]
  gross_cost: number
  net_cost: number
  net_edge: number
  cross_venue: boolean
  in_play: boolean
  min_volume_usd: number
}

export interface ArbSectorCount {
  sector: string
  kalshi: number
  polymarket_us: number
  baskets: number
}

export interface ArbScanResult {
  arbs: ArbRow[]
  sectors: ArbSectorCount[]
  max_cost: number
}

export interface BoardGate {
  value: number
  required: number
  ok: boolean
}

export interface BoardClv {
  n: number
  games?: number
  mean_clv_pp: number
  frac_positive: number
  clears: boolean
  excluded_stale: number
}

export interface BoardRow {
  sector: string
  market_type: string
  venue: string
  mode: string | null
  mode_split: Record<string, number>
  n_logged: number
  n_resolved: number
  n_clean_resolved: number
  n_not_live_eligible: number
  brier_blend: number | null
  brier_sharp: number | null
  brier_delta_per_1000: number | null
  brier_delta_z: number | null
  blend_divergence_pp: number | null
  blend_divergence_resolved_pp: number | null
  sharp_passthrough: boolean
  clv: BoardClv
  gates: Record<string, BoardGate>
  verdict: string
  promote_hint: string | null
  top_blockers: string[]
}

export interface PromotionBoardResult {
  days: number
  rows: BoardRow[]
}

// ── Projections tab (/api/projections/*, evmax.projections) ──
// Sector-agnostic: every sector's engine returns these shapes, so a new
// sector needs only a backend engine + a data/projections.yaml entry.

/** One configurable input of a run. A null default on a nullable int means "auto". */
export interface ProjectionOption {
  key: string
  label: string
  type: 'int' | 'bool'
  default: number | boolean | null
  help?: string
  min?: number
  max?: number
  step?: number
  nullable?: boolean
  placeholder?: string
}

export type ProjectionOptionValues = Record<string, number | boolean | null>

export interface ProjectionSector {
  key: string
  label: string
  status: 'available' | 'planned'
  engine: string | null
  description: string
  note: string
  slate_options?: ProjectionOption[]
  game_options?: ProjectionOption[]
  capabilities?: { stored: boolean; game_run: boolean }
  game_run_label?: string
}

/** One game. Every *_margin is the expected HOME margin (home − away). */
export interface ProjectionGame {
  game_id: string
  kickoff: string | null
  date: string | null
  neutral: boolean
  home: string
  away: string
  home_name: string
  away_name: string
  proj_home: number
  proj_away: number
  proj_margin: number
  proj_total: number
  p_home_win: number
  model_line: string | null
  market_home_margin: number | null
  market_line: string | null
  market_total: number | null
  actual_home: number | null
  actual_away: number | null
  subtitle: string | null
  flags: string[]
  /** Engine-private; echoed back on a per-game run. */
  context: Record<string, unknown>
  /** The model pick vs the market line, for engines that make one. */
  pick?: ProjectionPick | null
}

export type PickResult = 'W' | 'L' | 'P'

/** The spread side and over/under the model prefers vs `line` (edges in points), graded once final. */
export interface ProjectionPick {
  spread: string | null
  spread_edge: number | null
  total: string | null
  total_edge: number | null
  /** The total the O/U pick compares (NFL: the median, not the mean). */
  model_total: number | null
  /** The market line the pick was made against. */
  line: string | null
  /** True for the frozen pick a tracked record grades. */
  recorded: boolean
  /** Calibrated P(win) of each pick (the backtest's win rate at that edge) — what stakes are sized on. */
  spread_p?: number | null
  total_p?: number | null
  /** Graded at `line`. */
  spread_result: PickResult | null
  spread_result_close: PickResult | null
  total_result: PickResult | null
  total_result_close: PickResult | null
}

export interface ProjectionColumn {
  key: string
  label: string
  /** range: value (lo–hi) · prob: a percentage */
  kind: 'range' | 'prob'
  title: string
}

export interface ProjectionCell {
  value: number
  lo?: number | null
  hi?: number | null
  /** Small muted line under the value (e.g. "1.6 pass TD"). */
  sub?: string
  /** Graded result line (e.g. "actual 54", "scored 1"). */
  result?: string
  /** true = result inside the range / event happened; false = outside; absent = neutral. */
  hit?: boolean
}

export interface ProjectionPlayer {
  game_id: string
  player_id: string
  name: string
  detail: string
  team: string
  event: string
  note: string | null
  dimmed: boolean
  cells: Record<string, ProjectionCell | null>
}

export interface ProjectionPeriod {
  key: string
  label: string
  params: Record<string, string | number>
}

export interface ProjectionSlate {
  sector: string
  title: string
  source: 'run' | 'stored'
  games: ProjectionGame[]
  players: ProjectionPlayer[] | null
  player_columns: ProjectionColumn[]
  player_sort: string | null
  periods: ProjectionPeriod[]
  period: string | null
  summary: string[]
  notes: string[]
  footnote: string | null
  options?: ProjectionOptionValues
  elapsed_s?: number
  /** Present when the engine's picks carry calibrated probabilities: turns on stake sizing. */
  sizing?: ProjectionSizing | null
}

/** A place a pick could be bet, as American odds (fees included for exchanges). */
export interface ProjectionPricePreset {
  key: string
  label: string
  odds: number
}

export interface ProjectionSizing {
  presets: ProjectionPricePreset[]
  default_kelly: number
  /** Hard cap on one stake, as a bankroll fraction. */
  cap: number
  note: string
}

export type ProjectionSection =
  | { kind: 'kv'; title: string; items: { label: string; value: string }[] }
  | { kind: 'players'; title: string; columns: ProjectionColumn[]; rows: ProjectionPlayer[] }
  | { kind: 'table'; title: string; columns: { key: string; label: string; align?: 'right' }[]; rows: Record<string, string>[] }

export interface ProjectionGameDetail {
  sector: string
  game_id: string
  title: string
  sections: ProjectionSection[]
  notes: string[]
  options?: ProjectionOptionValues
  elapsed_s?: number
  /** Present when the engine's picks carry calibrated probabilities: turns on stake sizing. */
  sizing?: ProjectionSizing | null
}

/** A place a pick could be bet, as American odds (fees included for exchanges). */
export interface ProjectionPricePreset {
  key: string
  label: string
  odds: number
}

export interface ProjectionSizing {
  presets: ProjectionPricePreset[]
  default_kelly: number
  /** Hard cap on one stake, as a bankroll fraction. */
  cap: number
  note: string
}

// ── Eval tab (/api/eval = `evmax cleanup eval`, passed through unchanged) ──
export type EvalBlock = Record<string, unknown>

export interface EvalGroup {
  group: Record<string, string>
  funnel: { stage: string; n_rows: number; dropped: number | null }[]
  roi_population: EvalBlock
  clv_population: EvalBlock & { uncapped?: EvalBlock | null; empty_reason?: string | null }
  realized: EvalBlock
  roi_empty_reason: string | null
  sector_rules: EvalBlock[]
}

export interface EvalResult {
  spec: Record<string, unknown>
  db: Record<string, unknown>
  definitions: Record<string, string>
  groups: EvalGroup[]
}

// ── Modes panel (/api/modes, evmax.mode_report) ──
export interface ModeRow {
  category: string
  display_name: string
  market_type: string
  venue: string
  yaml_mode: string
  mode: string
  reason: string
}

export interface ModesReport {
  today: string
  rows: ModeRow[]
  shadow_leagues: string[]
  polymarket_us: { enabled: boolean; master_live: boolean; live_sectors: string[] }
}
