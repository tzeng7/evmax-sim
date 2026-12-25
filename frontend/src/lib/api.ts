import type { Summary, ProfitPoint, ScanResult, MetricsResult, Bet, SectorRow, Category, Portfolio, PortfolioDetail, PortfolioScanResult, ArbScanResult, PromotionBoardResult, EvalResult, VenueBalances, ProjectionSector, ProjectionSlate, ProjectionGame, ProjectionGameDetail, ProjectionOptionValues, ModesReport } from './types'

const json = (r: Response) => r.json()

export async function fetchCategories(): Promise<Category[]> {
  return fetch('/api/categories').then(json).then((d: { categories: Category[] }) => d.categories)
}

// Live total-wealth balance per venue (cash + open positions). Omit `venue` to
// fetch every supported venue at once. A null value means no credentials / the
// fetch failed — the UI keeps the manual bankroll rather than sizing against a
// guess.
export async function fetchBalances(venue?: string): Promise<VenueBalances> {
  const qs = venue ? `?venue=${encodeURIComponent(venue)}` : ''
  return fetch(`/api/balance${qs}`).then(json).then((d: { balances: VenueBalances }) => d.balances)
}

export async function fetchDashboard(): Promise<{
  summary_all: Summary
  summary_placed: Summary
  series_all: ProfitPoint[]
  series_placed: ProfitPoint[]
  sectors: SectorRow[]
  placed_bets: Bet[]
  unplaced_bets: Bet[]
  recent: Bet[]
}> {
  return fetch('/api/dashboard').then(json)
}

export async function fetchSummary(days: number, view: string): Promise<Summary> {
  return fetch(`/api/summary?days=${days}&view=${view}`).then(json)
}

export async function fetchProfit(): Promise<ProfitPoint[]> {
  return fetch('/api/profit').then(json)
}

export async function runScan(params: {
  sectors: string
  bankroll: number
  kelly: number
  date_from: string
  date_to: string
  // When set, the server sizes Kelly against this venue's LIVE balance and
  // ignores `bankroll` (falling back to it only if the balance is unavailable).
  bankroll_venue?: string
}): Promise<ScanResult> {
  return fetch('/api/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  }).then(json)
}

export interface PickSkip { market_id: string | null; reason: string }
export interface PickResult { placed: number; skipped?: PickSkip[] }

export async function pickBets(bets: { market_id: string; fill_price: number | null; fill_stake: number | null }[]): Promise<PickResult> {
  return fetch('/api/pick', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bets }),
  }).then(json)
}

export interface VerifyRow {
  market_id: string
  keep: boolean
  reason: string
  scan_ask: number | null
  live_ask: number | null
  delta: number | null
  scan_ev: number | null
  live_ev: number | null
  delta_ev: number | null
  live_fair: number | null
  threshold: number | null
  stake: number
  in_play: boolean
  price_is_live: boolean
  pin_is_live: boolean
  start_unknown: boolean
}
export interface VerifyResult { verified_at: string; live: boolean; kept: number; results: VerifyRow[]; warnings: string[] }

// Re-price open candidates at the LIVE ask (read-only — same engine as
// `evmax agents verify`). Rows below the EV floor come back keep=false.
export async function verifyBets(
  market_ids: string[],
  opts: { bankroll?: number; kelly?: number } = {},
): Promise<VerifyResult> {
  return fetch('/api/verify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ market_ids, ...opts }),
  }).then(json)
}

export function verifySummary(rows: VerifyRow[]): string {
  return `${rows.filter(r => r.keep).length} of ${rows.length} still +EV at live asks`
}

export interface MakerFillRow {
  market_id: string
  fill_price: number
  fill_stake: number
  contracts: number
  maker_fee: number
  venue: string
  prior_mode: string
  event_title: string
}
export interface MakerFillResult { filled: number; fills: MakerFillRow[]; skipped?: PickSkip[] }

// Record filled maker limit orders. A maker-only play is not crossable at the
// ask, so it logs as shadow and /api/pick refuses it — this is the path that
// turns one into a real position once your resting order actually fills.
// fill_price accepts cents or a fraction; the server normalizes.
export async function recordMakerFills(
  fills: { market_id: string; fill_price: number | null; fill_stake: number | null }[],
): Promise<MakerFillResult> {
  return fetch('/api/fill', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fills }),
  }).then(json)
}

// ── Limit orders the user rested on the exchange by hand (record-only) ──
export interface RestingOrder {
  market_id: string
  sector: string
  event_title: string
  event_date: string | null
  yes_team: string
  market_type: string
  line: number | null
  venue: string
  pilot: boolean
  status: 'resting' | 'past_kickoff'
  kickoff_at: string | null
  order_at: string | null
  age_minutes: number | null
  ask_price: number | null
  fair_prob: number | null
  order_price: number
  order_stake: number
  display_label?: string
}

export async function fetchRestingOrders(): Promise<RestingOrder[]> {
  const r = await fetch('/api/resting-orders')
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return (await r.json() as { orders: RestingOrder[] }).orders
}

export async function logLimitOrders(
  orders: { market_id: string; price: number; stake: number }[],
): Promise<{ logged: number; skipped: PickSkip[] }> {
  return fetch('/api/orders', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ orders }),
  }).then(json)
}

export async function cancelLimitOrders(market_ids: string[]): Promise<{ cancelled: number; skipped: PickSkip[] }> {
  return fetch('/api/orders/cancel', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ market_ids }),
  }).then(json)
}

export async function pickByIds(market_ids: string[]): Promise<PickResult> {
  return fetch('/api/pick', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ market_ids }),
  }).then(json)
}

export async function resolve(
  date: string,
  syncPortfolios = true,
): Promise<{ resolved: number; portfolio_resolved?: number }> {
  return fetch('/api/resolve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ date, sync_portfolios: syncPortfolios }),
  }).then(json)
}

export async function fetchMetrics(weeks: number): Promise<MetricsResult> {
  return fetch('/api/metrics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ weeks }),
  }).then(json)
}

export async function updatePlaced(edits: { market_id: string; fill_price: number | null; fill_stake: number | null }[]): Promise<{ updated: number }> {
  return fetch('/api/update-placed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ edits }),
  }).then(json)
}

export async function unplaceBets(market_ids: string[]): Promise<{ removed: number }> {
  return fetch('/api/unplace', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ market_ids }),
  }).then(json)
}

export async function fetchPortfolios(): Promise<Portfolio[]> {
  return fetch('/api/portfolios').then(json)
}

export async function fetchPortfolioDetail(id: string): Promise<PortfolioDetail> {
  return fetch(`/api/portfolios/${id}`).then(json)
}

export async function createDefaultPortfolios(): Promise<{ created: number; portfolios: Portfolio[] }> {
  return fetch('/api/portfolios/create-defaults', { method: 'POST' }).then(json)
}

export async function deletePortfolio(id: string): Promise<{ deleted: boolean }> {
  return fetch(`/api/portfolios/${id}`, { method: 'DELETE' }).then(json)
}

export async function scanPortfolios(portfolioIds?: string[]): Promise<PortfolioScanResult> {
  return fetch('/api/portfolios/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ portfolio_ids: portfolioIds || [] }),
  }).then(json)
}

export async function syncPortfolioOutcomes(): Promise<{ resolved: number }> {
  return fetch('/api/portfolios/sync-outcomes', { method: 'POST' }).then(json)
}

export async function runArbScan(params: {
  sectors: string
  max_cost: number
  include_in_play: boolean
}): Promise<ArbScanResult> {
  return fetch('/api/arb/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  }).then(json)
}

export interface PromotionBoardFilters {
  sector?: string
  /** Soccer only: one league key (epl/laliga/…/mls). */
  league?: string
  /** OUR-side entry-price bucket: '0-10' | '10-20' | '20-35' | '35-50' | '50-65' | '65-80' | '80-90' | '90+'. */
  priceBucket?: string
}

export async function fetchPromotionBoard(
  days: number,
  filters: PromotionBoardFilters | string = {},
): Promise<PromotionBoardResult> {
  // Back-compat: a bare string second arg is the sector.
  const f: PromotionBoardFilters = typeof filters === 'string' ? { sector: filters } : filters
  const params = new URLSearchParams({ days: String(days) })
  if (f.sector) params.set('sector', f.sector)
  if (f.league) params.set('league', f.league)
  if (f.priceBucket) params.set('price_bucket', f.priceBucket)
  return fetch(`/api/promotion-board?${params}`).then(json)
}

// ── Eval tab ──
export interface EvalParams {
  sector?: string
  market?: string
  venue?: string
  mode?: string
  since?: string
  population?: string
}

export async function fetchEval(p: EvalParams): Promise<EvalResult> {
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(p)) if (v) params.set(k, v)
  const r = await fetch(`/api/eval?${params}`)
  const body = await r.json()
  if (!r.ok) throw new Error(body.error ?? `HTTP ${r.status}`)
  return body
}

// ── Projections tab ──
// Runs can fail for user-fixable reasons (bad option, no games that week,
// sector not runnable). Those come back as {error} with a 4xx — surface the
// server's message instead of a generic parse failure.
async function projectionJson<T>(r: Response): Promise<T> {
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error((data as { error?: string }).error || `HTTP ${r.status}`)
  return data as T
}

export async function fetchProjectionSectors(): Promise<ProjectionSector[]> {
  return fetch('/api/projections/sectors')
    .then(r => projectionJson<{ sectors: ProjectionSector[] }>(r))
    .then(d => d.sectors)
}

export async function fetchStoredProjections(
  sector: string,
  params: Record<string, string | number> = {},
): Promise<ProjectionSlate> {
  const q = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])).toString()
  return fetch(`/api/projections/${encodeURIComponent(sector)}/stored${q ? `?${q}` : ''}`)
    .then(r => projectionJson<ProjectionSlate>(r))
}

export async function runProjectionSlate(sector: string, options: ProjectionOptionValues): Promise<ProjectionSlate> {
  return fetch(`/api/projections/${encodeURIComponent(sector)}/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ options }),
  }).then(r => projectionJson<ProjectionSlate>(r))
}

export async function runProjectionGame(
  sector: string,
  game: ProjectionGame,
  options: ProjectionOptionValues,
): Promise<ProjectionGameDetail> {
  return fetch(`/api/projections/${encodeURIComponent(sector)}/game`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ game, options }),
  }).then(r => projectionJson<ProjectionGameDetail>(r))
}

export async function fetchModes(): Promise<ModesReport> {
  return fetch('/api/modes').then(json)
}
