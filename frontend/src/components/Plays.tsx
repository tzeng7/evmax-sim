import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import { usePersistedState } from '../hooks/usePersistedState'
import type { Bet, ScanGap } from '../lib/types'
import type { RestingOrder, VerifyRow } from '../lib/api'
import { verifyBets, verifySummary } from '../lib/api'
import { outcomeLabel, probToCents } from '../lib/odds'
import { fmtAgo, fmtUsd, prettyOutcome } from '../lib/format'
import { evPctAt, pinnacleProb, recommend } from '../lib/orderMath'
import {
  BUCKET_ORDER, formatTimeToTip, minutesToTip, tipBucket, useNow, type TipBucket,
} from '../lib/tipTime'
import { SectorFilter } from './SectorFilter'
import { ModelsPopover } from './ModelsPopover'
import { OrderTicket } from './OrderTicket'
import '../scan.css'
import '../book.css'

// "Plays" — the market list, Kalshi/Polymarket style. One row per +EV bet with
// ONE action button that already says what to do:
//   green  "Buy 11¢"   → the edge clears the taker fee: buy now at the ask
//   blue   "Limit 25¢" → the edge only clears the maker fee: rest a limit order
// Clicking a row opens the order ticket with the recommended price + amount.
// Rows come from the latest scan plus earlier scans' unplaced live candidates.

interface Props {
  gaps: ScanGap[]
  openBets: Bet[]
  meta: { markets_fetched: number; markets_matched: number } | null
  scanAt: number | null
  bankroll: number
  kelly: number
  scanKelly: number
  resting: RestingOrder[]
  toast: (msg: string, type?: 'info' | 'ok' | 'err') => void
  onChanged: () => void
}

interface Play { g: ScanGap; earlier: boolean }

const STALE_AFTER_MS = 15 * 60 * 1000

const BUCKET_TITLE: Record<TipBucket, string> = {
  pick: 'Starting within the hour',
  watch: 'Later',
  unknown: 'Start time unknown',
  late: 'Started or about to start',
}

// An unplaced live candidate from an earlier scan, in the scan-row shape.
function betToGap(b: Bet): ScanGap {
  return {
    event_title: b.event_title, yes_team: b.yes_team, market_type: b.market_type,
    display_label: b.display_label, line: b.line ?? null, sector: b.sector,
    kalshi_price: b.kalshi_yes_price, true_prob: b.blended_true_prob,
    ev_pct: (b.ev_pct || 0) * 100, kelly_pct: 0, kelly_fraction: b.kelly_fraction, stake: 0,
    model_sources: b.model_sources, market_id: b.market_id, event_date: b.event_date,
    tip_time: b.tip_time, volume: b.volume_usd ?? 0, mode: 'live', venue: b.venue,
  }
}

function legsOf(g: ScanGap): ScanGap[] {
  return g.venue_options && g.venue_options.length > 1 ? g.venue_options : [g]
}

const venueShort = (v?: string | null) => (v === 'polymarket_us' ? 'Polymarket' : 'Kalshi')

// Below this width the ticket is a bottom sheet. It is portalled to <body>: the
// panel's entry animation leaves a transform, which would pin a fixed child to it.
const SHEET_QUERY = '(max-width: 1080px)'
function useIsSheet(): boolean {
  return useSyncExternalStore(
    cb => { const m = window.matchMedia(SHEET_QUERY); m.addEventListener('change', cb); return () => m.removeEventListener('change', cb) },
    () => window.matchMedia(SHEET_QUERY).matches,
  )
}

export function Plays({ gaps, openBets, meta, scanAt, bankroll, kelly, scanKelly, resting, toast, onChanged }: Props) {
  const [sector, setSector] = usePersistedState('plays.sector', '')
  const [venueFilter, setVenueFilter] = usePersistedState('plays.venue', '')
  const [showLate, setShowLate] = useState(false)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [venueSel, setVenueSel] = useState<Record<string, string>>({})
  const [verified, setVerified] = useState<Record<string, VerifyRow>>({})
  const [verifying, setVerifying] = useState(false)
  const now = useNow(15000)
  const isSheet = useIsSheet()

  const restingById = useMemo(() => new Map(resting.map(o => [o.market_id, o])), [resting])

  const plays: Play[] = useMemo(() => {
    const inScan = new Set<string>()
    for (const g of gaps) for (const l of legsOf(g)) inScan.add(l.market_id)
    const earlier = openBets
      .filter(b => !inScan.has(b.market_id) && b.status !== 'in_progress')
      .map(b => ({ g: betToGap(b), earlier: true }))
    return [...gaps.map(g => ({ g, earlier: false })), ...earlier]
  }, [gaps, openBets])

  const activeLeg = useCallback((g: ScanGap): ScanGap => {
    const sel = venueSel[g.market_id]
    if (!sel || sel === g.venue) return g
    return legsOf(g).find(l => l.venue === sel) ?? g
  }, [venueSel])

  const venuesPresent = useMemo(() => {
    const s = new Set<string>()
    for (const p of plays) for (const l of legsOf(p.g)) if (l.venue) s.add(l.venue)
    return [...s].sort()
  }, [plays])

  const bucketOf = useCallback((g: ScanGap) => tipBucket(minutesToTip(g.tip_time, now)), [now])

  const filtered = useMemo(() => plays.filter(({ g }) => {
    if (sector && g.sector !== sector) return false
    if (venueFilter && !legsOf(g).some(l => l.venue === venueFilter)) return false
    return true
  }), [plays, sector, venueFilter])
  const visible = useMemo(() => filtered.filter(p => showLate || bucketOf(p.g) !== 'late'), [filtered, showLate, bucketOf])
  const lateCount = filtered.length - visible.length

  // Drop the selection when its play disappears (logged, settled, filtered out).
  useEffect(() => {
    if (selectedId && !visible.some(p => p.g.market_id === selectedId)) setSelectedId(null)
  }, [visible, selectedId])

  // Close the ticket with Escape.
  useEffect(() => {
    if (!selectedId) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setSelectedId(null) }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [selectedId])

  const refreshPrices = useCallback(async () => {
    const ids = visible.map(p => activeLeg(p.g)).filter(l => !l.maker_only).map(l => l.market_id).slice(0, 200)
    if (!ids.length) { toast('No buy-now plays to re-price', 'info'); return }
    setVerifying(true)
    try {
      const res = await verifyBets(ids, { bankroll, kelly })
      setVerified(prev => ({ ...prev, ...Object.fromEntries(res.results.map(r => [r.market_id, r])) }))
      toast(`Live prices: ${verifySummary(res.results)}${res.warnings.length ? ' · ' + res.warnings[0] : ''}`, res.live ? 'ok' : 'err')
    } catch (e) {
      toast('Price refresh failed: ' + (e as Error).message, 'err')
    } finally {
      setVerifying(false)
    }
  }, [visible, activeLeg, bankroll, kelly, toast])

  const wrapSheet = (node: React.ReactNode) => (isSheet ? createPortal(<div className="sheet-host">{node}</div>, document.body) : node)
  const stale = scanAt != null && now - scanAt > STALE_AFTER_MS
  const selected = visible.find(p => p.g.market_id === selectedId) ?? null
  const selLeg = selected ? activeLeg(selected.g) : null

  const renderRow = ({ g, earlier }: Play) => {
    const leg = activeLeg(g)
    const v = verified[leg.market_id]
    const order = restingById.get(leg.market_id)
    const rec = recommend(leg, bankroll, kelly, scanKelly, v?.live_ask ?? null, v?.keep && v.stake > 0 ? v.stake : null)
    const edge = rec.type === 'limit' ? (leg.maker_bid_ev_pct ?? leg.maker_ev_pct ?? leg.ev_pct) : (v?.live_ev != null ? v.live_ev * 100 : leg.ev_pct)
    const gone = v && !v.keep
    const outcome = prettyOutcome(outcomeLabel(leg), g.event_title)
    const mins = minutesToTip(g.tip_time, now)
    const active = selectedId === g.market_id
    const open = () => setSelectedId(active ? null : g.market_id)
    const btnKind = order ? 'resting' : rec.type
    // Where the edge comes from: the sharp line alone vs the models' pull on it.
    const pin = pinnacleProb(leg)
    const pull = pin != null ? (leg.true_prob - pin) * 100 : null
    const pinEdge = pin != null ? evPctAt(pin, rec.price, leg.venue, rec.type === 'limit') : null
    const shadow = !!leg.mode && leg.mode !== 'live'
    const signed = (x: number, digits = 1) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}`
    return (
      <div key={g.market_id} role="button" tabIndex={0} aria-pressed={active}
        className={`mkt ${active ? 'is-active' : ''} ${gone ? 'is-gone' : ''}`}
        onClick={open}
        onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open() } }}>
        <div className="mkt-main">
          <div className="mkt-title">{g.event_title}</div>
          <div className="mkt-outcome">{outcome}</div>
          <div className="mkt-meta" onClick={e => e.stopPropagation()}>
            <span>{g.sector.toUpperCase()}{g.league_display ? ` ${g.league_display}` : ''}</span>
            <span className="sep" aria-hidden="true" />
            <span>{venueShort(leg.venue)}{legsOf(g).length > 1 ? ` +${legsOf(g).length - 1}` : ''}</span>
            <span className="sep" aria-hidden="true" />
            <span className={bucketOf(g) === 'late' ? 'warn' : ''} title={g.tip_time ? new Date(g.tip_time).toLocaleString() : 'Start time unknown'}>
              {mins == null ? 'start time unknown' : mins < 0 ? formatTimeToTip(mins) : `starts in ${formatTimeToTip(mins)}`}
            </span>
            {earlier && <><span className="sep" aria-hidden="true" /><span title="Found by an earlier scan. Refresh prices before betting.">earlier scan</span></>}
            {(g.sharp_only || g.model_diagnostics) && <><span className="sep" aria-hidden="true" /><ModelsPopover g={g} /></>}
            {shadow && <><span className="sep" aria-hidden="true" /><span className="tag-shadow" title="Shadow: logged to measure this market type, not counted as a live bet. Its edge has not passed the promotion gate.">shadow</span></>}
          </div>
          {pin != null && (
            <div className="mkt-src" title="Pinnacle's devigged price, and how far our models move it">
              Pinnacle {probToCents(pin)} · models {signed(pull!)}¢ · vs Pinnacle alone {pinEdge == null ? '—' : `${signed(pinEdge)}%`}
            </div>
          )}
        </div>
        <div className="mkt-num" title="Pinnacle's devigged price: the sharp line before our models">
          <span className="mkt-l">Pinnacle</span>
          <span className="mkt-v">{pin == null ? '—' : probToCents(pin)}</span>
        </div>
        <div className="mkt-num" title="Fair price: the Pinnacle line blended with our models. The small number is the models' pull.">
          <span className="mkt-l">Fair</span><span className="mkt-v">{probToCents(leg.true_prob)}</span>
          {pull != null && <span className="mkt-x">models {signed(pull)}¢</span>}
        </div>
        <div className="mkt-num" title={`${rec.type === 'limit' ? 'Expected value if your limit order fills (after the maker fee)' : 'Expected value buying at the ask (after the taker fee)'}. The small number is the edge against Pinnacle alone, without our models.`}>
          <span className="mkt-l">Edge</span>
          <span className={`mkt-v ${edge < 0 ? 'red' : 'green'}`}>{gone ? 'gone' : `${edge >= 0 ? '+' : ''}${edge.toFixed(1)}%`}</span>
          {pinEdge != null && !gone && <span className={`mkt-x ${pinEdge < 0 ? 'red' : 'green'}`}>Pin {signed(pinEdge)}%</span>}
        </div>
        <button type="button" className={`act act-${btnKind}`} tabIndex={-1}
          onClick={e => { e.stopPropagation(); setSelectedId(g.market_id) }}
          title={order ? 'You logged a resting order on this play' : rec.type === 'buy' ? 'Buy now at the ask' : 'Rest a limit order at this price'}>
          <span className="act-l">
            {order ? `Resting ${probToCents(order.order_price)}` : `${rec.type === 'buy' ? 'Buy' : 'Limit'} ${probToCents(rec.price)}`}
          </span>
          <span className="act-s">{fmtUsd(order ? order.order_stake : rec.stake)}</span>
        </button>
      </div>
    )
  }

  const header = (
    <div className="panel-header">
      <div className="panel-title">
        <h2>Plays</h2>
        <span className="panel-sub">
          {visible.length} {visible.length === 1 ? 'play' : 'plays'}
          {scanAt != null && <> · <span className={stale ? 'yellow' : ''} title={new Date(scanAt).toLocaleString()}>scanned {fmtAgo(scanAt, now)}</span></>}
          {meta && <> · {meta.markets_matched.toLocaleString()} of {meta.markets_fetched.toLocaleString()} markets priced</>}
        </span>
      </div>
      <div className="scan-tools">
        <div className="scan-filters">
          <SectorFilter value={sector} onChange={setSector} />
          {venuesPresent.length > 1 && (
            <select aria-label="Filter by venue" value={venueFilter} onChange={e => setVenueFilter(e.target.value)}>
              <option value="">All venues</option>
              {venuesPresent.map(v => <option key={v} value={v}>{venueShort(v)}</option>)}
            </select>
          )}
          <label className="scan-late" title="Games that start within 15 minutes or already started">
            <input type="checkbox" checked={showLate} onChange={e => setShowLate(e.target.checked)} />
            Started{lateCount > 0 && !showLate ? ` (${lateCount})` : ''}
          </label>
        </div>
        <button className="btn btn-sm btn-verify" disabled={verifying || !visible.length} onClick={refreshPrices}
          title="Re-fetch live asks and the Pinnacle line. Buy-now plays whose edge is gone are marked.">
          {verifying ? 'Refreshing…' : 'Refresh prices'}
        </button>
      </div>
    </div>
  )

  if (!visible.length) {
    return (
      <div className="panel">
        {header}
        <div className="empty-state empty-compact">
          <div className="empty-title">{scanAt != null || plays.length ? 'No plays right now' : 'No scan yet'}</div>
          <div>{scanAt != null || plays.length
            ? 'Scan again closer to game time, or widen the sectors and dates.'
            : <>Press <strong>Scan</strong> at the top. Plays appear here with the price and amount to bet.</>}</div>
        </div>
      </div>
    )
  }

  return (
    <div className="panel">
      {header}
      <p className="legend">
        <b className="buy">Buy</b> crosses the ask now. <b className="limit">Limit</b> rests an order below the ask: the edge only holds at the lower maker fee.
        {' '}<b>Fair</b> is Pinnacle's price plus our models' pull. When the edge against Pinnacle alone is negative, the whole edge comes from the models.
      </p>
      {stale && (
        <div className="notice warn">
          This scan is {fmtAgo(scanAt!, now).replace(' ago', '')} old. Prices move toward the sharp line before games start — press Refresh prices or scan again before you bet.
        </div>
      )}
      <div className={`book ${selLeg ? 'has-ticket' : ''}`}>
        <div className="book-list">
          <div className="mkt-head" aria-hidden="true"><span>Game and bet</span><span>Pinnacle</span><span>Fair</span><span>Edge</span><span>Order</span></div>
          {BUCKET_ORDER.map(b => {
            const rows = visible.filter(p => bucketOf(p.g) === b)
              .sort((x, y) => activeLeg(y.g).ev_pct - activeLeg(x.g).ev_pct)
            if (!rows.length) return null
            return (
              <section key={b} className="book-group">
                <div className={`book-group-head bucket-${b}`}>{BUCKET_TITLE[b]} <span className="muted">{rows.length}</span></div>
                {rows.map(renderRow)}
              </section>
            )
          })}
        </div>
        {selected && selLeg && wrapSheet(
          <>
            <div className="ticket-scrim" onClick={() => setSelectedId(null)} />
            <OrderTicket
              leg={selLeg}
              legs={legsOf(selected.g)}
              onVenue={v => setVenueSel(prev => ({ ...prev, [selected.g.market_id]: v }))}
              verified={verified[selLeg.market_id]}
              resting={restingById.get(selLeg.market_id)}
              bankroll={bankroll}
              kelly={kelly}
              scanKelly={scanKelly}
              now={now}
              onClose={() => setSelectedId(null)}
              onDone={onChanged}
              toast={toast}
            />
          </>
        )}
      </div>
    </div>
  )
}
