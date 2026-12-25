import { useEffect, useMemo, useState } from 'react'
import type { ScanGap } from '../lib/types'
import type { RestingOrder, VerifyRow } from '../lib/api'
import { cancelLimitOrders, logLimitOrders, pickBets, recordMakerFills } from '../lib/api'
import { outcomeLabel, probToCents } from '../lib/odds'
import { fmtUsd, prettyOutcome } from '../lib/format'
import { kellyLabel, quote, recommend, type OrderType } from '../lib/orderMath'
import { resizeStake } from '../lib/resizeStake'
import { VenueLogo } from './VenueLogo'
import { formatTimeToTip, minutesToTip } from '../lib/tipTime'

// The order ticket: one play, one decision. It pre-fills evmax's recommended
// order (Buy now at the ask, or a Limit order one tick above the bid) and
// shows what that price and amount cost, pay and are worth before you log it.
// RECORD-ONLY: evmax never sends orders. You place it on the exchange, then log it.

interface Props {
  leg: ScanGap                       // the venue leg being bet
  legs: ScanGap[]                    // all venue legs for this bet (dropdown when > 1)
  onVenue: (venue: string) => void
  verified?: VerifyRow
  resting?: RestingOrder
  bankroll: number
  kelly: number
  scanKelly: number
  now: number
  onClose: () => void
  onDone: () => void                 // refresh dashboard + resting orders
  toast: (msg: string, type?: 'info' | 'ok' | 'err') => void
}

const VENUE_NAME: Record<string, string> = { kalshi: 'Kalshi', polymarket_us: 'Polymarket' }
const venueName = (v?: string | null) => VENUE_NAME[v ?? 'kalshi'] ?? (v ?? '')

function parseCents(s: string): number | null {
  const n = parseFloat(s.replace(/[¢c]/gi, ''))
  return Number.isFinite(n) && n > 0 && n < 100 ? n / 100 : null
}

export function OrderTicket({
  leg, legs, onVenue, verified, resting, bankroll, kelly, scanKelly, now, onClose, onDone, toast,
}: Props) {
  const liveAsk = verified?.live_ask ?? null
  const ask = liveAsk ?? leg.kalshi_price
  const rec = recommend(leg, bankroll, kelly, scanKelly, liveAsk, verified?.keep && verified.stake > 0 ? verified.stake : null)
  const canBuy = !leg.maker_only && (leg.mode || 'live') === 'live'

  // The default price + amount for each order type on this play.
  const defaults = useMemo(() => {
    const limitPrice = rec.type === 'limit'
      ? rec.price
      : Math.max(0.01, Math.min(leg.maker_bid_price ?? ask - 0.01, ask - 0.01))
    const limitStake = rec.type === 'limit'
      ? rec.stake
      : leg.maker_bid_kelly_fraction != null
        ? resizeStake(leg.maker_bid_kelly_fraction, bankroll, kelly, scanKelly)
        : rec.stake
    return {
      buy: { price: ask, stake: rec.type === 'buy' ? rec.stake : 0 },
      limit: { price: limitPrice, stake: limitStake },
    }
  }, [rec.type, rec.price, rec.stake, ask, leg.maker_bid_price, leg.maker_bid_kelly_fraction, bankroll, kelly, scanKelly])

  const [type, setType] = useState<OrderType>(rec.type)
  const [priceStr, setPriceStr] = useState('')
  const [amountStr, setAmountStr] = useState('')
  const [busy, setBusy] = useState(false)

  const fmtPrice = (t: OrderType) => String(Math.round(defaults[t].price * 1000) / 10)
  const fmtAmount = (t: OrderType) => (defaults[t].stake > 0 ? defaults[t].stake.toFixed(2) : '')
  const reset = (t: OrderType) => {
    setType(t)
    setPriceStr(fmtPrice(t))
    setAmountStr(fmtAmount(t))
  }
  // New play, new venue, or a re-priced recommendation → back to the recommendation.
  useEffect(() => {
    reset(rec.type)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reset only on these keys, never on each keystroke
  }, [leg.market_id, rec.type, rec.price, rec.stake])

  const price = parseCents(priceStr)
  const amount = parseFloat(amountStr)
  const maker = type === 'limit'
  const q = price != null ? quote(price, amount, leg.true_prob, leg.venue, maker) : null
  const crosses = maker && price != null && price >= ask
  const isRec = type === rec.type && priceStr === fmtPrice(type) && amountStr === fmtAmount(type)

  const outcome = prettyOutcome(outcomeLabel(leg), leg.event_title)
  const mins = minutesToTip(leg.tip_time, now)

  let block: string | null = null
  if (type === 'buy' && !canBuy) block = leg.maker_only
    ? 'Not +EV at the ask once the taker fee is paid. Rest a limit order instead.'
    : `This play is in ${leg.mode} mode, so it can't be logged as a bet.`
  else if (crosses) block = `${probToCents(price)} is at or above the ask (${probToCents(ask)}). It would fill right away as a taker. Use Buy now, or lower the price.`
  else if (price == null) block = 'Enter a price between 1¢ and 99¢.'
  else if (!q) block = amount > 0 ? 'That amount buys less than one contract.' : 'Enter an amount.'

  const submit = async () => {
    if (!q || block || price == null) return
    setBusy(true)
    try {
      if (type === 'buy') {
        const res = await pickBets([{ market_id: leg.market_id, fill_price: price, fill_stake: q.cost }])
        if (res.placed > 0) toast(`Logged: ${outcome} · ${q.contracts} @ ${probToCents(price)} · ${fmtUsd(q.cost)}`, 'ok')
        else toast(`Not logged — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      } else {
        const res = await logLimitOrders([{ market_id: leg.market_id, price, stake: q.cost }])
        if (res.logged > 0) toast(`Limit order logged: ${outcome} · ${probToCents(price)} · ${fmtUsd(q.cost)}. Mark it filled in Portfolio when it fills.`, 'ok')
        else toast(`Not logged — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      }
      onDone()
    } catch (e) {
      toast('Failed: ' + (e as Error).message, 'err')
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside className="ticket" aria-label="Order ticket">
      <div className="ticket-head">
        <div className="ticket-event">{leg.event_title}</div>
        <button className="ticket-x" aria-label="Close order ticket" onClick={onClose}>×</button>
      </div>
      <div className="ticket-outcome">{outcome}</div>
      <div className="ticket-sub">
        {legs.length > 1 ? (
          <select className="ticket-venue" aria-label="Venue" value={leg.venue ?? ''} onChange={e => onVenue(e.target.value)}>
            {legs.map(l => (
              <option key={l.venue ?? l.market_id} value={l.venue ?? ''}>
                {venueName(l.venue)} · ask {probToCents(l.kalshi_price)}
              </option>
            ))}
          </select>
        ) : (
          <span className="chip chip-venue"><VenueLogo venue={leg.venue} />{venueName(leg.venue)}</span>
        )}
        <span className="chip chip-time">{mins == null ? 'tip time unknown' : mins < 0 ? formatTimeToTip(mins) : `starts in ${formatTimeToTip(mins)}`}</span>
      </div>

      {resting ? (
        <RestingState order={resting} onDone={onDone} toast={toast} />
      ) : (
        <>
          <div className="ticket-tabs" role="tablist" aria-label="Order type">
            <button role="tab" aria-selected={type === 'buy'} className={`ticket-tab buy ${type === 'buy' ? 'on' : ''}`} onClick={() => reset('buy')}>
              Buy now<span>{probToCents(ask)}</span>
            </button>
            <button role="tab" aria-selected={type === 'limit'} className={`ticket-tab limit ${type === 'limit' ? 'on' : ''}`} onClick={() => reset('limit')}>
              Limit order<span>{probToCents(defaults.limit.price)}</span>
            </button>
          </div>

          <div className={`ticket-rec ${rec.type}`}>
            <strong>evmax recommends:</strong>{' '}
            {rec.type === 'buy'
              ? <>buy now at {probToCents(rec.price)}, {fmtUsd(rec.stake)}</>
              : <>a limit order at {probToCents(rec.price)}, {fmtUsd(rec.stake)}</>}
            <span className="muted"> ({kellyLabel(kelly)} of {fmtUsd(bankroll)})</span>
            {rec.limitOnly && <div className="ticket-why">The edge only survives the lower maker fee. Rest the order and wait for a seller to hit it.</div>}
            {!isRec && <button className="linkish" onClick={() => reset(rec.type)}>Use recommendation</button>}
          </div>

          <div className="ticket-fields">
            <label className="tf">
              <span>{type === 'buy' ? 'Price you got' : 'Limit price'}</span>
              <div className="tf-box">
                <button type="button" aria-label="Lower price 1¢" onClick={() => price != null && setPriceStr(String(Math.max(1, Math.round(price * 100) - 1)))}>−</button>
                <input inputMode="decimal" aria-label="Price in cents" value={priceStr} onChange={e => setPriceStr(e.target.value)} />
                <em>¢</em>
                <button type="button" aria-label="Raise price 1¢" onClick={() => price != null && setPriceStr(String(Math.min(99, Math.round(price * 100) + 1)))}>+</button>
              </div>
            </label>
            <label className="tf">
              <span>Amount</span>
              <div className="tf-box">
                <em>$</em>
                <input inputMode="decimal" aria-label="Amount in dollars" value={amountStr} onChange={e => setAmountStr(e.target.value)} />
              </div>
            </label>
          </div>

          <dl className="ticket-calc">
            <div><dt>Contracts</dt><dd>{q ? q.contracts : '—'}</dd></div>
            <div><dt>Cost</dt><dd>{q ? fmtUsd(q.cost) : '—'}</dd></div>
            <div><dt>{maker ? 'Maker fee' : 'Fee'}</dt><dd>{q ? fmtUsd(q.fee) : '—'}</dd></div>
            <div><dt>Payout if it wins</dt><dd>{q ? fmtUsd(q.payout) : '—'}</dd></div>
            <div><dt>Profit if it wins</dt><dd className="green">{q ? `+${fmtUsd(q.profitIfWin)}` : '—'}</dd></div>
            <div className="sep"><dt>Fair value</dt><dd>{probToCents(leg.true_prob)}</dd></div>
            <div><dt>Expected profit</dt>
              <dd className={q && q.expectedProfit < 0 ? 'red' : 'green'}>
                {q ? `${q.expectedProfit >= 0 ? '+' : '−'}${fmtUsd(Math.abs(q.expectedProfit))} (${q.evPct >= 0 ? '+' : ''}${q.evPct.toFixed(1)}%)` : '—'}
              </dd></div>
          </dl>

          {block && <div className="ticket-warn" role="alert">{block}</div>}
          {!block && q && q.expectedProfit < 0 && <div className="ticket-warn" role="alert">At this price the bet is −EV. Lower the price or skip it.</div>}
          {verified && !verified.keep && <div className="ticket-warn">Live check: {verified.reason}</div>}

          <button className={`ticket-go ${type}`} disabled={!!block || busy} onClick={submit}>
            {busy ? 'Logging…' : type === 'buy' ? 'Log bet placed' : 'Log limit order'}
          </button>
          <p className="ticket-note">
            evmax does not send orders. Place it on {venueName(leg.venue)} first, then log it here
            {type === 'limit' ? '. It shows under Portfolio → Resting orders until you mark it filled or cancel it.' : '.'}
          </p>
        </>
      )}
    </aside>
  )
}

/** Ticket body when this play already has a logged resting order. */
export function RestingState({ order, onDone, toast }: {
  order: RestingOrder
  onDone: () => void
  toast: (msg: string, type?: 'info' | 'ok' | 'err') => void
}) {
  const [busy, setBusy] = useState(false)
  const fill = async () => {
    setBusy(true)
    try {
      const res = await recordMakerFills([{ market_id: order.market_id, fill_price: order.order_price, fill_stake: order.order_stake }])
      if (res.filled > 0) toast('Filled — moved to Positions', 'ok')
      else toast(`Not recorded — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      onDone()
    } catch (e) { toast('Failed: ' + (e as Error).message, 'err') } finally { setBusy(false) }
  }
  const cancel = async () => {
    setBusy(true)
    try {
      const res = await cancelLimitOrders([order.market_id])
      if (res.cancelled > 0) toast('Order cancelled', 'ok')
      else toast(`Not cancelled — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      onDone()
    } catch (e) { toast('Failed: ' + (e as Error).message, 'err') } finally { setBusy(false) }
  }
  return (
    <div className="ticket-resting">
      <div className="ticket-rec limit">
        <strong>Resting order:</strong> {probToCents(order.order_price)} · {fmtUsd(order.order_stake)}
        {order.status === 'past_kickoff' && <div className="ticket-why red">The game has started. Cancel it on the exchange now: the market keeps trading after the start.</div>}
      </div>
      <div className="ticket-pair">
        <button className="ticket-go limit" disabled={busy} onClick={fill}>It filled</button>
        <button className="btn" disabled={busy} onClick={cancel}>I cancelled it</button>
      </div>
      <p className="ticket-note">Partly filled? Mark it filled, then edit the amount under Positions.</p>
    </div>
  )
}
