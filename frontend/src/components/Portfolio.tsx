import { useState } from 'react'
import type { Bet } from '../lib/types'
import type { RestingOrder } from '../lib/api'
import type { ToastOptions } from '../hooks/useToast'
import { cancelLimitOrders, recordMakerFills } from '../lib/api'
import { outcomeLabel, probToCents } from '../lib/odds'
import { fmtUsd, prettyOutcome } from '../lib/format'
import { useNow } from '../lib/tipTime'
import { PlacedBets } from './PlacedBets'
import { RecentSettled } from './RecentSettled'
import { VenueLogo } from './VenueLogo'
import '../book.css'

// Portfolio, Kalshi-style: what you own (Positions), what you are waiting on
// (Resting orders — only orders you logged), and what has paid out (Settled).

type Tab = 'positions' | 'resting' | 'settled'

interface Props {
  placed: Bet[]
  resting: RestingOrder[]
  settled: Bet[]
  toast: (msg: string, type?: 'info' | 'ok' | 'err', opts?: ToastOptions) => void
  onChanged: () => void
}

export function Portfolio({ placed, resting, settled, toast, onChanged }: Props) {
  const [tab, setTab] = useState<Tab>('positions')
  const warn = resting.filter(o => o.status === 'past_kickoff').length
  const tabs: { key: Tab; label: string; count?: number }[] = [
    { key: 'positions', label: 'Positions', count: placed.length },
    { key: 'resting', label: 'Resting orders', count: resting.length },
    { key: 'settled', label: 'Settled' },
  ]
  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Portfolio</h2>
        <div className="segmented" role="tablist" aria-label="Portfolio">
          {tabs.map(t => (
            <button key={t.key} role="tab" aria-selected={tab === t.key}
              className={`seg ${tab === t.key ? 'active' : ''}`} onClick={() => setTab(t.key)}>
              {t.label}{t.count != null ? ` ${t.count}` : ''}
              {t.key === 'resting' && warn > 0 && <span className="seg-alert" title="Started with the order unfilled">!</span>}
            </button>
          ))}
        </div>
      </div>
      {tab === 'positions' && (
        placed.length
          ? <PlacedBets bets={placed} toast={toast} onChanged={onChanged} embedded />
          : <div className="empty-inline">No open positions. Bets you log from a play's ticket show up here.</div>
      )}
      {tab === 'resting' && <RestingTab orders={resting} toast={toast} onChanged={onChanged} />}
      {tab === 'settled' && (
        settled.length
          ? <RecentSettled bets={settled} embedded />
          : <div className="empty-inline">Nothing has settled yet.</div>
      )}
    </div>
  )
}

function countdown(kickoffIso: string | null, now: number): { text: string; late: boolean } {
  if (!kickoffIso) return { text: 'start unknown', late: false }
  const s = (Date.parse(kickoffIso) - now) / 1000
  const a = Math.abs(s)
  const h = Math.floor(a / 3600)
  const m = Math.floor((a % 3600) / 60)
  const span = h >= 24 ? `${Math.floor(h / 24)}d ${h % 24}h` : h > 0 ? `${h}h ${m}m` : `${m}m`
  return s >= 0 ? { text: `starts in ${span}`, late: false } : { text: `started ${span} ago`, late: true }
}

function outcomeText(o: RestingOrder): string {
  return prettyOutcome(outcomeLabel(o), o.event_title)
}

function RestingTab({ orders, toast, onChanged }: {
  orders: RestingOrder[]
  toast: (msg: string, type?: 'info' | 'ok' | 'err') => void
  onChanged: () => void
}) {
  const now = useNow(15000)
  const [busy, setBusy] = useState<string | null>(null)

  if (!orders.length) {
    return (
      <div className="empty-inline">
        No resting orders. When a play says <strong>Limit</strong>, place the order on the exchange, then press
        {' '}<em>Log limit order</em> on its ticket. It waits here until you mark it filled or cancel it.
      </div>
    )
  }

  const act = async (o: RestingOrder, kind: 'fill' | 'cancel') => {
    setBusy(o.market_id)
    try {
      if (kind === 'fill') {
        const res = await recordMakerFills([{ market_id: o.market_id, fill_price: o.order_price, fill_stake: o.order_stake }])
        if (res.filled > 0) toast('Filled — moved to Positions', 'ok')
        else toast(`Not recorded — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      } else {
        const res = await cancelLimitOrders([o.market_id])
        if (res.cancelled > 0) toast('Order cancelled', 'ok')
        else toast(`Not cancelled — ${res.skipped?.[0]?.reason ?? 'unknown reason'}`, 'err')
      }
      onChanged()
    } catch (e) {
      toast('Failed: ' + (e as Error).message, 'err')
    } finally {
      setBusy(null)
    }
  }

  const late = orders.filter(o => o.status === 'past_kickoff' || countdown(o.kickoff_at, now).late)
  return (
    <>
      {late.length > 0 && (
        <div className="notice warn" role="alert">
          {late.length} order{late.length > 1 ? 's have' : ' has'} not filled and the game has started. Cancel {late.length > 1 ? 'them' : 'it'} on the exchange now. Markets keep trading after the start, so a stale order is a free option for the other side.
        </div>
      )}
      <div className="orders">
        {orders.map(o => {
          const cd = countdown(o.kickoff_at, now)
          const contracts = o.order_price > 0 ? Math.floor(o.order_stake / o.order_price + 1e-9) : 0
          return (
            <div key={o.market_id} className={`order ${cd.late ? 'is-late' : ''}`}>
              <div className="order-main">
                <div className="mkt-title">{o.event_title}</div>
                <div className="mkt-outcome">{outcomeText(o)}</div>
                <div className="mkt-meta">
                  <span className="chip chip-sector">{o.sector}</span>
                  <span className="chip chip-venue"><VenueLogo venue={o.venue} />{o.venue === 'polymarket_us' ? 'Polymarket' : 'Kalshi'}</span>
                  <span className={`chip ${cd.late ? 'chip-warn' : 'chip-time'}`}>{cd.text}</span>
                </div>
              </div>
              <div className="mkt-num"><span className="mkt-l">Your limit</span><span className="mkt-v">{probToCents(o.order_price)}</span></div>
              <div className="mkt-num"><span className="mkt-l">Amount</span><span className="mkt-v">{fmtUsd(o.order_stake)}</span><span className="mkt-x">{contracts} contracts</span></div>
              <div className="mkt-num"><span className="mkt-l">Fair</span><span className="mkt-v">{probToCents(o.fair_prob)}</span></div>
              <div className="order-acts">
                <button className="act act-limit act-sm" disabled={busy === o.market_id} onClick={() => act(o, 'fill')}>Filled</button>
                <button className="btn btn-sm" disabled={busy === o.market_id} onClick={() => act(o, 'cancel')}>Cancel</button>
              </div>
            </div>
          )
        })}
      </div>
    </>
  )
}
