// Order-ticket math: the recommended order for a play, and the cost / fee /
// payout / expected profit of whatever price and amount the user types.
//
// Fees mirror evmax/fees.py (keep them in sync):
//   Kalshi        taker 0.07·C·p·(1−p), maker 25% of that, ceil to the cent per order
//   Polymarket US taker 0.0695·C·p·(1−p), maker 0 (tier 1), rounded to the cent
import type { ScanGap } from './types'
import { displayKellyFraction, resizeStake } from './resizeStake'

export type OrderType = 'buy' | 'limit'

const KALSHI_TAKER = 0.07
const KALSHI_MAKER = 0.07 * 0.25
const POLY_TAKER = 0.0695
const POLY_MAKER = 0

export function orderFee(venue: string | null | undefined, price: number, contracts: number, maker: boolean): number {
  if (!(price > 0 && price < 1) || !(contracts > 0)) return 0
  if (venue === 'polymarket_us') {
    const raw = (maker ? POLY_MAKER : POLY_TAKER) * contracts * price * (1 - price)
    return Math.round(raw * 100) / 100
  }
  const raw = (maker ? KALSHI_MAKER : KALSHI_TAKER) * contracts * price * (1 - price)
  return Math.ceil(raw * 100 - 1e-9) / 100
}

/**
 * Expected value, in percent, of buying at `price` when the true probability is
 * `prob`: (prob − price − fee) / (price + fee), with the fee per contract
 * unrounded. The same formula the scanner's ev_pct uses, so the Plays row can
 * show the edge against the sharp line alone next to the blended edge.
 */
export function evPctAt(prob: number, price: number, venue: string | null | undefined, maker: boolean): number | null {
  if (!(price > 0 && price < 1) || !(prob >= 0 && prob <= 1)) return null
  const rate = venue === 'polymarket_us' ? (maker ? POLY_MAKER : POLY_TAKER) : (maker ? KALSHI_MAKER : KALSHI_TAKER)
  const fee = rate * price * (1 - price)
  return ((prob - price - fee) / (price + fee)) * 100
}

/**
 * The sharp reference price of a play, or null when it has none we can call
 * Pinnacle: rows anchored on a retail book or on our own models (ncaaw) carry
 * that stand-in in sharp_true_prob, which must not be shown as Pinnacle.
 */
export function pinnacleProb(g: Pick<ScanGap, 'sharp_true_prob' | 'model_sources'>): number | null {
  const p = g.sharp_true_prob
  if (p == null || !(p > 0 && p < 1)) return null
  const src = g.model_sources || ''
  if (src.includes('soft_anchor') || src.includes('model_anchor')) return null
  return p
}

export interface Recommendation {
  type: OrderType
  price: number      // prob 0-1, whole cents
  stake: number      // dollars
  /** True when only a resting limit order is +EV (taker fee eats the edge at the ask). */
  limitOnly: boolean
}

const cents = (p: number) => Math.round(p * 100) / 100

/**
 * What evmax recommends for a play.
 *  - Taker-EV play: buy now at the ask, Kelly stake.
 *  - Maker-only play: rest a limit one tick above the best bid (maker_bid_price),
 *    never at or above the ask, sized by the Kelly fraction at that fill.
 * `liveAsk` (from Refresh prices) replaces the scan ask for buy-now rows.
 */
export function recommend(
  g: ScanGap, bankroll: number, kelly: number, scanKelly: number,
  liveAsk?: number | null, liveStake?: number | null,
): Recommendation {
  if (g.maker_only) {
    const ask = g.kalshi_price
    let price = g.maker_bid_price
      ?? (g.maker_limit_price != null ? Math.min(g.maker_limit_price, ask - 0.01) : ask - 0.01)
    price = Math.max(0.01, Math.min(cents(price), cents(ask - 0.01)))
    const stake = resizeStake(g.maker_bid_kelly_fraction ?? 0, bankroll, kelly, scanKelly)
    return { type: 'limit', price, stake: round2(stake), limitOnly: true }
  }
  const price = liveAsk ?? g.kalshi_price
  // A shadow row a gate zeroed shows its would-be stake (shadow_kelly_fraction).
  const stake = liveStake ?? resizeStake(displayKellyFraction(g), bankroll, kelly, scanKelly)
  return { type: 'buy', price, stake: round2(stake), limitOnly: false }
}

export interface Quote {
  contracts: number   // whole contracts the amount buys at this price
  cost: number        // contracts × price
  fee: number
  payout: number      // $1 per contract if it wins
  profitIfWin: number
  expectedProfit: number
  evPct: number       // expected profit ÷ (cost + fee), in percent
}

export function quote(price: number, amount: number, fair: number, venue: string | null | undefined, maker: boolean): Quote | null {
  if (!(price > 0 && price < 1) || !(amount > 0)) return null
  const contracts = Math.floor(amount / price + 1e-9)
  if (contracts < 1) return null
  const cost = round2(contracts * price)
  const fee = orderFee(venue, price, contracts, maker)
  const payout = contracts
  const profitIfWin = payout - cost - fee
  const expectedProfit = fair * payout - cost - fee
  return { contracts, cost, fee, payout, profitIfWin, expectedProfit, evPct: (expectedProfit / (cost + fee)) * 100 }
}

export function kellyLabel(k: number): string {
  if (Math.abs(k - 0.5) < 1e-9) return '½ Kelly'
  if (Math.abs(k - 0.25) < 1e-9) return '¼ Kelly'
  if (Math.abs(k - 1) < 1e-9) return 'full Kelly'
  return `${k}× Kelly`
}

function round2(n: number): number {
  return Math.round(n * 100) / 100
}
