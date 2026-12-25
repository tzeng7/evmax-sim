import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchRestingOrders, type RestingOrder } from '../lib/api'

/** Limit orders the user logged as resting. Shared by Plays (row state) and Portfolio. */
export function useRestingOrders(active = true) {
  const [orders, setOrders] = useState<RestingOrder[]>([])
  const inFlight = useRef(false)

  const refresh = useCallback(async () => {
    if (inFlight.current) return
    inFlight.current = true
    try {
      setOrders(await fetchRestingOrders())
    } catch (e) {
      console.error('Failed to load resting orders', e)
    } finally {
      inFlight.current = false
    }
  }, [])

  useEffect(() => { if (active) void refresh() }, [active, refresh])
  // A minute is fine: kickoff countdowns tick locally; this only catches
  // changes made from another tab or the CLI.
  useEffect(() => {
    if (!active) return
    const t = setInterval(() => { void refresh() }, 60_000)
    return () => clearInterval(t)
  }, [active, refresh])

  return { orders, refresh }
}
