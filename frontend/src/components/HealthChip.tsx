import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import './HealthChip.css'
import { useAnchoredPanel } from '../lib/anchoredPanel'

type Sev = 'ok' | 'info' | 'warning' | 'critical'
interface CheckIssue { severity: Sev; detail: string }
interface CheckRow { check: string; severity: Sev; issues: CheckIssue[] }
interface Integrity {
  status: 'ok' | 'warning' | 'critical'
  checks: CheckRow[]
  failed: string[]
  generated_at: string
}

const REFRESH_MS = 90_000

function ago(iso: string, now: number): string {
  const s = Math.max(0, Math.round((now - Date.parse(iso)) / 1000))
  if (Number.isNaN(s)) return '?'
  if (s < 60) return `${s}s ago`
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  return `${Math.floor(s / 3600)}h ago`
}

const PROBLEM: ReadonlySet<Sev> = new Set(['warning', 'critical'])
const RANK: Record<Sev, number> = { critical: 0, warning: 1, info: 2, ok: 3 }

/**
 * Top-bar alert chip over GET /api/integrity (the read-only `evmax cleanup
 * integrity` sweep). It renders ONLY when a check is at warning or critical, or
 * a check crashed: a healthy sweep, or no data at all, shows nothing. The panel
 * lists only those problem checks (critical first) plus a count of OK checks.
 * Fails soft: a fetch error never throws into the page, and keeps the last result.
 */
export function HealthChip() {
  const [data, setData] = useState<Integrity | null>(null)
  const [failed, setFailed] = useState(false)
  const [open, setOpen] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const [withPinnacle, setWithPinnacle] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  // Right-aligned under the chip, clamped inside the viewport: the chip wraps to
  // the LEFT of the header on narrow windows, where a plain `right: 0` panel
  // ran ~320px off-screen.
  const { anchorRef, panelRef, style: panelStyle } = useAnchoredPanel<HTMLButtonElement, HTMLDivElement>(open, { align: 'end' })

  const load = useCallback(async (pinnacle: boolean, signal: AbortSignal) => {
    try {
      const res = await fetch(`/api/integrity${pinnacle ? '?check_pinnacle=true' : ''}`, { signal })
      if (!res.ok) throw new Error(String(res.status))
      setData((await res.json()) as Integrity)
      setFailed(false)
    } catch {
      if (signal.aborted) return
      setFailed(true)
    }
    setNow(Date.now())
  }, [])

  // Visibility-aware poll (as in useDashboard): each request can cost the server
  // a full sweep, so there is no timer while the tab is hidden. `sync` refreshes
  // only when it (re)starts the timer, so focus + visibilitychange together send
  // one request. Toggling the probe re-runs the effect: it aborts the pending
  // request and starts with a fresh `inFlight`, so the probe is never skipped.
  useEffect(() => {
    const ctl = new AbortController()
    let timer: number | null = null
    let inFlight = false
    const refresh = () => {
      if (inFlight) return
      inFlight = true
      void load(withPinnacle, ctl.signal).finally(() => { inFlight = false })
    }
    const stop = () => { if (timer !== null) { window.clearInterval(timer); timer = null } }
    const sync = () => {
      if (document.hidden) { stop() }
      else if (timer === null) { timer = window.setInterval(refresh, REFRESH_MS); refresh() }
    }
    sync()
    document.addEventListener('visibilitychange', sync)
    window.addEventListener('focus', sync)
    return () => {
      ctl.abort()
      stop()
      document.removeEventListener('visibilitychange', sync)
      window.removeEventListener('focus', sync)
    }
  }, [load, withPinnacle])

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node
      // The panel is portalled to <body>, so it is not inside `root`.
      if (root.current?.contains(t) || panelRef.current?.contains(t)) return
      setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, panelRef])

  const problems = (data?.checks ?? [])
    .filter((c) => PROBLEM.has(c.severity))
    .sort((a, b) => RANK[a.severity] - RANK[b.severity])
  const crashed = data?.failed ?? []
  const visible = problems.length > 0 || crashed.length > 0

  // A chip that disappears (everything recovered) must not pop back open later.
  // Also drop the opt-in Pinnacle probe: with the chip gone it could not be unticked.
  useEffect(() => { if (!visible) { setOpen(false); setWithPinnacle(false) } }, [visible])

  if (!data || !visible) return null

  const nCrit = problems.filter((c) => c.severity === 'critical').length
  const nWarn = problems.length - nCrit
  const level = nCrit > 0 ? 'red' : 'amber'
  const label = [
    nCrit > 0 ? `${nCrit} critical` : '',
    nWarn > 0 ? `${nWarn} warning${nWarn === 1 ? '' : 's'}` : '',
    crashed.length > 0 ? `${crashed.length} crashed` : '',
  ].filter(Boolean).join(' · ')
  const nOk = data.checks.length - problems.length

  return (
    <div className="health-chip" ref={root}>
      <button
        ref={anchorRef}
        type="button"
        className={`health-btn ${level}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        title="System integrity"
        onClick={() => { setOpen((o) => !o); setNow(Date.now()) }}
      >
        <span className="health-dot" aria-hidden="true" />
        {label}
      </button>
      {open && createPortal(
        <div ref={panelRef} style={panelStyle} className="health-panel" role="dialog" aria-label="Integrity checks">
          <div className="health-head">
            <strong>Integrity</strong>
            <span className="health-age">
              checked {ago(data.generated_at, now)}
            </span>
          </div>
          {failed && <div className="health-err">Integrity endpoint unavailable — showing last result.</div>}
          <label className="health-opt">
            <input type="checkbox" checked={withPinnacle} onChange={(e) => setWithPinnacle(e.target.checked)} />
            Probe Pinnacle (live request)
          </label>
          <ul className="health-list">
            {problems.map((c) => (
              <li key={c.check} className="health-row">
                <div className="health-row-top">
                  <span className={`health-sev ${c.severity}`}>{c.severity}</span>
                  <span className="health-check">{c.check}</span>
                </div>
                {c.issues.filter((i) => PROBLEM.has(i.severity)).map((i, k) => (
                  <div key={k} className="health-msg">{i.detail}</div>
                ))}
              </li>
            ))}
          </ul>
          {crashed.length > 0 && (
            <div className="health-err">Crashed checks: {crashed.join(', ')}</div>
          )}
          {nOk > 0 && <div className="health-ok">{nOk} other check{nOk === 1 ? '' : 's'} OK</div>}
        </div>,
        // Portal: an ancestor with a transform/overflow would otherwise offset or clip the panel.
        document.body,
      )}
    </div>
  )
}
