import { useEffect, useRef, useState } from 'react'
import type { ScanGap } from '../lib/types'

// Models chip + anchored popover: which models fed a play's fair value.
export function ModelsPopover({ g }: { g: ScanGap }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false) }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const d = g.model_diagnostics
  const fired = Object.entries(d?.fired ?? {})
  const gated = Object.entries(d?.gated ?? {})
  const missing = d?.missing ?? []
  const total = fired.length + gated.length + missing.length
  if (!g.sharp_only && total === 0) return null

  const tone = g.sharp_only ? 'warn' : fired.length === total ? 'ok' : 'mix'
  const label = g.sharp_only ? 'Sharp only' : `Models ${fired.length}/${total}`
  return (
    <span className="pop" ref={ref}>
      <button type="button" className={`chip chip-btn chip-${tone}`} aria-expanded={open} aria-haspopup="dialog"
        onClick={e => { e.stopPropagation(); setOpen(o => !o) }}>
        <span className="chip-dot" />{label}<span className="chip-caret">▾</span>
      </button>
      {open && (
        <div className="pop-panel" role="dialog" aria-label="Model diagnostics">
          <div className="pop-head">Blend inputs</div>
          <div className="pop-sources">{g.model_sources || 'no sources'}</div>
          {g.sharp_only && (
            <div className="pop-note">No model fired — this price is the Pinnacle line, so any edge is venue lag, not model signal.</div>
          )}
          <ul className="pop-list">
            {fired.map(([m, v]) => (
              <li key={m} className="pop-row ok">
                <span className="pop-ico">✓</span><span className="pop-name">{m}</span>
                <span className="pop-detail">{v.conf != null ? `conf ${v.conf}` : 'fired'}</span>
              </li>
            ))}
            {gated.map(([m, v]) => (
              <li key={m} className="pop-row warn">
                <span className="pop-ico">!</span><span className="pop-name">{m}</span>
                <span className="pop-detail">{v.note ? `gated · ${v.note}` : 'gated'}</span>
              </li>
            ))}
            {missing.map(m => (
              <li key={m} className="pop-row bad">
                <span className="pop-ico">✕</span><span className="pop-name">{m}</span>
                <span className="pop-detail">missing</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </span>
  )
}
