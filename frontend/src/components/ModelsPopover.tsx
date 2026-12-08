import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useAnchoredPanel } from '../lib/anchoredPanel'
import type { ScanGap } from '../lib/types'

// Models chip + anchored popover: which models fed a play's fair value.
export function ModelsPopover({ g }: { g: ScanGap }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLSpanElement>(null)
  // Fixed, viewport-clamped and portalled to <body>: the absolute panel ran
  // off the bottom of the window, and the play card clipped it.
  const { anchorRef, panelRef, style } = useAnchoredPanel<HTMLButtonElement, HTMLDivElement>(open, { align: 'start' })
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node
      if (ref.current?.contains(t) || panelRef.current?.contains(t)) return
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
      <button ref={anchorRef} type="button" className={`chip chip-btn chip-${tone}`} aria-expanded={open} aria-haspopup="dialog"
        onClick={e => { e.stopPropagation(); setOpen(o => !o) }}>
        <span className="chip-dot" />{label}<span className="chip-caret">▾</span>
      </button>
      {open && createPortal(
        <div ref={panelRef} style={style} className="pop-panel" role="dialog" aria-label="Model diagnostics">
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
        </div>,
        document.body,
      )}
    </span>
  )
}
