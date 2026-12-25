import { useEffect, useState } from 'react'

// NFL maker-pilot checkpoint readout (evmax/ev/maker_pilot.py). Lives on the
// Board page: it is a promotion gate, not something you act on while betting.

interface PilotReadout {
  sector: string
  enabled: boolean
  checkpoint_games: number
  gate_games: number
  candidates_resolved: number
  candidates_filled: number
  fill_rate: number | null
  games: number
  mean_net_pp: number | null
  z: number | null
  frac_positive: number | null
  verdict: string
  action: string
}

export function MakerPilotCard() {
  const [r, setR] = useState<PilotReadout | null>(null)
  useEffect(() => {
    fetch('/api/maker-pilot').then(res => (res.ok ? res.json() : null)).then(setR).catch(() => setR(null))
  }, [])
  if (!r || (!r.enabled && r.games === 0)) return null
  const pct = (x: number | null) => (x == null ? '—' : `${(x * 100).toFixed(0)}%`)
  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Maker pilot · {r.sector.toUpperCase()}</h2>
        <span className={`badge ${r.verdict === 'STOP' ? 'warn' : ''}`} title={r.action}>{r.verdict}</span>
      </div>
      <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', fontSize: 12.5 }}>
        <span>Filled games <strong>{r.games}</strong> of {r.checkpoint_games} (checkpoint) · {r.gate_games} (gate)</span>
        <span>Net CLV per game after the maker fee{' '}
          <strong className={r.mean_net_pp != null && r.mean_net_pp < 0 ? 'red' : 'green'}>
            {r.mean_net_pp == null ? '—' : `${r.mean_net_pp >= 0 ? '+' : ''}${r.mean_net_pp.toFixed(2)}pp`}
          </strong>
          {r.z != null && <span className="muted"> (z {r.z.toFixed(2)})</span>}
        </span>
        <span>Rows positive <strong>{pct(r.frac_positive)}</strong> (need 55%)</span>
        <span>Fill rate <strong>{pct(r.fill_rate)}</strong> <span className="muted">({r.candidates_filled}/{r.candidates_resolved} resolved)</span></span>
      </div>
      <div className="muted" style={{ marginTop: 8, fontSize: 12 }}>{r.action}</div>
    </div>
  )
}
