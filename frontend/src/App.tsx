import { useState, useEffect } from 'react'
import { useHashRoute, type Page } from './hooks/useHashRoute'
import { usePersistedState } from './hooks/usePersistedState'
import { useDashboard } from './hooks/useDashboard'
import { useToast } from './hooks/useToast'
import { KpiCards } from './components/KpiCards'
import { ProfitChart } from './components/ProfitChart'
import { ActionBar } from './components/ActionBar'
import { Plays } from './components/Plays'
import { Portfolio } from './components/Portfolio'
import { useRestingOrders } from './hooks/useRestingOrders'
import { SectorPerformance } from './components/SectorPerformance'
import { MetricsPage } from './components/MetricsPage'
import { PromotionBoard } from './components/PromotionBoard'
import { ProjectionsPage } from './components/ProjectionsPage'
import { EvalPage } from './components/EvalPage'
import { ArbPage } from './components/ArbPage'
import { PortfolioGrid } from './components/PortfolioGrid'
import { PortfolioDetail } from './components/PortfolioDetail'
import { ShortcutHelp } from './components/ShortcutHelp'
import { HealthChip } from './components/HealthChip'
import { Toast } from './components/Toast'
import { ActivityLog } from './components/ActivityLog'
import { ErrorBoundary } from './components/ErrorBoundary'
import './App.css'

function RefreshChip({ updatedAt, paused, onTogglePause, onRefresh }: {
  updatedAt: number | null; paused: boolean; onTogglePause: () => void; onRefresh: () => void
}) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [])
  const age = updatedAt === null ? null : Math.max(0, Math.round((Math.max(now, updatedAt) - updatedAt) / 1000))
  return (
    <span className="refresh-chip" data-testid="refresh-chip">
      <span className="muted">{age === null ? 'Loading…' : `Updated ${age}s ago`}{paused ? ' · paused' : ''}</span>
      <button className="btn btn-sm" onClick={onRefresh}>Refresh</button>
      <button className="btn btn-sm" onClick={onTogglePause} aria-pressed={paused}
        title={paused ? 'Resume auto-refresh' : 'Stop the dashboard refreshing itself'}>{paused ? 'Resume' : 'Pause'}</button>
    </span>
  )
}

const NAV: [Page['kind'], string][] = [
  ['dashboard', 'Dashboard'], ['metrics', 'Metrics'], ['board', 'Board'], ['eval', 'Eval'],
  ['arb', 'Arb'], ['projections', 'Projections'], ['portfolios', 'Portfolios'],
]

export default function App() {
  const [route, updateRoute] = useHashRoute()
  const { page, view } = route
  const setPage = (p: Page) => updateRoute({ page: p })
  const setView = (v: 'all' | 'placed') => updateRoute({ view: v })
  const dash = useDashboard(page.kind === 'dashboard')
  const resting = useRestingOrders(page.kind === 'dashboard')
  const refreshAll = () => { void dash.refresh(); void resting.refresh() }
  const { toast, activity, ...toastProps } = useToast()
  // Top-bar slot that ActionBar portals its Scan/Resolve verbs into, so the
  // primary actions sit with navigation rather than trailing the toolbar.
  const [actionsSlot, setActionsSlot] = useState<HTMLDivElement | null>(null)
  // Lifted to App so Plays can re-size stakes live when these change
  // without forcing a re-scan. ActionBar still owns the inputs.
  const [bankrollStr, setBankrollStr] = usePersistedState('bankroll', '250')
  const [kelly, setKelly] = usePersistedState('kelly', 0.5)
  const bankroll = Number(bankrollStr) || 0

  const summary = view === 'placed' ? dash.summaryPlaced : dash.summaryAll
  const loadingDash = dash.loading && page.kind === 'dashboard'

  return (
    <div className="app">
      <ShortcutHelp />
      <header className="topbar">
        <div className="topbar-bar">
          <div className="brand">
            <h1
              className="home-link"
              role="button"
              tabIndex={0}
              onClick={() => setPage({ kind: 'dashboard' })}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setPage({ kind: 'dashboard' }) } }}
            >evmax</h1>
          </div>
          <nav className="tabs nav-tabs" aria-label="Main">
            {NAV.map(([kind, label]) => {
              const on = page.kind === kind || (kind === 'portfolios' && page.kind === 'portfolio')
              return (
                <button key={kind} className={`tab ${on ? 'active' : ''}`} aria-current={on ? 'page' : undefined}
                  onClick={() => setPage({ kind } as Page)}>
                  {label}
                </button>
              )
            })}
          </nav>
          <div className="topbar-right">
            <HealthChip />
            <ActivityLog entries={activity} />
            {page.kind === 'dashboard' && (
              <>
                <RefreshChip updatedAt={dash.updatedAt} paused={dash.paused} onTogglePause={() => dash.setPaused(!dash.paused)} onRefresh={() => { void dash.refresh() }} />
                <div className="topbar-actions" ref={setActionsSlot} />
              </>
            )}
          </div>
        </div>
      </header>

      <div className="content">
      <ErrorBoundary>
        {/* The scan controls stay mounted while the dashboard data loads so the
            Scan / Resolve verbs in the top bar never flicker out. */}
        {page.kind === 'dashboard' && (
          <div className="scanbar">
            <ActionBar
              bankrollStr={bankrollStr}
              setBankrollStr={setBankrollStr}
              kelly={kelly}
              setKelly={setKelly}
              onScanComplete={dash.setScanResults}
              onResolve={dash.refresh}
              toast={toast}
              actionsSlot={actionsSlot}
            />
          </div>
        )}
        {loadingDash && <DashboardSkeleton />}
        {!loadingDash && page.kind === 'dashboard' && (
          <>
            {/* Workflow order, like an exchange: what to bet (Plays + ticket)
                -> what you hold or wait on (Portfolio) -> how it has gone. */}
            <Plays
              gaps={dash.scanGaps}
              openBets={dash.openBets}
              meta={dash.scanMeta}
              scanAt={dash.scanAt}
              bankroll={bankroll}
              kelly={kelly}
              scanKelly={dash.scanKelly}
              resting={resting.orders}
              toast={toast}
              onChanged={refreshAll}
            />

            <Portfolio
              placed={dash.placedBets}
              resting={resting.orders}
              settled={dash.recent}
              toast={toast}
              onChanged={refreshAll}
            />

            <div className="section-head">
              <h2>Performance</h2>
              <div className="segmented" role="group" aria-label="Performance scope">
                <button aria-pressed={view === 'all'} className={`seg ${view === 'all' ? 'active' : ''}`} onClick={() => setView('all')}
                  title="Every logged live play, sized at its scan-time Kelly stake">All scanned</button>
                <button aria-pressed={view === 'placed'} className={`seg ${view === 'placed' ? 'active' : ''}`} onClick={() => setView('placed')}
                  title="Only bets you logged, at your recorded fill">Placed only</button>
              </div>
            </div>
            <KpiCards summary={summary} onOpenEval={() => setPage({ kind: 'eval' })} />
            <ProfitChart seriesAll={dash.seriesAll} seriesPlaced={dash.seriesPlaced} view={view} />

            <SectorPerformance sectors={dash.sectors} />
          </>
        )}

        {page.kind === 'metrics' && <MetricsPage toast={toast} onOpenEval={() => setPage({ kind: 'eval' })} />}

        {page.kind === 'board' && <PromotionBoard toast={toast} />}

        {page.kind === 'eval' && <EvalPage toast={toast} />}

        {page.kind === 'arb' && <ArbPage toast={toast} />}

        {page.kind === 'projections' && <ProjectionsPage toast={toast} />}

        {page.kind === 'portfolios' && (
          <PortfolioGrid
            onSelect={(id) => setPage({ kind: 'portfolio', id })}
            toast={toast}
          />
        )}

        {page.kind === 'portfolio' && (
          <PortfolioDetail
            portfolioId={page.id}
            onBack={() => setPage({ kind: 'portfolios' })}
            toast={toast}
          />
        )}
      </ErrorBoundary>
      </div>

      <Toast {...toastProps} />
    </div>
  )
}

function DashboardSkeleton() {
  return (
    <>
      <div className="skeleton" style={{ height: 150, marginBottom: 18 }} />
      <div className="skeleton" style={{ height: 200, marginBottom: 18 }} />
      <div className="grid-kpi">
        {Array.from({ length: 6 }).map((_, i) => (
          <div key={i} className="skeleton" style={{ height: 74 }} />
        ))}
      </div>
      <div className="skeleton" style={{ height: 320 }} />
    </>
  )
}
