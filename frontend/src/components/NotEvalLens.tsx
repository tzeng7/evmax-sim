/** Caption: these figures are a dashboard view; Eval holds the reportable numbers. */
export function NotEvalLens({ onOpenEval }: { onOpenEval?: () => void }) {
  return (
    <p className="muted" style={{ fontSize: 12, margin: '6px 0 12px' }}>
      Report ROI, CLV and Brier from{' '}
      {onOpenEval ? (
        <a href="#eval" onClick={e => { e.preventDefault(); onOpenEval() }}>Eval</a>
      ) : 'Eval'}
      , not from these figures.
    </p>
  )
}
