const TONES = { bad: 'loss', warning: 'caution' }

// label, value and sub can be text or nodes. tone 'good' and 'neutral' are both
// bone: only a loss or something to watch takes a colour. `small` is the
// secondary size. `title` is the full figure when `value` is shortened.
export default function MetricCard({ label, value, sub, tone = 'neutral', mono = true, small = false, title }) {
  return (
    <div className="metric">
      <div className="metric-inner">
        <div className="label label-line" title={typeof label === 'string' ? label : undefined}>{label}</div>
        <div
          className={`metric-value${small ? ' sm' : ''}`}
          data-tone={TONES[tone]}
          title={title}
          style={mono ? undefined : { fontFamily: 'var(--font-body)' }}
        >
          {value}
        </div>
        <div className="metric-sub" title={typeof sub === 'string' ? sub : undefined}>{sub}</div>
      </div>
    </div>
  )
}

// Same box as a loaded card, so nothing moves when the data arrives.
export function MetricCardSkeleton({ small = false }) {
  return (
    <div className="metric" aria-hidden="true">
      <div className="metric-inner">
        <div className="label"><span className="skeleton" style={{ width: '55%', height: '1.4em' }} /></div>
        <div className={`metric-value${small ? ' sm' : ''}`}><span className="skeleton" style={{ width: '70%', height: '1.2em' }} /></div>
        <div className="metric-sub"><span className="skeleton" style={{ width: '85%', height: '1.2em' }} /></div>
      </div>
    </div>
  )
}

// A row of metric cards with the layout from DESIGN.md (5, 3 + 2, 2 + 2 + 1).
export function MetricRow({ children }) {
  return (
    <div className="metric-row">
      <div className="metric-grid">{children}</div>
    </div>
  )
}
