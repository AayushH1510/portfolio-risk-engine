// States for data that comes with the slower full analysis (/api/analyse-full:
// Monte Carlo, efficient frontier, backtest) after the summary is already on
// screen. A tab keeps its loaded layout and fills each card with these
// (DESIGN.md, "Data that arrives later").
import BusyNotice from './BusyNotice'
import { ChartEmpty } from './ChartParts'
import { SpinnerIcon } from './Icons'

// name: what the tab shows, e.g. 'Monte Carlo'.
// Returns the sentence for a full-width spot, a short sub-line for a metric
// card, and the body for a chart box.
export function heavyPending(name, { heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }) {
  const text = heavyLoading
    ? `Full analysis loading. ${name} appears here when it finishes.`
    : `${name} is not available for this run.`
  const short = heavyLoading ? 'Full analysis loading' : 'Not available for this run'
  const body = heavyError && !heavyLoading
    ? (heavyRateLimited ? <BusyNotice onRetry={onRetryHeavy} /> : <ChartEmpty>{heavyError}</ChartEmpty>)
    : <ChartEmpty>{text}</ChartEmpty>
  return { text, short, body }
}

// A card note that changes with the state but not the card's height: every
// version sits in the same grid cell and the card takes the tallest.
export function NoteSwap({ notes, show }) {
  return (
    <div className="note-swap">
      {notes.map((n, i) => (
        <p key={i} className="card-note" aria-hidden={i !== show || undefined} style={i === show ? undefined : { visibility: 'hidden' }}>{n}</p>
      ))}
    </div>
  )
}

// The older whole-tab spinner, kept for tabs not yet rebuilt.
export default function HeavyTierPending({ label, error, rateLimited, onRetry }) {
  const frame = { display: 'grid', placeContent: 'center', justifyItems: 'center', gap: 8, height: '100%', padding: 24, textAlign: 'center' }

  if (error) {
    return (
      <div style={frame}>
        {rateLimited
          ? <div style={{ maxWidth: 420 }}><BusyNotice onRetry={onRetry} /></div>
          : <div role="alert" style={{ maxWidth: '52ch', fontSize: 13, color: 'var(--text-2)' }}>{error}</div>}
      </div>
    )
  }

  return (
    <div style={frame} role="status">
      <SpinnerIcon size={24} stroke={1.5} style={{ color: 'var(--text-3)', marginBottom: 8 }} />
      <div style={{ fontSize: 14, color: 'var(--text-1)' }}>{label}</div>
      <div style={{ maxWidth: '46ch', fontSize: 12, color: 'var(--text-3)' }}>
        Running the full simulation, this can take up to a minute. Taking longer? A quick refresh usually does the trick.
      </div>
    </div>
  )
}
