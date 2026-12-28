// States for data that comes with the slower full analysis (/api/analyse-full:
// Monte Carlo, efficient frontier, backtest) after the summary is already on
// screen. A tab keeps its loaded layout and fills each card with these
// (DESIGN.md, "Data that arrives later").
import BusyNotice from './BusyNotice'
import { ChartEmpty } from './ChartParts'

// name: what the tab shows, e.g. 'Monte Carlo'.
// Returns the sentence for a full-width spot, a short sub-line for a metric
// card, and the body for a chart box.
export function heavyPending(name, { heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }) {
  const text = heavyLoading
    ? `Full analysis loading. ${name} appears here when it finishes.`
    : `${name} is not available for this run.`
  const short = heavyLoading ? 'Full analysis loading' : 'Not available for this run'
  const body = heavyError && !heavyLoading
    ? (heavyRateLimited ? <BusyNotice busy={heavyRateLimited} onRetry={onRetryHeavy} /> : <ChartEmpty>{heavyError}</ChartEmpty>)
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
