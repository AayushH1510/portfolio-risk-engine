import { ArrowIcon } from './Icons'

// A ticker that opens the stock drawer. stopPropagation because some of these
// sit in rows that have their own click.
export default function TickerLink({ ticker, onClick }) {
  return (
    <button
      type="button"
      className="ticker-link"
      title={`View ${ticker} details`}
      onClick={e => { e.stopPropagation(); onClick?.(ticker) }}
    >
      <span className="label-line">{ticker}</span>
      <ArrowIcon size={10} />
    </button>
  )
}
