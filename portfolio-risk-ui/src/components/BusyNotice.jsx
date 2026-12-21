// Shown in place of the raw message when the market-data provider's rate
// limit has been hit (see lib/rateLimit.js). "Try again" calls onRetry, which
// re-runs the same request; nothing retries on its own, so a busy provider
// isn't hit again at the moment it's least able to take it.
export default function BusyNotice({ onRetry }) {
  return (
    <div role="status" className="insight" data-tone="caution" style={{ textAlign: 'left' }}>
      <div style={{ fontSize: 14, color: 'var(--text-1)' }}>Varense is busy right now.</div>
      <div className="insight-body">
        Lots of people are running analyses at the moment. Please try again in a minute.
      </div>
      <button type="button" className="btn-outline" style={{ marginTop: 12 }} onClick={onRetry}>Try again</button>
    </div>
  )
}
