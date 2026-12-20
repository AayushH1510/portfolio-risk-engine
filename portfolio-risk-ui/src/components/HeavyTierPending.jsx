// Scoped loading/error state for a tab whose data comes from the background
// /api/analyse-full call, not the fast /api/analyse-summary response the
// Dashboard renders from immediately. Used by MonteCarlo, Frontier, and
// Backtest — each still renders instantly once heavy data arrives, no
// manual refresh needed, since it's just a normal prop update from
// useAnalysis once setData(fullResponse) runs.
import BusyNotice from './BusyNotice'
import { SpinnerIcon } from './Icons'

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
