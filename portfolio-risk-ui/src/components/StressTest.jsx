import { useEffect, useState } from 'react'
import axios from 'axios'
import { errorMessage } from '../lib/errorMessage'
import { busyFromError } from '../lib/rateLimit'
import { EMPTY } from '../lib/format'
import BusyNotice from './BusyNotice'
import InsightBox from './InsightBox'
import { MetricCardSkeleton, MetricRow } from './MetricCard'
import MetricTooltip from './MetricTooltip'
import { StressCards, StressDetails } from './StressResults'

// The backend's catch-all message for an unexpected server error (api.py's
// GENERIC_ERROR_DETAIL), swapped for something the reader can act on.
const GENERIC_BACKEND_ERROR = 'Something went wrong processing your request. Please try again.'
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// The three windows the backend replays, with stand-in figures. Every state that isn't the
// result lays its message over an invisible copy of this, so the card never changes size.
const GHOST = [
  { name: '2008 Financial Crisis', period: '2007-10-01 to 2009-03-31', max_drawdown: -0.57, peak_date: '2007-12-26', trough_date: '2008-11-20', worst_day: -0.089, recovery_days: 378 },
  { name: 'COVID Crash', period: '2020-02-01 to 2020-03-31', max_drawdown: -0.27, peak_date: '2020-02-19', trough_date: '2020-03-23', worst_day: -0.115, recovery_days: 118 },
  { name: '2022 Rate Shock', period: '2022-01-01 to 2022-12-31', max_drawdown: -0.33, peak_date: '2022-01-03', trough_date: '2022-11-03', worst_day: -0.049, recovery_days: 411 },
]

function Framed({ portfolioValue, children }) {
  return (
    <div className="state-frame">
      <div className="state-ghost stress-body" aria-hidden="true" inert="">
        <StressCards scenarios={GHOST} portfolioValue={portfolioValue ?? 10000} />
        <StressDetails scenarios={GHOST} />
      </div>
      <div className="state-over">{children}</div>
    </div>
  )
}

// Replays the portfolio through three crises (POST /api/stress-test): one
// card per scenario with the loss, then the details. Fetches for itself.
export default function StressTest({ tickers, weights, portfolioValue, onStressTestLoaded }) {
  const [scenarios, setScenarios] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [rateLimited, setRateLimited] = useState(null)   // busyInfo in lib/rateLimit.js
  const [attempt, setAttempt] = useState({ auto: false })

  useEffect(() => {
    if (!tickers?.length) return
    setLoading(true)
    setError(null)
    setRateLimited(null)
    axios.post(`${API}/api/stress-test`, { tickers, weights, portfolio_value: portfolioValue })
      .then(res => {
        setScenarios(res.data.scenarios)
        // A copy for App.jsx, which the Full report PDF reads.
        onStressTestLoaded?.(res.data.scenarios)
      })
      .catch(e => {
        setRateLimited(busyFromError(e, attempt.auto))
        const msg = errorMessage(e, 'The stress test could not be loaded.')
        setError(msg === GENERIC_BACKEND_ERROR ? 'The stress test could not be loaded. Refresh the page to try again.' : msg)
      })
      .finally(() => setLoading(false))
  }, [tickers.join(','), weights.join(','), attempt])

  let body
  if (loading) {
    body = (
      <div role="status" aria-label="Running the historical scenarios"><Pending /></div>
    )
  } else if (error) {
    body = rateLimited ? <BusyNotice busy={rateLimited} onRetry={auto => setAttempt({ auto })} /> : <div className="state-box">{error}</div>
  } else if (!scenarios) {
    body = <div className="state-box"><span className="num">{EMPTY}</span>Run the analysis to replay the crises.</div>
  } else if (!scenarios.length) {
    body = <div className="state-box"><span className="num">{EMPTY}</span>None of the crisis windows have price data for these holdings.</div>
  }
  body = body
    ? <Framed portfolioValue={portfolioValue}>{body}</Framed>
    : <div className="stress-body"><StressCards scenarios={scenarios} portfolioValue={portfolioValue} /><StressDetails scenarios={scenarios} /></div>

  return <Card>{body}</Card>
}

// The card before the analysis is back, the same as while the scenarios run.
export function StressTestSkeleton() {
  return <Card><Framed><Pending /></Framed></Card>
}

function Pending() {
  return (
    <>
      <MetricRow>{GHOST.map(s => <MetricCardSkeleton key={s.name} label={s.name} />)}</MetricRow>
      <p className="state-note">Running the historical scenarios. This can take up to a minute.</p>
    </>
  )
}

// The results come first, so they are on screen without scrolling.
function Card({ children }) {
  return (
    <section className="card chart-card stress-card" aria-label="Stress test">
      <h2 className="heading"><MetricTooltip metricKey="stress_test">Stress test</MetricTooltip></h2>
      {children}
      <InsightBox
        label="Why stress testing matters"
        text="Backtested returns show how your portfolio performs in normal conditions. Stress tests show what happens when markets panic: your exact weights, replayed through three real crises."
        priority="secondary"
      />
    </section>
  )
}
