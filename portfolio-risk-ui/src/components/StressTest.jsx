import { useEffect, useState } from 'react'
import axios from 'axios'
import { errorMessage } from '../lib/errorMessage'
import { isRateLimitError } from '../lib/rateLimit'
import { EMPTY, fmtDate, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, isNum } from '../lib/format'
import BusyNotice from './BusyNotice'
import InsightBox from './InsightBox'
import MetricCard, { MetricCardSkeleton, MetricRow } from './MetricCard'
import MetricTooltip from './MetricTooltip'
import ScrollX from './ScrollX'

// The backend's catch-all message for an unexpected server error (api.py's
// GENERIC_ERROR_DETAIL), swapped for something the reader can act on.
const GENERIC_BACKEND_ERROR = 'Something went wrong processing your request. Please try again.'
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// The API sends each window as "2008-09-01 to 2009-03-31".
const fmtPeriod = text => String(text ?? '').replace(/\d{4}-\d{2}-\d{2}/g, fmtDate)
const recovery = days => (days == null ? 'Not yet' : `${fmtInt(days)} day${days === 1 ? '' : 's'}`)

function Cards({ scenarios, portfolioValue }) {
  return (
    <MetricRow>
        {scenarios.map(s => {
          const ret = s.portfolio_return
          const dollars = isNum(ret) && isNum(portfolioValue) ? portfolioValue * ret : null
          return (
            <MetricCard
              key={s.name}
              label={s.name}
              value={fmtPct(ret)}
              tone={ret < 0 ? 'bad' : 'neutral'}
              title={isNum(dollars) ? fmtMoneyFull(dollars) : undefined}
              sub={isNum(ret) ? `${fmtMoney(dollars)} on ${fmtMoney(portfolioValue)}` : 'No price data for this window'}
            />
          )
        })}
    </MetricRow>
  )
}

// The three windows the backend replays, with stand-in figures. Every state that isn't the
// result lays its message over an invisible copy of this, so the card never changes size.
const GHOST = [
  { name: '2008 Financial Crisis', period: '2008-09-01 to 2009-03-31', portfolio_return: -0.42, worst_day: -0.089, recovery_days: 378 },
  { name: 'COVID Crash', period: '2020-02-01 to 2020-03-31', portfolio_return: -0.27, worst_day: -0.115, recovery_days: 118 },
  { name: '2022 Rate Shock', period: '2022-01-01 to 2022-12-31', portfolio_return: -0.33, worst_day: -0.049, recovery_days: 411 },
]

function Framed({ portfolioValue, children }) {
  return (
    <div className="state-frame">
      <div className="state-ghost stress-body" aria-hidden="true" inert="">
        <Cards scenarios={GHOST} portfolioValue={portfolioValue ?? 10000} />
        <Details scenarios={GHOST} />
      </div>
      <div className="state-over">{children}</div>
    </div>
  )
}

function Details({ scenarios }) {
  return (
    <ScrollX label="Stress test details">
      <table className="data-table">
        <thead>
          <tr><th>Scenario</th><th>Window</th><th className="num-col">Worst day</th><th className="num-col">Recovery</th></tr>
        </thead>
        <tbody>
          {scenarios.map(s => (
            <tr key={s.name}>
              <td>
                {s.name}
                {s.excluded_tickers?.length > 0 && <div className="data-table-note">Excludes {s.excluded_tickers.join(', ')}: no data then</div>}
              </td>
              <td className="num">{fmtPeriod(s.period)}</td>
              <td className="num num-col" style={s.worst_day < 0 ? { color: 'var(--loss)' } : undefined}>{fmtPct(s.worst_day)}</td>
              <td className="num num-col">{isNum(s.portfolio_return) ? recovery(s.recovery_days) : EMPTY}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollX>
  )
}

// Replays the portfolio through three crises (POST /api/stress-test): one
// card per scenario with the loss, then the details. Fetches for itself.
export default function StressTest({ tickers, weights, portfolioValue, onStressTestLoaded }) {
  const [scenarios, setScenarios] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [rateLimited, setRateLimited] = useState(false)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!tickers?.length) return
    setLoading(true)
    setError(null)
    setRateLimited(false)
    axios.post(`${API}/api/stress-test`, { tickers, weights, portfolio_value: portfolioValue })
      .then(res => {
        setScenarios(res.data.scenarios)
        // A copy for App.jsx, which the Full report PDF reads.
        onStressTestLoaded?.(res.data.scenarios)
      })
      .catch(e => {
        setRateLimited(isRateLimitError(e))
        const msg = errorMessage(e, 'The stress test could not be loaded.')
        setError(msg === GENERIC_BACKEND_ERROR ? 'The stress test could not be loaded. Refresh the page to try again.' : msg)
      })
      .finally(() => setLoading(false))
  }, [tickers.join(','), weights.join(','), attempt])

  let body
  if (loading) {
    body = (
      <div role="status" aria-label="Running the historical scenarios">
        <MetricRow>{[1, 2, 3].map(i => <MetricCardSkeleton key={i} />)}</MetricRow>
        <p className="state-note">Running the historical scenarios. This can take up to a minute.</p>
      </div>
    )
  } else if (error) {
    body = rateLimited ? <BusyNotice onRetry={() => setAttempt(a => a + 1)} /> : <div className="state-box">{error}</div>
  } else if (!scenarios) {
    body = <div className="state-box"><span className="num">{EMPTY}</span>Run the analysis to replay the crises.</div>
  } else if (!scenarios.length) {
    body = <div className="state-box"><span className="num">{EMPTY}</span>None of the crisis windows have price data for these holdings.</div>
  }
  body = body
    ? <Framed portfolioValue={portfolioValue}>{body}</Framed>
    : <div className="stress-body"><Cards scenarios={scenarios} portfolioValue={portfolioValue} /><Details scenarios={scenarios} /></div>

  return (
    <section className="card chart-card stress-card" aria-label="Stress test">
      <h2 className="heading"><MetricTooltip metricKey="stress_test">Stress test</MetricTooltip></h2>
      <InsightBox
        label="Why stress testing matters"
        text="Backtested returns show how your portfolio performs in normal conditions. Stress tests show what happens when markets panic: your exact weights, replayed through three real crises."
        priority="secondary"
      />
      {body}
    </section>
  )
}
