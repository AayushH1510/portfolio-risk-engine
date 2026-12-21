// The stress test's loaded state: one card per crisis, then the details table.
// Takes the scenarios from POST /api/stress-test and fetches nothing, so the
// landing page's preview uses it too.
import { EMPTY, fmtDate, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, isNum } from '../lib/format'
import MetricCard, { MetricRow } from './MetricCard'
import ScrollX from './ScrollX'

// The API sends each window as "2008-09-01 to 2009-03-31".
const fmtPeriod = text => String(text ?? '').replace(/\d{4}-\d{2}-\d{2}/g, fmtDate)
const recovery = days => (days == null ? 'Not yet' : `${fmtInt(days)} day${days === 1 ? '' : 's'}`)

export function StressCards({ scenarios, portfolioValue }) {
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

export function StressDetails({ scenarios }) {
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
