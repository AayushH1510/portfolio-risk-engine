// The stress test's loaded state: one card per crisis, then the details table.
// Takes the scenarios from POST /api/stress-test and fetches nothing, so the
// landing page's preview uses it too.
import { EMPTY, fmtDate, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, isNum } from '../lib/format'
import { NO_COVERAGE, excludedNote } from '../lib/stress'
import MetricCard, { MetricRow } from './MetricCard'
import ScrollX from './ScrollX'

// The API sends each window as "2007-10-01 to 2009-03-31".
const fmtPeriod = text => String(text ?? '').replace(/\d{4}-\d{2}-\d{2}/g, fmtDate)
const fell = s => (s.peak_date && s.max_drawdown < 0 ? `${fmtDate(s.peak_date)} to ${fmtDate(s.trough_date)}` : EMPTY)
const recovery = days => (days == null ? 'Not yet' : `${fmtInt(days)} day${days === 1 ? '' : 's'}`)

export function StressCards({ scenarios, portfolioValue }) {
  return (
    <MetricRow>
        {scenarios.map(s => {
          const loss = s.max_drawdown
          const dollars = isNum(loss) && isNum(portfolioValue) ? portfolioValue * loss : null
          return (
            <MetricCard
              key={s.name}
              label={s.name}
              value={fmtPct(loss)}
              tone={loss < 0 ? 'bad' : 'neutral'}
              title={isNum(dollars) ? fmtMoneyFull(dollars) : undefined}
              sub={isNum(loss) ? `${fmtMoney(dollars)}, peak to trough` : NO_COVERAGE}
            />
          )
        })}
    </MetricRow>
  )
}

export function StressDetails({ scenarios }) {
  return (
    <div>
      <ScrollX label="Stress test details">
        <table className="data-table">
          <thead>
            <tr><th>Scenario</th><th>Peak to trough</th><th className="num-col">Worst day</th><th className="num-col">Recovery</th></tr>
          </thead>
          <tbody>
            {scenarios.map(s => (
              <tr key={s.name}>
                <td>
                  {s.name}
                  <div className="data-table-note num">{fmtPeriod(s.period)}</div>
                  {excludedNote(s) && <div className="data-table-note stress-excluded">{excludedNote(s)}</div>}
                </td>
                <td className="num">{fell(s)}</td>
                <td className="num num-col" style={s.worst_day < 0 ? { color: 'var(--loss)' } : undefined}>{fmtPct(s.worst_day)}</td>
                <td className="num num-col">{isNum(s.max_drawdown) ? recovery(s.recovery_days) : EMPTY}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollX>
      <p className="state-note">
        Each loss is the worst fall from a peak to a low inside the window. Recovery is trading days from that low back to the same peak.
      </p>
    </div>
  )
}
