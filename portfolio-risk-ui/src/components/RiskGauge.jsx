import { EMPTY, fmtPct, fmtScore, isNum } from '../lib/format'
import MetricTooltip from './MetricTooltip'

function computeRiskScore(vol, drawdown, varPct) {
  const volScore = Math.min((vol / 0.40) * 100, 100)
  const ddScore  = Math.min((Math.abs(drawdown) / 0.60) * 100, 100)
  const varScore = Math.min((Math.abs(varPct) / 0.05) * 100, 100)
  return Math.round(volScore * 0.4 + ddScore * 0.35 + varScore * 0.25)
}

const riskLabel = score =>
  score < 25 ? 'Low' : score < 50 ? 'Moderate' : score < 75 ? 'Elevated' : 'High'

// Four arcs, low to high, meeting at scores 25, 50 and 75 with a small gap.
const ARCS = [
  { d: 'M20 98.7A80 80 0 0 1 41.7 45.2',   stroke: 'rgb(246 241 234 / 0.22)' },
  { d: 'M45.2 41.7A80 80 0 0 1 97.5 20',   stroke: 'rgb(246 241 234 / 0.38)' },
  { d: 'M102.5 20A80 80 0 0 1 154.8 41.7', stroke: 'var(--caution)' },
  { d: 'M158.3 45.2A80 80 0 0 1 180 98.7', stroke: 'var(--loss)' },
]
const NEEDLE = 62

export default function RiskGauge({ vol, drawdown, varPct }) {
  const known = [vol, drawdown, varPct].every(isNum)
  const score = known ? computeRiskScore(vol, drawdown, varPct) : null
  const verdict = known ? riskLabel(score) : EMPTY
  const angle = Math.PI * (1 - (score ?? 0) / 100)

  return (
    <div className="card gauge">
      <div className="label label-line"><MetricTooltip metricKey="risk_gauge">Risk level</MetricTooltip></div>
      <svg viewBox="0 10 200 96" role="img" aria-label={known ? `Risk gauge: ${verdict}, ${fmtScore(score)}` : 'Risk gauge: no reading'} fill="none">
        {ARCS.map(a => <path key={a.d} d={a.d} stroke={a.stroke} strokeWidth="10" />)}
        {known && <path d={`M100 100L${100 + NEEDLE * Math.cos(angle)} ${100 - NEEDLE * Math.sin(angle)}`} stroke="var(--text-1)" strokeWidth="2" />}
        <rect x="96" y="96" width="8" height="8" fill="var(--text-1)" />
      </svg>
      <div className="gauge-verdict">
        <div className="verdict">{verdict}</div>
        <div className="num">
          {known ? `${fmtScore(score)} · vol ${fmtPct(vol)}` : 'Not enough data for a reading'}
        </div>
      </div>
    </div>
  )
}
