import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import MetricCard, { MetricRow } from '../components/MetricCard'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import FrontierChart from '../components/FrontierChart'
import ScrollX from '../components/ScrollX'
import TickerLink from '../components/TickerLink'
import { NoteSwap, heavyPending } from '../components/HeavyTierPending'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { EMPTY, fmtInt, fmtPct, fmtRatio, isNum } from '../lib/format'
import { RAMP_CSS, frontierInsight, weightRows } from '../lib/frontier'

const pct0 = v => fmtPct(v, { digits: 0 })

function WeightCell({ value, index, pending }) {
  return (
    <td className="num num-col">
      <span className="weight-cell">
        {pending || !isNum(value) ? EMPTY : pct0(value)}
        <span className="weight-bar" style={{ '--w': `${pending || !isNum(value) ? 0 : Math.max(0, Math.min(1, value)) * 100}%`, color: `var(--holding-${(index % 5) + 1})` }} />
      </span>
    </td>
  )
}

function WeightsTable({ rows, pending, onTickerClick }) {
  return (
    <ScrollX label="Weights by holding">
      <table className="data-table weights-table">
        <thead>
          <tr>
            <th>Holding</th>
            <th className="num-col">Yours</th>
            <th className="num-col">Best Sharpe</th>
            <th className="num-col">Change</th>
            <th className="num-col">Lowest risk</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.ticker}>
              <td>
                <span className="holding-name">
                  <span className="marker" style={{ color: `var(--holding-${(i % 5) + 1})` }} />
                  {onTickerClick ? <TickerLink ticker={r.ticker} onClick={onTickerClick} /> : r.ticker}
                </span>
              </td>
              <WeightCell value={r.yours} index={i} />
              <WeightCell value={r.optimal} index={i} pending={pending} />
              <td className="num num-col">{pending || !isNum(r.change) ? EMPTY : fmtPct(r.change, { digits: 0, signed: true })}</td>
              <WeightCell value={r.minVar} index={i} pending={pending} />
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollX>
  )
}

export default function Frontier({ data, run, tickers, weights, onTickerClick, heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }) {
  const ef = data?.efficient_frontier
  const hasFrontier = !!(ef?.vols?.length && ef?.returns?.length && ef?.sharpes?.length)

  // Full screen holds only while there is a frontier to show.
  const [expandRequested, setExpandRequested] = useState(false)
  const expanded = expandRequested && hasFrontier
  useEffect(() => { if (!hasFrontier) setExpandRequested(false) }, [hasFrontier])
  const chartCardRef = useRef(null)
  useOverlay(expanded, chartCardRef, useCallback(() => setExpandRequested(false), []))

  if (!data) return null

  // The weights this analysis ran with, not whatever the sidebar says now.
  const runTickers = run?.tickers ?? tickers ?? []
  const runWeights = run?.weights ?? weights ?? []
  const you = { vol: data.annualised_volatility, ret: data.annualised_return, sharpe: data.sharpe_ratio }
  const best = hasFrontier ? { sharpe: ef.max_sharpe_sharpe, vol: ef.max_sharpe_vol, ret: ef.max_sharpe_return } : null
  const minVar = hasFrontier ? { vol: ef.min_vol_vol, ret: ef.min_vol_return } : null
  const rows = weightRows(runTickers, runWeights, ef?.max_sharpe_weights, ef?.min_vol_weights)
  const n = ef?.vols?.length

  const pending = heavyPending('The efficient frontier', { heavyLoading, heavyError, heavyRateLimited, onRetryHeavy })
  const insight = hasFrontier ? frontierInsight({ yourSharpe: you.sharpe, yourVol: you.vol, best, minVar, rows, n }) : { tone: 'neutral', text: pending.text }

  const loss = v => (isNum(v) && v < 0 ? 'bad' : 'neutral')
  const cards = [
    { key: 'sharpe_ratio', label: 'Your Sharpe', value: fmtRatio(you.sharpe), tone: loss(you.sharpe), sub: `${fmtPct(you.ret)} return at ${fmtPct(you.vol)} risk`, ready: true },
    { key: 'best_sharpe', label: 'Best Sharpe', value: fmtRatio(best?.sharpe), tone: loss(best?.sharpe), sub: `${fmtPct(best?.ret)} return at ${fmtPct(best?.vol)} risk` },
    { key: 'lowest_risk', label: 'Lowest risk', value: fmtPct(minVar?.vol), sub: `Returning ${fmtPct(minVar?.ret)} a year` },
    { key: 'mixes', label: 'Mixes simulated', value: fmtInt(n), sub: 'Random long-only weights' },
  ]

  const chartCard = (
    <section
      ref={chartCardRef}
      className={`card chart-card frontier-card${expanded ? ' chart-fullscreen-expanded' : ''}`}
      aria-label="Risk and return"
    >
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">Risk and return</h2>
          {/* Always there, disabled until there is a chart, so the head keeps its size. */}
          {(
            <button
              type="button"
              className="chart-expand-btn"
              disabled={!hasFrontier}
              onClick={() => setExpandRequested(v => !v)}
              aria-label={expanded ? 'Close full screen chart' : 'Show chart full screen'}
            >
              {expanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
            </button>
          )}
        </div>
        <div className="legend">
          <span className="legend-item"><span className="legend-band" style={{ width: 40, background: RAMP_CSS }} />Low to high Sharpe</span>
          <span className="legend-item"><span className="legend-line" style={{ color: 'rgb(246 241 234 / 0.75)' }} />Efficient boundary</span>
          <span className="legend-item"><span className="marker marker--lg" style={{ color: 'var(--caution)' }} />Your mix</span>
          <span className="legend-item"><span className="marker marker--lg" style={{ color: 'var(--text-1)' }} />Best Sharpe</span>
          <span className="legend-item"><span className="marker marker--lg marker--outline" style={{ color: 'var(--text-1)' }} />Lowest risk</span>
        </div>
      </div>
      <div className="chart-box chart-box--tall">
        {hasFrontier ? <div className="chart-fill"><FrontierChart ef={ef} you={you} /></div> : pending.body}
      </div>
    </section>
  )

  return (
    <div className="tab-page tab-scroll-root">
      <InsightBox
        label="Why the mix matters"
        priority="primary"
        text="You picked the holdings. This shows whether you picked the right mix of them. Each dot is one random mix of the same holdings over the same period; the line along the top is the best return available at each level of risk."
      />

      <MetricRow>
        {cards.map(c => (
          <MetricCard
            key={c.key}
            label={<MetricTooltip metricKey={c.key}>{c.label}</MetricTooltip>}
            value={hasFrontier || c.ready ? c.value : EMPTY}
            tone={hasFrontier || c.ready ? c.tone : 'neutral'}
            sub={hasFrontier || c.ready ? c.sub : pending.short}
          />
        ))}
      </MetricRow>

      <InsightBox label="What this means" tone={insight.tone} text={insight.text} reserve={!hasFrontier && heavyLoading ? 270 : 0} />

      {expanded ? createPortal(chartCard, document.body) : chartCard}

      <section className="card chart-card" aria-label="Weights by holding">
        <h2 className="heading">Weights by holding</h2>
        <WeightsTable rows={rows} pending={!hasFrontier} onTickerClick={onTickerClick} />
        <NoteSwap
          show={hasFrontier ? 0 : 1}
          notes={['Change is the move from your weight to the best-Sharpe weight, in percentage points.', pending.text]}
        />
      </section>
    </div>
  )
}
