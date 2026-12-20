import { useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  CartesianGrid, LineChart, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, ReferenceLine, Customized,
} from 'recharts'
import MetricCard from '../components/MetricCard'
import InsightBox from '../components/InsightBox'
import HeavyTierPending from '../components/HeavyTierPending'
import MetricTooltip from '../components/MetricTooltip'
import useOverlay from '../hooks/useOverlay'
import Segmented from '../components/Segmented'
import { ChartTooltip, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import { CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, drawIn, moneyAxis } from '../lib/chartTheme'
import { fmtInt, fmtMoney, fmtMoneyFull, fmtPct } from '../lib/format'

const SCENARIOS = [
  { value: 'bear', label: 'Bear', sub: '−10%/yr headwind' },
  { value: 'base', label: 'Base', sub: 'historical drift' },
  { value: 'bull', label: 'Bull', sub: '+10%/yr tailwind' },
]

function ScenarioToggle({ scenario, onChange }) {
  return (
    <div style={{ flexShrink: 0 }}>
      <Segmented label="Scenario" options={SCENARIOS} value={scenario} onChange={onChange} />
      <div style={{ marginTop: 6, fontSize: 11, color: 'var(--text-3)' }}>
        {SCENARIOS.find(s => s.value === scenario).label} case: {SCENARIOS.find(s => s.value === scenario).sub}
      </div>
    </div>
  )
}

// Canvas layer that draws the 1,000 faint grey paths
// Custom Recharts layer — renders sampled paths using the chart's own coordinate system
function SimulatedPaths({ allPaths, xAxisMap, yAxisMap }) {
  if (!allPaths || !xAxisMap || !yAxisMap) return null

  const xAxis = Object.values(xAxisMap)[0]
  const yAxis = Object.values(yAxisMap)[0]
  if (!xAxis || !yAxis) return null

  const { scale: xScale } = xAxis
  const { scale: yScale } = yAxis
  if (!xScale || !yScale) return null

  const nDays = allPaths[0]?.length - 1 || 252
  const step  = Math.max(1, Math.floor(allPaths.length / 150))

  const paths = allPaths
    .filter((_, i) => i % step === 0)
    .map((path, pi) => {
      const d = path.map((v, i) => {
        const x = xScale(i)
        const y = yScale(v)
        return `${i === 0 ? 'M' : 'L'}${x},${y}`
      }).join(' ')
      return <path key={pi} d={d} stroke="rgb(246 241 234 / 0.06)" strokeWidth="0.7" fill="none" />
    })

  return <g>{paths}</g>
}

export default function MonteCarlo({ data, heavyError, heavyRateLimited, onRetryHeavy }) {
  const [scenario, setScenario] = useState('base')
  // Same hooks-before-early-return placement as Backtest.jsx's/
  // RiskAnalysis.jsx's identical reasoning: `data` (and `data.monte_carlo`,
  // gated just below) genuinely toggles within one mounted instance of this
  // component, so the hooks that drive the fullscreen expand control have
  // to run every render regardless of which return path fires. Expand/
  // collapse is a plain request, not gated on viewport — the button is
  // shown at every width now (previously compact-viewport only).
  const [expandRequested, setExpandRequested] = useState(false)
  const isChartExpanded = expandRequested
  const chartCardRef = useRef(null)
  useOverlay(isChartExpanded, chartCardRef, () => setExpandRequested(false))

  if (!data) return null

  // Monte Carlo lives in the heavy tier — the summary response Dashboard
  // renders from doesn't include it yet, /api/analyse-full fills it in in
  // the background right after. Show a scoped state here instead of
  // crashing on the missing fields; this re-renders on its own the moment
  // useAnalysis's background call resolves and replaces `data`.
  if (!data.monte_carlo) {
    return <HeavyTierPending label="Loading Monte Carlo simulation..." error={heavyError} rateLimited={heavyRateLimited} onRetry={onRetryHeavy} />
  }

  const mc = data[`monte_carlo_${scenario}`] || data.monte_carlo
  const {
    percentile_5: p5, percentile_50: p50, percentile_95: p95,
    p5_final, p50_final, p95_final,
    prob_profit, prob_loss_10pct, portfolio_value, n_simulations,
    all_paths,
  } = mc

  const chartData = p50.map((val, i) => ({
    day: i, p5: p5[i], p50: val, p95: p95[i],
  }))

  const gain    = p50_final - portfolio_value
  const gainPct = (p50_final / portfolio_value) - 1
  const tone    = prob_profit > 0.75 ? 'good' : prob_profit > 0.5 ? 'warning' : 'bad'

  // Built once here, referenced twice below (normal flex slot vs.
  // portalled fullscreen) — same reasoning as Backtest.jsx's chartCardEl
  // (that const's own comment): App.jsx's .fade-up mount-animation wrapper
  // is a containing block for position:fixed descendants, so a portal to
  // document.body is required to actually cover the viewport, not a style
  // choice.
  const chartCardEl = (
    <div
      ref={chartCardRef}
      className={`montecarlo-chart-card card${isChartExpanded ? ' chart-fullscreen-expanded' : ''}`}
      style={{ padding: '16px', flex: 1, display: 'flex', flexDirection: 'column' }}
    >

      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexShrink: 0, flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{ fontSize: 'var(--text-caption)', fontWeight: 'var(--weight-medium)', textTransform: 'uppercase', letterSpacing: 'var(--tracking-caption)', color: 'var(--text-muted)', fontFamily: 'var(--font-label)' }}>
            {fmtInt(n_simulations)} simulated futures, next 12 months
          </div>
          {/* Shown at every width now, not just compact viewport. Same
              control, reused from Dashboard/Backtest (.chart-expand-btn,
              index.css), not reimplemented. */}
          <button
            onClick={() => setExpandRequested(v => !v)}
            className="chart-expand-btn"
            aria-label={isChartExpanded ? 'Collapse chart' : 'Expand chart to full screen'}
            title={isChartExpanded ? 'Collapse' : 'Expand'}
          >
            {isChartExpanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
          </button>
        </div>
        <div className="legend">
          {[
            { color: 'var(--loss)', label: 'Bad (5th)', value: p5_final, dash: true },
            { color: 'var(--text-1)', label: 'Median', value: p50_final },
            { color: 'var(--caution)', label: 'Good (95th)', value: p95_final, dash: true },
          ].map(l => (
            <span key={l.label} className="legend-item">
              <span className="legend-line" data-dash={l.dash ? '' : undefined} style={{ color: l.color }} />
              {l.label} <span className="num" title={fmtMoneyFull(l.value)}>{fmtMoney(l.value)}</span>
            </span>
          ))}
          <span className="legend-item">
            <span className="legend-line" style={{ color: 'rgb(246 241 234 / 0.2)' }} />
            Simulated paths
          </span>
        </div>
      </div>

      {/* Chart */}
      <div style={{ flex: 1, minHeight: 0, overflow: 'hidden' }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ ...CHART_MARGIN, bottom: 6 }}>
            <CartesianGrid {...GRID} />
            <XAxis
              {...X_AXIS}
              dataKey="day"
              height={42}
              label={{ value: 'Trading days (252 = 1 year)', position: 'insideBottom', offset: 4, fill: 'var(--text-3)', fontSize: 10 }}
            />
            <YAxis {...Y_AXIS} {...moneyAxis(chartData, ['p5', 'p50', 'p95'])} width={54} />
            <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={`Day ${label}`} format={fmtMoneyFull} />} />
            <ReferenceLine {...ZERO_LINE} y={portfolio_value}
              label={{ value: 'Start', fill: 'var(--text-3)', fontSize: 10, position: 'insideBottomLeft' }} />
            <Line {...SERIES.loss} strokeDasharray="5 4" {...drawIn()} dataKey="p5" name="Bad scenario" activeDot={<SquareMarker />} />
            <Line {...SERIES.caution} strokeDasharray="5 4" {...drawIn()} dataKey="p95" name="Good scenario" activeDot={<SquareMarker />} />
            <Line {...SERIES.portfolio} {...drawIn()} dataKey="p50" name="Median" activeDot={<SquareMarker />} />
            {all_paths && (
              <Customized component={<SimulatedPaths allPaths={all_paths} />} />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Secondary: restates numbers already shown in the metric cards
          above, unlike "Why three scenarios" which explains a control the
          reader hasn't used yet. */}
      <InsightBox
        label="Monte Carlo insight"
        tone={tone}
        compact
        priority="secondary"
        text={`Based on ${fmtInt(n_simulations)} simulations, <strong>${fmtPct(prob_profit, { digits: 0 })}</strong> of futures end the year profitable. The median outcome is <strong>${fmtMoneyFull(p50_final)}</strong>, a ${gainPct > 0 ? 'gain' : 'loss'} of <strong>${fmtMoneyFull(Math.abs(gain))}</strong>. Good year: <strong>${fmtMoneyFull(p95_final)}</strong>. Bad year: <strong>${fmtMoneyFull(p5_final)}</strong>. ${prob_loss_10pct > 0.2 ? `Note: <strong>${fmtPct(prob_loss_10pct, { digits: 0 })} chance of losing 10%+</strong>. Ensure you can hold through that.` : 'Past performance does not guarantee future results.'}`}
      />
    </div>
  )

  return (
    <div className="tab-scroll-root" style={{ display:'flex', flexDirection:'column', gap:12, height:'100%', overflowY:'auto' }}>

      {/* Why three scenarios — primary: explains the Bear/Base/Bull control
          directly below it, so it's the one that should default open. */}
      <InsightBox
        label="Why three scenarios, not one"
        compact
        priority="primary"
        text="Most tools show you one future. This shows you three, the realistic downside, the expected path, and the upside if things go right. See how your exact portfolio holds up before the market decides for you."
      />

      {/* Scenario toggle */}
      <ScenarioToggle scenario={scenario} onChange={setScenario} />

      {/* Metrics row — flex-wrap, not grid repeat(4,1fr): see
          .montecarlo-metrics-row's own comment in index.css. */}
      <div className="montecarlo-metrics-row" style={{ display:'flex', flexWrap:'wrap', gap:10, flexShrink:0 }}>
        <MetricCard small label={<MetricTooltip metricKey="starting_value">Starting value</MetricTooltip>}      value={fmtMoney(portfolio_value)} title={fmtMoneyFull(portfolio_value)} tone="neutral" />
        <MetricCard small label={<MetricTooltip metricKey="median_outcome">Median outcome</MetricTooltip>}      value={fmtMoney(p50_final)} title={fmtMoneyFull(p50_final)} sub={fmtPct(gainPct, { signed: true })} tone={gain > 0 ? 'good' : 'bad'} />
        <MetricCard small label={<MetricTooltip metricKey="chance_of_profit">Chance of profit</MetricTooltip>}    value={fmtPct(prob_profit, { digits: 0 })} tone={prob_profit > 0.6 ? 'good' : 'warning'} sub={`${fmtInt(n_simulations)} simulations`} />
        <MetricCard small label={<MetricTooltip metricKey="chance_of_loss">Chance of 10% Loss</MetricTooltip>} value={fmtPct(prob_loss_10pct, { digits: 0 })} tone={prob_loss_10pct < 0.1 ? 'good' : prob_loss_10pct < 0.25 ? 'warning' : 'bad'} />
      </div>

      {/* Chart — built once above (chartCardEl), rendered either in its
          normal flex slot or through a portal when expanded. See
          Backtest.jsx's identical render call for why a portal is required,
          not a style choice. */}
      {isChartExpanded ? createPortal(chartCardEl, document.body) : chartCardEl}
    </div>
  )
}