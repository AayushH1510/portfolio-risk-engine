import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import MetricCard, { MetricRow } from '../components/MetricCard'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import Segmented from '../components/Segmented'
import BusyNotice from '../components/BusyNotice'
import FinalValueHistogram from '../components/FinalValueHistogram'
import { ChartEmpty, ChartTooltip, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { AREAS, CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, drawIn, moneyAxis } from '../lib/chartTheme'
import { EMPTY, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, isNum } from '../lib/format'
import { chanceText, mcBands, mcFinals, mcInsight } from '../lib/monteCarlo'

const SCENARIOS = [
  { value: 'bear', label: 'Bear', sub: '10% a year headwind on each holding' },
  { value: 'base', label: 'Base', sub: 'each holding keeps its historical drift' },
  { value: 'bull', label: 'Bull', sub: '10% a year tailwind on each holding' },
]

// Flat bone bands (DESIGN.md Charts): 5th–95th faint, 25th–75th stronger.
const OUTER_BAND = { ...AREAS.portfolio, fill: 'rgb(246 241 234 / 0.05)' }
const INNER_BAND = { ...AREAS.portfolio, fill: 'rgb(246 241 234 / 0.11)' }
const GOOD_LINE = { ...SERIES.portfolio, strokeDasharray: '5 4' }
const BAD_LINE = { ...SERIES.loss, strokeDasharray: '5 4' }

// "Now", "3 mo", ... "12 mo" for a year of trading days.
function monthTicks(lastDay) {
  const ticks = [0, 1, 2, 3, 4].map(q => Math.round((q / 4) * lastDay))
  const label = d => (d === 0 ? 'Now' : `${Math.round((d / lastDay) * 12)} mo`)
  return { ticks, tickFormatter: label }
}

const lossTone = (v, start) => (isNum(v) && isNum(start) && v < start ? 'bad' : 'neutral')

export default function MonteCarlo({ data, heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }) {
  const [scenario, setScenario] = useState('base')
  const mc = data?.[`monte_carlo_${scenario}`] || data?.monte_carlo || null
  const hasMc = !!mc

  // Full screen is a request that only holds while there is a chart to show:
  // if the simulation disappears (a new run starts) the overlay closes.
  const [expandRequested, setExpandRequested] = useState(false)
  const expanded = expandRequested && hasMc
  useEffect(() => { if (!hasMc) setExpandRequested(false) }, [hasMc])
  const chartCardRef = useRef(null)
  useOverlay(expanded, chartCardRef, useCallback(() => setExpandRequested(false), []))

  const bands = useMemo(() => mcBands(mc), [mc])
  const finals = useMemo(() => mcFinals(mc), [mc])
  const rows = useMemo(() => (bands ? bands.p50.map((v, i) => ({
    day: i,
    p5: bands.p5[i], p50: v, p95: bands.p95[i],
    outer: [bands.p5[i], bands.p95[i]],
    inner: bands.p25 ? [bands.p25[i], bands.p75[i]] : undefined,
  })) : []), [bands])

  if (!data) return null

  const start = mc?.portfolio_value
  const { p5_final: p5, p50_final: p50, p95_final: p95, prob_profit: pp, prob_loss_10pct: p10, n_simulations: n } = mc ?? {}
  const scenarioInfo = SCENARIOS.find(s => s.value === scenario)

  // Monte Carlo arrives with the slower full analysis. Until it does, every
  // card keeps its loaded layout and says why it is empty.
  const pendingText = heavyLoading
    ? 'Full analysis loading. Monte Carlo appears here when it finishes.'
    : 'Monte Carlo is not available for this run.'
  const pendingShort = heavyLoading ? 'Full analysis loading' : 'Not available for this run'
  const pendingBody = heavyError && !heavyLoading
    ? (heavyRateLimited ? <BusyNotice onRetry={onRetryHeavy} /> : <ChartEmpty>{heavyError}</ChartEmpty>)
    : <ChartEmpty>{pendingText}</ChartEmpty>

  const change = isNum(p50) && isNum(start) && start ? p50 / start - 1 : null
  const cards = [
    {
      key: 'median_outcome', label: 'Median final value',
      value: fmtMoney(p50), title: fmtMoneyFull(p50), tone: lossTone(p50, start),
      sub: `${fmtPct(change, { signed: true })} on ${fmtMoney(start)}`,
    },
    { key: 'chance_of_profit', label: 'Chance of profit', value: chanceText(pp) ?? EMPTY, sub: `of ${fmtInt(n)} simulated years` },
    { key: 'chance_of_loss', label: 'Chance of 10% loss', value: chanceText(p10) ?? EMPTY, sub: 'Ending 10% or more below the start' },
    { key: 'bad_year', label: 'Bad year · 5th', value: fmtMoney(p5), title: fmtMoneyFull(p5), tone: lossTone(p5, start), sub: '1 year in 20 ends lower' },
    { key: 'good_year', label: 'Good year · 95th', value: fmtMoney(p95), title: fmtMoneyFull(p95), tone: lossTone(p95, start), sub: '1 year in 20 ends higher' },
  ]

  const insight = hasMc ? mcInsight(mc) : { tone: 'neutral', text: pendingText }
  const lastDay = Math.max(rows.length - 1, 1)

  const chartCard = (
    <section
      ref={chartCardRef}
      className={`card chart-card${expanded ? ' chart-fullscreen-expanded' : ''}`}
      aria-label="Simulated year"
    >
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">Simulated year</h2>
          {hasMc && (
            <button
              type="button"
              className="chart-expand-btn"
              onClick={() => setExpandRequested(v => !v)}
              aria-label={expanded ? 'Close full screen chart' : 'Show chart full screen'}
            >
              {expanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
            </button>
          )}
        </div>
        <div className="legend">
          <span className="legend-item"><span className="legend-line" style={{ color: 'var(--text-1)' }} />Median</span>
          <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'var(--text-1)' }} />Good year, 95th</span>
          <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'var(--loss)' }} />Bad year, 5th</span>
          <span className="legend-item"><span className="legend-band" style={{ background: 'rgb(246 241 234 / 0.16)' }} />25th to 75th</span>
          <span className="legend-item"><span className="legend-band" style={{ background: 'rgb(246 241 234 / 0.07)' }} />5th to 95th</span>
        </div>
      </div>

      <div className="chart-box">
        {!hasMc ? pendingBody : rows.length < 2 ? <ChartEmpty>No simulated paths to draw</ChartEmpty> : (
          <div className="chart-fill">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={CHART_MARGIN}>
                <CartesianGrid {...GRID} />
                <XAxis {...X_AXIS} dataKey="day" type="number" domain={[0, lastDay]} {...monthTicks(lastDay)} interval={0} />
                <YAxis {...Y_AXIS} {...moneyAxis(rows, ['p5', 'p95'])} width={52} />
                <Tooltip
                  isAnimationActive={false}
                  cursor={CURSOR}
                  content={({ label, ...p }) => <ChartTooltip {...p} label={`Trading day ${fmtInt(label)}`} format={fmtMoneyFull} />}
                />
                <Area {...OUTER_BAND} dataKey="outer" className="chart-area-fade" />
                {bands.p25 && <Area {...INNER_BAND} dataKey="inner" className="chart-area-fade" />}
                <ReferenceLine {...ZERO_LINE} y={start} />
                <Line {...GOOD_LINE} {...drawIn()} dataKey="p95" name="Good year, 95th" activeDot={<SquareMarker />} />
                <Line {...BAD_LINE} {...drawIn()} dataKey="p5" name="Bad year, 5th" activeDot={<SquareMarker />} />
                <Line {...SERIES.portfolio} {...drawIn()} dataKey="p50" name="Median" activeDot={<SquareMarker />} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
      <p className="card-note">
        Dashed line{isNum(start) ? ` at ${fmtMoney(start)}` : ''}: where every path starts.
      </p>
    </section>
  )

  return (
    <div className="tab-page tab-scroll-root">
      <InsightBox
        label="Why three scenarios, not one"
        priority="primary"
        text="Most tools show one future. This shows three: a headwind, the historical drift and a tailwind. Each runs 1,000 simulated years from your exact weights, with your holdings moving together as they have in the past."
      />

      <div className="mc-controls">
        <Segmented label="Scenario" options={SCENARIOS} value={scenario} onChange={setScenario} />
        <p className="card-note">{scenarioInfo.label} case: {scenarioInfo.sub}.</p>
      </div>

      <MetricRow>
        {cards.map(c => (
          <MetricCard
            key={c.key}
            label={<MetricTooltip metricKey={c.key}>{c.label}</MetricTooltip>}
            value={hasMc ? c.value : EMPTY}
            title={hasMc ? c.title : undefined}
            tone={hasMc ? c.tone : 'neutral'}
            sub={hasMc ? c.sub : pendingShort}
          />
        ))}
      </MetricRow>

      <InsightBox label="What this means" tone={insight.tone} text={insight.text} />

      {expanded ? createPortal(chartCard, document.body) : chartCard}

      <section className="card chart-card" aria-label="Where the year ends">
        <h2 className="heading">Where the year ends</h2>
        <InsightBox
          label="How to read this"
          priority="secondary"
          text="Each bar counts the simulated years that ended in that range. Red bars ended below where you started. A wide spread means the same portfolio could plausibly end the year in very different places."
        />
        <FinalValueHistogram
          finals={hasMc ? finals : null}
          start={start}
          median={p50}
          pending={hasMc ? null : pendingBody}
        />
      </section>
    </div>
  )
}
