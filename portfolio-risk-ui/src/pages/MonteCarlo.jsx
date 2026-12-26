import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import MetricCard, { MetricRow } from '../components/MetricCard'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import Segmented from '../components/Segmented'
import { heavyPending } from '../components/HeavyTierPending'
import FinalValueHistogram from '../components/FinalValueHistogram'
import McStrands from '../components/McStrands'
import { ChartEmpty, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, drawIn, monthTicks, moneyAxisFit } from '../lib/chartTheme'
import { EMPTY, fmtInt, fmtMoneyFull } from '../lib/format'
import { mcBands, mcCards, mcFinals, mcInsight, mcRange, mcStrandNote, mcStrands } from '../lib/monteCarlo'

const SCENARIOS = [
  { value: 'bear', label: 'Bear', sub: '10% a year headwind on each holding' },
  { value: 'base', label: 'Base', sub: 'each holding keeps its historical drift' },
  { value: 'bull', label: 'Bull', sub: '10% a year tailwind on each holding' },
]

// Summary lines over the simulated paths (DESIGN.md Charts). Each sits on a
// halo in the card colour so it stays readable where the paths are thickest.
const MEDIAN_LINE = { ...SERIES.portfolio, strokeWidth: 2 }
const GOOD_LINE = { ...SERIES.portfolio, strokeDasharray: '5 4' }
const BAD_LINE = { ...SERIES.loss, strokeDasharray: '5 4' }
const START = { stroke: 'var(--text-3)', strokeDasharray: '4 4' }
const HALO = { type: 'linear', dot: false, activeDot: false, stroke: 'var(--surface-2)', strokeOpacity: 0.75, strokeLinejoin: 'round', tooltipType: 'none', legendType: 'none' }
const Y_WIDTH = 52
// The Recharts plot area's inset from each edge of the chart, for the canvas.
const PLOT = { left: CHART_MARGIN.left + Y_WIDTH, top: CHART_MARGIN.top, right: CHART_MARGIN.right, bottom: CHART_MARGIN.bottom + X_AXIS.height }

const TIP_ROWS = [
  { key: 'p95', label: 'Good year, 95th', color: 'var(--text-1)' },
  { key: 'p50', label: 'Median', color: 'var(--text-1)' },
  { key: 'p5', label: 'Bad year, 5th', color: 'var(--loss)' },
]
// The summary values for the hovered day, top to bottom as they are drawn.
function McTooltip({ active, payload, label }) {
  const row = payload?.[0]?.payload
  if (!active || !row) return null
  return (
    <div className="popover">
      <div className="chart-tooltip-title num">Trading day {fmtInt(label)}</div>
      {TIP_ROWS.map(r => (
        <div key={r.key} className="chart-tooltip-row">
          <span className="marker" style={{ color: r.color }} />
          {r.label}
          <span className="num">{fmtMoneyFull(row[r.key])}</span>
        </div>
      ))}
    </div>
  )
}

// The legend's sample of strands: two that gain, one that loses.
const StrandSwatch = () => (
  <svg className="legend-strands" viewBox="0 0 18 10" aria-hidden="true">
    <path d="M0 6L5 4L10 5L18 1" stroke="var(--text-1)" strokeOpacity="0.45" />
    <path d="M0 6L6 7L12 3L18 4" stroke="var(--text-1)" strokeOpacity="0.45" />
    <path d="M0 6L6 8L12 7L18 9" stroke="var(--loss)" strokeOpacity="0.8" />
  </svg>
)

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
  const rows = useMemo(() => (bands ? bands.p50.map((v, i) => ({ day: i, p5: bands.p5[i], p50: v, p95: bands.p95[i] })) : []), [bands])
  const strands = useMemo(() => mcStrands(mc), [mc])
  // Fitted to every drawn path, not the 5th to 95th, so no path is cut off.
  const yAxis = useMemo(() => {
    const r = mcRange(mc, bands)
    return r ? moneyAxisFit(r.lo, r.hi) : null
  }, [mc, bands])

  if (!data) return null

  const start = mc?.portfolio_value
  const p50 = mc?.p50_final
  const scenarioInfo = SCENARIOS.find(s => s.value === scenario)

  // Monte Carlo arrives with the slower full analysis. Until it does, every
  // card keeps its loaded layout and says why it is empty.
  const { text: pendingText, short: pendingShort, body: pendingBody } =
    heavyPending('Monte Carlo', { heavyLoading, heavyError, heavyRateLimited, onRetryHeavy })

  const cards = mcCards(mc)
  const insight = hasMc ? mcInsight(mc) : { tone: 'neutral', text: pendingText }
  const lastDay = Math.max(rows.length - 1, 1)
  const domain = yAxis?.domain

  const chartCard = (
    <section
      ref={chartCardRef}
      className={`card chart-card${expanded ? ' chart-fullscreen-expanded' : ''}`}
      aria-label="Simulated year"
    >
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">Simulated year</h2>
          {/* Always there, disabled until there is a chart, so the head keeps its size. */}
          {(
            <button
              type="button"
              className="chart-expand-btn"
              disabled={!hasMc}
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
          <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: START.stroke }} />Start</span>
          <span className="legend-item"><StrandSwatch />Simulated paths</span>
        </div>
      </div>

      <div className="chart-box chart-box--mc">
        {!hasMc ? pendingBody : rows.length < 2 ? <ChartEmpty>No simulated paths to draw</ChartEmpty> : (
          <div className="chart-fill">
            <McStrands strands={strands} domain={domain} lastDay={lastDay} plot={PLOT} />
            <div className="chart-fill">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={rows} margin={CHART_MARGIN}>
                  <CartesianGrid {...GRID} />
                  <XAxis {...X_AXIS} dataKey="day" type="number" domain={[0, lastDay]} {...monthTicks(lastDay)} interval={0} />
                  <YAxis {...Y_AXIS} {...yAxis} width={Y_WIDTH} />
                  <Tooltip isAnimationActive={false} cursor={CURSOR} content={<McTooltip />} />
                  <ReferenceLine y={start} stroke="var(--surface-2)" strokeOpacity={0.75} strokeWidth={4} />
                  <ReferenceLine y={start} {...START} />
                  <Line {...HALO} {...drawIn()} dataKey="p95" strokeWidth={4} />
                  <Line {...HALO} {...drawIn()} dataKey="p5" strokeWidth={4} />
                  <Line {...HALO} {...drawIn()} dataKey="p50" strokeWidth={5} />
                  <Line {...GOOD_LINE} {...drawIn()} dataKey="p95" name="Good year, 95th" activeDot={<SquareMarker />} />
                  <Line {...BAD_LINE} {...drawIn()} dataKey="p5" name="Bad year, 5th" activeDot={<SquareMarker />} />
                  <Line {...MEDIAN_LINE} {...drawIn()} dataKey="p50" name="Median" activeDot={<SquareMarker />} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
      <p className="card-note">{mcStrandNote(mc)}</p>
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

      <InsightBox label="What this means" tone={insight.tone} text={insight.text} reserve={!hasMc && heavyLoading ? 270 : 0} />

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
