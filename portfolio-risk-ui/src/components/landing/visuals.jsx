// The four pictures beside "The engine", one per tab they describe. Cards, tables
// and every figure are the app's own components and helpers, on the sample data.
import { SAMPLE } from '../../content/sampleData'
import { SERIES, monthTicks, moneyAxisFit } from '../../lib/chartTheme'
import { niceTicks, stepDigits } from '../../lib/canvasLabels'
import { fmtInt, fmtMoney, fmtPct, fmtRatio } from '../../lib/format'
import { RAMP_CSS, frontierCards, rampCss } from '../../lib/frontier'
import { BONE_BAR } from '../../lib/histogramCanvas'
import { mcCards } from '../../lib/monteCarlo'
import MetricCard from '../MetricCard'
import { StressCards, StressDetails } from '../StressResults'
import Plot, { PlotBar, PlotLine, scale } from './Plot'
import Preview from './Preview'
import { sampleMetrics } from './sampleMetrics'

const { run, data, bands, strands, frontier, histogram, stress } = SAMPLE
// The sample's simulated paths as [day, value] points: each is stored as its
// first value and the changes after it, in steps of strands.unit dollars.
const STRANDS = strands.paths.map(steps => {
  let v = 0
  return steps.map((s, i) => { v += s; return [i * strands.every, v * strands.unit] })
})
// Round percent ticks with as many decimals as their step needs.
const pctTicks = (lo, hi, count, at) => {
  const ticks = niceTicks(lo, hi, count)
  return ticks.map(v => ({ at: at(v), label: fmtPct(v, { digits: stepDigits(ticks[1] - ticks[0]) }) }))
}
const pct2 = v => fmtPct(v, { digits: 2 })

function Legend({ items }) {
  return (
    <div className="legend">
      {items.map(([label, mark]) => <span key={label} className="legend-item">{mark}{label}</span>)}
    </div>
  )
}
const line = (color, dash = {}) => <span className="legend-line" style={{ color }} {...dash} />
const square = (color, className = 'marker marker--lg') => <span className={className} style={{ color }} />

function Pair({ cards }) {
  return (
    <div className="preview-pair">
      {cards.map(c => <MetricCard key={c.key} small label={c.label} value={c.value} tone={c.tone} sub={c.sub} />)}
    </div>
  )
}

function VisualCard({ title, legend, description, children }) {
  return (
    <Preview description={description} caption="Sample data, the same portfolio as above.">
      <div className="card preview-card">
        <div className="chart-card-head"><span className="heading">{title}</span></div>
        {legend && <Legend items={legend} />}
        {children}
      </div>
    </Preview>
  )
}

const tail = sampleMetrics.secondary.slice(0, 2).map(m => ({ ...m, value: m.format(m.value) }))

function DistributionVisual() {
  const { start, end, cutoff, bins } = histogram
  const x = scale(start, end)
  const most = Math.max(...bins.map(([, count]) => count))
  const y = scale(0, most * 1.14)
  const lines = [
    { key: 'var', at: x(cutoff), text: `VaR ${pct2(cutoff)}`, color: 'var(--loss)', dash: '5 4', top: 18 },
    { key: 'cvar', at: x(data.var_cvar.cvar_pct), text: `CVaR ${pct2(data.var_cvar.cvar_pct)}`, color: 'var(--caution)', dash: '2 3', top: 0 },
  ]
  return (
    <VisualCard
      title="Daily returns"
      description={`Histogram of ${data.period.n_days - 1} daily returns. The worst 5% of days lost ${pct2(-cutoff)} or more, and ${pct2(-data.var_cvar.cvar_pct)} on average.`}
      legend={[
        ['Days', square('rgb(246 241 234 / 0.4)', 'marker')], ['Beyond VaR 95%', square('var(--loss)', 'marker')],
        ['VaR', line('var(--loss)', { 'data-dash': '' })], ['CVaR', line('var(--caution)', { 'data-dot': '' })],
      ]}
    >
      <Plot
        height={230}
        xTicks={pctTicks(start, end, 6, x)}
        yTicks={niceTicks(0, most, 3).filter(Boolean).map(v => ({ at: y(v), label: v }))}
        marks={lines.map(l => (
          <span key={l.key} className="plot-label" style={{ right: `${(1 - l.at) * 100}%`, top: l.top, color: l.color }}>{l.text}</span>
        ))}
      >
        {bins.map(([to, count], i) => (
          <PlotBar key={to} x0={x(i ? bins[i - 1][0] : start)} x1={x(to)} y={y(count)} fill={to <= cutoff + 1e-5 ? 'var(--loss)' : BONE_BAR} />
        ))}
        {lines.map(l => <PlotLine key={l.key} data={[[l.at, 0], [l.at, 1]]} series={{ stroke: l.color, strokeWidth: 1.5, strokeDasharray: l.dash }} />)}
      </Plot>
      <Pair cards={tail} />
    </VisualCard>
  )
}

// Short enough for one line at every width, so neither card has an empty strip.
const SHORT = {
  median_outcome: { label: 'Median value', sub: `${fmtPct(data.monte_carlo.p50_final / data.monte_carlo.portfolio_value - 1, { signed: true })} return` },
  chance_of_profit: { label: 'Profit chance', sub: `of ${fmtInt(data.monte_carlo.n_simulations)} years` },
}

// The app's fan chart (pages/MonteCarlo.jsx), drawn once: 80 faint strands,
// red when they end below the start, under the summary lines and their halos.
const STRAND = { gain: { stroke: 'var(--text-1)', strokeOpacity: 0.2, strokeWidth: 1 }, loss: { stroke: 'var(--loss)', strokeOpacity: 0.26, strokeWidth: 1 } }
const HALO = w => ({ stroke: 'var(--surface-2)', strokeOpacity: 0.75, strokeWidth: w })
const strandSwatch = (
  <svg className="legend-strands" viewBox="0 0 18 10" aria-hidden="true">
    <path d="M0 6L5 4L10 5L18 1" stroke="var(--text-1)" strokeOpacity="0.45" />
    <path d="M0 6L6 7L12 3L18 4" stroke="var(--text-1)" strokeOpacity="0.45" />
    <path d="M0 6L6 8L12 7L18 9" stroke="var(--loss)" strokeOpacity="0.8" />
  </svg>
)

function SimulationVisual() {
  const last = bands[bands.length - 1].day
  const x = scale(0, last)
  const start = data.monte_carlo.portfolio_value
  const values = [start, ...STRANDS.flatMap(p => p.map(q => q[1])), ...bands.flatMap(b => [b.p5, b.p95])]
  const axis = moneyAxisFit(Math.min(...values), Math.max(...values))
  const y = scale(...axis.domain)
  const at = key => bands.map(b => [x(b.day), y(b[key])])
  const months = monthTicks(last)
  const startLine = [[0, y(start)], [1, y(start)]]
  return (
    <VisualCard
      title="Simulated year"
      description={`${fmtInt(STRANDS.length)} of ${fmtInt(data.monte_carlo.n_simulations)} simulated years, each a faint line, red where it ends below ${fmtMoney(start)}. A bad year ends near ${fmtMoney(data.monte_carlo.p5_final)}, the median at ${fmtMoney(data.monte_carlo.p50_final)}, a good year near ${fmtMoney(data.monte_carlo.p95_final)}.`}
      legend={[
        ['Median', line('var(--text-1)')], ['Good year, 95th', line('var(--text-1)', { 'data-dash': '' })],
        ['Bad year, 5th', line('var(--loss)', { 'data-dash': '' })], ['Start', line('var(--text-3)', { 'data-dash': '' })],
        ['Simulated paths', strandSwatch],
      ]}
    >
      <Plot
        height={240}
        xTicks={months.ticks.map(d => ({ at: x(d), label: months.tickFormatter(d) }))}
        yTicks={axis.ticks.map(v => ({ at: y(v), label: axis.tickFormatter(v) }))}
      >
        {STRANDS.map((p, i) => (
          <PlotLine key={i} data={p.map(([d, v]) => [x(d), y(v)])} series={STRAND[p[p.length - 1][1] < start ? 'loss' : 'gain']} />
        ))}
        <PlotLine data={startLine} series={HALO(4)} />
        <PlotLine data={startLine} series={{ stroke: 'var(--text-3)', strokeWidth: 1, strokeDasharray: '4 4' }} />
        <PlotLine data={at('p95')} series={HALO(4)} />
        <PlotLine data={at('p5')} series={HALO(4)} />
        <PlotLine data={at('p50')} series={HALO(5)} />
        <PlotLine data={at('p95')} series={{ ...SERIES.portfolio, strokeDasharray: '5 4' }} />
        <PlotLine data={at('p5')} series={{ ...SERIES.loss, strokeDasharray: '5 4' }} />
        <PlotLine data={at('p50')} series={{ ...SERIES.portfolio, strokeWidth: 2 }} />
      </Plot>
      <Pair cards={mcCards(data.monte_carlo).slice(0, 2).map(c => ({ ...c, ...SHORT[c.key] }))} />
    </VisualCard>
  )
}

function StressVisual() {
  return (
    <VisualCard
      title="Stress test"
      description={stress.map(s => `${s.name}: ${fmtPct(s.max_drawdown)} from peak to trough, back at the peak ${s.recovery_days} trading days later.`).join(' ')}
    >
      <StressCards scenarios={stress.map(s => ({ ...s, name: s.name.replace('Financial ', '') }))} portfolioValue={run.portfolioValue} />
      <StressDetails scenarios={stress} />
    </VisualCard>
  )
}

function FrontierVisual() {
  const { domain, grid: [cols, rows], dots, boundary, best, minVar, n } = frontier
  const x = scale(...domain.vol)
  const y = scale(...domain.ret)
  const you = { vol: data.annualised_volatility, ret: data.annualised_return, sharpe: data.sharpe_ratio }
  const marks = [
    { label: 'Your mix', ...you, color: 'var(--caution)', className: '', place: { left: 12, top: -7 } },
    { label: 'Best Sharpe', ...best, color: 'var(--text-1)', className: '', place: { right: 12, bottom: 0 } },
    { label: 'Lowest risk', ...minVar, color: 'var(--text-1)', className: ' marker--outline', place: { left: 12, top: 4 } },
  ]
  return (
    <VisualCard
      title="Risk and return"
      description={`${fmtInt(n)} simulated mixes by risk and return. Your mix has a Sharpe ratio of ${fmtRatio(you.sharpe)}, the best simulated mix ${fmtRatio(best.sharpe)}.`}
      legend={[
        ['Low to high Sharpe', <span key="ramp" className="legend-band" style={{ width: 40, background: RAMP_CSS }} />],
        ['Efficient boundary', line('rgb(246 241 234 / 0.75)')],
      ]}
    >
      <Plot
        height={270}
        xTicks={pctTicks(...domain.vol, 5, x)}
        yTicks={pctTicks(...domain.ret, 5, y)}
        marks={marks.map(m => (
          <span key={m.label} className={`plot-mark${m.className}`} style={{ left: `${x(m.vol) * 100}%`, top: `${(1 - y(m.ret)) * 100}%`, color: m.color, background: m.className ? 'var(--surface-2)' : m.color }}>
            <span className="plot-label" style={m.place}>{m.label}</span>
          </span>
        ))}
      >
        {dots.map((cells, step) => {
          let d = ''
          for (let i = 0; i < cells.length; i += 2) d += `M${((cells[i] / cols) * 1000).toFixed(0)} ${((cells[i + 1] / rows) * 1000).toFixed(0)}h.01`
          return <path key={step} d={d} fill="none" stroke={rampCss((step + 0.5) / dots.length)} strokeWidth="2.5" strokeLinecap="square" />
        })}
        <PlotLine data={boundary.map(p => [x(p.v), y(p.r)])} series={{ stroke: 'rgb(246 241 234 / 0.75)', strokeWidth: 1.5 }} />
      </Plot>
      <Pair cards={frontierCards({ you, best, minVar, n }).slice(0, 2)} />
    </VisualCard>
  )
}

export const VISUALS = {
  distribution: DistributionVisual,
  simulation: SimulationVisual,
  stress: StressVisual,
  frontier: FrontierVisual,
}
