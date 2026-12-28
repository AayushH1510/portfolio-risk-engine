import { useMemo } from 'react'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import ChartCard from '../components/ChartCard'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import ScrollX from '../components/ScrollX'
import { ChartEmpty, SquareMarker } from '../components/ChartParts'
import { SeriesLegend, SeriesTooltip, useSeriesToggle } from '../components/SeriesLegend'
import { NoteSwap, heavyPending } from '../components/HeavyTierPending'
import { getBenchmarkLabel } from '../lib/benchmarks'
import { CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn, monthTicks, pctAxis } from '../lib/chartTheme'
import { compareInsight, compareRows, hasMonteCarlo, mergeGrowth, mergeMedians, monteCarloRows } from '../lib/compare'
import { EMPTY, fmtDate, fmtMoney, fmtMoneyFull, fmtPct, fmtRatio } from '../lib/format'
import { wholePercents } from '../lib/weights'

const A = { key: 'a', label: 'Portfolio A', color: 'var(--text-1)', line: SERIES.portfolio }
const B = { key: 'b', label: 'Portfolio B', color: 'var(--series-2)', line: SERIES.second }
const PAIR = [A, B]

function Identity({ side, run, period, pending }) {
  const pct = run ? wholePercents(run.weights) : []
  return (
    <div className="compare-side">
      <dt style={{ color: side.color }}><span className="marker marker--lg" />{side.label}</dt>
      <dd className="num">{run ? run.tickers.map((t, i) => <span key={t}>{t} {pct[i]}%</span>) : EMPTY}</dd>
      <dd className="compare-side-note">
        {run && period?.start ? <>{fmtDate(period.start)} to {fmtDate(period.end)} · <span title={fmtMoneyFull(run.portfolioValue)}>{fmtMoney(run.portfolioValue)}</span></> : pending}
      </dd>
      {run && period?.short && <dd className="compare-side-note">{period.short.note}</dd>}
    </div>
  )
}

function CompareTable({ label, rows }) {
  const fmt = (r, v, signed) => (r.ratio ? fmtRatio : fmtPct)(v, { signed })
  const cell = (r, side) => {
    const v = side === 'A' ? r.a : r.b
    const better = r.better === side
    return (
      <td className="num num-col" data-better={better ? '' : undefined} style={v < 0 ? { color: 'var(--loss)' } : undefined}>
        {fmt(r, v)}{better && <span className="visually-hidden"> (better)</span>}
      </td>
    )
  }
  return (
    <ScrollX label={label}>
      <table className="data-table compare-table">
        <thead>
          <tr>
            <th>Measure</th>
            {PAIR.map(s => <th key={s.key} className="num-col" style={{ color: s.color }}><span className="holding-name"><span className="marker" /><span className="narrow-drop">Portfolio</span> {s.key.toUpperCase()}</span></th>)}
            <th className="num-col">Diff<span className="narrow-drop">erence</span></th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => (
            <tr key={r.key}>
              <td><MetricTooltip metricKey={r.explain}>{r.label}</MetricTooltip></td>
              {cell(r, 'A')}
              {cell(r, 'B')}
              <td className="num num-col">{fmt(r, r.diff, true)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollX>
  )
}

// A line per series, drawn in reverse so portfolio A is on top.
function Lines({ rows, series, state, xAxis, title }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={rows} margin={CHART_MARGIN}>
        <CartesianGrid {...GRID} />
        <XAxis {...X_AXIS} {...xAxis} />
        <YAxis {...Y_AXIS} {...pctAxis(rows, state.shown)} />
        <ReferenceLine {...ZERO_LINE} />
        <Tooltip isAnimationActive={false} cursor={CURSOR} content={p => <SeriesTooltip {...p} series={series} visible={state.visible} title={title} />} />
        {[...series].reverse().map(s => (
          <Line key={s.key} {...s.line} {...drawIn()} hide={!state.visible[s.key]} dataKey={s.key} name={s.label} activeDot={<SquareMarker />} />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

// dataA is the main analysis: the summary response alone until the full
// analysis lands, and again after every new run. dataB is null until the first
// comparison. So neither is assumed to have Monte Carlo.
export default function Comparison({ dataA, dataB, runA, runB, loadingB, errorB, heavy }) {
  const waiting = loadingB ? 'Portfolio B is running.' : errorB ? 'Portfolio B did not load.' : 'Run the comparison to add Portfolio B.'

  const bench = dataA.benchmark_cumulative ? { key: 'bench', label: getBenchmarkLabel(dataA.benchmark), color: 'var(--text-4)', dashed: true, line: SERIES.benchmark } : null
  const growthSeries = bench ? [...PAIR, bench] : PAIR
  const growthState = useSeriesToggle(growthSeries)
  const { rows: growthRows, rebased } = useMemo(() => mergeGrowth(dataA, dataB), [dataA, dataB])

  const mcState = useSeriesToggle(PAIR)
  const medians = useMemo(() => mergeMedians(dataA, dataB), [dataA, dataB])
  const hasMc = medians.length > 0
  // B always comes with its simulations, so once it is here only A can be waiting.
  const pending = heavyPending('Monte Carlo', dataB && !hasMonteCarlo(dataA) ? heavy : {})
  const mcText = dataB ? pending.text : waiting
  const lastDay = medians.length - 1

  const insight = dataB ? compareInsight(dataA, dataB) : { tone: 'neutral', text: waiting }

  return (
    <>
      <section className="card chart-card" aria-label="Head to head">
        <h2 className="heading">Head to head</h2>
        <dl className="compare-sides">
          <Identity side={A} run={runA} period={dataA.period} />
          <Identity side={B} run={runB} period={dataB?.period} pending={waiting} />
        </dl>
        <CompareTable label="Head to head" rows={compareRows(dataA, dataB)} />
        <NoteSwap show={dataB ? 0 : 1} notes={['Difference is B minus A. The better value on each line is in heavier type.', waiting]} />
      </section>

      <InsightBox label="What this means" tone={insight.tone} text={insight.text} reserve={!dataB && loadingB ? 300 : 0} />

      <ChartCard
        title="Growth of both portfolios"
        ready={growthRows.length > 1}
        legend={<SeriesLegend series={growthSeries} visible={growthState.visible} onToggle={growthState.toggle} />}
        chart={growthRows.length > 1
          ? <Lines rows={growthRows} series={growthSeries} state={growthState} title={fmtDate} xAxis={{ dataKey: 'date', tickFormatter: dateTickFor(growthRows) }} />
          : <ChartEmpty>The two portfolios share too few dates to draw a chart</ChartEmpty>}
      >
        <NoteSwap
          show={!dataB ? 2 : rebased ? 1 : 0}
          notes={[
            'Select a name in the legend to hide or show its line.',
            `The periods differ, so every line starts from zero on ${fmtDate(growthRows[0]?.date)}, the first date they share.`,
            waiting,
          ]}
        />
      </ChartCard>

      <ChartCard
        title="Monte Carlo compared"
        ready={hasMc}
        legend={<SeriesLegend series={PAIR} visible={mcState.visible} onToggle={mcState.toggle} />}
        chart={hasMc
          ? <Lines rows={medians} series={PAIR} state={mcState} title={d => `Day ${d}`} xAxis={{ dataKey: 'day', type: 'number', domain: [0, lastDay], interval: 0, ...monthTicks(lastDay) }} />
          : dataB ? pending.body : <ChartEmpty>{waiting}</ChartEmpty>}
      >
        <CompareTable label="Monte Carlo compared" rows={hasMc ? monteCarloRows(dataA.monte_carlo, dataB.monte_carlo) : monteCarloRows(null, null)} />
        <NoteSwap show={hasMc ? 0 : 1} notes={['The chart shows each portfolio’s median path. Figures are the change after a simulated year, so different starting values compare fairly.', mcText]} />
      </ChartCard>
    </>
  )
}
