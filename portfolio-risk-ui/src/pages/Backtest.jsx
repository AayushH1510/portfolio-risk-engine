import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import MetricCard, { MetricRow } from '../components/MetricCard'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import ScrollX from '../components/ScrollX'
import { ChartEmpty, SquareMarker } from '../components/ChartParts'
import { NoteSwap, heavyPending } from '../components/HeavyTierPending'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { getBenchmarkLabel, getBenchmarkPhrase } from '../lib/benchmarks'
import { CURSOR, CHART_MARGIN, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn, pctAxis } from '../lib/chartTheme'
import { EMPTY, fmtDate, fmtPct, fmtRatio, isNum } from '../lib/format'
import { STRATEGY_KEYS, backtestInsight, strategyMeta, totalReturn, yearsInPeriod } from '../lib/backtest'

const lossStyle = v => (isNum(v) && v < 0 ? { color: 'var(--loss)' } : undefined)
const loss = v => (isNum(v) && v < 0 ? 'bad' : 'neutral')

const seriesFor = (key, meta) => (
  key === 'sp500' ? SERIES.benchmark
    : key === 'equal_weight' ? { ...SERIES.portfolio, stroke: meta.color }
      : SERIES.portfolio
)

// Every strategy on the hovered day, shown or not, in legend order.
function BacktestTooltip({ active, payload, label, meta, visible }) {
  const row = payload?.[0]?.payload
  if (!active || !row) return null
  return (
    <div className="popover">
      <div className="chart-tooltip-title num">{fmtDate(label)}</div>
      {STRATEGY_KEYS.map(k => (
        <div key={k} className="chart-tooltip-row" data-hidden={visible[k] ? undefined : ''}>
          <span className="marker" style={{ color: meta[k].color }} />
          {meta[k].label}
          <span className="num">{fmtPct(row[k], { signed: true })}</span>
        </div>
      ))}
    </div>
  )
}

// The legend doubles as the series switch. One series always stays on.
function LegendToggles({ meta, visible, onToggle }) {
  const onCount = STRATEGY_KEYS.filter(k => visible[k]).length
  return (
    <div className="legend" role="group" aria-label="Show or hide lines">
      {STRATEGY_KEYS.map(k => (
        <button
          key={k}
          type="button"
          className="legend-item legend-toggle"
          aria-pressed={visible[k]}
          aria-disabled={visible[k] && onCount === 1 ? true : undefined}
          onClick={() => onToggle(k)}
        >
          <span className="legend-line" data-dash={meta[k].dashed ? '' : undefined} style={{ color: meta[k].color }} />
          {meta[k].label}
        </button>
      ))}
    </div>
  )
}

export default function Backtest({ data, heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }) {
  const bt = data?.backtest
  const hasBacktest = !!bt?.your_portfolio?.cumulative_returns?.values?.length

  const [visible, setVisible] = useState({ your_portfolio: true, equal_weight: true, sp500: true })
  const toggle = useCallback(k => setVisible(v => {
    const next = { ...v, [k]: !v[k] }
    return STRATEGY_KEYS.some(x => next[x]) ? next : v
  }), [])

  // Full screen holds only while there is a backtest to show.
  const [expandRequested, setExpandRequested] = useState(false)
  const expanded = expandRequested && hasBacktest
  useEffect(() => { if (!hasBacktest) setExpandRequested(false) }, [hasBacktest])
  const chartCardRef = useRef(null)
  useOverlay(expanded, chartCardRef, useCallback(() => setExpandRequested(false), []))

  const rows = useMemo(() => {
    if (!hasBacktest) return []
    const dates = bt.your_portfolio.cumulative_returns.dates
    return dates.map((d, i) => Object.fromEntries([['date', d], ...STRATEGY_KEYS.map(k => [k, bt[k]?.cumulative_returns?.values?.[i]])]))
  }, [bt, hasBacktest])

  if (!data) return null

  const benchLabel = getBenchmarkLabel(data.benchmark)
  const meta = strategyMeta(benchLabel)
  const noBenchmark = !bt && !data.benchmark_cumulative
  const pending = noBenchmark
    ? {
      text: 'Pick a benchmark in the sidebar and run the analysis again to see the backtest.',
      short: 'Needs a benchmark',
      body: <ChartEmpty>Pick a benchmark in the sidebar and run the analysis again to see the backtest.</ChartEmpty>,
    }
    : heavyPending('The backtest', { heavyLoading, heavyError, heavyRateLimited, onRetryHeavy })

  const you = bt?.your_portfolio
  const period = bt?.period ?? data.period
  const years = hasBacktest ? Object.keys(you.annual_returns ?? {}).sort() : yearsInPeriod(data.period)
  const shownKeys = STRATEGY_KEYS.filter(k => visible[k])
  const insight = hasBacktest ? backtestInsight(bt, benchLabel, getBenchmarkPhrase(data.benchmark)) : { tone: 'neutral', text: pending.text }

  const vsBench = isNum(you?.annualised_return) && isNum(bt?.sp500?.annualised_return) ? you.annualised_return - bt.sp500.annualised_return : null
  const total = totalReturn(you)
  const eq = bt?.equal_weight
  const cards = [
    { key: 'total_return', label: 'Total return', value: fmtPct(total, { signed: true }), tone: loss(total), sub: 'Bought once, held to the end' },
    { key: 'annual_return', label: 'A year', value: fmtPct(you?.annualised_return), tone: loss(you?.annualised_return), sub: `Equal split ${fmtPct(eq?.annualised_return)}` },
    { key: 'sharpe_ratio', label: 'Sharpe ratio', value: fmtRatio(you?.sharpe_ratio), tone: loss(you?.sharpe_ratio), sub: `Equal split ${fmtRatio(eq?.sharpe_ratio)}` },
    { key: 'max_drawdown', label: 'Max drawdown', value: fmtPct(you?.max_drawdown), tone: loss(you?.max_drawdown), sub: `Equal split ${fmtPct(eq?.max_drawdown)}` },
    { key: 'vs_benchmark', label: 'Versus benchmark', value: fmtPct(vsBench, { signed: true }), tone: loss(vsBench), sub: `A year, against ${benchLabel}` },
  ]

  const chartCard = (
    <section
      ref={chartCardRef}
      className={`card chart-card${expanded ? ' chart-fullscreen-expanded' : ''}`}
      aria-label="Growth of each strategy"
    >
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">Growth of each strategy</h2>
          {/* Always there, disabled until there is a chart, so the head keeps its size. */}
          <button
            type="button"
            className="chart-expand-btn"
            disabled={!hasBacktest}
            onClick={() => setExpandRequested(v => !v)}
            aria-label={expanded ? 'Close full screen chart' : 'Show chart full screen'}
          >
            {expanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
          </button>
        </div>
        <LegendToggles meta={meta} visible={visible} onToggle={toggle} />
      </div>
      <div className="chart-box">
        {!hasBacktest ? pending.body : rows.length < 2 ? <ChartEmpty>Not enough days in this window to draw a chart</ChartEmpty> : (
          <div className="chart-fill">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={CHART_MARGIN}>
                <CartesianGrid {...GRID} />
                <XAxis {...X_AXIS} dataKey="date" tickFormatter={dateTickFor(rows)} />
                <YAxis {...Y_AXIS} {...pctAxis(rows, shownKeys)} />
                <ReferenceLine {...ZERO_LINE} />
                <Tooltip isAnimationActive={false} cursor={CURSOR} content={p => <BacktestTooltip {...p} meta={meta} visible={visible} />} />
                {[...STRATEGY_KEYS].reverse().map(k => (
                  <Line key={k} {...seriesFor(k, meta[k])} {...drawIn()} hide={!visible[k]} dataKey={k} name={meta[k].label} activeDot={<SquareMarker />} />
                ))}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
      <p className="card-note">
        {period?.start ? `${fmtDate(period.start)} to ${fmtDate(period.end)}. ` : ''}Select a name in the legend to hide or show its line.
      </p>
    </section>
  )

  return (
    <div className="tab-page tab-scroll-root">
      <InsightBox
        label="Why run the backtest"
        priority="primary"
        text={`This runs your exact weights through the real historical period, beside a plain equal split of the same holdings and ${getBenchmarkPhrase(data.benchmark)}: same dates, bought once and held. See which would actually have come out ahead.`}
      />

      <MetricRow>
        {cards.map(c => (
          <MetricCard
            key={c.key}
            label={<MetricTooltip metricKey={c.key}>{c.label}</MetricTooltip>}
            value={hasBacktest ? c.value : EMPTY}
            tone={hasBacktest ? c.tone : 'neutral'}
            sub={hasBacktest ? c.sub : pending.short}
          />
        ))}
      </MetricRow>

      <InsightBox label="What this means" tone={insight.tone} text={insight.text} />

      {expanded ? createPortal(chartCard, document.body) : chartCard}

      <section className="card chart-card" aria-label="Strategies compared">
        <h2 className="heading">Strategies compared</h2>
        <ScrollX label="Strategies compared">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num-col">Total</th>
                <th className="num-col">A year</th>
                <th className="num-col">Volatility</th>
                <th className="num-col">Sharpe</th>
                <th className="num-col">Max drawdown</th>
              </tr>
            </thead>
            <tbody>
              {STRATEGY_KEYS.map(k => {
                const s = bt?.[k]
                const t = totalReturn(s)
                return (
                  <tr key={k}>
                    <td><span className="holding-name"><span className="legend-line" data-dash={meta[k].dashed ? '' : undefined} style={{ color: meta[k].color }} />{meta[k].label}</span></td>
                    <td className="num num-col" style={lossStyle(t)}>{fmtPct(t, { signed: true })}</td>
                    <td className="num num-col" style={lossStyle(s?.annualised_return)}>{fmtPct(s?.annualised_return)}</td>
                    <td className="num num-col">{fmtPct(s?.annualised_volatility)}</td>
                    <td className="num num-col" style={lossStyle(s?.sharpe_ratio)}>{fmtRatio(s?.sharpe_ratio)}</td>
                    <td className="num num-col" style={lossStyle(s?.max_drawdown)}>{fmtPct(s?.max_drawdown)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </ScrollX>
        <NoteSwap show={hasBacktest ? 0 : 1} notes={['Total is the whole period; A year is the compound annual rate.', pending.text]} />
      </section>

      <section className="card chart-card" aria-label="Year by year">
        <h2 className="heading">Year by year</h2>
        <ScrollX label="Year by year returns">
          <table className="data-table">
            <thead>
              <tr>
                <th>Year</th>
                {STRATEGY_KEYS.map(k => <th key={k} className="num-col">{meta[k].label}</th>)}
              </tr>
            </thead>
            <tbody>
              {years.map(y => (
                <tr key={y}>
                  <td className="num">{y}</td>
                  {STRATEGY_KEYS.map(k => {
                    const v = bt?.[k]?.annual_returns?.[y]
                    return <td key={k} className="num num-col" style={lossStyle(v)}>{fmtPct(v, { signed: true })}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollX>
        <NoteSwap show={hasBacktest ? 0 : 1} notes={['A part year at either end counts only the days inside the period.', pending.text]} />
      </section>
    </div>
  )
}
