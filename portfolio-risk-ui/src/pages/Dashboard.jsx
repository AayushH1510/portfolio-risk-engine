import { useCallback, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import MetricCard, { MetricCardSkeleton } from '../components/MetricCard'
import RiskGauge from '../components/RiskGauge'
import InsightBox from '../components/InsightBox'
import SectorChart from '../components/SectorChart'
import FirstResultCallout from '../components/FirstResultCallout'
import MetricTooltip from '../components/MetricTooltip'
import Segmented from '../components/Segmented'
import TickerLink from '../components/TickerLink'
import CountUp from '../components/CountUp'
import HeroContours from '../components/HeroContours'
import { ChartTooltip, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { getBenchmarkLabel, getBenchmarkPhrase } from '../lib/benchmarks'
import {
  AREAS, CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn, holdingSeries, pctAxis,
} from '../lib/chartTheme'
import {
  EMPTY, fmtDate, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, fmtRatio, fmtScore, isNum, splitUnit,
} from '../lib/format'

const PERIOD_PHRASES = {
  '1M': 'over the last month', '3M': 'over the last 3 months', '6M': 'over the last 6 months',
  '1Y': 'over the last year', '3Y': 'over the last 3 years', '5Y': 'over the last 5 years',
}

const capitalise = s => s[0].toUpperCase() + s.slice(1)

// Below this a drawdown rounds to 0.0% and "fell 0.0%" would be nonsense.
const NO_DRAWDOWN = 0.0005

function HeroSentence({ dd, value, when }) {
  if (!isNum(dd)) return "There isn't enough price history in this window to measure a drawdown."
  if (Math.abs(dd) < NO_DRAWDOWN) return `${capitalise(when)}, your portfolio never fell meaningfully below its peak.`
  const loss = dd * value
  return (
    <>
      At its worst point {when}, your portfolio fell <span className="num">{fmtPct(Math.abs(dd))}</span> from its peak.
      {Math.abs(loss) >= 0.5 && (
        <>
          {' '}On <span className="num" title={fmtMoneyFull(value)}>{fmtMoney(value)}</span>, that
          is <span className="num" title={fmtMoneyFull(loss)}>{fmtMoney(loss)}</span>.
        </>
      )}
    </>
  )
}

function Hero({ dd, run, period, benchmark }) {
  const when = PERIOD_PHRASES[run.period]
    ?? (run.period ? `since ${fmtDate(period.start)}` : `between ${fmtDate(period.start)} and ${fmtDate(period.end)}`)
  const label = `Max drawdown · ${run.tickers.join(' / ')} · ${run.period ?? 'Custom dates'}`
  const [figure, unit] = splitUnit(isNum(dd) && Math.abs(dd) >= NO_DRAWDOWN ? fmtPct(dd) : isNum(dd) ? fmtPct(0) : EMPTY)

  return (
    <section className="hero rise" aria-label="Max drawdown">
      <div className="hero-panel">
        <HeroContours />
        <div className="hero-content">
          <div className="hero-main">
            <div className="label label-line" title={label}>{label}</div>
            <div className="hero-value num">{figure}{unit && <span className="unit">{unit}</span>}</div>
            <p><HeroSentence dd={dd} value={run.portfolioValue} when={when} /></p>
          </div>
          <div className="hero-facts">
            <dl>
              <div><dt>Holdings</dt><dd className="num">{run.tickers.length}</dd></div>
              <div><dt>Value</dt><dd className="num" title={fmtMoneyFull(run.portfolioValue)}>{fmtMoney(run.portfolioValue)}</dd></div>
              <div><dt>Benchmark</dt><dd title={benchmark}>{benchmark}</dd></div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  )
}

// The return summary under the growth chart. Every clause follows the sign of
// its own number, so it can't say "grew at −5%" or "beat by −1%".
function returnInsight({ ret, vsBenchmark, benchmarkPhrase, mc, heavyError }) {
  if (!isNum(ret)) return { tone: 'neutral', text: "There isn't enough data in this window to work out a return." }

  const flat = Math.abs(ret) < 0.0005
  let text = flat
    ? 'Your portfolio ended this window where it started'
    : `Your portfolio ${ret > 0 ? 'grew at' : 'lost'} <strong>${fmtPct(Math.abs(ret))} a year</strong>`
  if (isNum(vsBenchmark)) {
    const points = fmtRatio(Math.abs(vsBenchmark) * 100, { digits: 1 })
    text += points === '0.0'
      ? `, level with ${benchmarkPhrase}`
      : `, <strong>${points} points</strong> ${vsBenchmark > 0 ? 'ahead of' : 'behind'} ${benchmarkPhrase}`
  }
  text += '. '
  text += isNum(mc?.p50_final)
    ? `Median 1-year projection: <strong>${fmtMoney(mc.p50_final)}</strong> (${fmtPct(mc.prob_profit, { digits: 0 })} chance of profit).`
    : heavyError
      ? "The 1-year projection couldn't be loaded."
      : 'The 1-year projection appears here once the simulation finishes.'

  return { tone: ret < 0 && !flat ? 'bad' : vsBenchmark < 0 ? 'warning' : 'neutral', text }
}

const term = (key, label) => <MetricTooltip metricKey={key}>{label}</MetricTooltip>
const loss = v => (v < 0 ? 'bad' : 'neutral')
const watch = on => (on ? 'warning' : 'neutral')

function MetricRow({ items, offset, small }) {
  return (
    <div className="metric-row">
      <div className="metric-grid">
      {items.map((m, i) => (
        <div key={m.key} className="metric-cell rise" style={{ '--i': offset + i }} data-tour={m.tour}>
          <MetricCard
            label={term(m.key, m.label)}
            value={<CountUp value={m.value} format={m.format} dimUnit={m.dimUnit} />}
            title={m.title}
            tone={m.tone}
            sub={m.sub}
            small={small}
          />
        </div>
      ))}
      </div>
    </div>
  )
}

function ChartEmpty({ children }) {
  return <div className="chart-empty"><span className="num">{EMPTY}</span>{children}</div>
}

export default function Dashboard({ data, run, onTickerClick, sectorData, sectorLoading, heavyError }) {
  const [growthMode, setGrowthMode] = useState('combined')
  const [expanded, setExpanded] = useState(false)
  const growthCardRef = useRef(null)
  useOverlay(expanded, growthCardRef, useCallback(() => setExpanded(false), []))

  const cum = data?.cumulative_returns
  const bench = data?.benchmark_cumulative
  const perTicker = data?.per_ticker_cumulative_returns
  const ddSeries = data?.drawdown_series
  const tickers = run?.tickers

  const canShowByHolding = !!perTicker && !!tickers?.every(t => perTicker[t])
  const byHolding = canShowByHolding && growthMode === 'byHolding'

  const growth = useMemo(() => (cum?.dates ?? []).map((date, i) => ({
    date,
    portfolio: cum.values[i],
    ...(bench && { benchmark: bench.values[i] }),
    ...(canShowByHolding && Object.fromEntries(tickers.map(t => [t, perTicker[t].values[i]]))),
  })), [cum, bench, perTicker, tickers, canShowByHolding])
  const drawdown = useMemo(
    () => (ddSeries?.dates ?? []).map((date, i) => ({ date, drawdown: ddSeries.values[i] })), [ddSeries])

  if (!data || !run) return null

  const {
    annualised_return: ret, annualised_volatility: vol, sharpe_ratio: sharpe, sortino_ratio: sortino,
    max_drawdown: dd, var_cvar: vc, beta_alpha: ba, period, diversification_score: div,
  } = data

  const hasBenchmark = !!data.benchmark
  const benchmarkLabel = hasBenchmark ? getBenchmarkLabel(data.benchmark) : 'None'
  const noBeta = hasBenchmark ? 'Not enough shared history' : 'Pick a benchmark to see this'

  const primary = [
    { key: 'annual_return', label: 'Annual return', value: ret, format: fmtPct, tone: loss(ret),
      sub: ba ? `${benchmarkLabel} returned ${fmtPct(ba.benchmark_return)}` : 'Compound rate per year' },
    { key: 'volatility', label: 'Volatility', value: vol, format: fmtPct, tone: watch(vol >= 0.35), sub: 'Size of typical swings, per year' },
    { key: 'sharpe_ratio', label: 'Sharpe ratio', value: sharpe, format: fmtRatio, tone: watch(sharpe < 1), sub: 'Above 1.0 is good', tour: 'sharpe-card' },
    { key: 'sortino_ratio', label: 'Sortino ratio', value: sortino, format: fmtRatio, tone: watch(sortino < 1), sub: 'Counts downside swings only' },
    { key: 'max_drawdown', label: 'Max drawdown', value: dd, format: fmtPct, tone: loss(dd), sub: 'Largest fall from a peak' },
  ]
  const secondary = [
    { key: 'var_95', label: 'VaR 95%', value: vc?.var_dollar, format: fmtMoney, title: fmtMoneyFull(vc?.var_dollar), tone: loss(vc?.var_dollar),
      sub: 'One day in 20 is worse than this' },
    { key: 'cvar_95', label: 'CVaR 95%', value: vc?.cvar_dollar, format: fmtMoney, title: fmtMoneyFull(vc?.cvar_dollar), tone: loss(vc?.cvar_dollar),
      sub: 'Average loss on those days' },
    { key: 'diversification_score', label: 'Diversification', value: div?.score, format: fmtScore, dimUnit: true, tone: watch(div?.score < 40),
      sub: div ? `${div.label} · avg corr ${fmtRatio(div.avg_pairwise_corr)} · ${period.n_years}yr window` : 'Needs at least two holdings' },
    { key: 'beta', label: 'Beta', value: ba?.beta, format: fmtRatio, tone: watch(ba?.beta > 1.5), sub: ba ? `${benchmarkLabel} = 1.00` : noBeta },
    { key: 'alpha', label: 'Alpha', value: ba?.alpha, format: fmtPct, tone: loss(ba?.alpha), sub: ba ? 'Return per year beyond its market risk' : noBeta },
  ]

  const insight = returnInsight({
    ret, vsBenchmark: ba ? ret - ba.benchmark_return : null,
    benchmarkPhrase: getBenchmarkPhrase(data.benchmark), mc: data.monte_carlo, heavyError,
  })

  const growthKeys = [...(byHolding ? tickers : ['portfolio']), ...(bench ? ['benchmark'] : [])]
  const growthCard = (
    <section
      ref={growthCardRef}
      className={`card chart-card${expanded ? ' chart-fullscreen-expanded' : ' rise'}`}
      style={{ '--i': 4 }}
      aria-label="Portfolio growth"
    >
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">Portfolio growth</h2>
          {canShowByHolding && (
            <Segmented
              compact
              label="Chart lines"
              value={growthMode}
              onChange={setGrowthMode}
              options={[{ value: 'combined', label: 'Combined' }, { value: 'byHolding', label: 'By holding' }]}
            />
          )}
          <button
            type="button"
            className="chart-expand-btn"
            onClick={() => setExpanded(v => !v)}
            aria-label={expanded ? 'Close full screen chart' : 'Show chart full screen'}
          >
            {expanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
          </button>
        </div>
        <div className="legend">
          {byHolding ? tickers.map((t, i) => (
            <span key={t} className="legend-item">
              <span className="legend-line" style={{ color: holdingSeries(i).stroke }} />
              <TickerLink ticker={t} onClick={onTickerClick} />
            </span>
          )) : (
            <span className="legend-item">
              <span className="legend-line" style={{ color: 'var(--text-1)' }} />Your portfolio
            </span>
          )}
          {bench && (
            <span className="legend-item">
              <span className="legend-line" data-dash="" style={{ color: 'var(--text-4)' }} />{benchmarkLabel}
            </span>
          )}
        </div>
      </div>

      <div className="chart-box">
        {growth.length < 2 ? <ChartEmpty>Not enough days in this window to draw a chart</ChartEmpty> : (
          <div className="chart-fill">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart key={growthMode} data={growth} margin={CHART_MARGIN}>
                <CartesianGrid {...GRID} />
                <XAxis {...X_AXIS} dataKey="date" tickFormatter={dateTickFor(growth)} />
                <YAxis {...Y_AXIS} {...pctAxis(growth, growthKeys)} />
                <ReferenceLine {...ZERO_LINE} />
                <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={fmtDate(label)} />} />
                {!byHolding && <Area {...AREAS.portfolio} dataKey="portfolio" className="chart-area-fade" />}
                {bench && <Line {...SERIES.benchmark} {...drawIn()} dataKey="benchmark" name={benchmarkLabel} activeDot={<SquareMarker />} />}
                {byHolding
                  ? tickers.map((t, i) => <Line key={t} {...holdingSeries(i)} {...drawIn()} dataKey={row => row[t]} name={t} activeDot={<SquareMarker />} />)
                  : <Line {...SERIES.portfolio} {...drawIn()} dataKey="portfolio" name="Your portfolio" activeDot={<SquareMarker />} />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      <InsightBox label="Return" tone={insight.tone} text={insight.text} />
    </section>
  )

  return (
    <div className="dashboard tab-scroll-root">
      <FirstResultCallout />

      <div className="pill-row">
        {[fmtDate(period.start), fmtDate(period.end), `${fmtInt(period.n_days)} trading days`, `${period.n_years}yr`].map((p, i) => (
          <span key={i} className="pill num">{p}</span>
        ))}
      </div>

      <Hero dd={dd} run={run} period={period} benchmark={benchmarkLabel} />
      <MetricRow items={primary} offset={1} />
      <MetricRow items={secondary} offset={3} small />

      <div className="dashboard-split">
        <div className="dashboard-split__main">
          {/* Full screen goes through a portal: an animated ancestor would
              otherwise become the containing block of position: fixed. */}
          {expanded ? createPortal(growthCard, document.body) : growthCard}
        </div>
        <div className="dashboard-split__side">
          <RiskGauge vol={vol} drawdown={dd} varPct={vc?.var_pct} />
          <section className="card chart-card" aria-label="Drawdown">
            <div className="label label-line">{term('drawdown', 'Drawdown')}</div>
            <div className="chart-box chart-box--sm">
              {drawdown.length < 2 ? <ChartEmpty>Not enough days to draw a chart</ChartEmpty> : (
                <div className="chart-fill">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={drawdown} margin={CHART_MARGIN}>
                      <CartesianGrid {...GRID} />
                      <XAxis {...X_AXIS} dataKey="date" tickFormatter={dateTickFor(drawdown)} />
                      <YAxis {...Y_AXIS} {...pctAxis(drawdown, ['drawdown'], 3)} />
                      <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={fmtDate(label)} />} />
                      <Area {...AREAS.loss} dataKey="drawdown" className="chart-area-fade" />
                      <Line {...SERIES.loss} {...drawIn()} dataKey="drawdown" name="Below peak" activeDot={<SquareMarker />} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
            <div className="worst-drop">Worst drop <span className="num" style={dd < 0 ? { color: 'var(--loss)' } : undefined}>{fmtPct(dd)}</span></div>
          </section>
        </div>
      </div>

      <SectorChart sectorData={sectorData} loading={sectorLoading} />
    </div>
  )
}

const bar = (width, height) => <span className="skeleton" style={{ width, height }} />

// The loaded layout with static blocks in place of the data.
export function DashboardSkeleton() {
  const row = small => (
    <div className="metric-row">
      <div className="metric-grid">
      {[1, 2, 3, 4, 5].map(i => <MetricCardSkeleton key={i} small={small} />)}
      </div>
    </div>
  )
  return (
    <div className="dashboard tab-scroll-root" role="status" aria-label="Running the analysis">
      <div className="pill-row">{[92, 92, 112, 44].map((w, i) => <span key={i} className="skeleton" style={{ width: w, height: 26, borderRadius: 'var(--r-pill)' }} />)}</div>
      <div className="hero">
        <div className="hero-panel" style={{ background: 'var(--surface-2)' }}>
          <div className="hero-content">
            <div className="hero-main" style={{ display: 'grid', gap: 16 }}>{bar('60%', 14)}{bar('75%', 80)}{bar('90%', 46)}</div>
          </div>
        </div>
      </div>
      {row(false)}
      {row(true)}
      <div className="dashboard-split">
        <div className="dashboard-split__main">
          <div className="card chart-card"><h2 className="heading">Portfolio growth</h2><div className="chart-box"><div className="chart-fill skeleton" /></div>{bar('100%', 84)}</div>
        </div>
        <div className="dashboard-split__side">
          <div className="card gauge"><div className="label">Risk level</div>{bar('100%', 170)}</div>
          <div className="card chart-card"><div className="label">Drawdown</div><div className="chart-box chart-box--sm"><div className="chart-fill skeleton" /></div></div>
        </div>
      </div>
    </div>
  )
}
