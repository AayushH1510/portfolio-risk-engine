import { useCallback, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import MetricCard, { MetricCardSkeleton, MetricRow as Row } from '../components/MetricCard'
import RiskGauge from '../components/RiskGauge'
import InsightBox from '../components/InsightBox'
import SectorChart from '../components/SectorChart'
import FirstResultCallout from '../components/FirstResultCallout'
import MetricTooltip from '../components/MetricTooltip'
import Segmented from '../components/Segmented'
import TickerLink from '../components/TickerLink'
import CountUp from '../components/CountUp'
import HeroPanel from '../components/HeroPanel'
import { ChartEmpty, ChartTooltip, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import useOverlay from '../hooks/useOverlay'
import { getBenchmarkLabel, getBenchmarkPhrase } from '../lib/benchmarks'
import {
  AREAS, CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn, holdingSeries, pctAxis,
} from '../lib/chartTheme'
import { fmtDate, fmtInt, fmtPct } from '../lib/format'
import { dashboardMetrics, returnInsight } from '../lib/dashboard'

const term = (key, label) => <MetricTooltip metricKey={key}>{label}</MetricTooltip>

function MetricRow({ items, offset, small }) {
  return (
    <Row>
      {items.map((m, i) => (
        <div key={m.key} className="metric-cell rise" style={{ '--i': offset + i }} data-tour={m.tour}>
          <MetricCard
            label={term(m.key, m.label)}
            value={<CountUp value={m.value} format={m.format} />}
            title={m.title}
            tone={m.tone}
            sub={m.sub}
            small={small}
          />
        </div>
      ))}
    </Row>
  )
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

  const { annualised_return: ret, annualised_volatility: vol, max_drawdown: dd, var_cvar: vc, beta_alpha: ba, period } = data
  const benchmarkLabel = data.benchmark ? getBenchmarkLabel(data.benchmark) : 'None'
  const { primary, secondary } = dashboardMetrics(data)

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
            data-autofocus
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
        {period.short && <p className="period-note">{period.short.note}</p>}
      </div>

      <HeroPanel dd={dd} run={run} period={period} benchmark={benchmarkLabel} />
      <MetricRow items={primary} offset={1} />
      <MetricRow items={secondary} offset={3} small />

      <div className="dashboard-split">
        <div className="dashboard-split__main">
          {/* Full screen goes through a portal: an animated ancestor would
              otherwise become the containing block of position: fixed. */}
          {expanded ? createPortal(growthCard, document.body) : growthCard}
        </div>
        <div className="dashboard-split__side">
          <RiskGauge label={term('risk_gauge', 'Risk level')} vol={vol} drawdown={dd} varPct={vc?.var_pct} />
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
    <Row>
      {[1, 2, 3, 4, 5].map(i => <MetricCardSkeleton key={i} small={small} />)}
    </Row>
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
