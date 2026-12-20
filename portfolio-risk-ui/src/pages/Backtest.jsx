import { useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  CartesianGrid, LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts'
import HeavyTierPending from '../components/HeavyTierPending'
import InsightBox from '../components/InsightBox'
import useOverlay from '../hooks/useOverlay'
import { getBenchmarkLabel, getBenchmarkPhrase } from '../lib/benchmarks'
import { ChartTooltip, SquareMarker } from '../components/ChartParts'
import { CollapseIcon, ExpandIcon } from '../components/Icons'
import { CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn, pctAxis } from '../lib/chartTheme'
import { fmtDate, fmtPct, fmtRatio } from '../lib/format'

const getStrategies = benchmarkLabel => [
  { key: 'your_portfolio', label: 'Your Portfolio', color: 'var(--text-1)', series: SERIES.portfolio },
  { key: 'equal_weight',   label: 'Equal Weight',   color: 'var(--caution)', series: SERIES.caution },
  { key: 'sp500',          label: benchmarkLabel,   color: 'var(--text-4)', series: SERIES.benchmark },
]

function Row({ label, value, tone }) {
  const color = { good: 'var(--signal-positive)', warning: 'var(--signal-caution)', bad: 'var(--signal-negative)' }[tone] || 'var(--text-primary)'
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ fontSize: 14, fontWeight: 700, fontFamily: 'var(--font-mono)', color }}>{value}</span>
    </div>
  )
}

function StrategyCard({ label, color, sub, stats, borderTone }) {
  const { annualised_return, sharpe_ratio, max_drawdown } = stats
  const borderColor = borderTone === 'good' ? 'var(--signal-positive)' : borderTone === 'bad' ? 'var(--signal-negative)' : color

  return (
    <div className="card" style={{ padding: '14px 16px', borderTop: `2px solid ${borderColor}`, display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div>
        <div style={{ fontSize: 'var(--text-caption)', fontWeight: 'var(--weight-medium)', textTransform: 'uppercase', letterSpacing: 'var(--tracking-caption)', color: 'var(--text-muted)', fontFamily: 'var(--font-label)' }}>
          {label}
        </div>
        {sub && (
          <div style={{ fontSize: 10, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>{sub}</div>
        )}
      </div>
      <Row label="Annualised return" value={fmtPct(annualised_return)} tone={annualised_return >= 0 ? 'good' : 'bad'} />
      <Row label="Sharpe ratio"      value={fmtRatio(sharpe_ratio)}   tone={sharpe_ratio > 1 ? 'good' : sharpe_ratio > 0 ? 'warning' : 'bad'} />
      <Row label="Max drawdown"      value={fmtPct(max_drawdown)}      tone={Math.abs(max_drawdown) < 0.2 ? 'good' : Math.abs(max_drawdown) < 0.35 ? 'warning' : 'bad'} />
    </div>
  )
}

function ReturnsTable({ backtest, strategies }) {
  const years = Object.keys(backtest.your_portfolio.annual_returns).sort()

  return (
    <div className="card" style={{ padding: '14px 16px' }}>
      <div style={{ fontSize: 'var(--text-caption)', fontWeight: 'var(--weight-medium)', textTransform: 'uppercase', letterSpacing: 'var(--tracking-caption)', color: 'var(--text-muted)', fontFamily: 'var(--font-label)', marginBottom: 12 }}>
        Year-by-year returns
      </div>
      {/* overflowX:'auto' already made this reachable at any width — the
          complaint was distribution, not overflow: with no explicit column
          widths, the browser's default auto table layout sizes each column
          to its own content's max-content width, so "Year" (4 characters)
          gets a narrow column while the three longer strategy-label/percent
          columns bunch into the remaining space instead of sharing it. Below
          768px (.backtest-returns-table, index.css) table-layout:fixed
          divides the available width evenly across all four columns
          instead, regardless of what any one column's content needs — a
          phone-width fix, not a blanket relayout: at desktop width the
          table's content already has enough room that auto-layout's
          content-based columns and an even four-way split land close
          enough that forcing the change everywhere isn't worth trading away
          "desktop stays byte-for-byte as before," so table-layout stays
          the plain CSS default there (base rule, index.css). table-layout
          lives in a class, not inline — same "inline always wins over a
          stylesheet rule" reason as every other viewport-conditional style
          this pass touched. */}
      <div style={{ overflowX: 'auto' }}>
        <table className="backtest-returns-table" style={{ width: '100%', borderCollapse: 'separate', borderSpacing: 0, fontFamily: 'var(--font-mono)' }}>
          <thead>
            <tr>
              <th style={{ textAlign: 'left', fontSize: 10, fontWeight: 700, color: 'var(--text-muted)', padding: '4px 10px 8px 4px', borderBottom: 'var(--border-default)' }}>
                Year
              </th>
              {strategies.map(s => (
                <th key={s.key} style={{ textAlign: 'right', fontSize: 10, fontWeight: 500, color: 'var(--text-2)', padding: '4px 10px 8px', borderBottom: 'var(--border-default)' }}>
                  {s.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {years.map(y => (
              <tr key={y}>
                <td style={{ fontSize: 12, color: 'var(--text-secondary)', padding: '7px 10px 7px 4px', borderBottom: '1px solid rgba(var(--text-primary-rgb),0.04)' }}>
                  {y}
                </td>
                {strategies.map(s => {
                  const v = backtest[s.key].annual_returns[y]
                  return (
                    <td key={s.key} style={{
                      textAlign: 'right', fontSize: 12, fontWeight: 600, padding: '7px 10px',
                      borderBottom: '1px solid rgba(var(--text-primary-rgb),0.04)',
                      color: v >= 0 ? 'var(--text-1)' : 'var(--signal-negative)',
                    }}>
                      {fmtPct(v)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function Backtest({ data, tickers, heavyError, heavyRateLimited, onRetryHeavy }) {
  // Hooks placed before either early return below (both `data` and
  // `backtest` genuinely toggle null -> non-null within one mounted
  // instance of this component, before/after Run Analysis and while the
  // heavy tier is still loading) so they always run the same number of
  // times regardless of which return path fires. Expand/collapse is a plain
  // request, not gated on viewport — the expand button is shown at every
  // width (previously compact-viewport only), so there's no separate
  // isCompactViewport signal needed here at all anymore.
  const [expandRequested, setExpandRequested] = useState(false)
  const isChartExpanded = expandRequested
  const chartCardRef = useRef(null)
  useOverlay(isChartExpanded, chartCardRef, () => setExpandRequested(false))

  if (!data) return null

  const backtest = data.backtest
  // backtest is null two different ways: benchmark comparison is off (a
  // real, permanent state — benchmark_cumulative is absent too in that
  // case), or it just hasn't arrived from the background /api/analyse-full
  // call yet (benchmark_cumulative IS present already, since that's fast-
  // tier — only backtest itself is heavy). Tell those apart instead of
  // showing the "enable benchmark" message while it's simply still loading.
  if (!backtest) {
    if (!data.benchmark_cumulative) {
      return (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-muted)', fontSize: 13 }}>
          Select a benchmark in the sidebar and rerun the analysis to see the backtest.
        </div>
      )
    }
    return <HeavyTierPending label="Loading backtest results..." error={heavyError} rateLimited={heavyRateLimited} onRetry={onRetryHeavy} />
  }

  const strategies = getStrategies(getBenchmarkLabel(data.benchmark))

  const sharpes = {
    your_portfolio: backtest.your_portfolio.sharpe_ratio,
    equal_weight:   backtest.equal_weight.sharpe_ratio,
    sp500:          backtest.sp500.sharpe_ratio,
  }
  const bestKey  = Object.entries(sharpes).reduce((a, b) => (b[1] > a[1] ? b : a))[0]
  const worstKey = Object.entries(sharpes).reduce((a, b) => (b[1] < a[1] ? b : a))[0]
  const yourBorderTone = bestKey === 'your_portfolio' ? 'good' : worstKey === 'your_portfolio' ? 'bad' : null

  const dates = backtest.your_portfolio.cumulative_returns.dates
  const chartData = dates.map((d, i) => ({
    date: d,
    your_portfolio: backtest.your_portfolio.cumulative_returns.values[i],
    equal_weight:   backtest.equal_weight.cumulative_returns.values[i],
    sp500:          backtest.sp500.cumulative_returns.values[i],
  }))

  // Built once here, referenced twice below (normal flex slot vs.
  // portalled fullscreen) — see the render call's own comment for why a
  // portal is required, not just a CSS class swap in place.
  const chartCardEl = (
    <div
      ref={chartCardRef}
      // min-height lives in CSS (.backtest-chart-card, index.css), not
      // inline — an inline value always wins over a stylesheet rule
      // regardless of media-query match, so a compact-viewport min-height
      // override couldn't reach an inline minHeight:0 here. Dashboard.jsx's
      // growth chart hit this exact bug first (see .dashboard-grid__growth's
      // own comment): min-height:260px inline-shadowed by minHeight:0 was
      // silently inert. Confirmed here too, not just inferred from that
      // precedent — the min-height:280px rule below measured 0 effect until
      // this moved out.
      className={`backtest-chart-card card${isChartExpanded ? ' chart-fullscreen-expanded' : ''}`}
      style={{ padding: '14px 16px', flex: 1, display: 'flex', flexDirection: 'column' }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexShrink: 0, flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{ fontSize: 'var(--text-caption)', fontWeight: 'var(--weight-medium)', textTransform: 'uppercase', letterSpacing: 'var(--tracking-caption)', color: 'var(--text-muted)', fontFamily: 'var(--font-label)' }}>
            Cumulative return, {fmtDate(backtest.period.start)} to {fmtDate(backtest.period.end)}
          </div>
          {/* Shown at every width now, not just compact viewport. Same
              control, same 44x44 ::before tap target, as Dashboard's growth
              chart (.chart-expand-btn, index.css) — reused, not
              reimplemented. */}
          <button
            onClick={() => setExpandRequested(v => !v)}
            className="chart-expand-btn"
            aria-label={isChartExpanded ? 'Collapse chart' : 'Expand chart to full screen'}
            title={isChartExpanded ? 'Collapse' : 'Expand'}
          >
            {isChartExpanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
          </button>
        </div>
        {/* flexWrap — same as Dashboard's identical growth-chart legend row
            (Dashboard.jsx); without it this was the one remaining clipped
            element found in the full re-sweep (RESPONSIVE_AUDIT.md), a
            small (~37px) contained-vertical-only overflow at 320px from the
            three-item legend not fitting one line and having no wrap
            behaviour to fall back on. */}
        <div className="legend">
          {strategies.map(s => (
            <span key={s.key} className="legend-item">
              <span className="legend-line" data-dash={s.series.strokeDasharray ? '' : undefined} style={{ color: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>
      {/* overflow:'hidden' — same Recharts tooltip-position containment
          backstop as Dashboard/Comparison/RiskAnalysis's chart wrappers
          (see RESPONSIVE_AUDIT.md); this tab's chart didn't have it yet. */}
      <div style={{ flex: 1, minHeight: 0, overflow: 'hidden' }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={CHART_MARGIN}>
            <CartesianGrid {...GRID} />
            <XAxis {...X_AXIS} dataKey="date" tickFormatter={dateTickFor(chartData)} />
            <YAxis {...Y_AXIS} {...pctAxis(chartData, strategies.map(s => s.key))} />
            <ReferenceLine {...ZERO_LINE} />
            <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={fmtDate(label)} />} />
            {[...strategies].reverse().map(s => (
              <Line key={s.key} {...s.series} {...drawIn()} dataKey={s.key} name={s.label} activeDot={<SquareMarker />} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )

  return (
    <div className="tab-scroll-root" style={{ display: 'flex', flexDirection: 'column', gap: 12, height: '100%', overflowY: 'auto' }}>

      {/* Why this tab matters — same compact InsightBox pattern as the other tabs.
          Benchmark is named dynamically (getBenchmarkPhrase) so the copy stays
          accurate for whichever benchmark is selected, never hardcodes "S&P 500". */}
      <InsightBox
        label="Why run the backtest"
        compact
        priority="primary"
        text={`Stop guessing whether your weights make sense. This runs your exact allocation through the real historical period, side by side with a plain equal split and ${getBenchmarkPhrase(data.benchmark)}, same buy-and-hold, same dates for all three. See which one would actually have come out ahead.`}
      />

      {/* Summary cards — flex-wrap, not grid repeat(3,1fr): see
          .backtest-strategy-row's own comment in index.css. At a width
          where all three don't fit one line, grid's auto-fit/repeat shares
          one column count across every wrapped row, so a 3-into-2 wrap
          strands the last card at one-third width on its own line instead
          of filling it — the identical failure mode Dashboard's metric-card
          rows already fixed the same way (RESPONSIVE_AUDIT.md). flex sizes
          each wrapped line independently, so the lone third card grows to
          fill its own row. */}
      <div className="backtest-strategy-row" style={{ display: 'flex', flexWrap: 'wrap', gap: 10, flexShrink: 0 }}>
        <StrategyCard
          label="Your Portfolio"
          sub={tickers?.join(', ')}
          color="var(--text-1)"
          stats={backtest.your_portfolio}
          borderTone={yourBorderTone}
        />
        <StrategyCard label="Equal Weight" color="var(--caution)" stats={backtest.equal_weight} />
        <StrategyCard label={strategies[2].label} color="var(--text-4)" stats={backtest.sp500} />
      </div>

      {/* Cumulative return chart — built once, rendered either in its normal
          flex slot or through a portal when expanded, same reasoning as
          Dashboard's growthCardEl (see that const's own comment,
          Dashboard.jsx): App.jsx's .fade-up mount-animation wrapper leaves a
          resting transform that makes it a containing block for any
          position:fixed descendant, so a plain position:fixed here would
          resolve against .fade-up's box instead of the viewport — portalling
          to document.body (which has no such ancestor) is required, not a
          style preference. */}
      {isChartExpanded ? createPortal(chartCardEl, document.body) : chartCardEl}

      {/* Year-by-year table */}
      <ReturnsTable backtest={backtest} strategies={strategies} />

    </div>
  )
}
