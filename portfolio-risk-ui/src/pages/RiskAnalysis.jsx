import { useMemo } from 'react'
import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import ReturnHistogram from '../components/ReturnHistogram'
import StressTest, { StressTestSkeleton } from '../components/StressTest'
import MetricTooltip from '../components/MetricTooltip'
import InsightBox from '../components/InsightBox'
import TickerLink from '../components/TickerLink'
import ScrollX from '../components/ScrollX'
import MetricCard, { MetricCardSkeleton, MetricRow } from '../components/MetricCard'
import { ChartEmpty, ChartTooltip, SquareMarker } from '../components/ChartParts'
import { getBenchmarkLabel } from '../lib/benchmarks'
import { corrStyle } from '../lib/corrColor'
import {
  AREAS, CHART_MARGIN, CURSOR, GRID, SERIES, X_AXIS, Y_AXIS, ZERO_LINE, dateTickFor, drawIn,
} from '../lib/chartTheme'
import { EMPTY, fmtDate, fmtMoney, fmtMoneyFull, fmtPct, fmtRatio, isNum } from '../lib/format'

const term = (key, label) => <MetricTooltip metricKey={key}>{label}</MetricTooltip>
const pct2 = v => fmtPct(v, { digits: 2 })
const asLoss = v => (isNum(v) ? -Math.abs(v) : null)
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))

// ── Rolling charts ─────────────────────────────────────────────────────────

function RollingCard({ title, metricKey, rows, series, area, full, latest, format, latestTone, verdict, win }) {
  const enough = rows.length >= 2
  return (
    <section className="card chart-card" aria-label={title}>
      <div className="chart-card-head">
        <h2 className="heading">{term(metricKey, title)}</h2>
        <dl className="stat-inline">
          <div><dt className="label">Latest</dt><dd className="num" data-tone={enough ? latestTone : undefined}>{enough ? format(latest) : EMPTY}</dd></div>
          <div><dt className="label">Full period</dt><dd className="num">{format(full)}</dd></div>
        </dl>
      </div>
      <div className="chart-box chart-box--sm">
        {!enough ? <ChartEmpty>The period is shorter than the {win}-day rolling window</ChartEmpty> : (
          <div className="chart-fill">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={CHART_MARGIN}>
                <CartesianGrid {...GRID} />
                <XAxis {...X_AXIS} dataKey="date" tickFormatter={dateTickFor(rows)} />
                <YAxis {...Y_AXIS} tickFormatter={format} domain={['auto', 'auto']} tickCount={4} />
                {isNum(full) && <ReferenceLine {...ZERO_LINE} y={full} ifOverflow="extendDomain" />}
                <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={fmtDate(label)} format={format} />} />
                <Area {...area} dataKey="value" baseValue="dataMin" className="chart-area-fade" />
                <Line {...series} {...drawIn()} dataKey="value" name={title} activeDot={<SquareMarker />} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
      <div className="legend">
        <span className="legend-item"><span className="legend-line" style={{ color: series.stroke }} />{win}-day {title.toLowerCase().replace('rolling ', '')}</span>
        <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'rgb(246 241 234 / 0.4)' }} />Full period</span>
      </div>
      <p className="card-note">{enough ? verdict : 'Pick a longer period to see how this has changed over time.'}</p>
    </section>
  )
}

// ── Correlation ────────────────────────────────────────────────────────────

// Highest and lowest pair, upper triangle only (the diagonal is always 1).
function pairStats({ tickers, values }) {
  let max = { v: -Infinity }, min = { v: Infinity }
  for (let i = 0; i < tickers.length; i++) {
    for (let j = i + 1; j < tickers.length; j++) {
      const v = values[i][j]
      if (v > max.v) max = { v, pair: [tickers[i], tickers[j]] }
      if (v < min.v) min = { v, pair: [tickers[i], tickers[j]] }
    }
  }
  return { max, min }
}

function corrText(corr) {
  if (corr.tickers.length < 2) return null
  const { max, min } = pairStats(corr)
  const pair = p => `${esc(p[0])} and ${esc(p[1])}`
  const value = v => `<strong>${fmtRatio(v)}</strong>`
  let text = max.v >= 0.7
    ? `${pair(max.pair)} move together the most, at ${value(max.v)}. Holding both adds little diversification over holding one.`
    : max.v >= 0.4
      ? `${pair(max.pair)} are your most closely linked holdings, at ${value(max.v)}: a moderate link, so they still spread some risk.`
      : `Even your most closely linked pair, ${pair(max.pair)}, is only at ${value(max.v)}. Your holdings largely move independently.`
  if (corr.tickers.length >= 3 && max.v - min.v >= 0.15) {
    text += ` ${pair(min.pair)} are the most independent, at ${value(min.v)}, and do the most to spread risk.`
  }
  return text
}

const RAMP = [-1, -0.5, 0, 0.5, 1].map(v => corrStyle(v).background)

function CorrelationCard({ corr, onTickerClick }) {
  const text = corrText(corr)
  return (
    <section className="card chart-card" aria-label="Correlation matrix">
      <div className="chart-card-head">
        <h2 className="heading">{term('correlation_matrix', 'Correlation')}</h2>
        <div className="corr-scale" aria-label="Colour scale from −1 to +1">
          <span className="num">−1</span>
          <span className="corr-scale-bar" style={{ background: `linear-gradient(90deg in oklch, ${RAMP.join(', ')})` }} />
          <span className="num">+1</span>
        </div>
      </div>
      {corr.tickers.length < 2 ? (
        <div className="state-box"><span className="num">{EMPTY}</span>Correlation needs at least two holdings</div>
      ) : (
        <ScrollX label="Correlation matrix">
          <table className="corr-table">
            <thead>
              <tr><th aria-hidden="true" />{corr.tickers.map(t => <th key={t} scope="col"><TickerLink ticker={t} onClick={onTickerClick} /></th>)}</tr>
            </thead>
            <tbody>
              {corr.tickers.map((row, ri) => (
                <tr key={row}>
                  <th scope="row"><TickerLink ticker={row} onClick={onTickerClick} /></th>
                  {corr.values[ri].map((v, ci) => (
                    <td key={ci} className="num" style={corrStyle(v)} title={`${row} and ${corr.tickers[ci]}: ${fmtRatio(v)}`}>{fmtRatio(v)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollX>
      )}
      {text && <InsightBox label="What this means" text={`${text} The more your holdings move together, the more one bad day becomes a bad day for all of them.`} />}
    </section>
  )
}

// ── Page ───────────────────────────────────────────────────────────────────

export default function RiskAnalysis({ data, run, tickers, weights, portfolioValue, onTickerClick, onStressTestLoaded }) {
  const rv = data?.rolling_volatility
  const rs = data?.rolling_sharpe
  const volRows = useMemo(() => (rv?.dates ?? []).map((date, i) => ({ date, value: rv.values[i] })).filter(r => isNum(r.value)), [rv])
  const sharpeRows = useMemo(() => (rs?.dates ?? []).map((date, i) => ({ date, value: rs.values[i] })).filter(r => isNum(r.value)), [rs])

  if (!data) return null

  const {
    correlation_matrix: corr, var_cvar: vc, var_cvar_99: vc99,
    annualised_volatility: vol, sharpe_ratio: sharpe,
    portfolio_returns, treynor_ratio: treynor, information_ratio: infoRatio,
  } = data
  const win = run?.rollingWindow ?? 30
  const value = run?.portfolioValue ?? portfolioValue

  const latestVol = volRows.at(-1)?.value
  const latestSharpe = sharpeRows.at(-1)?.value
  const volRising = latestVol > vol
  const sharpeUp = latestSharpe > sharpe

  const downside = [
    { key: 'var_95', label: 'VaR 95%', pct: vc?.var_pct, dollars: vc?.var_dollar, sub: d => `${d} on one day in 20` },
    { key: 'cvar_95', label: 'CVaR 95%', pct: vc?.cvar_pct, dollars: vc?.cvar_dollar, sub: d => `${d} on average on those days` },
    { key: 'var_99', label: 'VaR 99%', pct: vc99?.var_pct, dollars: vc99?.var_dollar, sub: d => `${d} on one day in 100` },
    { key: 'cvar_99', label: 'CVaR 99%', pct: vc99?.cvar_pct, dollars: vc99?.cvar_dollar, sub: d => `${d} on average on those days` },
  ]
  const typical = asLoss(vc?.var_dollar)
  const severe = asLoss(vc99?.cvar_dollar)

  const hasBenchmark = !!data.benchmark
  const benchmarkLabel = getBenchmarkLabel(data.benchmark)
  const noBench = hasBenchmark ? 'Not enough shared history with the benchmark' : 'Pick a benchmark to see this'
  const relative = [
    { key: 'treynor_ratio', label: 'Treynor ratio', v: treynor, sub: isNum(treynor) ? 'Return per unit of market risk' : noBench },
    { key: 'information_ratio', label: 'Information ratio', v: infoRatio, sub: isNum(infoRatio) ? 'Extra return per unit of drift' : noBench },
  ]

  return (
    <div className="tab-page tab-scroll-root">
      <StressTest tickers={tickers} weights={weights} portfolioValue={value} onStressTestLoaded={onStressTestLoaded} />

      <InsightBox
        label="Why risk-adjusted metrics matter"
        text="Two portfolios can have the same return but very different risk. These show whether you are being paid fairly for the risk you take, not just how much you made."
        priority="primary"
      />

      <section className="card chart-card" aria-label="Downside risk">
        <h2 className="heading">{term('downside_risk', 'Downside risk')}</h2>
        <MetricRow>
          {downside.map(d => {
            const dollars = asLoss(d.dollars)
            return (
              <MetricCard
                key={d.key}
                label={term(d.key, d.label)}
                value={pct2(asLoss(d.pct))}
                tone={isNum(d.pct) ? 'bad' : 'neutral'}
                title={isNum(dollars) ? fmtMoneyFull(dollars) : undefined}
                sub={isNum(dollars) ? d.sub(fmtMoney(dollars)) : 'Not enough days to measure'}
              />
            )
          })}
        </MetricRow>
        {isNum(typical) && (
          <InsightBox
            label="In dollars"
            tone="bad"
            text={`On ${fmtMoney(value)}, a typical bad day costs around <strong>${fmtMoney(typical)}</strong>.${isNum(severe) ? ` A rare, severe day costs closer to <strong>${fmtMoney(severe)}</strong>.` : ''}`}
          />
        )}
      </section>

      <section className="card chart-card" aria-label="Against the benchmark">
        <h2 className="heading">Against the benchmark</h2>
        <MetricRow>
          {relative.map(r => (
            <MetricCard
              key={r.key}
              small
              label={term(r.key, r.label)}
              value={fmtRatio(r.v)}
              tone={r.v < 0 ? 'bad' : 'neutral'}
              sub={r.sub}
            />
          ))}
        </MetricRow>
        {(isNum(treynor) || isNum(infoRatio)) && <p className="card-note">Measured against {benchmarkLabel}.</p>}
      </section>

      <div className="split-2">
        <RollingCard
          title="Rolling volatility" metricKey="rolling_volatility" rows={volRows} win={win}
          series={SERIES.caution} area={AREAS.caution} full={vol} latest={latestVol} format={fmtPct}
          latestTone={volRising ? 'caution' : undefined}
          verdict={volRising
            ? 'Volatility is above its full-period level: swings have been bigger lately.'
            : 'Volatility is at or below its full-period level: swings have been smaller lately.'}
        />
        <RollingCard
          title="Rolling Sharpe" metricKey="rolling_sharpe" rows={sharpeRows} win={win}
          series={SERIES.portfolio} area={AREAS.portfolio} full={sharpe} latest={latestSharpe} format={fmtRatio}
          latestTone={latestSharpe < 0 ? 'loss' : undefined}
          verdict={`${sharpeUp
            ? 'Return per unit of risk has been better lately than over the full period.'
            : 'Return per unit of risk has been weaker lately than over the full period.'}${latestSharpe < 0 ? ' Below zero, a Treasury bill would have done better.' : ''}`}
        />
      </div>

      {corr && <CorrelationCard corr={corr} onTickerClick={onTickerClick} />}

      <section className="card chart-card" aria-label="Daily returns">
        <h2 className="heading">{term('daily_returns_distribution', 'Daily returns')}</h2>
        <InsightBox
          label="How to read this"
          text="Each bar counts the days whose gain or loss fell in that range, from big losses on the left to big gains on the right. A tight cluster in the middle means steady days. Bars far out to either side are sharp outlier days: a portfolio can look calm most of the time and still carry real downside risk."
          priority="secondary"
        />
        <ReturnHistogram
          portfolioReturns={portfolio_returns}
          varPct={asLoss(vc?.var_pct)}
          cvarPct={asLoss(vc?.cvar_pct)}
          varDollar={asLoss(vc?.var_dollar)}
          cvarDollar={asLoss(vc?.cvar_dollar)}
          confidence={vc?.confidence ?? 0.95}
        />
      </section>
    </div>
  )
}

const block = (w, h) => <span className="skeleton" style={{ width: w, height: h }} />

// The loaded layout with static blocks in place of the data.
export function RiskAnalysisSkeleton() {
  const card = (rows, body) => (
    <div className="card chart-card">
      {block(180, 28)}
      {rows && <MetricRow>{Array.from({ length: rows }, (_, i) => <MetricCardSkeleton key={i} small={rows === 2} />)}</MetricRow>}
      {body}
    </div>
  )
  const chart = <div className="chart-box chart-box--sm">{block('100%', '100%')}</div>
  return (
    <div className="tab-page tab-scroll-root" role="status" aria-label="Running the analysis">
      <StressTestSkeleton />
      <div className="insight">{block('40%', 14)}</div>
      {card(4)}
      {card(2)}
      <div className="split-2">{card(0, chart)}{card(0, chart)}</div>
      {card(0, <div className="chart-box chart-box--sm">{block('100%', '100%')}</div>)}
    </div>
  )
}
