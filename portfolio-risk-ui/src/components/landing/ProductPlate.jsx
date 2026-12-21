// The Dashboard, tilted: the app's own components and classes on the sample data,
// with a static growth chart. Everything the app would load (Recharts, the API
// client, auth) stays out.
import { SAMPLE } from '../../content/sampleData'
import { AREAS, SERIES, ZERO_LINE, pctAxis } from '../../lib/chartTheme'
import { getBenchmarkLabel, getBenchmarkPhrase } from '../../lib/benchmarks'
import { returnInsight } from '../../lib/dashboard'
import { fmtDate, fmtInt, fmtMonth, fmtPct } from '../../lib/format'
import { APP_VERSION } from '../../lib/version'
import HeroPanel from '../HeroPanel'
import { PlayIcon } from '../Icons'
import InsightBox from '../InsightBox'
import Logo from '../Logo'
import MetricCard, { MetricRow } from '../MetricCard'
import RiskGauge from '../RiskGauge'
import Segmented from '../Segmented'
import TickerLink from '../TickerLink'
import Plot, { PlotArea, PlotLine, scale } from './Plot'
import Preview from './Preview'
import { sampleMetrics } from './sampleMetrics'

const { run, data, growth, drawdown } = SAMPLE
const { annualised_return: ret, annualised_volatility: vol, max_drawdown: dd, var_cvar: vc, beta_alpha: ba, period } = data
const benchmark = getBenchmarkLabel(data.benchmark)
const { primary, secondary } = sampleMetrics
const insight = returnInsight({ ret, vsBenchmark: ret - ba.benchmark_return, benchmarkPhrase: getBenchmarkPhrase(data.benchmark), mc: data.monte_carlo })
const PERIODS = ['1M', '3M', '6M', '1Y', '3Y', '5Y', 'Max']

function PlateSidebar() {
  return (
    <div className="sidebar-shell">
      <div className="sidebar-brand"><Logo variant="mark" size={20} /><span className="heading">Varense</span><span className="label">{APP_VERSION}</span></div>
      <div className="sidebar-section">
        <div className="field"><span className="label">1. Stocks</span><input className="num" readOnly value={run.tickers.join(', ')} /></div>
        <div className="field">
          <span className="label">2. Portfolio value</span>
          <div className="money-input"><span>$</span><input className="num" readOnly value={run.portfolioValue} /></div>
        </div>
        <div className="field" style={{ gap: 10 }}>
          <span className="label">3. Weights</span>
          <Segmented value="pct" options={[{ value: 'pct', label: '% Split' }, { value: 'dollar', label: '$ Amount' }]} />
          {run.tickers.map((t, i) => {
            const share = Math.round(run.weights[i] * 100)
            const auto = i === run.tickers.length - 1
            return (
              <div key={t} className="weight-row">
                <div className="weight-row-head"><TickerLink ticker={t} /><span className="num">{share}%{auto && <span className="unit"> auto</span>}</span></div>
                {auto ? <div className="weight-auto" style={{ '--fill': `${share}%` }} /> : <input type="range" readOnly value={share} />}
              </div>
            )
          })}
        </div>
        <div className="field"><span className="label">4. Period</span><Segmented num columns={4} value={run.period} options={PERIODS.map(p => ({ value: p, label: p }))} /></div>
        <div className="field"><span className="label">5. Risk window</span><input readOnly value="30d · standard" /></div>
        <div className="field"><span className="label">6. Benchmark</span><input readOnly value={`${benchmark} (${data.benchmark})`} /></div>
      </div>
      <div className="sidebar-actions"><div className="btn-primary"><PlayIcon />Run analysis</div></div>
    </div>
  )
}

function GrowthCard() {
  const axis = pctAxis(growth, ['portfolio', 'benchmark'])
  const x = scale(0, growth.length - 1)
  const y = scale(...axis.domain)
  const line = key => growth.map((row, i) => [x(i), y(row[key])])
  return (
    <div className="card chart-card">
      <div className="chart-card-head">
        <span className="heading">Portfolio growth</span>
        <div className="legend">
          <span className="legend-item"><span className="legend-line" style={{ color: 'var(--text-1)' }} />Your portfolio</span>
          <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'var(--text-4)' }} />{benchmark}</span>
        </div>
      </div>
      <Plot
        height={250}
        xTicks={[0.06, 0.28, 0.5, 0.72, 0.94].map(at => ({ at, label: fmtMonth(growth[Math.round(at * (growth.length - 1))].date) }))}
        yTicks={axis.ticks.map(v => ({ at: y(v), label: axis.tickFormatter(v) }))}
      >
        <PlotArea data={line('portfolio')} base={y(0)} fill={AREAS.portfolio.fill} />
        <PlotLine data={[[0, y(0)], [1, y(0)]]} series={{ ...ZERO_LINE, strokeWidth: 1 }} />
        <PlotLine data={line('benchmark')} series={SERIES.benchmark} />
        <PlotLine data={line('portfolio')} series={SERIES.portfolio} />
      </Plot>
      <InsightBox label="Return" tone={insight.tone} text={insight.text} />
    </div>
  )
}

function DrawdownCard() {
  const rows = drawdown.map(v => ({ v }))
  const axis = pctAxis(rows, ['v'], 3)
  const x = scale(0, rows.length - 1)
  const y = scale(...axis.domain)
  const line = drawdown.map((v, i) => [x(i), y(v)])
  return (
    <div className="card chart-card">
      <div className="label">Drawdown</div>
      <Plot height={130} xTicks={[]} yTicks={axis.ticks.map(v => ({ at: y(v), label: axis.tickFormatter(v) }))}>
        <PlotArea data={line} base={y(0)} fill={AREAS.loss.fill} />
        <PlotLine data={line} series={SERIES.loss} />
      </Plot>
      <div className="worst-drop">Worst drop <span className="num" style={{ color: 'var(--loss)' }}>{fmtPct(dd)}</span></div>
    </div>
  )
}

const Metrics = ({ items, small }) => (
  <MetricRow>
    {items.map(m => <MetricCard key={m.key} small={small} label={m.label} value={m.format(m.value)} tone={m.tone} sub={m.sub} />)}
  </MetricRow>
)

export default function ProductPlate({ block }) {
  return (
    <section className="site-plate">
      <div data-parallax="0.22" className="site-wrap preview">
        <Preview description={`The Varense dashboard for a sample portfolio of ${run.tickers.join(', ')}: annual return ${fmtPct(ret)}, volatility ${fmtPct(vol)}, max drawdown ${fmtPct(dd)}, and a chart of growth against the ${benchmark}.`}>
          <div className="plate">
            <PlateSidebar />
            <div className="plate-main">
              <div className="tab-bar">
                <div className="tab-bar-scroll">
                  {block.tabs.map((tab, i) => (
                    <span key={tab} className="app-tab-btn" aria-current={i === 0 ? 'page' : undefined}>{tab}{i === 0 && <span className="tab-underline" />}</span>
                  ))}
                </div>
              </div>
              <div className="pill-row plate-wide">
                {[fmtDate(period.start), fmtDate(period.end), `${fmtInt(period.n_days)} trading days`, `${period.n_years}yr`].map(p => <span key={p} className="pill num">{p}</span>)}
              </div>
              <HeroPanel dd={dd} run={run} period={period} benchmark={benchmark} />
              <Metrics items={primary} />
              <div className="plate-wide"><Metrics items={secondary} small /></div>
              <div className="dashboard-split">
                <div className="dashboard-split__main"><GrowthCard /></div>
                <div className="dashboard-split__side plate-wide"><RiskGauge vol={vol} drawdown={dd} varPct={vc.var_pct} /><DrawdownCard /></div>
              </div>
            </div>
          </div>
        </Preview>
      </div>
    </section>
  )
}
