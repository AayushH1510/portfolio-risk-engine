import { EMPTY, fmtDate, fmtMoney, fmtMoneyFull, fmtPct, isNum, splitUnit } from '../lib/format'
import Figure from './Figure'
import HeroContours from './HeroContours'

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
      At its worst point {when}, your portfolio fell <span className="num"><Figure>{fmtPct(Math.abs(dd))}</Figure></span> from its peak.
      {Math.abs(loss) >= 0.5 && (
        <>
          {' '}On <span className="num" title={fmtMoneyFull(value)}><Figure>{fmtMoney(value)}</Figure></span>, that
          is <span className="num" title={fmtMoneyFull(loss)}><Figure>{fmtMoney(loss)}</Figure></span>.
        </>
      )}
    </>
  )
}

// The Dashboard's opening panel: the max drawdown on the signature gradient.
// Also in the landing page's preview, so it takes data and nothing else.
export default function HeroPanel({ dd, run, period, benchmark }) {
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
            <div className="hero-value num"><Figure>{figure}</Figure>{unit && <span className="unit">{unit}</span>}</div>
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
