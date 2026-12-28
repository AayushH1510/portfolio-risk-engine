import { EMPTY, fmtMoney, fmtMoneyFull, fmtPct, isNum, splitUnit } from '../lib/format'
import { periodPhrase } from '../lib/sharedPeriod'
import Figure from './Figure'
import HeroContours from './HeroContours'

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
  const when = periodPhrase(run.period, period)
  const label = `Max drawdown · ${run.tickers.join(' / ')} · ${period.short?.length ?? run.period ?? 'Custom dates'}`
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
