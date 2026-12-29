import { useEffect, useRef, useState } from 'react'
import Comparison from '../pages/Comparison'
import InsightBox from './InsightBox'
import BusyNotice from './BusyNotice'
import Segmented from './Segmented'
import { fmtPct } from '../lib/format'
import { wholePercents } from '../lib/weights'

const PERIODS = ['1M', '3M', '6M', '1Y', '3Y', '5Y', 'Max'].map(p => ({ value: p, label: p }))
const MAX_TICKERS = 5

const sameTickers = (a, b) => !!a && !!b && [...a].sort().join() === [...b].sort().join()

// Moves one holding and splits what is left evenly over the others. A single
// holding is always 100%.
function withWeight(count, idx, pct) {
  if (count === 1) return [1]
  const mine = Math.max(0, Math.min(pct, 100))
  const each = Math.floor((100 - mine) / (count - 1))
  let extra = 100 - mine - each * (count - 1)
  return Array.from({ length: count }, (_, i) => (i === idx ? mine : each + (extra-- > 0 ? 1 : 0)) / 100)
}

function ConfigCard({ cardRef, compB, portfolios, tickersA, onRun }) {
  const { tickers, weights, period, portfolioValue, loading, hasRun, setTickers, setWeightsAll, setPeriod, setPortfolioValue, setEditing } = compB
  const [tickerInput, setTickerInput] = useState(tickers.join(', '))
  const percents = wholePercents(weights)

  const commitTickers = () => {
    const parsed = [...new Set(tickerInput.split(',').map(t => t.trim().toUpperCase()).filter(Boolean))].slice(0, MAX_TICKERS)
    if (!parsed.length) return setTickerInput(tickers.join(', '))
    setTickerInput(parsed.join(', '))
    if (parsed.join() !== tickers.join()) setTickers(parsed)
  }

  const load = id => {
    const p = portfolios.find(x => String(x.id) === id)
    if (!p) return
    const total = p.weights.reduce((a, b) => a + b, 0)
    setTickers(p.tickers)
    setTickerInput(p.tickers.join(', '))
    setWeightsAll(p.weights.map(w => w / total))
    setPeriod(p.period)
    setPortfolioValue(p.portfolio_value)
  }

  return (
    <section ref={cardRef} tabIndex={-1} className="card chart-card" aria-label="Set up Portfolio B">
      <div className="chart-card-head">
        <h2 className="heading">Set up Portfolio B</h2>
        {portfolios.length > 0 && (
          <select className="compare-saved" aria-label="Load a saved portfolio as Portfolio B" value="" onChange={e => load(e.target.value)}>
            <option value="" disabled>Load saved portfolio</option>
            {portfolios.map(p => {
              const isA = sameTickers(tickersA, p.tickers)
              return <option key={p.id} value={p.id} disabled={isA}>{p.name}{isA ? ' (Portfolio A)' : ''} · {p.tickers.join(', ')} · {p.period}</option>
            })}
          </select>
        )}
      </div>

      <div className="compare-fields">
        <div className="field">
          <label className="label" htmlFor="cmp-stocks">Stocks</label>
          <input
            id="cmp-stocks" className="num" value={tickerInput} placeholder="SPY, QQQ, GLD"
            autoCapitalize="characters" spellCheck={false}
            onChange={e => setTickerInput(e.target.value)}
            onBlur={commitTickers}
            onKeyDown={e => e.key === 'Enter' && commitTickers()}
          />
          <div className="field-hint">Comma separated tickers · max {MAX_TICKERS}</div>
        </div>
        <div className="field">
          <label className="label" htmlFor="cmp-value">Portfolio value</label>
          <div className="money-input">
            <span>$</span>
            <input id="cmp-value" className="num" type="number" min={1} value={portfolioValue} onChange={e => setPortfolioValue(parseFloat(e.target.value) || 1)} />
          </div>
        </div>
        <div className="field">
          <span className="label">Period</span>
          <Segmented num label="Portfolio B period" options={PERIODS} value={period} onChange={setPeriod} />
        </div>
      </div>

      <div className="field">
        <span className="label">Weights</span>
        <div className="compare-weights">
          {tickers.map((t, i) => (
            <div key={t} className="weight-row">
              <div className="weight-row-head">
                <span className="num">{t}</span>
                <span className="num">{fmtPct(percents[i] / 100, { digits: 0 })}</span>
              </div>
              <input
                type="range" min={0} max={100} value={percents[i]} disabled={tickers.length === 1}
                aria-label={`${t} weight`} aria-valuetext={`${percents[i]}%`}
                onChange={e => setWeightsAll(withWeight(tickers.length, i, parseInt(e.target.value)))}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="compare-actions">
        <button type="button" className="btn-primary" onClick={onRun} disabled={loading}>
          {loading ? 'Running...' : 'Run comparison'}
        </button>
        {hasRun && <button type="button" className="btn-quiet" onClick={() => setEditing(false)}>Cancel</button>}
      </div>
    </section>
  )
}

// Portfolio A is the main analysis; portfolio B is set up and run here.
export default function CompareWrapper({ dataA, runA, compB, portfolios = [], heavyLoading = false, heavyError, heavyRateLimited, onRetryHeavy }) {
  const { data: dataB, run: runB, loading, error, rateLimited, editing, setEditing, runComparison } = compB
  const onRun = () => runComparison(dataA?.benchmark)
  const onRetry = auto => runComparison(dataA?.benchmark, auto)

  // Opening and closing the set-up removes the button that was pressed, so the
  // focus moves to what took its place.
  const setupRef = useRef(null)
  const wasEditing = useRef(editing)
  useEffect(() => {
    if (wasEditing.current === editing) return
    wasEditing.current = editing
    if (document.activeElement === document.body) setupRef.current?.focus({ preventScroll: true })
  }, [editing])

  return (
    <div className="tab-page tab-scroll-root">
      <InsightBox
        label="Why the comparison matters"
        priority="primary"
        text="Two portfolios through the same maths: the same return, risk and Monte Carlo calculations run on both. See which one earned its risk, not just which one felt right."
      />

      {/* Outside the set-up card, so a failed second run still says so. */}
      {error && (rateLimited
        ? <BusyNotice busy={rateLimited} onRetry={onRetry} />
        : <div className="notice" role="alert">{error}</div>)}

      {editing ? <ConfigCard cardRef={setupRef} compB={compB} portfolios={portfolios} tickersA={runA?.tickers} onRun={onRun} /> : (
        <div className="compare-actions">
          <button type="button" className="btn-outline" onClick={onRun} disabled={loading}>{loading ? 'Running...' : 'Run again'}</button>
          <button ref={setupRef} type="button" className="btn-quiet" onClick={() => setEditing(true)}>Reconfigure Portfolio B</button>
        </div>
      )}

      {dataA && (
        <Comparison
          dataA={dataA} dataB={dataB} runA={runA} runB={runB}
          loadingB={loading} errorB={error}
          heavy={{ heavyLoading, heavyError, heavyRateLimited, onRetryHeavy }}
        />
      )}
    </div>
  )
}
