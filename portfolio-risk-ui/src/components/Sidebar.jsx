import { useState, useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'
import SavedPortfolios from './SavedPortfolios'
import Logo from './Logo'
import ExportPDF from './ExportPDF'
import ExportCSV from './ExportCSV'
import Segmented from './Segmented'
import TickerLink from './TickerLink'
import { CheckIcon, PlayIcon, SpinnerIcon } from './Icons'
import useOverlay from '../hooks/useOverlay'
import { BENCHMARKS } from '../lib/benchmarks'
import { fmtMoney, fmtMoneyFull, fmtPct } from '../lib/format'
import { equalWeights, isEvenSplit, wholeDollars, wholePercents } from '../lib/weights'
import { APP_VERSION } from '../lib/version'

const PERIODS = ['1M', '3M', '6M', '1Y', '3Y', '5Y', 'Max']
const WINDOWS = [
  { val: 20, label: '20d · reactive' },
  { val: 30, label: '30d · standard' },
  { val: 60, label: '60d · smooth' },
  { val: 90, label: '90d · long term' },
]

const SIDEBAR_MIN = 220
const SIDEBAR_MAX = 400
const SIDEBAR_STORAGE_KEY = 'varense-sidebar-width'

// index.css's --sidebar-width is the source of truth for the default (see
// DESIGN.md) — only read a hardcoded fallback here for the rare case this
// runs before the stylesheet has applied (or in a non-browser context).
function getInitialSidebarWidth() {
  if (typeof window === 'undefined') return 280
  const stored = parseInt(localStorage.getItem(SIDEBAR_STORAGE_KEY), 10)
  if (!Number.isNaN(stored)) return Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, stored))
  const cssValue = parseInt(getComputedStyle(document.documentElement).getPropertyValue('--sidebar-width'), 10)
  return Number.isNaN(cssValue) ? 280 : cssValue
}

export default function Sidebar({
  tickers, weights, period, portfolioValue,
  benchmark, rollingWindow,
  setTickers, setWeightsAll, setPeriod,
  portfolios, onSavePortfolio, onLoadPortfolio, onDeletePortfolio,
  setPortfolioValue, setBenchmark, setRollingWindow,
  onRun, loading, onTickerClick,
  data, run, hasRun, drawerOpen, tourActive, onCloseDrawer,
  user, authLoading, onSignOut, onShowAuth,
  sectorData, comparison, stressTestData, valuationData,
}) {
  const [sidebarWidth, setSidebarWidth]   = useState(getInitialSidebarWidth)
  const asideRef = useRef(null)
  // The Run button shows a tick for two seconds after each successful run.
  const [justRan, setJustRan] = useState(false)
  useEffect(() => {
    if (!run) return
    setJustRan(true)
    const t = setTimeout(() => setJustRan(false), 2000)
    return () => clearTimeout(t)
  }, [run])
  // Reactive, not computed once — a live resize/rotate (not just the
  // initial load) needs to release the drawer-only behaviour below the
  // moment the viewport crosses back over --breakpoint-tablet. Same
  // real-capability-detection pattern as MetricTooltip's (hover: hover)
  // check, applied to a value that can change after mount rather than one
  // that can't.
  const [isNarrow, setIsNarrow] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(max-width: 1023px)').matches
  )

  useEffect(() => {
    const mql = window.matchMedia('(max-width: 1023px)')
    const handler = (e) => setIsNarrow(e.matches)
    mql.addEventListener('change', handler)
    return () => mql.removeEventListener('change', handler)
  }, [])

  const isDrawerActive = drawerOpen && isNarrow

  // Body scroll lock, focus trap, and focus in/out — only while genuinely
  // acting as an overlay drawer (isDrawerActive), not just because
  // drawerOpen happens to be true at a width where CSS has already put the
  // sidebar back in the normal flex row. See useOverlay.js. During the tour
  // the tour's own popover holds the focus instead.
  useOverlay(isDrawerActive && !tourActive, asideRef, onCloseDrawer)

  const [tickerInput, setTickerInput]     = useState(tickers.join(', '))
  const [inputMode, setInputMode]         = useState('pct')
  const [useCustomDate, setUseCustomDate] = useState(false)
  const [customStart, setCustomStart]     = useState({ day: '01', month: '01', year: '2022' })
  const [customEnd, setCustomEnd]         = useState({
    day:   new Date().getDate().toString().padStart(2, '0'),
    month: (new Date().getMonth() + 1).toString().padStart(2, '0'),
    year:  new Date().getFullYear().toString(),
  })
  useEffect(() => {
    setTickerInput(tickers.join(', '))
  }, [tickers.join(',')])

  // .sidebar-shell takes its width from --sidebar-width.
  useEffect(() => {
    document.documentElement.style.setProperty('--sidebar-width', `${sidebarWidth}px`)
  }, [sidebarWidth])

  const handleResizeStart = (e) => {
    e.preventDefault()
    const startX     = e.clientX
    const startWidth = sidebarWidth

    const onMove = (moveEvent) => {
      const next = Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, startWidth + (moveEvent.clientX - startX)))
      setSidebarWidth(next)
    }
    const onUp = () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
      // Persist only on drag end, not every intermediate mousemove — a
      // functional update so this reads whatever the latest width actually
      // settled on rather than a value closed over at drag-start.
      setSidebarWidth(w => {
        localStorage.setItem(SIDEBAR_STORAGE_KEY, String(w))
        return w
      })
    }

    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
  }

  const handleTickerBlur = () => {
    const parsed = tickerInput.split(',').map(t => t.trim().toUpperCase()).filter(Boolean)
    if (parsed.length > 0) {
      setTickers(parsed.slice(0, 5))
      if (inputMode === 'dollar') setWeightsAll(equalWeights(Math.min(parsed.length, 5)))
    }
    if (parsed.length > 5) setTickerInput(parsed.slice(0, 5).join(', '))
  }

  // An even split is held as whole percents (34/33/33) until someone asks for
  // dollars, where it should be even to the dollar.
  const changeInputMode = mode => {
    setInputMode(mode)
    if (mode === 'dollar' && isEvenSplit(weights)) setWeightsAll(equalWeights(tickers.length))
  }

  // Both read straight from the weights, so the sidebar always shows what the
  // next run will use.
  const weightPct  = wholePercents(weights)
  const dollarAmts = wholeDollars(weights, portfolioValue)

  const handlePctChange = (idx, newPct) => {
    const isLast = idx === tickers.length - 1
    if (isLast) return
    const newW     = [...weightPct]
    const otherSum = newW.reduce((s, v, i) => i !== idx && i !== tickers.length - 1 ? s + v : s, 0)
    const maxVal   = 100 - otherSum
    newW[idx] = Math.max(0, Math.min(newPct, maxVal))
    const usedSum = newW.reduce((s, v, i) => i !== tickers.length - 1 ? s + v : s, 0)
    newW[tickers.length - 1] = Math.max(0, 100 - usedSum)
    setWeightsAll(newW.map(v => v / 100))
  }

  const handleDollarChange = (idx, val) => {
    const clamped   = Math.max(0, Math.min(val, portfolioValue))
    const remaining = portfolioValue - clamped
    const newAmts   = [...dollarAmts]
    newAmts[idx]    = clamped
    const others      = newAmts.map((v, i) => ({ i, v })).filter(o => o.i !== idx)
    const totalOthers = others.reduce((s, o) => s + o.v, 0)
    others.forEach((o, j) => {
      if (j === others.length - 1) {
        const sumSoFar = others.slice(0, j).reduce((s, oo) => s + newAmts[oo.i], 0)
        newAmts[o.i] = Math.max(0, remaining - sumSoFar)
      } else {
        const share  = totalOthers > 0 ? o.v / totalOthers : 1 / others.length
        newAmts[o.i] = Math.max(0, Math.round(remaining * share))
      }
    })
    const total = newAmts.reduce((s, v) => s + v, 0)
    const drift = portfolioValue - total
    if (drift !== 0) {
      const lastOther = others[others.length - 1]
      if (lastOther) newAmts[lastOther.i] = Math.max(0, newAmts[lastOther.i] + drift)
    }
    setWeightsAll(newAmts.map(v => v / portfolioValue))
  }

  const weightRow = (i, { text, share, slider, scale }) => {
    const isLast = i === tickers.length - 1
    return (
      <div key={tickers[i]} className="weight-row">
        <div className="weight-row-head">
          <TickerLink ticker={tickers[i]} onClick={t => onTickerClick?.(t, weights[i])} />
          <span className="num">{text}{isLast && <span className="unit"> auto</span>}</span>
        </div>
        {isLast
          ? <div className="weight-auto" style={{ '--fill': `${share}%` }} />
          : <input type="range" aria-label={`${tickers[i]} weight`} aria-valuetext={text} {...slider} />}
        {scale}
      </div>
    )
  }

  const runState = loading ? 'loading' : justRan ? 'done' : 'idle'

  return (
    <aside
      ref={asideRef}
      tabIndex={-1}
      role={isDrawerActive ? 'dialog' : undefined}
      aria-modal={isDrawerActive ? 'true' : undefined}
      aria-label="Portfolio settings"
      className={`sidebar-shell${drawerOpen ? ' sidebar-open' : ''}`}
    >
      <div className="sidebar-brand">
        <Link to="/" title="Varense home">
          <Logo variant="mark" size={20} />
          <span className="heading">Varense</span>
        </Link>
        <span className="label">{APP_VERSION}</span>
      </div>

      <div className="sidebar-scroll">
        <SavedPortfolios
          portfolios={portfolios}
          onLoad={onLoadPortfolio}
          onDelete={onDeletePortfolio}
          onSave={onSavePortfolio}
          currentTickers={tickers}
          currentWeights={weights}
          currentPeriod={period}
          currentPortfolioValue={portfolioValue}
        />

        <section className="sidebar-section">
          <div className="field" data-tour="stocks">
            <label className="label" htmlFor="sb-stocks">1. Stocks</label>
            <input
              id="sb-stocks"
              className="num"
              value={tickerInput}
              onChange={e => setTickerInput(e.target.value)}
              onBlur={handleTickerBlur}
              onKeyDown={e => e.key === 'Enter' && handleTickerBlur()}
              placeholder="AAPL, MSFT, GOOGL"
              autoCapitalize="characters"
              spellCheck={false}
            />
            <div className="field-hint">Comma separated tickers · max 5, works best with 3</div>
          </div>

          <div className="field">
            <label className="label" htmlFor="sb-value">2. Portfolio value</label>
            <div className="money-input">
              <span>$</span>
              <input
                id="sb-value" className="num"
                type="number" min={1} value={portfolioValue}
                onChange={e => setPortfolioValue(parseFloat(e.target.value) || 1)}
              />
            </div>
          </div>

          <div className="field" data-tour="weights" style={{ gap: 10 }}>
            <span className="label">3. Weights</span>
            <Segmented
              label="Weight mode"
              value={inputMode}
              onChange={changeInputMode}
              options={[{ value: 'pct', label: '% Split' }, { value: 'dollar', label: '$ Amount' }]}
            />

            {inputMode === 'pct' && (
              <>
                {tickers.map((_, i) => weightRow(i, {
                  text: `${weightPct[i]}%`,
                  share: weightPct[i],
                  slider: { min: 0, max: 100, value: weightPct[i], onChange: e => handlePctChange(i, parseInt(e.target.value)) },
                }))}
                <div className="field-hint num">100% allocated</div>
              </>
            )}

            {inputMode === 'dollar' && (
              <>
                {tickers.map((_, i) => weightRow(i, {
                  text: fmtMoneyFull(dollarAmts[i]),
                  share: (dollarAmts[i] / portfolioValue) * 100,
                  slider: {
                    min: 0, max: portfolioValue,
                    step: Math.max(1, Math.round(portfolioValue / 200)),
                    value: Math.round(dollarAmts[i]),
                    onChange: e => handleDollarChange(i, parseFloat(e.target.value)),
                  },
                  scale: (
                    <div className="weight-row-scale num">
                      <span>{fmtMoney(0)}</span>
                      <span>{fmtPct(dollarAmts[i] / portfolioValue, { digits: 0 })}</span>
                      <span>{fmtMoney(portfolioValue)}</span>
                    </div>
                  ),
                }))}
                <div className="field-hint num">{fmtMoneyFull(portfolioValue)} allocated</div>
              </>
            )}
          </div>

          <div className="field" data-tour="period">
            <span className="label">4. Period</span>
            <Segmented
              label="Period"
              num
              columns={4}
              value={useCustomDate ? null : period}
              onChange={p => { setPeriod(p); setUseCustomDate(false) }}
              options={PERIODS.map(p => ({ value: p, label: p }))}
            />
            <button
              type="button"
              className="btn-quiet btn-sm"
              aria-pressed={useCustomDate}
              onClick={() => setUseCustomDate(v => !v)}
            >
              Custom dates
            </button>

            {useCustomDate && [
              { label: 'Start', state: customStart, set: setCustomStart },
              { label: 'End',   state: customEnd,   set: setCustomEnd   },
            ].map(({ label, state, set }) => (
              <div key={label} className="field" role="group" aria-label={`${label} date`}>
                <span className="field-hint">{label}</span>
                <div className="date-selects">
                  <select aria-label="Day" value={state.day} onChange={e => set(s => ({ ...s, day: e.target.value }))}>
                    {Array.from({ length: 31 }, (_, i) => (i + 1).toString().padStart(2, '0')).map(d => (
                      <option key={d} value={d}>{d}</option>
                    ))}
                  </select>
                  <select aria-label="Month" value={state.month} onChange={e => set(s => ({ ...s, month: e.target.value }))}>
                    {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'].map((name, i) => {
                      const m = String(i + 1).padStart(2, '0')
                      return <option key={m} value={m}>{name}</option>
                    })}
                  </select>
                  <select aria-label="Year" value={state.year} onChange={e => set(s => ({ ...s, year: e.target.value }))}>
                    {Array.from({ length: 15 }, (_, i) => (new Date().getFullYear() - i).toString()).map(y => (
                      <option key={y} value={y}>{y}</option>
                    ))}
                  </select>
                </div>
              </div>
            ))}
          </div>

          <div className="field">
            <label className="label" htmlFor="sb-window">5. Risk window</label>
            <select id="sb-window" value={rollingWindow} onChange={e => setRollingWindow(parseInt(e.target.value))}>
              {WINDOWS.map(w => <option key={w.val} value={w.val}>{w.label}</option>)}
            </select>
          </div>

          <div className="field">
            <label className="label" htmlFor="sb-benchmark">6. Benchmark</label>
            <select id="sb-benchmark" value={benchmark ?? 'none'} onChange={e => setBenchmark(e.target.value === 'none' ? null : e.target.value)}>
              {BENCHMARKS.map(b => <option key={b.ticker} value={b.ticker}>{b.label} ({b.ticker})</option>)}
              <option value="none">None</option>
            </select>
          </div>
        </section>
      </div>

      <div className="sidebar-actions">
        <button
          data-tour="run-analysis"
          className="btn-primary run-btn"
          onClick={() => onRun(useCustomDate ? {
            start: `${customStart.year}-${customStart.month}-${customStart.day}`,
            end:   `${customEnd.year}-${customEnd.month}-${customEnd.day}`,
          } : null)}
          disabled={loading}
        >
          <span className="icon-swap">
            <PlayIcon data-off={runState !== 'idle' || undefined} />
            <SpinnerIcon data-off={runState !== 'loading' || undefined} />
            <CheckIcon data-off={runState !== 'done' || undefined} />
          </span>
          {{ idle: 'Run analysis', loading: 'Analysing…', done: 'Analysis ready' }[runState]}
        </button>

        {/* Export: the header's copy is hidden below 1024px. */}
        {hasRun && (
          <div className="sidebar-export-actions">
            <ExportPDF data={data} tickers={tickers} weights={weights} portfolioValue={portfolioValue} sectorData={sectorData} comparison={comparison} stressTestData={stressTestData} valuationData={valuationData} />
            <ExportCSV data={data} tickers={tickers} weights={weights} />
          </div>
        )}

        {/* Account: the header's copy is hidden on a phone. */}
        <div className="sidebar-account-actions">
          {authLoading ? null : user ? (
            <>
              <span className="label-line" style={{ paddingLeft: 8, fontSize: 12, color: 'var(--text-2)' }} title={user.email}>{user.email}</span>
              <button type="button" className="btn-quiet" onClick={onSignOut}>Sign out</button>
            </>
          ) : (
            <button type="button" className="btn-outline" style={{ flex: 1 }} onClick={onShowAuth}>Sign in</button>
          )}
        </div>
      </div>

      {/* Mouse only: hidden on touch screens and below 1024px. */}
      <div className="sidebar-resize-handle" onMouseDown={handleResizeStart} title="Drag to resize" />
    </aside>
  )
}
