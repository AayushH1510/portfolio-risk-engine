import { useEffect, useState, useRef } from 'react'
import Figure from './Figure'
import {
  ComposedChart, Line, ReferenceLine, XAxis, YAxis, Tooltip, ResponsiveContainer,
} from 'recharts'
import { isRateLimited } from '../lib/rateLimit'
import BusyNotice from './BusyNotice'
import { ChartTooltip, SquareMarker } from './ChartParts'
import { CloseIcon } from './Icons'
import { CURSOR, SERIES, ZERO_LINE, drawIn } from '../lib/chartTheme'
import { EMPTY, fmtCount, fmtDate, fmtMoneyCompact, fmtMultiple, fmtPct, fmtPrice, fmtRatio } from '../lib/format'
import useOverlay from '../hooks/useOverlay'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// Stands in for a figure that is still loading, on a line of the same height.
const Pending = ({ width = 56 }) => <span className="skeleton drawer-pending" style={{ width }} />

const Row = ({ label, children }) => <div className="drawer-row"><span>{label}</span><span className="num">{children}</span></div>

const FUNDAMENTALS = [
  ['Market cap',     s => fmtMoneyCompact(s.market_cap, { currency: s.currency })],
  ['P/E ratio',      s => fmtMultiple(s.pe_ratio)],
  ['EPS (TTM)',      s => fmtPrice(s.eps, { currency: s.eps_currency })],
  ['52-week high',   s => fmtPrice(s.week_52_high, { currency: s.currency })],
  ['52-week low',    s => fmtPrice(s.week_52_low, { currency: s.currency })],
  ['Beta',           s => fmtRatio(s.beta)],
  ['Dividend yield', s => (s.dividend_yield ? fmtPct(s.dividend_yield) : 'None')],
  ['Average volume', s => fmtCount(s.avg_volume)],
]

// Price change over the end of the analysed period, from the returns the last run
// already downloaded. `history` is [{ date, change }], starting at 0%.
function PriceHistory({ history }) {
  const total = history[history.length - 1].change
  return (
    <div className="sidebar-section">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
        <span className="label">Last {history.length} trading days</span>
        <span className="num" style={{ fontSize: 12, color: total < 0 ? 'var(--loss)' : 'var(--text-1)' }}>{fmtPct(total, { signed: true })}</span>
      </div>
      <div className="chart-box" style={{ minHeight: 84 }}>
        <div className="chart-fill">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={history} margin={{ top: 6, right: 4, bottom: 6, left: 4 }}>
              <XAxis dataKey="date" hide />
              <YAxis domain={['auto', 'auto']} hide />
              <ReferenceLine {...ZERO_LINE} />
              <Tooltip isAnimationActive={false} cursor={CURSOR} content={({ label, ...p }) => <ChartTooltip {...p} label={fmtDate(label)} format={v => fmtPct(v, { signed: true })} />} />
              <Line {...(total < 0 ? SERIES.loss : SERIES.portfolio)} {...drawIn()} dataKey="change" name="Change" activeDot={<SquareMarker />} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div style={{ fontSize: 11, color: 'var(--text-3)' }}>{fmtDate(history[0].date)} to {fmtDate(history[history.length - 1].date)}</div>
    </div>
  )
}

const FETCH_TIMEOUT_MS = 15000

export default function StockDrawer({ ticker, weight, history, onClose }) {
  const [stock, setStock]         = useState(null)
  const [loading, setLoading]     = useState(true)
  const [error, setError]         = useState(null)
  const [rateLimited, setRateLimited] = useState(false)
  const [visible, setVisible]     = useState(false)
  // Bumped by the retry button below to force the fetch effect to re-run
  // for the same ticker — its value never means anything beyond "changed
  // since last time".
  const [retryCount, setRetryCount] = useState(0)
  const drawerRef = useRef(null)

  // Animate in
  useEffect(() => {
    if (ticker) {
      setVisible(false)
      requestAnimationFrame(() => requestAnimationFrame(() => setVisible(true)))
    }
  }, [ticker])

  // Fetch data — AbortController-backed with a client-side timeout. Before
  // this, a slow/queued backend response left `loading` true forever: the
  // only two places it was ever cleared were this fetch's own .then/.catch,
  // and neither fires if the fetch itself never settles. `cancelled` guards
  // against a still-in-flight request from a *previous* ticker (or from
  // before the drawer closed) landing after the effect has already moved
  // on — the drawer closing sets `ticker` to null (App.jsx's closeDrawer),
  // which re-runs this effect and fires the cleanup below, aborting
  // whatever was in flight; a fresh ticker does the same before starting
  // its own fetch.
  useEffect(() => {
    if (!ticker) return
    let cancelled = false
    setLoading(true)
    setError(null)
    setRateLimited(false)
    setStock(null)

    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS)

    fetch(`${API}/stock-detail/${ticker}`, { signal: controller.signal })
      .then(async r => {
        const d = await r.json()
        if (!r.ok) {
          if (isRateLimited(r.status, d.detail)) {
            const busy = new Error(d.detail)
            busy.rateLimited = true
            throw busy
          }
          throw new Error(d.detail || 'Could not load data')
        }
        if (cancelled) return
        setStock(d)
        setLoading(false)
      })
      .catch(e => {
        if (cancelled) return
        const message = e.name === 'AbortError'
          ? 'Taking too long to respond. Please try again.'
          : (e.message || 'Could not load data')
        setRateLimited(e.rateLimited === true)
        setError(message)
        setLoading(false)
      })
      .finally(() => clearTimeout(timeoutId))

    return () => {
      cancelled = true
      clearTimeout(timeoutId)
      controller.abort()
    }
  }, [ticker, retryCount])

  const handleClose = () => {
    setVisible(false)
    setTimeout(onClose, 220)
  }

  // Escape to close, Tab kept inside, focus returned to the ticker.
  useOverlay(!!ticker, drawerRef, handleClose)

  if (!ticker) return null

  const fell = stock?.change_pct < 0
  const value = (get, width) => (stock ? get(stock) : <Pending width={width} />)

  return (
    <>
      <div className="drawer-backdrop" onClick={handleClose} style={{ opacity: visible ? 1 : 0 }} />

      <div
        ref={drawerRef}
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label={`${ticker} details`}
        tabIndex={-1}
        style={{ transform: visible ? 'none' : 'translateX(100%)' }}
      >
        <div className="drawer-head">
          <div style={{ minWidth: 0 }}>
            <h2 className="num">{ticker}</h2>
            <div className="label-line drawer-company" title={stock?.company_name}>{loading ? <Pending width={120} /> : stock?.company_name}</div>
          </div>
          <button type="button" className="drawer-close" onClick={handleClose} aria-label="Close"><CloseIcon size={16} stroke={1.5} /></button>
        </div>

        {/* While loading, the sections are already in place with the figures
            blanked out, so nothing moves when they arrive. */}
        <div className="drawer-scroll" aria-busy={loading}>
          {loading && <span role="status" className="visually-hidden">Loading {ticker}</span>}

          {error && rateLimited && <BusyNotice onRetry={() => setRetryCount(c => c + 1)} />}

          {error && !rateLimited && (
            <div role="alert" className="sidebar-section">
              <div style={{ fontSize: 13, color: 'var(--text-2)' }}>{error}</div>
              <button type="button" className="btn-outline" onClick={() => setRetryCount(c => c + 1)}>Try again</button>
            </div>
          )}

          {!error && (
            <div className="sidebar-section drawer-quote">
              <div className="num drawer-price">{value(s => <Figure>{fmtPrice(s.price)}</Figure>, 130)}</div>
              <div className="num" style={{ fontSize: 12, color: fell ? 'var(--loss)' : 'var(--text-2)' }}>
                {value(s => <>{fmtPrice(s.change)} ({fmtPct(s.change_pct, { digits: 2, signed: true })}) <span className="unit">today</span></>, 150)}
              </div>
            </div>
          )}

          {/* From the last analysis, so it needs no quote and shows either way. */}
          {history && <PriceHistory history={history} />}

          {!error && (
            <>
              {weight != null && (
                <div className="sidebar-section" style={{ gap: 0 }}>
                  <h3 className="label" style={{ marginBottom: 4 }}>Portfolio position</h3>
                  <Row label="Weight">{fmtPct(weight, { digits: 0 })}</Row>
                  <div className="drawer-row"><span>Sector</span><span style={{ minWidth: 0, color: 'var(--text-1)', textAlign: 'right' }}>{value(s => s.sector ?? EMPTY, 90)}</span></div>
                </div>
              )}

              <div className="sidebar-section" style={{ gap: 0 }}>
                <h3 className="label" style={{ marginBottom: 4 }}>Fundamentals</h3>
                {FUNDAMENTALS.map(([label, get]) => <Row key={label} label={label}>{value(get)}</Row>)}
              </div>
              <div className="drawer-source">
                Quote and fundamentals via Finnhub.
                {stock?.listing && stock.listing !== ticker && ` Company figures come from the ${stock.listing} listing. EPS, the 52-week range and average volume are left blank because that listing’s would not apply to ${ticker} shares.`}
                {stock?.eps != null && stock.eps_currency && stock.eps_currency !== stock.currency && ` EPS is per ordinary share in ${stock.eps_currency}, the currency of the company’s accounts.`}
              </div>
            </>
          )}
        </div>
      </div>
    </>
  )
}
