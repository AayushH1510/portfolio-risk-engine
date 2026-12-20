import { useEffect, useState, useRef } from 'react'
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

function Row({ label, value }) {
  return <div className="drawer-row"><span>{label}</span><span className="num">{value}</span></div>
}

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
  const [loading, setLoading]     = useState(false)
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
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, padding: '12px 14px 8px' }}>
          <div style={{ minWidth: 0 }}>
            <div className="num" style={{ fontSize: 20, letterSpacing: '-0.04em' }}>{ticker}</div>
            {stock?.company_name && (
              <div className="label-line" style={{ fontSize: 12, color: 'var(--text-3)' }} title={stock.company_name}>{stock.company_name}</div>
            )}
          </div>
          <button type="button" className="btn-icon" onClick={handleClose} aria-label="Close"><CloseIcon size={12} /></button>
        </div>

        {loading && (
          <div role="status" aria-label={`Loading ${ticker}`} style={{ display: 'grid', gap: 6 }}>
            {(history ? [78, 160, 96, 260] : [78, 96, 260]).map(h => <div key={h} className="sidebar-section" style={{ height: h }}><span className="skeleton" style={{ width: '50%', height: 14 }} /></div>)}
          </div>
        )}

        {error && rateLimited && <BusyNotice onRetry={() => setRetryCount(c => c + 1)} />}

        {error && !rateLimited && (
          <div role="alert" className="sidebar-section">
            <div style={{ fontSize: 13, color: 'var(--text-2)' }}>{error}</div>
            <button type="button" className="btn-outline" onClick={() => setRetryCount(c => c + 1)}>Try again</button>
          </div>
        )}

        {stock && (
          <>
            <div className="sidebar-section" style={{ gap: 4 }}>
              <div className="num" style={{ fontSize: 28, fontWeight: 300, letterSpacing: '-0.06em', lineHeight: 1.2 }}>{fmtPrice(stock.price)}</div>
              <div className="num" style={{ fontSize: 12, color: fell ? 'var(--loss)' : 'var(--text-2)' }}>
                {fmtPrice(stock.change)} ({fmtPct(stock.change_pct, { digits: 2, signed: true })}) <span className="unit">today</span>
              </div>
            </div>

            {history && <PriceHistory history={history} />}

            {weight != null && (
              <div className="sidebar-section" style={{ gap: 0 }}>
                <div className="label" style={{ marginBottom: 4 }}>Portfolio position</div>
                <Row label="Weight" value={fmtPct(weight, { digits: 0 })} />
                <div className="drawer-row"><span>Sector</span><span style={{ minWidth: 0, color: 'var(--text-1)', textAlign: 'right' }}>{stock.sector ?? EMPTY}</span></div>
              </div>
            )}

            <div className="sidebar-section" style={{ gap: 0 }}>
              <div className="label" style={{ marginBottom: 4 }}>Fundamentals</div>
              <Row label="Market cap"     value={fmtMoneyCompact(stock.market_cap)} />
              <Row label="P/E ratio"      value={fmtMultiple(stock.pe_ratio)} />
              <Row label="EPS (TTM)"      value={fmtPrice(stock.eps)} />
              <Row label="52-week high"   value={fmtPrice(stock.week_52_high)} />
              <Row label="52-week low"    value={fmtPrice(stock.week_52_low)} />
              <Row label="Beta"           value={fmtRatio(stock.beta)} />
              <Row label="Dividend yield" value={stock.dividend_yield ? fmtPct(stock.dividend_yield) : 'None'} />
              <Row label="Average volume" value={fmtCount(stock.avg_volume)} />
            </div>
            <div style={{ padding: '4px 14px 8px', fontSize: 11, color: 'var(--text-3)' }}>Quote and fundamentals via Finnhub</div>
          </>
        )}
      </div>
    </>
  )
}
