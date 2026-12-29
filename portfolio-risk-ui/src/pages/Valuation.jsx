import { useEffect, useState } from 'react'
import axios from 'axios'
import BusyNotice from '../components/BusyNotice'
import InsightBox from '../components/InsightBox'
import MetricTooltip from '../components/MetricTooltip'
import ScrollX from '../components/ScrollX'
import Segmented from '../components/Segmented'
import TickerLink from '../components/TickerLink'
import { NoteSwap } from '../components/HeavyTierPending'
import { errorMessage } from '../lib/errorMessage'
import { busyFromError } from '../lib/rateLimit'
import { EMPTY, fmtMoneyCompact, fmtMoneyFull, fmtMultiple, fmtPct, fmtRatio, isNum } from '../lib/format'
import { hasFundamentals, rankHoldings, valuationInsight } from '../lib/valuation'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const COLUMNS = [
  { key: 'ps_ratio',     label: 'P/S',          text: s => fmtMultiple(s.ps_ratio) },
  { key: 'ev_ebitda',    label: 'EV/EBITDA',    text: s => fmtMultiple(s.ev_ebitda) },
  { key: 'gross_margin', label: 'Gross margin', text: s => fmtPct(s.gross_margin) },
  { key: 'rev_growth',   label: 'Growth',       text: s => fmtPct(s.rev_growth, { signed: true }) },
  { key: 'market_cap',   label: 'Market cap',   text: s => fmtMoneyCompact(s.market_cap, { currency: s.currency }), title: s => fmtMoneyFull(s.market_cap, { currency: s.currency }) },
  { key: 'vg_score',     label: 'Score',        text: s => fmtRatio(s.vg_score) },
]

// Metrics with `revenue` are built on reported revenue, which the API drops for banks.
const BANK_NOTE = 'Revenue data is not reliable for banks'
const METRICS = [
  { key: 'ps_ratio',      label: 'Price to sales', note: 'Price per $1 of revenue', revenue: true,        text: s => fmtMultiple(s.ps_ratio) },
  { key: 'ev_ebitda',     label: 'EV/EBITDA',      note: 'Company value against earnings', text: s => fmtMultiple(s.ev_ebitda) },
  { key: 'gross_margin',  label: 'Gross margin',   note: 'Kept after cost of goods', revenue: true,       text: s => fmtPct(s.gross_margin) },
  { key: 'profit_margin', label: 'Net margin',     note: 'Kept after all costs', revenue: true,           text: s => fmtPct(s.profit_margin) },
  { key: 'rev_growth',    label: 'Revenue growth', note: 'Year over year', revenue: true,                 text: s => fmtPct(s.rev_growth, { signed: true }) },
  // Percent already, unlike the other fractions.
  { key: 'debt_equity',   label: 'Debt to equity', note: 'Leverage',                       text: s => fmtPct(isNum(s.debt_equity) ? s.debt_equity / 100 : null, { digits: 0 }) },
  { key: 'current_ratio', label: 'Current ratio',  note: 'Short-term liquidity',           text: s => fmtMultiple(s.current_ratio, { digits: 2 }) },
  { key: 'roe',           label: 'Return on equity', note: 'Profit on shareholder capital', text: s => fmtPct(s.roe) },
  { key: 'beta',          label: 'Beta',           note: 'Market sensitivity', explain: 'stock_beta', text: s => fmtRatio(s.beta) },
  { key: 'market_cap',    label: 'Market cap',     note: 'Total company value',            text: s => fmtMoneyCompact(s.market_cap, { currency: s.currency }), title: s => fmtMoneyFull(s.market_cap, { currency: s.currency }) },
]

const lossStyle = v => (isNum(v) && v < 0 ? { color: 'var(--loss)' } : undefined)
const SEVERITY = { high: { text: 'High', color: 'var(--loss)' }, medium: { text: 'Medium', color: 'var(--caution)' }, low: { text: 'Low', color: 'var(--text-3)' } }
const CATEGORY = { accounting: 'Accounting', concentration: 'Leverage and ownership', competitive: 'Competitive' }
const FUND_TEXT = 'Fund or ETF: company ratios don’t apply'

function useFundamentals(tickers, onLoaded) {
  const key = tickers.join(',')
  const [state, setState] = useState({ key: null })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!key) return
    let stale = false
    setState({ key: null })
    axios.get(`${API}/api/fundamentals?tickers=${key}`)
      .then(r => {
        if (stale) return
        setState({ key, list: rankHoldings(r.data.tickers ?? []) })
        // A copy for the full PDF report; App.jsx clears it on a new run.
        onLoaded?.(rankHoldings(r.data.tickers ?? []))
      })
      .catch(e => {
        if (!stale) setState({ key, rateLimited: busyFromError(e), error: errorMessage(e, 'Something went wrong loading data. Please try again in a moment.') })
      })
    return () => { stale = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt])
  // Rows for a different set of tickers count as loading.
  const current = state.key === key ? state : {}
  return { ...current, loading: !current.list && !current.error, retry: () => setAttempt(n => n + 1) }
}

function Row({ stock, loading, selected, onSelect, onTickerClick }) {
  const message = stock.error || (stock.is_fund ? FUND_TEXT : null)
  const flags = stock.flags?.length ?? 0
  const serious = stock.flags?.some(f => f.severity === 'high')
  return (
    <tr data-selected={selected ? '' : undefined} onClick={onSelect}>
      <td className="num">{stock.rank ?? EMPTY}</td>
      <td className="sticky-col">
        <div className="holding-line">
          <TickerLink ticker={stock.ticker} onClick={onTickerClick} />
          {flags > 0 && <span className="flag-count" style={{ color: serious ? 'var(--loss)' : 'var(--caution)' }}>{flags} flag{flags > 1 ? 's' : ''}</span>}
        </div>
        <div className="holding-company" title={stock.name || undefined}>
          {loading ? <span className="skeleton" style={{ width: '80%', height: 16 }} /> : stock.name || EMPTY}
        </div>
      </td>
      {message
        ? <td colSpan={COLUMNS.length} className="row-message">{message}</td>
        : COLUMNS.map(c => (
          <td key={c.key} className="num num-col" title={c.title && isNum(stock[c.key]) ? c.title(stock) : undefined} style={lossStyle(stock[c.key])}>
            {loading ? <span className="skeleton cell-skeleton" /> : c.text(stock)}
          </td>
        ))}
    </tr>
  )
}

function Flags({ stock, message }) {
  if (message) return <div className="state-box"><span className="num">{EMPTY}</span>{message}</div>
  const flags = stock.flags ?? []
  const strengths = stock.positives ?? []
  return (
    <>
      <div className="flag-group">
        <h3 className="label">Risk flags ({flags.length})</h3>
        {flags.length === 0 && <p className="card-note">None of the checks raised a flag.</p>}
        <ul>
          {flags.map(f => (
            <li key={f.title} className="flag">
              <div className="flag-head">
                <span>{f.title}</span>
                <span className="label" style={{ color: SEVERITY[f.severity]?.color }}>{SEVERITY[f.severity]?.text}</span>
              </div>
              <p>{f.detail}</p>
              <p className="flag-category">{CATEGORY[f.category]}</p>
            </li>
          ))}
        </ul>
      </div>
      <div className="flag-group">
        <h3 className="label">Strengths ({strengths.length})</h3>
        {strengths.length === 0 && <p className="card-note">None of the checks found one.</p>}
        <ul>{strengths.map(p => <li key={p} className="strength"><span className="marker" />{p}</li>)}</ul>
      </div>
    </>
  )
}

// Fetches its own data for the sidebar's tickers, so it works without a run.
export default function Valuation({ tickers, onTickerClick, onValuationLoaded }) {
  const { list, loading, error, rateLimited, retry } = useFundamentals(tickers, onValuationLoaded)
  const [picked, setPicked] = useState(null)

  // One row per ticker from the start, so the table never changes height.
  const rows = list ?? tickers.map(ticker => ({ ticker, rank: null }))
  const stock = rows.find(s => s.ticker === picked) ?? rows.find(hasFundamentals) ?? rows[0] ?? {}
  const allFunds = !!list?.length && list.every(s => !s.error && s.is_fund)
  const pending = loading ? 'Loading fundamentals.' : error ? 'Fundamentals did not load.' : null
  const insight = pending ? { tone: 'neutral', text: pending } : valuationInsight(rows)
  const message = pending ?? (stock.error || (stock.is_fund ? FUND_TEXT : null))

  return (
    <div className="tab-page tab-scroll-root">
      <InsightBox
        label={allFunds ? 'Not applicable' : 'Why fundamentals, not just price'}
        priority="primary"
        text={allFunds
          ? 'Your portfolio is made up of funds and ETFs. Each one holds many companies rather than being one, so ratios like price to sales or gross margin don’t apply to the fund itself. This tab works best with individual stocks.'
          : 'Price tells you what the market thinks; fundamentals help explain why. This ranks each holding by what you pay for its growth, then lists the risk flags and strengths in its accounts.'}
      />

      {error && (rateLimited
        ? <BusyNotice busy={rateLimited} onRetry={retry} />
        : <div className="notice valuation-error" role="alert"><span>{error}</span><button type="button" className="btn-outline btn-sm" onClick={retry}>Try again</button></div>)}

      <section className="card chart-card" aria-label="Relative valuation" aria-busy={loading}>
        <h2 className="heading">Relative valuation</h2>
        <ScrollX label="Relative valuation">
          <table className="data-table valuation-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th className="sticky-col">Holding</th>
                {COLUMNS.map(c => <th key={c.key} className="num-col"><MetricTooltip metricKey={c.key}>{c.label}</MetricTooltip></th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map(s => (
                <Row key={s.ticker} stock={s} loading={loading} selected={!loading && s.ticker === stock.ticker} onSelect={() => setPicked(s.ticker)} onTickerClick={onTickerClick} />
              ))}
            </tbody>
          </table>
        </ScrollX>
        <NoteSwap
          show={pending ? 1 : 0}
          notes={['Score is price to sales divided by revenue growth in percent. Lower means more growth for the price. A holding without growing revenue has no score, so it is not ranked.', pending]}
        />
      </section>

      {!allFunds && (
        <>
          <InsightBox label="What this means" tone={insight.tone} text={insight.text} reserve={loading ? 78 : 0} />

          {rows.length > 1 && (
            <div className="valuation-pick">
              <Segmented label="Holding shown below" num options={rows.map(s => ({ value: s.ticker, label: s.ticker }))} value={stock.ticker} onChange={setPicked} />
            </div>
          )}

          <div className="split-2">
            <section className="card chart-card" aria-label="Key metrics">
              <div>
                <h2 className="heading">{stock.ticker} key metrics</h2>
                <p className="card-note">{stock.name ? [stock.name, stock.sector].filter(Boolean).join(' · ') : pending ?? EMPTY}</p>
              </div>
              <dl className="fact-list">
                {METRICS.map(m => (
                  <div key={m.key}>
                    <dt><MetricTooltip metricKey={m.explain ?? m.key}>{m.label}</MetricTooltip><span>{m.revenue && stock.rev_growth_dropped === 'bank' ? BANK_NOTE : m.note}</span></dt>
                    <dd className="num" title={m.title && isNum(stock[m.key]) ? m.title(stock) : undefined} style={lossStyle(stock[m.key])}>
                      {loading ? <span className="skeleton cell-skeleton" /> : m.text(stock)}
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
            <section className="card chart-card" aria-label="Risk flags and strengths">
              <h2 className="heading">Risk flags and strengths</h2>
              <Flags stock={stock} message={message} />
            </section>
          </div>
        </>
      )}

      <p className="card-note">Fundamentals come from Finnhub. Risk flags follow fixed rules and are for education only, not financial advice. Check figures against primary sources.</p>
    </div>
  )
}
