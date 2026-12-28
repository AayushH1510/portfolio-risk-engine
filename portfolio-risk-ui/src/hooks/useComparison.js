import { useState, useCallback } from 'react'
import axios from 'axios'
import { format, subMonths, subYears } from 'date-fns'
import { errorMessage } from '../lib/errorMessage'
import { isRateLimitError } from '../lib/rateLimit'
import { withSharedPeriod } from '../lib/sharedPeriod'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const periodMap = {
  '1M':  () => subMonths(new Date(), 1),
  '3M':  () => subMonths(new Date(), 3),
  '6M':  () => subMonths(new Date(), 6),
  '1Y':  () => subYears(new Date(), 1),
  '3Y':  () => subYears(new Date(), 3),
  '5Y':  () => subYears(new Date(), 5),
  'Max': () => subYears(new Date(), 10),
}
const fmt = d => format(d, 'yyyy-MM-dd')

export function useComparison() {
  const [tickers, setTickersRaw]   = useState(['SPY', 'QQQ', 'GLD'])
  const [weights, setWeights]      = useState([0.34, 0.33, 0.33])
  const [period, setPeriod]        = useState('1Y')
  const [portfolioValue, setPortfolioValue] = useState(10000)

  const [data, setData]       = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState(null)
  const [rateLimited, setRateLimited] = useState(false)
  const [hasRun, setHasRun]   = useState(false)
  // Whether the set-up card is open. The inputs that produced `data` are kept in
  // `run`, so editing the card never relabels the result already on screen.
  const [editing, setEditing] = useState(true)
  const [run, setRun]         = useState(null)

  const setTickers = useCallback((newTickers) => {
    setTickersRaw(newTickers)
    const n    = newTickers.length
    const base = Math.floor(100 / n)
    const rem  = 100 - base * n
    setWeights(newTickers.map((_, i) => (base + (i < rem ? 1 : 0)) / 100))
  }, [])

  const setWeightsAll = useCallback((w) => setWeights(w), [])

  // `benchmark` is the ticker portfolio A was measured against, so beta and alpha
  // compare like with like. The API downloads a benchmark for every run whether
  // or not it is shown, so asking for it here costs no extra credit.
  const runComparison = useCallback(async (benchmark = null) => {
    setLoading(true)
    setError(null)
    setRateLimited(false)
    // The set-up card closes on the click, not when the result lands seconds
    // later, so the results below it don't jump. A failure opens it again.
    setEditing(false)
    const startDate = fmt(periodMap[period]())
    const endDate   = fmt(new Date())
    try {
      // Normalise weights to exactly 1.0 before sending
      const total = weights.reduce((a, b) => a + b, 0)
      const normWeights = weights.map(w => w / total)

      const res = await axios.post(`${API}/api/analyse`, {
        tickers,
        weights: normWeights,
        start_date:      startDate,
        end_date:        endDate,
        portfolio_value: portfolioValue,
        show_benchmark:  !!benchmark,
        ...(benchmark && { benchmark }),
      })
      setData(withSharedPeriod(res.data, { tickers, startDate }))
      setRun({ tickers, weights: normWeights, period, portfolioValue })
      setHasRun(true)
    } catch (err) {
      // Same reasoning as useAnalysis.js: errorMessage() surfaces the
      // backend's real detail whenever it responded at all. This fallback
      // only fires when there's no response to read one from — a network
      // failure or timeout, not a tickers problem — so it must not imply
      // the user did anything wrong.
      setEditing(editing)
      setRateLimited(isRateLimitError(err))
      setError(errorMessage(err, 'Something went wrong loading data. Please try again in a moment.'))
    } finally {
      setLoading(false)
    }
  }, [tickers, weights, period, portfolioValue, editing])

  return {
    tickers, weights, period, portfolioValue,
    data, run, loading, error, rateLimited, hasRun, editing,
    setTickers, setWeightsAll, setPeriod, setPortfolioValue, setEditing,
    runComparison,
  }
}