import { useState, useCallback, useEffect, useRef } from 'react'
import axios from 'axios'
import { format, subMonths, subYears } from 'date-fns'
import { errorMessage } from '../lib/errorMessage'
import { isRateLimitError } from '../lib/rateLimit'
import { withSharedPeriod } from '../lib/sharedPeriod'
import { evenPercents, linkPercents } from '../lib/weights'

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

const fmt = (d) => format(d, 'yyyy-MM-dd')

// Set by src/dev/installFixture.js; always undefined in production.
const FIXTURE = import.meta.env.DEV ? globalThis.__VARENSE_FIXTURE__ : undefined

const INITIAL = FIXTURE ?? {
  tickers: ['AAPL', 'MSFT', 'GOOGL'],
  weights: [0.34, 0.33, 0.33],
  period: '1Y',
  portfolioValue: 10000,
  benchmark: 'SPY',   // ticker, or null for "None"
  rollingWindow: 30,
}

// `linkTickers` (from /app?tickers=) replace the default holdings, split evenly, over
// three years, as on the landing page.
export function useAnalysis(linkTickers) {
  const [tickers, setTickers]           = useState(linkTickers ?? INITIAL.tickers)
  const [weights, setWeights]           = useState(() => (linkTickers ? linkPercents(linkTickers.length) : INITIAL.weights))
  const [period, setPeriod]             = useState(linkTickers ? '3Y' : INITIAL.period)
  const [portfolioValue, setPortfolioValue] = useState(INITIAL.portfolioValue)
  const [benchmark, setBenchmark]           = useState(INITIAL.benchmark)
  const [rollingWindow, setRollingWindow]   = useState(INITIAL.rollingWindow)

  const [data, setData]         = useState(null)
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)
  const [hasRun, setHasRun]     = useState(false)
  // The inputs that produced `data`. The sidebar's own state moves on as soon
  // as someone edits it, so anything that describes the result ("On $10,000,
  // that is...") reads these instead. period is null for custom dates.
  const [run, setRun]           = useState(null)

  // The heavy tier (Monte Carlo, Efficient Frontier, backtest) fetches in
  // the background right after the fast summary resolves — hasRun/loading
  // above track the fast tier only, so the Dashboard renders the moment
  // /api/analyse-summary comes back instead of waiting on the full
  // simulation too. These track that second, slower call separately so
  // Monte Carlo/Frontier/Backtest can show their own scoped loading state
  // instead of blocking the whole app.
  const [heavyLoading, setHeavyLoading] = useState(false)
  const [heavyError, setHeavyError]     = useState(null)

  // True when the error above is the market-data rate limit (see lib/rateLimit.js),
  // so the UI can show a busy state with a retry instead of the raw message.
  const [rateLimited, setRateLimited]           = useState(false)
  const [heavyRateLimited, setHeavyRateLimited] = useState(false)

  // The last run's arguments and request body, so "Try again" re-sends exactly
  // the same request without re-reading (or resetting) any input.
  const lastRunArgs = useRef({ customDates: null, onSuccess: undefined })
  const lastPayload = useRef(null)

  // The full response repeats the summary's figures and adds the simulations.
  // Spreading the summary last keeps the series already on screen as the same
  // objects, so their charts don't draw themselves again. A response that
  // belongs to an earlier run is dropped.
  const addHeavyTier = (payload, full) => {
    if (payload === lastPayload.current) setData(summary => ({ ...full, ...summary }))
  }

  const runAnalysis = useCallback(async (customDates = null, onSuccess) => {
    setLoading(true)
    setError(null)
    setRateLimited(false)
    setHeavyError(null)
    setHeavyRateLimited(false)
    lastRunArgs.current = { customDates, onSuccess }

    const startDate = customDates ? customDates.start : fmt(periodMap[period]())
    const endDate   = customDates ? customDates.end   : fmt(new Date())

    const payload = {
      tickers,
      weights,
      start_date:      startDate,
      end_date:        endDate,
      portfolio_value: portfolioValue,
      show_benchmark:  benchmark !== null,
      benchmark:       benchmark || 'SPY',
      rolling_window:  rollingWindow,
    }
    lastPayload.current = payload

    try {
      const res = await axios.post(`${API}/api/analyse-summary`, payload)
      setData(withSharedPeriod(res.data, { tickers, startDate }))
      setHasRun(true)
      setRun({ tickers, weights, portfolioValue, rollingWindow, period: customDates ? null : period })
      onSuccess?.()

      // Not awaited — the summary render above already happened. Fires
      // immediately, not on-demand per tab click, so Monte Carlo/Frontier/
      // Backtest are usually already loaded (or loading) by the time
      // someone navigates there.
      setHeavyLoading(true)
      axios.post(`${API}/api/analyse-full`, payload)
        .then(fullRes => addHeavyTier(payload, fullRes.data))
        .catch(err => {
          setHeavyRateLimited(isRateLimitError(err))
          setHeavyError(errorMessage(err, 'Something went wrong loading the full simulation. Please try again in a moment.'))
        })
        .finally(() => setHeavyLoading(false))

    } catch (err) {
      // errorMessage() surfaces the backend's actual detail whenever the
      // server responded at all (invalid-ticker 404, rate-limit 503, or our
      // own generic 500 all carry their own accurate message already — see
      // api.py). This fallback only fires when there was no response to
      // read a detail from at all — a real network failure, a timeout, or
      // the request never reaching the server — so it must not imply the
      // user did anything wrong; the tickers may be completely fine.
      setRateLimited(isRateLimitError(err))
      setError(errorMessage(err, 'Something went wrong loading data. Please try again in a moment.'))
    } finally {
      setLoading(false)
    }
  }, [tickers, weights, period, portfolioValue, benchmark, rollingWindow])

  // Opening on a fixture runs it straight away.
  useEffect(() => {
    if (FIXTURE) runAnalysis()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Re-runs the last Run Analysis exactly as it was called.
  const retryRun = useCallback(() => {
    const { customDates, onSuccess } = lastRunArgs.current
    return runAnalysis(customDates, onSuccess)
  }, [runAnalysis])

  // Re-sends only the heavy-tier request (/api/analyse-full) with the last
  // run's body. The fast summary already on screen is left as it is.
  const retryHeavy = useCallback(() => {
    const payload = lastPayload.current
    if (!payload) return
    setHeavyLoading(true)
    setHeavyError(null)
    setHeavyRateLimited(false)
    axios.post(`${API}/api/analyse-full`, payload)
      .then(fullRes => addHeavyTier(payload, fullRes.data))
      .catch(err => {
        setHeavyRateLimited(isRateLimitError(err))
        setHeavyError(errorMessage(err, 'Something went wrong loading the full simulation. Please try again in a moment.'))
      })
      .finally(() => setHeavyLoading(false))
  }, [])

  const updateWeight = useCallback((index, value) => {
    setWeights(prev => {
      const next = [...prev]
      next[index] = value
      return next
    })
  }, [])

  const updateTickers = useCallback((newTickers) => {
    setTickers(newTickers)
    setWeights(evenPercents(newTickers.length))
  }, [])

  const setWeightsAll = useCallback((newWeights) => {
    setWeights(newWeights)
  }, [])

  return {
    tickers, weights, period, portfolioValue, benchmark, rollingWindow,
    data, run, loading, error, hasRun, heavyLoading, heavyError,
    rateLimited, heavyRateLimited, retryRun, retryHeavy,
    setTickers: updateTickers,
    updateWeight,
    setWeightsAll,
    setPeriod,
    setPortfolioValue,
    setBenchmark,
    setRollingWindow,
    runAnalysis,
  }
}