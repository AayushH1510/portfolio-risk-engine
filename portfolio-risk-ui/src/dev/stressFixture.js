// A complete set of API responses with extreme values (DESIGN.md, "Test
// fixture"), in the shapes api.py and stock_detail_route.py return. Loaded only
// by installFixture.js, in development: /app?fixture=stress.
//
// Five tickers including BRK.B, a $10,000,000 portfolio, a 1-month period,
// every figure that can be negative is, beta/alpha null, dollar values from 2
// to 8 digits. One month with a 30-day window also means the rolling series
// come back empty, which is what the backend really does.

const TICKERS = ['BRK.B', 'GOOGL', 'NVDA', 'MSFT', 'TSLA']
const VALUE = 10_000_000
const DAYS = 20

export const stressInputs = {
  tickers: TICKERS,
  weights: [0.22, 0.21, 0.2, 0.19, 0.18],
  period: '1M',
  portfolioValue: VALUE,
  benchmark: null,
  rollingWindow: 30,
}

// Deterministic, so two screenshots of the same build are identical.
function seeded(seed) {
  let s = seed
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296
    return s / 4294967296
  }
}
const round = (v, d = 6) => Number(v.toFixed(d))

const dates = Array.from({ length: DAYS }, (_, i) => {
  const d = new Date(Date.UTC(2026, 8, 1))
  d.setUTCDate(d.getUTCDate() + i + Math.floor((i + 1) / 5) * 2)
  return d.toISOString().slice(0, 10)
})

// A fall to `end`, with noise.
function fallingSeries(end, seed) {
  const rnd = seeded(seed)
  const step = Math.pow(1 + end, 1 / DAYS)
  return dates.map((_, i) => round(Math.pow(step, i + 1) * (1 + (i === DAYS - 1 ? 0 : (rnd() - 0.5) * 0.16)) - 1))
}
const series = values => ({ dates, values })

const cumulative = fallingSeries(-0.871, 7)
const dailyReturns = cumulative.map((v, i) => round((1 + v) / (1 + (i ? cumulative[i - 1] : 0)) - 1))
let peak = 1
const drawdown = cumulative.map(v => {
  peak = Math.max(peak, 1 + v)
  return round((1 + v) / peak - 1)
})

const summary = {
  period: { start: '2026-08-31', end: dates[DAYS - 1], n_days: 21, n_years: 0.1 },
  annualised_return: -0.9998,
  annualised_volatility: 1.274,
  sharpe_ratio: -12.48,
  sortino_ratio: -10.31,
  var_cvar:    { var_pct: -0.1284, var_dollar: -1284330.42, cvar_pct: -0.2136, cvar_dollar: -2136005.17, confidence: 0.95, n_tail_days: 1 },
  var_cvar_99: { var_pct: -0.4912, var_dollar: -4912480.9,  cvar_pct: -0.6377, cvar_dollar: -6377204.33, confidence: 0.99, n_tail_days: 1 },
  max_drawdown: Math.min(...drawdown),
  beta_alpha: null,
  treynor_ratio: null,
  information_ratio: null,
  diversification_score: { score: 3, avg_pairwise_corr: 0.9712, label: 'High correlation' },
  portfolio_returns: dailyReturns,
  cumulative_returns: series(cumulative),
  per_ticker_cumulative_returns: Object.fromEntries(
    TICKERS.map((t, i) => [t, series(fallingSeries(-0.62 - i * 0.07, 11 + i))]),
  ),
  drawdown_series: series(drawdown),
  rolling_volatility: { dates: [], values: [] },
  rolling_sharpe: { dates: [], values: [] },
  correlation_matrix: {
    tickers: TICKERS,
    values: TICKERS.map((_, r) => TICKERS.map((__, c) => (r === c ? 1 : (r + c) % 4 === 0 ? -0.8734 : 0.9712))),
  },
  benchmark: null,
}

function monteCarlo(scenario, seed, p5, p50, p95) {
  const rnd = seeded(seed)
  const to = end => Array.from({ length: 253 }, (_, i) => round(VALUE * Math.pow(end / VALUE, i / 252), 2))
  const all_paths = Array.from({ length: 300 }, () => {
    const t = rnd()
    const end = t < 0.5 ? p5 * Math.pow(p50 / p5, t * 2) : p50 * Math.pow(p95 / p50, t * 2 - 1)
    return to(end).map((v, i) => round(v * (1 + (rnd() - 0.5) * 0.12 * (i ? 1 : 0)), 2))
  })
  // Probabilities from the paths themselves, so the cards agree with the histogram.
  const finals = all_paths.map(p => p[p.length - 1])
  const share = test => round(finals.filter(test).length / finals.length, 4)
  return {
    all_paths,
    percentile_5: to(p5), percentile_50: to(p50), percentile_95: to(p95),
    p5_final: p5, p50_final: p50, p95_final: p95,
    prob_profit: share(v => v > VALUE), prob_loss_10pct: share(v => v < VALUE * 0.9),
    portfolio_value: VALUE, n_simulations: 1000, scenario,
  }
}

function frontier() {
  const rnd = seeded(23)
  const pts = Array.from({ length: 5000 }, () => {
    const vol = 0.72 + rnd() * 0.9
    return [vol, -0.99 + rnd() * 0.35 * (1.7 - vol)]
  })
  const vols = pts.map(p => round(p[0], 4))
  const returns = pts.map(p => round(p[1], 4))
  const sharpes = pts.map(p => round((p[1] - 0.045) / p[0], 4))
  // The markers come from the cloud itself, as they do from the API.
  const best = sharpes.indexOf(Math.max(...sharpes))
  const low = vols.indexOf(Math.min(...vols))
  return {
    vols, returns, sharpes,
    max_sharpe_vol: vols[best], max_sharpe_return: returns[best], max_sharpe_sharpe: sharpes[best],
    max_sharpe_weights: Object.fromEntries(TICKERS.map((t, i) => [t, [0.9999, 0.0001, 0, 0, 0][i]])),
    min_vol_vol: vols[low], min_vol_return: returns[low],
    min_vol_weights: Object.fromEntries(TICKERS.map((t, i) => [t, [0.0003, 0.2, 0.2997, 0.25, 0.25][i]])),
  }
}

const strategy = (end, seed, values = fallingSeries(end, seed)) => ({
  cumulative_returns: series(values),
  annualised_return: -0.9998, annualised_volatility: 1.274, sharpe_ratio: -12.48, max_drawdown: end,
  annual_returns: { 2026: end },
})

const base = monteCarlo('base', 31, 42.15, 1284330.42, 98400000)
const full = {
  ...summary,
  // api.py returns null here when there is no benchmark. Filled in so the
  // Backtest tab has extreme values to show.
  backtest: {
    your_portfolio: strategy(-0.871, 7, cumulative),
    equal_weight: strategy(-0.904, 41),
    sp500: strategy(-0.312, 43),
    period: { start: dates[0], end: dates[DAYS - 1], n_days: DAYS, n_years: 0.1 },
  },
  efficient_frontier: frontier(),
  monte_carlo: base,
  monte_carlo_base: base,
  // Every path loses money: even the best ends below the $10M start.
  monte_carlo_bear: monteCarlo('bear', 37, 11.02, 84210.55, 8_400_000),
  monte_carlo_bull: monteCarlo('bull', 39, 912.4, 9999999, 412000000),
}

const FAILED = { name: null, sector: null, industry: null, is_fund: false, ps_ratio: null, ev_ebitda: null, gross_margin: null, rev_growth: null, profit_margin: null, debt_equity: null, current_ratio: null, roe: null, beta: null, market_cap: null, vg_score: null, flags: [], positives: [] }
const fundamentals = {
  tickers: [
    { ...FAILED, ticker: 'BRK.B', name: 'Berkshire Hathaway Inc. Class B', sector: 'Diversified Financial Services & Insurance', error: null, market_cap: 1_050_000_000_000 },
    { ...FAILED, ticker: 'GOOGL', error: 'Unable to load data for this ticker right now.', transient: true },
    { ticker: 'NVDA', name: 'NVIDIA Corporation', sector: 'Semiconductors', industry: 'Semiconductors', is_fund: false, error: null, ps_ratio: 1284.33, ev_ebitda: -412.7, gross_margin: -1.274, rev_growth: -0.874, profit_margin: -9.412, debt_equity: 12840.2, current_ratio: 0.02, roe: -14.2, beta: -3.41, market_cap: 4_120_000_000_000, vg_score: null,
      flags: [
        { category: 'accounting', severity: 'high', title: 'Significant losses', detail: 'Net margin is -941.2%. Company is burning cash — watch cash runway.' },
        { category: 'concentration', severity: 'high', title: 'Very high leverage', detail: 'Debt/Equity ratio is 12840%. Heavily indebted — vulnerable in rising rate environments.' },
        { category: 'accounting', severity: 'high', title: 'Liquidity concern', detail: 'Current ratio is 0.02. Short-term liabilities exceed short-term assets.' },
        { category: 'competitive', severity: 'high', title: 'Revenue declining', detail: 'Revenue shrank 87.4% YoY. Declining top line is a serious competitive concern.' },
      ], positives: [] },
    { ticker: 'MSFT', name: 'Microsoft Corporation', sector: 'Technology', industry: 'Technology', is_fund: false, error: null, currency: 'TWD', ps_ratio: 12.1, ev_ebitda: 22.4, gross_margin: 0.69, rev_growth: 0.15, profit_margin: 0.36, debt_equity: 33.1, current_ratio: 1.35, roe: 0.33, beta: 0.91, market_cap: 54_198_639_257_812, vg_score: 0.81,
      flags: [], positives: ['Healthy gross margin', 'Low debt'] },
    { ...FAILED, ticker: 'TSLA', error: 'Ticker not found.', transient: false },
  ],
}

const scenario = (name, period, max_drawdown, worst_day, recovery_days, excluded_tickers = []) =>
  ({ name, period, max_drawdown, peak_date: period.slice(0, 10), trough_date: period.slice(-10), portfolio_return: max_drawdown, worst_day, recovery_days, excluded_tickers })
const stressTest = {
  portfolio_value: VALUE,
  scenarios: [
    scenario('2008 Financial Crisis', '2008-09-01 to 2009-03-31', -0.8742, -0.3128, null, ['TSLA', 'GOOGL']),
    scenario('COVID Crash', '2020-02-19 to 2020-03-23', -0.6231, -0.2284, 1378),
    scenario('2022 Rate Shock', '2022-01-03 to 2022-10-12', -0.7715, -0.1919, 912),
  ],
}

const stockDetail = ticker => ({
  ticker, company_name: 'Berkshire Hathaway Inc. Class B', sector: 'Diversified Financial Services & Insurance',
  price: 1284.33, change: -187.42, change_pct: -0.1274, market_cap: 1_050_000_000_000,
  pe_ratio: -104.08, eps: -12.34, currency: 'TWD', eps_currency: 'CNY', listing: '2330.TW', week_52_high: 12840.5, week_52_low: 0.42, beta: -3.41, dividend_yield: null, avg_volume: 4_210_000,
})

// Portfolio B on the Compare tab: far worse than A on every measure.
const worse = fallingSeries(-0.9987, 53)
const comparison = {
  ...full,
  annualised_return: -1, annualised_volatility: 4.812, sharpe_ratio: -31.94, sortino_ratio: -28.07,
  var_cvar: { ...summary.var_cvar, var_pct: -0.6128, cvar_pct: -0.9471 },
  max_drawdown: -0.9991,
  cumulative_returns: series(worse),
  monte_carlo: monteCarlo('base', 59, 1.07, 1284.33, 912_400),
}

// The response for a request URL, or undefined to let it through.
// ?fixture=stress&mc=none drops the Monte Carlo block, and &heavy=none
// everything the full analysis adds (frontier, Monte Carlo, backtest), as
// when it never arrives.
const HEAVY = ['efficient_frontier', 'backtest']
const without = drop => Object.fromEntries(Object.entries(full).filter(([k]) => !drop(k)))
function fullResponse() {
  const q = new URLSearchParams(globalThis.location?.search)
  if (q.get('heavy') === 'none') return without(k => k.startsWith('monte_carlo') || HEAVY.includes(k))
  if (q.get('mc') === 'none') return without(k => k.startsWith('monte_carlo'))
  return full
}

export function stressResponse(url) {
  if (url.includes('/api/analyse-summary')) return summary
  if (url.includes('/api/analyse-full')) return fullResponse()
  if (url.includes('/api/analyse')) return comparison
  if (url.includes('/api/fundamentals')) return fundamentals
  if (url.includes('/api/stress-test')) return stressTest
  const detail = url.match(/\/stock-detail\/([^/?]+)/)
  if (detail) return stockDetail(decodeURIComponent(detail[1]))
}
