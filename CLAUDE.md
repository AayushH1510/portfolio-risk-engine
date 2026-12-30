# Varense — Portfolio Risk Analysis Engine
> Context file for Claude Code / Codex. Read this before touching any file.
> **[DESIGN.md](DESIGN.md) is the source of truth for everything visual.** Where this
> file and DESIGN.md disagree, DESIGN.md wins.

---

## What this is
A professional portfolio risk analytics platform. Not a toy project — the math engine
uses established techniques (Cholesky-corrected Monte Carlo, CAGR-based frontier
simulation, dual confidence VaR/CVaR). Target users: serious retail investors, finance
students, early-stage fintech teams. Goal: something worth purchasing or investing in.

---

## How to run

**Backend (Terminal 1):**
```bash
cd "C:\Users\aayus\Desktop\Career\Portfolio Risk Analysis Engine"
venv\Scripts\activate
uvicorn api:app --reload --port 8000
```

**Frontend (Terminal 2):**
```bash
cd "C:\Users\aayus\Desktop\Career\Portfolio Risk Analysis Engine\portfolio-risk-ui"
npm run dev
```

Open: `http://localhost:5173`

---

## Project structure

```
Portfolio Risk Analysis Engine/
├── DESIGN.md               # Design system v2 — source of truth for the UI
├── api.py                  # FastAPI — HTTP endpoints
├── stats_engine.py         # All maths — pure Python/NumPy/Pandas, no HTTP
├── data_fetcher.py         # Price tables for a period, cut from price_store.py
├── price_store.py          # One shared price history per ticker, fetched once per trading day
├── twelvedata_utils.py     # Twelve Data requests, retry and error types
├── twelvedata_credits.py   # Counts credits per minute and per day before they are spent
├── stock_detail_route.py   # /stock-detail/{ticker} (Finnhub, separate router)
├── cache.py                # Redis caching, fail-open
├── log_privacy.py          # Keeps tickers out of the access log
├── test_finnhub_reliability.py   # Backend tests: python -m unittest test_finnhub_reliability
├── test_stats_engine.py          # Maths tests: python -m unittest test_stats_engine
├── test_prices.py                # Shared prices, credits and limits, all mocked: python -m unittest test_prices
└── portfolio-risk-ui/      # React + Vite frontend
    └── src/
        ├── App.jsx         # App root — shell, tabs, auth, drawer state, global fetch
        ├── index.css       # v2 tokens and every shared component, for all pages
        ├── fonts.css       # Every font face, swap, with size-matched fallbacks
        ├── site.css        # Layout of / and /methodology only; never redefines a token
        ├── pages/          # Dashboard, RiskAnalysis, MonteCarlo, Frontier, Valuation,
        │                   # Comparison, Backtest, Learn + landing, about, methodology, legal
        ├── components/
        │   ├── Sidebar.jsx         # Portfolio controls (tickers, weights, period)
        │   ├── StockDrawer.jsx     # Slide-in panel — price, 30-trading-day chart, fundamentals
        │   ├── MetricCard.jsx      # Metric card and its skeleton
        │   ├── InsightBox.jsx, RiskGauge.jsx, ReturnHistogram.jsx, SectorChart.jsx
        │   ├── FinalValueHistogram.jsx  # Monte Carlo final values (canvas)
        │   ├── McStrands.jsx       # Monte Carlo simulated paths behind the fan chart (canvas)
        │   ├── FrontierChart.jsx   # Efficient frontier scatter and boundary (canvas)
        │   ├── ChartCard.jsx       # Chart card with heading, legend slot and full-screen button
        │   ├── SeriesLegend.jsx    # Legend that hides and shows lines, and its tooltip
        │   ├── CompareWrapper.jsx  # Compare tab: Portfolio B set-up; results are in pages/Comparison
        │   ├── HeavyTierPending.jsx  # Loading/missing states for full-analysis data
        │   ├── Segmented.jsx       # Segmented control (period, weight mode, chart mode)
        │   ├── TickerLink.jsx      # Clickable ticker that opens the drawer
        │   ├── ScrollX.jsx         # Horizontal scroll with the edge mask (wide tables, matrices)
        │   ├── ChartParts.jsx      # Shared chart tooltip and square marker
        │   ├── CountUp.jsx, HeroContours.jsx, Icons.jsx, Logo.jsx
        │   ├── ExportMenu.jsx      # PDF and CSV exports
        │   ├── OnboardingTour.jsx  # First-visit tour: highlight ring and popover
        │   ├── TrustPage.jsx       # Page shell of /privacy and /terms
        │   ├── AuthModal.jsx, SavedPortfolios.jsx, StressTest.jsx, ...
        │   ├── HeroPanel.jsx      # Also used in the landing page's dashboard preview
        │   ├── StressResults.jsx
        │   ├── Figure.jsx          # Tightens . and , in hero and metric values
        │   └── landing/            # Sections of /, its charts, the dashboard tour and DashboardPreview
        ├── content/                # landing.ts, methodology.ts, sampleData.js and home/*.json (generated), Learn text
        ├── lib/
        │   ├── format.js           # The only number and date formatter
        │   ├── chartTheme.js       # The only Recharts styling
        │   ├── tickers.js          # Reads and checks ticker lists, for / and /app?tickers=
        │   ├── analytics.js        # Drops the query (someone's tickers) before a visit is recorded
        │   ├── pageMeta.js         # Writes each site page's own title and share text into its HTML at build (all but /)
        │   ├── weights.js          # Whole-percent and whole-dollar splits that add up
        │   ├── sharedPeriod.js     # Real dates and wording when holdings share a short history
        │   ├── figures.js          # Finds the figures and formulas in prose (Learn)
        │   ├── toast.js            # showToast: failures with no place on the page
        │   ├── correlation.js      # The Correlation metric: average, verdict limits
        │   ├── recentChange.js     # Drawer chart data from the analysis response
        │   ├── corrColor.js        # Correlation cell colours (oklch ramp, 4.5:1 text)
        │   ├── canvasLabels.js     # Round axis ticks and non-colliding canvas labels
        │   ├── histogramCanvas.js  # Shared binning and drawing for both histograms
        │   ├── monteCarlo.js       # Fan bands, final values and the Monte Carlo insight text
        │   ├── frontier.js         # Efficient boundary, Sharpe ramp, weight rows, frontier insight text
        │   ├── stress.js           # Stress test: messages for holdings a window can't include
        │   ├── valuation.js        # Valuation ranking and insight text
        │   ├── dashboard.js        # Dashboard metric cards and return insight
        │   ├── compare.js          # Compare rows, shared-date growth, medians and insight text
        │   ├── backtest.js         # Backtest series, years in a period, ranking and insight text
        │   ├── exportPdfReport.js, exportFullReportPdf.js, pdfReportShared.js, reportCharts.js
        │   └── *.test.js           # node --test src/lib/*.test.js
        ├── dev/stressFixture.js    # Extreme values for layout checks (dev only)
        └── hooks/                  # useAnalysis, useComparison, useAuth, usePortfolios, ...
```

---

## Backend — API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/validate` | Validate ticker symbols |
| POST | `/api/analyse` | Full analysis in one response (Compare tab) |
| POST | `/api/analyse-summary` | Fast first response: metrics and series, no simulations |
| POST | `/api/analyse-full` | The rest: frontier, Monte Carlo, backtest |
| POST | `/api/stress-test` | 2008 / 2020 / 2022 windows: worst peak-to-trough loss (`max_drawdown`) and trading days back to that peak. A ticker without prices for the whole window is left out |
| GET | `/api/fundamentals?tickers=AAPL,MSFT` | Per-ticker fundamentals + risk flags |
| GET | `/stock-detail/{ticker}` | Live quote and fundamentals for the drawer (no price history) |

**`/api/analyse` request shape:**
```json
{
  "tickers": ["AAPL", "MSFT", "GOOGL"],
  "weights": [0.34, 0.33, 0.33],
  "start_date": "2024-01-01",
  "end_date": "2025-01-01",
  "portfolio_value": 10000,
  "rolling_window": 30,
  "show_benchmark": true
}
```

**`/api/analyse` response includes:**
- `period`, `annualised_return`, `annualised_volatility`
- `price_dates` — `{ TICKER: { first, last } }`, whatever the period. For a stock with a very long record `first` is the oldest price held
- `sharpe_ratio`, `sortino_ratio`
- `var_cvar` (95%), `var_cvar_99` (99%)
- `max_drawdown`, `beta_alpha`
- `diversification_score` — `{ score: 0-100, label, avg_pairwise_corr }`
- `cumulative_returns`, `drawdown_series`
- `per_ticker_cumulative_returns` — `{ TICKER: { dates, values } }`; also feeds the drawer chart
- `rolling_volatility`, `rolling_sharpe`
- `correlation_matrix`
- `efficient_frontier` — 5,000 simulated portfolios (CAGR-based)
- `monte_carlo` (and `_base`, `_bear`, `_bull`) — 1,000 simulations with Cholesky correlation:
  `percentile_bands` (per-day 5/25/50/75/95), `final_values` (all 1,000), `p5/p50/p95_final`,
  chances of profit and of a 10% loss, and a 300-path sample in `all_paths`
- `benchmark_cumulative` — S&P 500 comparison
- `portfolio_returns` — daily return series

---

## Stats engine — key implementation details

**`stats_engine.py` — DO NOT break these:**

- `compute_annualised_return` uses **CAGR** (geometric): `cumulative^(252/n) - 1`
  — NOT arithmetic mean × 252. This is critical — the frontier simulation must match.
- `compute_efficient_frontier` uses the same CAGR formula for consistency — this is
  what keeps "Your portfolio" dot inside the simulation cloud.
- `compute_monte_carlo` uses **Cholesky decomposition** to model asset correlations.
  Falls back to univariate normal if matrix is non-positive-definite (rare).
- `compute_diversification_score` — average off-diagonal correlation, and a 0-100 score from it.
  `avg_pairwise_corr` is what the app shows, as **Correlation**: below 0.30 Low, 0.30-0.60 Moderate, above 0.60 High
  (`src/lib/correlation.js`; the API's `label` follows the same rule).
  The score, (1 − avg_corr) × 100 clamped, stays in the response but is shown nowhere. Neither covers sector/factor exposure.
- `compute_sortino_ratio` measures each day's shortfall below the daily risk-free rate, squares it and averages over
  **every** day (days that beat the rate count as zero). Not the standard deviation of the losing days.
- `compute_cvar` is called twice — once at 0.95, once at 0.99. Both go into the response.
- `TRADING_DAYS = 252`, `RISK_FREE_RATE = 0.045`

---

## Frontend — critical conventions

### Design system v2
Read [DESIGN.md](DESIGN.md) before changing anything visual. In short:
- **Colour:** warm near-black surfaces (`--bg`, `--surface-1` to `--surface-4`), bone text
  (`--text-1` to `--text-4`). Mint `--accent` means "you can interact with this" and nothing
  else. Positive numbers are bone, losses `--loss`, things to watch `--caution`.
- **Fonts:** Newsreader for headings, IBM Plex Sans for body, IBM Plex Mono for labels,
  Azeret Mono for every number.
- **Radii:** outer shells `--r-hero` / `--r-shell` / `--r-card` / `--r-metric`; an inner radius
  is the outer radius minus the padding.
- **Layout:** numbers never wrap, no fixed heights on boxes holding text, `dvh` not `vh`.
  Metric rows go in `.metric-row > .metric-grid`.
- Tokens live in `src/index.css`. Use them; no raw colours in components. The v1 names
  (`--card`, `--signal-positive`, ...) are gone.
- `/pro` and `/overview` are retired: `vercel.json` redirects them to `/methodology` and `/`.
- The landing pages use the same tokens and components. See "Landing pages" in DESIGN.md for what
  stays editorial. `/` must not load Recharts, the API client or the App chunk.

### Styling
- No Tailwind. Shared styles are classes in `src/index.css`; one-off layout is inline.

### Numbers and dates
- Every figure goes through `src/lib/format.js` (`fmtPct`, `fmtRatio`, `fmtMoney`, `fmtMoneyFull`,
  `fmtDate`, ...). It handles the true minus sign, compact dollars and `—` for missing values.
  No `toFixed` or `toLocaleString` for figures in components.

### Charts
- Recharts charts take axes, grid, series and line animation from `src/lib/chartTheme.js` and
  the tooltip and marker from `components/ChartParts.jsx`.
- Frontier, Histogram and the risk gauge keep their own drawing code; colours come from the tokens.

### Stress fixture
- `http://localhost:5173/app?fixture=stress` (development builds only) loads
  `src/dev/stressFixture.js`: five tickers, $10M, every metric negative, missing values. It makes
  no API calls. Check it and a real run at 390, 768, 1280 and 1440px before calling UI work done.

### Component patterns
- `MetricCard` — `label`, `value`, `sub`, `tone` ('good'|'bad'|'warning'|'neutral'), `small`,
  `title` (the full figure when `value` is shortened)
- `InsightBox` — `label`, `text` (HTML string), `tone`
- Finnhub money figures are not always USD. Market cap and 52-week range are in `currency` (from the listing's
  exchange: `market_currency` in `stock_detail_route.py`), EPS in `eps_currency` (the company's accounts); the quote
  price is USD. When Finnhub answers with another listing (BRK.A for BRK.B, 2330.TW for TSM), EPS, 52-week range and
  average volume are `null` (`is_same_listing`). Pass the currency to the formatter, and never compare or score money across holdings
- For Finnhub's "Banking" industry, everything built on revenue is `null` (P/S, gross and net margin, growth,
  score). Growth is also `null` above 200%. `rev_growth_dropped` says why
- PDF reports use the shared formatter but keep their own light print palette.

### Twelve Data credits
- A run costs one credit per new ticker plus the benchmark, whatever the period, and nothing when the tickers were already fetched since the last
  close. Every endpoint reads prices through `load_prices` or `fetch_closing_prices`; never call Twelve Data from anywhere else
- Prices are cut to `start_date <= day < end_date`: Twelve Data leaves the end date out. A day counts once it is final, at 17:00 New York time
- When the credits are gone the API answers 503 with `limit` ("minute", "day" or "provider") and `retry_after`, plus a `Retry-After` header.
  `busyInfo` (`lib/rateLimit.js`) reads it, and `BusyNotice` counts down and tries again once
- One request returns 5,000 rows. Once that stops reaching 2007 (about August 2027), the stress test fetches the older part too, for one more credit per
  ticker, and keeps it for 30 days

### Privacy
- Tickers must not reach a log or analytics: `/privacy` and the homepage questions say we don't link them to anyone.
  Don't print or log a ticker, a request URL or a raw `requests` exception (its message holds the URL and the API key)

### State / data flow
- `useAnalysis` owns all analysis state (tickers, weights, period, data, loading)
- The engine uses only the days every holding has a price for, but the response's `period` covers the whole request. Both hooks pass
  responses through `withSharedPeriod` (`lib/sharedPeriod.js`), which corrects `period` when the shared history is shorter
- Weights are fractions and the only source for both the % and $ views in the sidebar
- `/app?tickers=AAPL,MSFT` (the landing page's "See my risk") fills in those holdings with equal weights (any leftover percent on the first, as on `/`) over 3Y, runs the
  analysis once and opens on Risk Analysis at the top, where the stress test is. The first-visit tour is skipped. A bad list shows a plain message, never
  the text from the link. Plain `/app` is unchanged
- `App.jsx` opens the drawer with `openDrawer(ticker, weight)` and passes it `history`, the last
  30 trading days from the current analysis. No data for that ticker means no chart section.
- Pages receive `data` as a prop and do not fetch the analysis themselves
- Exceptions that fetch their own data: `StockDrawer`, `Valuation`, `StressTest`, Compare

### Sidebar
- Up to 5 tickers (cap enforced, works best with 3)
- Two weight modes: `% Split` and `$ Amount`. The last holding takes the rounding remainder, so
  both always add up exactly.
- Tickers are clickable (dotted underline + arrow) and open the stock drawer

---

## What's been built ✅

- All 8 tabs working: Dashboard, Risk Analysis, Monte Carlo, Efficient Frontier, Valuation, Compare, Backtest, Learn
- Design system v2 on every tab, drawer, dialog, the tour, and the `/privacy` and `/terms` pages
- Sector exposure chart, stress test, backtest, Treynor and Information ratios, CSV export
- Stock detail drawer (quote, last 30 trading days from the analysis data, fundamentals)
- Supabase auth — Google sign-in + email, saved portfolios
- PDF export (one-page summary and full report)
- Risk gauge
- Returns histogram (canvas — VaR/CVaR lines, normal curve overlay)
- Efficient frontier (canvas — 5,000 dots, efficient boundary as the upper hull, labelled markers, hover tooltips)
- Monte Carlo (Recharts fan of percentile bands, canvas histogram of final values)
- Correlation matrix (auto-scales for 3–5 tickers)
- Correlation (average over each pair of holdings, −1 to 1) on the Dashboard's second metrics row, in Compare, both PDFs and the CSV
- VaR/CVaR at 95% and 99% on Risk Analysis tab
- 5-ticker support across all views
- Redis caching (Upstash) — `price_store.py` keeps one history per ticker until the next close, and `cache.py`
  serves
  `_fetch_ticker_fundamentals` (`api.py`, backs `/api/fundamentals`) at a 24hr
  TTL (60s for transient failures). Fail-open by design: if `REDIS_URL` is unset or Redis is unreachable,
  every cache op silently no-ops; prices and credit counts then stay in the server's memory.

---

## What's next

- Rework the Learn content (the layout is done; the text is unchanged from v1)
- Watchlists (Supabase table)
- Volatility regime detection

### Deploy:
- Frontend → **Vercel**
- Backend → **Render** (`ALLOWED_ORIGINS` lists the sites allowed to call it)
- Redis → **Upstash**, wired via `REDIS_URL` (see `cache.py`)

---

## Known decisions / things NOT to change

- Do NOT switch to Tailwind — styling is tokens and classes in `index.css` plus inline styles
- Do NOT replace Recharts — it's already imported and working
- Do NOT add Celery — asyncio is sufficient, Celery adds unnecessary complexity
- Do NOT roll custom auth — Supabase handles it
- Do NOT use arithmetic mean × 252 for annualised returns anywhere — always use CAGR
- The frontier simulation MUST use the same return calculation as `compute_annualised_return`
  or "Your portfolio" dot will appear outside the simulation cloud

---

## Auth / external services

- **Supabase URL:** `https://wzjtyosijxacgytfmjtu.supabase.co`
- **Data:** two sources, split by purpose —
  - **Finnhub** (`stock_detail_route.py`, `FINNHUB_API_KEY`): real-time quotes and company fundamentals, powering the stock detail drawer and the Valuation tab.
  - **Twelve Data** (`data_fetcher.py` via `twelvedata_utils.py`, `TWELVEDATA_API_KEY`): historical price series, powering portfolio analysis, backtesting, and Monte Carlo simulation. Replaced yfinance in Sept 2026 — Yahoo's rate-limiting on Render's IP was silently misreporting valid tickers as "not found." Free tier: 800 calls/day, 8/minute, shared across every user — `twelvedata_credits.py` counts them and logs as the daily cap approaches. No free-tier access to the raw S&P 500 index (`^GSPC`/`SPX` are paywalled there), so the benchmark is `SPY` (S&P 500 ETF) instead of the literal index — see `fetch_with_benchmark`'s docstring.
- **Streamlit prototype:** `https://portfolio-risk-engine.streamlit.app` (legacy — ignore)

In stats_engine.py compute_diversification_score — verified correct Aug 2026. AAPL/MSFT/GOOGL at an average correlation of ~0.14 (score 86) over trailing 1yr is accurate — the three stocks genuinely decorrelated in this window due to AI capex divergence. Not a bug. The figure is window-dependent by design.