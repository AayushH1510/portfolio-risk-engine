<a href="https://varense.vercel.app">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="portfolio-risk-ui/public/wordmark.svg">
    <img src="portfolio-risk-ui/public/wordmark-inverse.svg" alt="Varense" width="220">
  </picture>
</a>

## You know the upside. What about the rest?

Varense shows what a crash would do to your stocks, how much one bad day could cost, and what next year could look like.

**[varense.vercel.app](https://varense.vercel.app)** · free in beta, no account needed

[![The Varense homepage. Behind the headline, a line shows $10,000 in Apple, Microsoft and Google falling to $4,260 in the 2008 crash and recovering by April 2010.](portfolio-risk-ui/public/og-image.jpg)](https://varense.vercel.app)

> Varense is an educational tool. It is not financial advice, and past performance does not guarantee future results.

## What it does

Type in up to five US-listed stocks or ETFs, how much you have in them and how it's split. Pick a period from one month to ten years, or your own dates.

**How bad could it get?**
- The 2008 financial crisis, the COVID crash and the 2022 rate shock, replayed on your own mix: the worst fall, the worst day, and how many trading days it took to get back.
- A stock that didn't trade through a whole crash is left out, the rest fill its place, and the app says which one.
- Value at Risk and Expected Shortfall for one day, at 95% and 99%.
- The largest fall in your period, and how volatility changed along the way.

**Was the risk worth it?**
- Sharpe, Sortino, Treynor and Information ratios.
- Beta and alpha against a benchmark you choose. The default is SPY, an ETF that tracks the S&P 500.
- Correlation: how closely your stocks move together, as an average and pair by pair.

**What could next year look like?**
- 1,000 simulated years from your stocks' own history, with the full range of outcomes and the chance of a profit.
- The same again with each stock's return shifted down or up by 10% a year.

**Is there a better mix?**
- 5,000 random ways to split the same stocks, with the best return for the risk and the smallest swings marked.
- A backtest of your split against an equal split and your benchmark, year by year.
- Two portfolios side by side.

**What do you own?**
- Valuation, margins, debt and growth for each company, with flags for things like losses, heavy debt or shrinking revenue.
- Your sector split.

You can save the results as a PDF or CSV. With an account you can also save portfolios.

Every standard measure is explained on the [methodology page](https://varense.vercel.app/methodology), with its formula, a worked example and the choices behind it.

## Choices in the maths

**Annual return is compound growth.** `compute_annualised_return` uses `cumulative ** (252 / n_days) - 1`, not the average day times 252. The efficient frontier uses the same method, so your own portfolio lines up with the simulated ones.

**The simulated years keep your stocks' correlations.** Each day is drawn for all your stocks together, using a Cholesky decomposition of their covariance matrix. If that matrix can't be decomposed, the simulation uses the portfolio's own average and volatility instead. Daily returns are drawn from a normal distribution, so extreme days come up less often than in real markets.

**Alpha is the intercept of a fitted line.** It is your daily returns against the benchmark's, with the intercept multiplied by 252. The risk-free rate isn't taken off each day first.

**Weights stay fixed.** The figures assume your split is restored every day, with no trading costs or taxes.

**The risk-free rate is 4.5%.** It is a constant in `stats_engine.py`, not a live rate.

## What it's built with

| Part | Technology |
|---|---|
| Frontend | React, Vite, Recharts, Canvas and SVG |
| Backend | FastAPI, NumPy, Pandas |
| Accounts | Supabase, with email or Google sign-in |
| Cache | Redis on Upstash, optional |
| Market data | Twelve Data for price history, Finnhub for quotes and company figures |
| Hosting | Vercel for the frontend, Render for the backend |

```
├── api.py                  # HTTP endpoints (FastAPI)
├── stats_engine.py         # All the maths, with no HTTP
├── data_fetcher.py         # Price tables for a period
├── price_store.py          # One shared price history per ticker
├── twelvedata_utils.py     # Twelve Data requests and errors
├── twelvedata_credits.py   # Counts Twelve Data credits before they are spent
├── stock_detail_route.py   # Quote and company figures for one stock (Finnhub)
├── cache.py                # Redis, skipped when it can't be reached
├── rate_limit.py           # Request limits per visitor
├── log_privacy.py          # Keeps tickers out of the access log
├── test_*.py               # Backend tests
├── DESIGN.md               # The design system
└── portfolio-risk-ui/      # The site and the app (React)
    └── src/
        ├── pages/          # One file per page and per tab of the app
        ├── components/     # Shared interface, charts and dialogs
        ├── content/        # The words on the site, and the recorded example
        ├── hooks/          # Analysis, comparison, sign-in and saved portfolios
        └── lib/            # Formatting, chart styling, calculations for display, and tests
```

## Run it locally

You need Python 3.11 or newer, Node 20 or newer, and two API keys: [Twelve Data](https://twelvedata.com) for prices and [Finnhub](https://finnhub.io) for quotes and company figures. Both have a free tier.

**1. Settings**

Copy `.env.example` to `.env` and fill it in. Git ignores `.env`, so your keys stay on your computer.

```
TWELVEDATA_API_KEY=     # needed for every analysis
FINNHUB_API_KEY=        # needed for quotes, valuation and sectors
REDIS_URL=              # optional
ALLOWED_ORIGINS=http://localhost:5173
```

Without Redis, prices and credit counts stay in the server's memory and company figures are fetched each time.

**2. Backend**

The server reads its settings from environment variables, so load `.env` into the terminal before starting it.

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
Get-Content .env | Where-Object { $_ -match '^\w+=' } | ForEach-Object { $name, $value = $_ -split '=', 2; Set-Item "env:$name" ($value -replace '\s+#.*$') }
uvicorn api:app --reload --port 8000
```

macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
set -a; source .env; set +a
uvicorn api:app --reload --port 8000
```

**3. Frontend**, in a second terminal

```bash
cd portfolio-risk-ui
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend calls `http://localhost:8000` unless `VITE_API_URL` is set in `portfolio-risk-ui/.env`.

**Tests**

```bash
python -m unittest test_finnhub_reliability test_stats_engine test_prices

cd portfolio-risk-ui
node --test src/lib/*.test.js src/components/landing/*.test.js src/content/*.test.js
```

## API

| Method | Path | What it returns |
|---|---|---|
| `GET` | `/api/health` | Whether the server is up, and whether Redis is reachable |
| `POST` | `/api/validate` | Which tickers exist |
| `POST` | `/api/analyse-summary` | The main figures and daily series, without the simulations |
| `POST` | `/api/analyse-full` | The same, plus the simulated years, efficient frontier and backtest |
| `POST` | `/api/analyse` | The same as `/api/analyse-full`, used by Compare |
| `POST` | `/api/stress-test` | The three past crashes |
| `GET` | `/api/fundamentals?tickers=AAPL,MSFT` | Company figures and flags |
| `GET` | `/stock-detail/{ticker}` | Quote and company figures for one stock |

With the server running, FastAPI's own documentation is at `http://localhost:8000/docs`.

## What's next

- A rewrite of the Learn tab
- Watchlists
- Spotting calm and stormy markets (volatility regimes)
- Volatility forecasts (GARCH or EWMA) for the simulated years
