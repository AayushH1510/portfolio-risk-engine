"""
api.py
------
FastAPI backend that wraps stats_engine.py and data_fetcher.py.
Run with: uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from datetime import date, timedelta
import logging
import os
import pandas as pd
import numpy as np
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from data_fetcher import (
    fetch_with_benchmark, fetch_closing_prices, validate_tickers,
    MIN_ROWS_TO_CACHE,
)
from stats_engine import compute_all_metrics, compute_stress_scenario, compute_monte_carlo
from stock_detail_route import router as stock_router, _finnhub_get, market_currency, FinnhubRateLimitError, FinnhubAuthError
from cache import cache_get, cache_set, is_available as redis_is_available
from twelvedata_utils import TwelveDataRateLimitError, TwelveDataAuthError, TickerNotFoundError
from rate_limit import limiter

logger = logging.getLogger(__name__)

# Shown to the client for any unhandled error — the real exception is logged
# server-side via logger.exception() right before this gets raised, so
# nothing about the failure (message, internal state, stack trace) reaches
# the response body.
GENERIC_ERROR_DETAIL = "Something went wrong processing your request. Please try again."

HOUR = 60 * 60
DAY = 24 * HOUR

STRESS_SCENARIOS = [
    {"name": "2008 Financial Crisis", "start": "2008-09-01", "end": "2009-03-31"},
    {"name": "COVID Crash",           "start": "2020-02-01", "end": "2020-03-31"},
    {"name": "2022 Rate Shock",       "start": "2022-01-01", "end": "2022-12-31"},
]

app = FastAPI(title="Portfolio Risk Engine API", version="1.0.0")

origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-IP rate limiting (slowapi) for the endpoints that hit an external data
# provider (Twelve Data, Finnhub) and cost real compute per request. See
# rate_limit.py for the shared Limiter instance and each @limiter.limit(...)
# call below for the per-endpoint ceiling.
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    # Shaped like every other error response in this API ({"detail": "..."})
    # so the frontend's existing error handling (lib/errorMessage.js) picks
    # it up automatically — no client-side changes needed.
    return JSONResponse(
        status_code=429,
        content={
            "detail": (
                f"Too many requests ({exc.detail}). "
                "Please wait a moment and try again."
            )
        },
    )


app.include_router(stock_router)


class AnalyseRequest(BaseModel):
    tickers: List[str]
    weights: List[float]
    start_date: str
    end_date: str
    portfolio_value: float = 10_000
    rolling_window: int = 30
    show_benchmark: bool = True
    benchmark: str = "SPY"   # ticker to compare against — see Sidebar's benchmark dropdown


class ValidateRequest(BaseModel):
    tickers: List[str]


class StressTestRequest(BaseModel):
    tickers: List[str]
    weights: List[float]
    portfolio_value: float = 10_000


@app.get("/api/health")
def health():
    # Plain `def` (not `async def`) now that this does a real, blocking
    # Redis round-trip (redis-py's ping() isn't async) — see redis_is_
    # available's own comment. Previously this endpoint did nothing that
    # blocked, so async cost nothing either way; that's no longer true.
    #
    # Reports Redis reachability rather than gating "status" on it — Redis
    # is a soft dependency by design (cache.py fails open), so the app is
    # genuinely still "ok" with it down, just slower and hitting Finnhub
    # more. This is what makes that distinguishable from the outside: a
    # dead Redis and heavy upstream load previously looked identical
    # (everything slow, nothing in the logs to tell them apart).
    return {"status": "ok", "redis": redis_is_available()}


@app.post("/api/validate")
def validate(req: ValidateRequest):
    valid, invalid = validate_tickers(req.tickers)
    return {"valid": valid, "invalid": invalid}


# Revenue more than tripling in a year is far more often a merger, a change in
# reporting or a near-zero base than growth. NVIDIA, the fastest large company of
# recent years, peaked at about 195%, so real growth stays under the bound.
MAX_PLAUSIBLE_REV_GROWTH = 2.0


def usable_rev_growth(growth, industry):
    """
    (growth, reason it was dropped). Finnhub's year-over-year figure is wrong for
    the whole "Banking" industry, not just for outliers (in 2026: JPM +109%, BAC
    +99%, WFC +73%, HDB +47%), so a bound alone would let some of them through.
    No other field can replace it: its bank revenue has no consistent basis. For
    JPM, market cap / P/S implies $279B but revenue per share implies $139B.
    """
    if growth is None:
        return None, None
    if industry == "Banking":
        return None, "bank"
    if growth > MAX_PLAUSIBLE_REV_GROWTH or growth < -1:
        return None, "implausible"
    return growth, None


def _fetch_ticker_fundamentals_raw(ticker: str) -> dict:
    """Fetch + derive one ticker's fundamentals via Finnhub. Raises on failure
    — split out from _fetch_ticker_fundamentals below (which is what
    everything else in this file calls) purely so that wrapper can cache
    this function's outcome at a TTL that depends on *why* it raised — a
    genuine "not found" vs. a timeout/429 need very different treatment
    (see that function's own comment), which a plain @cached(ttl=...)
    can't express: one fixed TTL for whatever the wrapped function
    returns, and it never caches an exception at all.

    Finnhub's /stock/metric doesn't cover everything yfinance did:
      - insider ownership % and short interest % aren't available at all on
        this tier — pct_insiders / short_pct stay None, so the flags/positives
        gated on them below just never fire (already-existing behaviour for
        any None metric, not new logic).
      - free cash flow and absolute revenue aren't in the summary metrics
        endpoint either (only per-share figures) — free_cashflow / revenue
        stay None, which likewise just skips the cash-burn flag that needs
        both.
      - sector/industry: Finnhub only exposes one combined "finnhubIndustry"
        field, so both response fields use it (same limitation as the
        stock-detail drawer migration).
    """
    quote = _finnhub_get("quote", {"symbol": ticker})
    if not quote.get("c"):
        raise ValueError(f"Ticker '{ticker}' not found")

    profile = _finnhub_get("stock/profile2", {"symbol": ticker})
    metric  = _finnhub_get("stock/metric", {"symbol": ticker, "metric": "all"}).get("metric", {})

    def g(key, fallback=None):
        val = metric.get(key)
        return val if val not in (None, 'N/A', float('inf'), float('-inf')) else fallback

    def pct(key, fallback=None):
        # Finnhub reports these as percent-scale numbers (14.24 == 14.24%);
        # convert to the decimal-fraction convention the rest of this
        # function (and the frontend's *100 display) expects.
        val = g(key)
        return round(val / 100, 4) if val is not None else fallback

    ps_ratio      = g('psTTM') or g('psAnnual')
    ev_ebitda     = g('evEbitdaTTM')
    gross_margin  = pct('grossMarginTTM')
    rev_growth    = pct('revenueGrowthTTMYoy')
    profit_margin = pct('netProfitMarginTTM')
    current_ratio = g('currentRatioAnnual')
    roe           = pct('roeTTM')
    beta          = g('beta')

    # Finnhub's D/E is a raw ratio (1.35 == 135%); yfinance's debtToEquity
    # was already percent-scale, and the flag thresholds below (>100, >200)
    # assume that scale.
    debt_equity_raw = g('totalDebt/totalEquityAnnual')
    debt_equity   = round(debt_equity_raw * 100, 1) if debt_equity_raw is not None else None

    market_cap    = profile.get('marketCapitalization')
    market_cap    = round(market_cap * 1_000_000) if market_cap else None
    currency      = market_currency(profile)
    sector        = profile.get('finnhubIndustry') or 'Unknown'
    industry      = profile.get('finnhubIndustry') or 'Unknown'
    name          = profile.get('name') or ticker

    rev_growth, growth_dropped = usable_rev_growth(rev_growth, industry)
    if industry == "Banking":
        # Everything built on revenue, before any flag, strength or score reads it.
        ps_ratio = gross_margin = profit_margin = None
        growth_dropped = "bank"

    # Finnhub's /stock/profile2 and /stock/metric are company-fundamentals
    # endpoints — an ETF/fund genuinely has no P/S ratio, gross margin, etc.
    # of its own (those belong to its underlying holdings, not the fund
    # wrapper), so both come back empty for a fund's ticker even though
    # /quote succeeds (it trades and has a real price). That's not a fetch
    # failure, it's Finnhub correctly having nothing to report — same
    # signal App.jsx already uses to exclude funds from Sector Exposure,
    # reused here rather than re-derived, so the two features never
    # disagree about which tickers are funds.
    is_fund = sector == 'Unknown'

    # Not available on Finnhub's free tier — see docstring.
    pct_insiders  = None
    short_pct     = None
    revenue       = None
    free_cashflow = None

    # Ratios only: market_cap is in `currency`, which differs between holdings, so
    # it must never go into a score or a comparison.
    vg_score = None
    if ps_ratio and rev_growth and rev_growth > 0:
        vg_score = round(ps_ratio / (rev_growth * 100), 3)

    flags = []

    if profit_margin is not None and profit_margin < -0.1:
        flags.append({ "category": "accounting", "severity": "high",
            "title": "Significant losses",
            "detail": f"Net margin is {profit_margin*100:.1f}%. Company is burning cash — watch cash runway." })
    elif profit_margin is not None and profit_margin < 0:
        flags.append({ "category": "accounting", "severity": "medium",
            "title": "Unprofitable",
            "detail": f"Net margin is {profit_margin*100:.1f}%. Not yet profitable — common in growth stage but adds risk." })

    if free_cashflow is not None and revenue is not None and revenue > 0:
        fcf_margin = free_cashflow / revenue
        if fcf_margin < -0.15:
            flags.append({ "category": "accounting", "severity": "high",
                "title": "Heavy cash burn",
                "detail": f"Free cash flow margin is {fcf_margin*100:.1f}%. Company is consuming cash significantly." })

    if debt_equity is not None:
        if debt_equity > 200:
            flags.append({ "category": "concentration", "severity": "high",
                "title": "Very high leverage",
                "detail": f"Debt/Equity ratio is {debt_equity:.0f}%. Heavily indebted — vulnerable in rising rate environments." })
        elif debt_equity > 100:
            flags.append({ "category": "concentration", "severity": "medium",
                "title": "Elevated debt",
                "detail": f"Debt/Equity ratio is {debt_equity:.0f}%. Above average leverage — monitor debt servicing capacity." })

    if current_ratio is not None and current_ratio < 1.0:
        flags.append({ "category": "accounting", "severity": "high",
            "title": "Liquidity concern",
            "detail": f"Current ratio is {current_ratio:.2f}. Short-term liabilities exceed short-term assets." })

    if short_pct is not None and short_pct > 0.20:
        flags.append({ "category": "competitive", "severity": "high",
            "title": "High short interest",
            "detail": f"{short_pct*100:.1f}% of float is sold short. Significant bearish sentiment from sophisticated investors." })
    elif short_pct is not None and short_pct > 0.10:
        flags.append({ "category": "competitive", "severity": "medium",
            "title": "Elevated short interest",
            "detail": f"{short_pct*100:.1f}% of float sold short. Worth monitoring — indicates some investor scepticism." })

    if pct_insiders is not None and pct_insiders < 0.03:
        flags.append({ "category": "concentration", "severity": "medium",
            "title": "Low insider ownership",
            "detail": f"Insiders own only {pct_insiders*100:.1f}% of shares. Low skin in the game from management." })

    if beta is not None and beta > 2.0:
        flags.append({ "category": "competitive", "severity": "medium",
            "title": "Very high market sensitivity",
            "detail": f"Beta of {beta:.2f} means this stock moves more than 2x the market. Amplified losses in downturns." })

    if rev_growth is not None and rev_growth < -0.05:
        flags.append({ "category": "competitive", "severity": "high",
            "title": "Revenue declining",
            "detail": f"Revenue shrank {abs(rev_growth)*100:.1f}% YoY. Declining top line is a serious competitive concern." })

    positives = []
    if gross_margin is not None and gross_margin > 0.60:
        positives.append(f"High gross margin ({gross_margin*100:.1f}%) — strong pricing power")
    if roe is not None and roe > 0.20:
        positives.append(f"Strong ROE ({roe*100:.1f}%) — efficient use of shareholder capital")
    if rev_growth is not None and rev_growth > 0.20:
        positives.append(f"Strong revenue growth ({rev_growth*100:.1f}% YoY)")
    if current_ratio is not None and current_ratio > 2.0:
        positives.append(f"Strong liquidity (current ratio {current_ratio:.1f}x)")
    if pct_insiders is not None and pct_insiders > 0.10:
        positives.append(f"High insider ownership ({pct_insiders*100:.1f}%) — management aligned with shareholders")

    return {
        "ticker":       ticker,
        "name":         name,
        "sector":       sector,
        "industry":     industry,
        "ps_ratio":     round(ps_ratio, 2)      if ps_ratio      else None,
        "ev_ebitda":    round(ev_ebitda, 2)     if ev_ebitda     else None,
        "gross_margin": round(gross_margin, 4)  if gross_margin  else None,
        "rev_growth":   round(rev_growth, 4)    if rev_growth    else None,
        "profit_margin":round(profit_margin, 4) if profit_margin else None,
        "debt_equity":  round(debt_equity, 1)   if debt_equity   else None,
        "current_ratio":round(current_ratio, 2) if current_ratio else None,
        "roe":          round(roe, 4)           if roe           else None,
        "beta":         round(beta, 2)          if beta          else None,
        "market_cap":   market_cap,
        "currency":     currency,
        "rev_growth_dropped": growth_dropped,
        "vg_score":     vg_score,
        "is_fund":      is_fund,
        "flags":        flags,
        "positives":    positives,
    }


# 24h — sector, market cap, and valuation ratios barely move within a day,
# and every hour this was shorter is an hour of extra load on a provider
# that's currently unreliable. Was 1h.
FUNDAMENTALS_TTL = DAY
# 60s — deliberately much shorter than FUNDAMENTALS_TTL. See
# _fetch_ticker_fundamentals's own comment for why a failure needs a
# different, much briefer TTL than a real result.
FUNDAMENTALS_FAILURE_TTL = 60


def _fetch_ticker_fundamentals(ticker: str) -> dict:
    """
    Cache-aware wrapper around _fetch_ticker_fundamentals_raw. Manual
    caching here, not the @cached decorator every other cached fetch in
    this codebase uses, because the right TTL depends on *why* the raw
    fetch didn't return real data:

      - A genuine, permanent condition — Finnhub responded and the ticker
        just doesn't exist — is cached for the same 24h as a real success
        (FUNDAMENTALS_TTL): retrying sooner can't possibly produce a
        different answer.
      - A transient or service-level failure — a timeout, a 429, a
        connection error, or even the API key itself being rejected — is
        cached for only 60s (FUNDAMENTALS_FAILURE_TTL): long enough that
        the very next request for this ticker doesn't immediately re-hit
        Finnhub, short enough that once the underlying problem clears (or
        someone fixes the key), the next request after that window picks
        it up within a minute rather than being stuck behind a day-old
        cached failure.

    Previously *neither* case was cached at all — the plain @cached
    decorator this replaced only ever calls cache_set after a successful
    return, so any failure, for any reason, was retried against Finnhub on
    literally every subsequent request. That's the actual structural cause
    of "MSFT and GOOGL keep dropping out of Sector Exposure as unrecognised
    while AAPL keeps working": AAPL's one successful fetch got cached and
    stopped costing anything, while MSFT/GOOGL's one bad timeout never did,
    so every request kept re-spending part of the shared 60-calls/minute
    Finnhub budget on tickers that were never going to succeed within that
    same request anyway.
    """
    # v3: revenue-based metrics dropped for banks.
    key = f"varense:fundamentals:v3:{ticker}"
    cached_value = cache_get(key)
    if cached_value is not None:
        failure = cached_value.get("_cached_failure")
        if failure == "not_found":
            raise ValueError(f"Ticker '{ticker}' not found")
        if failure == "auth":
            raise FinnhubAuthError()
        if failure == "rate_limit":
            raise FinnhubRateLimitError()
        if failure == "transient":
            raise RuntimeError(cached_value.get("_message", "Cached transient Finnhub failure"))
        return cached_value

    try:
        result = _fetch_ticker_fundamentals_raw(ticker)
    except ValueError:
        cache_set(key, {"_cached_failure": "not_found"}, FUNDAMENTALS_TTL)
        raise
    except FinnhubAuthError:
        cache_set(key, {"_cached_failure": "auth"}, FUNDAMENTALS_FAILURE_TTL)
        raise
    except FinnhubRateLimitError:
        cache_set(key, {"_cached_failure": "rate_limit"}, FUNDAMENTALS_FAILURE_TTL)
        raise
    except Exception as e:
        cache_set(key, {"_cached_failure": "transient", "_message": str(e)}, FUNDAMENTALS_FAILURE_TTL)
        raise
    else:
        cache_set(key, result, FUNDAMENTALS_TTL)
        return result


@app.get("/api/fundamentals")
@limiter.limit("30/minute")
# Plain `def`, not `async def` — this calls _fetch_ticker_fundamentals in a
# loop, which makes blocking `requests.get` calls to Finnhub (via
# _finnhub_get). An `async def` route running blocking I/O directly on the
# event loop stalls every other in-flight request on this worker for as
# long as Finnhub takes to respond — confirmed as the live production
# mechanism (Render's logs showed Finnhub responding in 10-30s under load,
# not erroring), not a theoretical concern. FastAPI runs a sync route in
# its own thread pool automatically, so this is the only change needed.
# Every other route below with the same shape (a blocking Twelve Data or
# Finnhub call, or heavy synchronous computation) gets the same fix, for
# the same reason — see stock_detail's identical comment in
# stock_detail_route.py for the fuller version of this reasoning.
def fundamentals(request: Request, tickers: str):
    try:
        ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        results = []

        for ticker in ticker_list:
            try:
                results.append(_fetch_ticker_fundamentals(ticker))
            except ValueError:
                # Finnhub responded and the ticker genuinely doesn't exist —
                # `transient: False` is what tells the frontend (App.jsx's
                # Sector Exposure aggregation, per the request this
                # addresses) not to bother auto-retrying this one: a typo'd
                # or delisted symbol isn't going to start existing in 60
                # seconds the way a rate-limited/timed-out one might.
                results.append({ "ticker": ticker, "error": "Ticker not found.", "transient": False })
            except FinnhubRateLimitError:
                results.append({ "ticker": ticker, "error":
                    "Finnhub rate limit reached (60 calls/minute). Please try again in a minute.",
                    "transient": True })
            except FinnhubAuthError:
                # Every remaining ticker in this batch will fail the exact
                # same way — this is Finnhub rejecting the API key, not a
                # per-ticker data problem — so log it loudly once per
                # occurrence rather than let it look like N unrelated
                # "ticker not found"-style failures. Still `transient: True`
                # — the *key* isn't going to fix itself, but caching this
                # for only 60s (see _fetch_ticker_fundamentals) means a
                # fix takes effect within a minute instead of being stuck
                # behind a day-long cache, and the frontend's one retry
                # gets a real chance to succeed if someone's mid-fix.
                logger.error("Finnhub rejected the API key (401) fetching fundamentals for %s — "
                              "check FINNHUB_API_KEY in the environment", ticker)
                results.append({ "ticker": ticker, "error": "Unable to load data for this ticker right now.",
                    "transient": True })
            except Exception as e:
                logger.exception("Error fetching fundamentals for %s: %s", ticker, e)
                results.append({ "ticker": ticker, "error": "Unable to load data for this ticker right now.",
                    "transient": True })

        results.sort(key=lambda r: (r.get("vg_score") is None, r.get("vg_score") or 999))
        return { "tickers": results }

    except Exception as e:
        logger.exception("Unhandled error in /api/fundamentals: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_DETAIL)


@app.post("/api/stress-test")
@limiter.limit("20/minute")
# Plain `def` — see /api/fundamentals's comment above. This one calls
# fetch_closing_prices (data_fetcher.py), a blocking Twelve Data fetch.
def stress_test(request: Request, req: StressTestRequest):
    try:
        tickers = [t.strip().upper() for t in req.tickers]
        scenarios = []

        # One combined fetch spanning every scenario's crash + recovery
        # window, instead of one fetch per scenario. Three separate calls
        # (N tickers each) reliably exceeded Twelve Data's free-tier
        # 8-credits/minute cap on every single request — a 3-ticker
        # portfolio alone is 3 x 3 = 9 credits, worse for 4-5 tickers.
        # Twelve Data has no per-request cost for a wider date range (1
        # credit/symbol regardless of row count), so fetching the full
        # 2008-to-today span once, then slicing per scenario below, costs
        # the same as a single scenario used to and stays under the cap.
        earliest_start = min(s["start"] for s in STRESS_SCENARIOS)
        combined_prices = fetch_closing_prices(tickers, start_date=earliest_start, end_date=date.today().isoformat())

        for scenario in STRESS_SCENARIOS:
            start = scenario["start"]
            crash_end = scenario["end"]
            # Search up to 5 years past the crash for recovery — comfortably
            # covers all three scenarios, capped at today for recent ones.
            extended_end = min(
                date.today(),
                date.fromisoformat(start) + timedelta(days=5 * 365),
            ).isoformat()

            # Slice the combined fetch down to exactly this scenario's own
            # window before handing it to compute_stress_scenario() — it
            # computes a cumulative wealth index over whatever range it's
            # given (see its docstring), so passing the full 2008-to-today
            # frame unsliced would make every scenario's "recovery" and
            # "peak" compound from 2008 onward instead of from its own
            # crash date, silently changing the results this endpoint
            # returns. Slicing first reproduces exactly what a standalone
            # per-scenario fetch used to hand it.
            prices = combined_prices.loc[start:extended_end]
            result = compute_stress_scenario(
                prices=prices,
                crash_start=start,
                crash_end=crash_end,
                tickers=tickers,
                weights=req.weights,
            )

            if result is None:
                scenarios.append({
                    "name":             scenario["name"],
                    "period":           f"{start} to {crash_end}",
                    "max_drawdown":     None,
                    "peak_date":        None,
                    "trough_date":      None,
                    "portfolio_return": None,
                    "worst_day":        None,
                    "recovery_days":    None,
                    "excluded_tickers": tickers,
                })
                continue

            scenarios.append({
                "name":             scenario["name"],
                "period":           f"{start} to {crash_end}",
                # The headline loss: worst peak to trough inside the window.
                "max_drawdown":     round(result["max_drawdown"], 4),
                "peak_date":        result["peak_date"],
                "trough_date":      result["trough_date"],
                # Start-to-end return of the window. Not shown in the app.
                "portfolio_return": round(result["window_return"], 4),
                "worst_day":        round(result["worst_day"], 4),
                "recovery_days":    result["recovery_days"],
                "excluded_tickers": result["excluded_tickers"],
            })

        return { "scenarios": scenarios, "portfolio_value": req.portfolio_value }

    except TickerNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except TwelveDataRateLimitError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Unable to fetch data for: {', '.join(e.failed_tickers)}. "
                "The market data provider's rate limit may have been reached. Please try again in a minute."
            ),
        )
    except TwelveDataAuthError:
        logger.error("Twelve Data rejected the API key (401) in /api/stress-test — check TWELVEDATA_API_KEY in the environment")
        raise HTTPException(status_code=503, detail=GENERIC_ERROR_DETAIL)
    except Exception as e:
        logger.exception("Unhandled error in /api/stress-test: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_DETAIL)


def _serialize_var_cvar(vc: dict) -> dict:
    return {
        "var_pct":     round(vc["var_pct"], 6),
        "var_dollar":  round(vc["var_dollar"], 2),
        "cvar_pct":    round(vc["cvar_pct"], 6),
        "cvar_dollar": round(vc["cvar_dollar"], 2),
        "confidence":  vc["confidence"],
        "n_tail_days": vc["n_tail_days"],
    }


def _serialize_monte_carlo(mc: dict) -> dict:
    return {
        "all_paths":       [[round(v, 2) for v in mc["all_paths"][:, i].tolist()] for i in range(min(300, mc["all_paths"].shape[1]))],
        "percentile_5":    [round(v, 2) for v in mc["percentile_5"].tolist()],
        "percentile_50":   [round(v, 2) for v in mc["percentile_50"].tolist()],
        "percentile_95":   [round(v, 2) for v in mc["percentile_95"].tolist()],
        "percentile_bands": {k: [round(v, 2) for v in band.tolist()] for k, band in mc["percentile_bands"].items()},
        "final_values":    [round(v, 2) for v in mc["final_values"].tolist()],
        "p5_final":        round(mc["p5_final"], 2),
        "p50_final":       round(mc["p50_final"], 2),
        "p95_final":       round(mc["p95_final"], 2),
        "prob_profit":     round(mc["prob_profit"], 4),
        "prob_loss_10pct": round(mc["prob_loss_10pct"], 4),
        "portfolio_value": mc["portfolio_value"],
        "n_simulations":   mc["n_simulations"],
        "scenario":        mc["scenario"],
    }


def _serialize_backtest_strategy(s: dict) -> dict:
    return {
        "cumulative_returns": {
            "dates":  s["cumulative_returns"]["dates"],
            "values": [round(v, 6) for v in s["cumulative_returns"]["values"]],
        },
        "annualised_return":     round(s["annualised_return"], 6),
        "annualised_volatility": round(s["annualised_volatility"], 6),
        "sharpe_ratio":          round(s["sharpe_ratio"], 6),
        "max_drawdown":          round(s["max_drawdown"], 6),
        "annual_returns":        {y: round(v, 6) for y, v in s["annual_returns"].items()},
    }


def _serialize_backtest(bt: dict) -> dict:
    return {
        "your_portfolio": _serialize_backtest_strategy(bt["your_portfolio"]),
        "equal_weight":   _serialize_backtest_strategy(bt["equal_weight"]),
        "sp500":          _serialize_backtest_strategy(bt["sp500"]),
        "period":         bt["period"],
    }


def _serialize_fast_tier(m: dict, req: AnalyseRequest, benchmark_prices) -> dict:
    """
    The subset of compute_all_metrics()'s output that's cheap regardless of
    include_heavy — annualised return/volatility, Sharpe/Sortino/Treynor/
    Information ratios, VaR/CVaR at both confidences, max drawdown, beta/
    alpha, diversification score, correlation matrix, cumulative/rolling
    series. Shared verbatim between /api/analyse-summary and the full
    response so a number on screen never differs depending on which
    endpoint produced it.
    """
    port_rets  = m["portfolio_returns"]
    cum_rets   = (1 + port_rets).cumprod() - 1
    dd_series  = m["max_drawdown"]["drawdown_series"]
    roll_vol   = m["rolling"]["rolling_volatility"].dropna()
    roll_sh    = m["rolling"]["rolling_sharpe"].dropna()
    ds         = m["diversification_score"]

    result = {
        "period":                m["period"],
        "annualised_return":     round(m["annualised_return"], 6),
        "annualised_volatility": round(m["annualised_volatility"], 6),
        "sharpe_ratio":          round(m["sharpe_ratio"], 4),
        "sortino_ratio":         round(m["sortino_ratio"], 4),
        "var_cvar":              _serialize_var_cvar(m["var_cvar"]),
        "var_cvar_99":           _serialize_var_cvar(m["var_cvar_99"]),
        "max_drawdown":          round(m["max_drawdown"]["max_drawdown"], 6),
        "beta_alpha":            m["beta_alpha"],
        "treynor_ratio":         round(m["treynor_ratio"], 4)     if m["treynor_ratio"]     is not None else None,
        "information_ratio":     round(m["information_ratio"], 4) if m["information_ratio"] is not None else None,
        "diversification_score": {
            "score":             ds["score"],
            "avg_pairwise_corr": ds["avg_pairwise_corr"],
            "label":             ds["label"],
        },

        "portfolio_returns": [round(v, 6) for v in port_rets.values.tolist()],
        "cumulative_returns": {
            "dates":  cum_rets.index.strftime("%Y-%m-%d").tolist(),
            "values": [round(v, 6) for v in cum_rets.values.tolist()],
        },
        "per_ticker_cumulative_returns": {
            ticker: {
                "dates":  series.index.strftime("%Y-%m-%d").tolist(),
                "values": [round(v, 6) for v in series.values.tolist()],
            }
            for ticker, series in m["per_ticker_cumulative_returns"].items()
        },
        "drawdown_series": {
            "dates":  dd_series.index.strftime("%Y-%m-%d").tolist(),
            "values": [round(v, 6) for v in dd_series.values.tolist()],
        },
        "rolling_volatility": {
            "dates":  roll_vol.index.strftime("%Y-%m-%d").tolist(),
            "values": [round(v, 6) for v in roll_vol.values.tolist()],
        },
        "rolling_sharpe": {
            "dates":  roll_sh.index.strftime("%Y-%m-%d").tolist(),
            "values": [round(v, 6) for v in roll_sh.values.tolist()],
        },
        "correlation_matrix": {
            "tickers": list(m["correlation_matrix"].columns),
            "values":  m["correlation_matrix"].round(4).values.tolist(),
        },
    }

    result["benchmark"] = None
    if req.show_benchmark and benchmark_prices is not None:
        bench_rets   = benchmark_prices.pct_change().dropna().iloc[:, 0]
        bench_cumret = (1 + bench_rets).cumprod() - 1
        bench_cumret = bench_cumret.reindex(cum_rets.index)
        result["benchmark_cumulative"] = {
            "dates":  bench_cumret.index.strftime("%Y-%m-%d").tolist(),
            "values": [round(v, 6) if not np.isnan(v) else None
                       for v in bench_cumret.values.tolist()],
        }
        result["benchmark"] = req.benchmark

    return result


def _serialize_heavy_tier(m: dict, req: AnalyseRequest) -> dict:
    """
    The three expensive computations — efficient frontier, Monte Carlo
    (base/bear/bull), and backtesting — shaped exactly as /api/analyse has
    always returned them. Only called with include_heavy=True results, so
    m["efficient_frontier"] / m["monte_carlo"] are never None here.
    """
    ef = m["efficient_frontier"]
    mc = m["monte_carlo"]
    port_rets = m["portfolio_returns"]

    return {
        "backtest": _serialize_backtest(m["backtest"]) if m["backtest"] is not None else None,
        "efficient_frontier": {
            "vols":               [round(v, 6) for v in ef["vols"].tolist()],
            "returns":            [round(v, 6) for v in ef["returns"].tolist()],
            "sharpes":            [round(v, 4) for v in ef["sharpes"].tolist()],
            "max_sharpe_vol":     round(ef["max_sharpe_vol"], 6),
            "max_sharpe_return":  round(ef["max_sharpe_return"], 6),
            "max_sharpe_sharpe":  round(ef["max_sharpe_sharpe"], 4),
            "max_sharpe_weights": ef["max_sharpe_weights"],
            "min_vol_vol":        round(ef["min_vol_vol"], 6),
            "min_vol_return":     round(ef["min_vol_return"], 6),
            "min_vol_weights":    ef["min_vol_weights"],
        },
        "monte_carlo":      _serialize_monte_carlo(mc),
        "monte_carlo_base": _serialize_monte_carlo(mc),
        "monte_carlo_bear": _serialize_monte_carlo(compute_monte_carlo(
            portfolio_returns=port_rets,
            asset_returns=m["returns"],
            weights=req.weights,
            portfolio_value=req.portfolio_value,
            n_simulations=mc["n_simulations"],
            scenario="bear",
        )),
        "monte_carlo_bull": _serialize_monte_carlo(compute_monte_carlo(
            portfolio_returns=port_rets,
            asset_returns=m["returns"],
            weights=req.weights,
            portfolio_value=req.portfolio_value,
            n_simulations=mc["n_simulations"],
            scenario="bull",
        )),
    }


def _fetch_and_check(req: AnalyseRequest):
    """Shared price fetch + minimum-data guard for every /api/analyse* variant."""
    portfolio_prices, benchmark_prices = fetch_with_benchmark(
        tickers=req.tickers,
        start_date=req.start_date,
        end_date=req.end_date,
        benchmark=req.benchmark,
    )
    if len(portfolio_prices) < MIN_ROWS_TO_CACHE:
        raise HTTPException(
            status_code=400,
            detail="Insufficient price data for the selected period — try a wider date range.",
        )
    return portfolio_prices, benchmark_prices


def _compute_summary_analysis(req: AnalyseRequest) -> dict:
    """
    The fast tier only — everything /api/analyse has always returned except
    efficient frontier, Monte Carlo, and backtesting. Backs
    /api/analyse-summary: what the Dashboard needs to render immediately.
    """
    portfolio_prices, benchmark_prices = _fetch_and_check(req)
    m = compute_all_metrics(
        prices=portfolio_prices,
        weights=req.weights,
        portfolio_value=req.portfolio_value,
        benchmark_prices=benchmark_prices if req.show_benchmark else None,
        rolling_window=req.rolling_window,
        include_heavy=False,
    )
    return _serialize_fast_tier(m, req, benchmark_prices)


def _compute_full_analysis(req: AnalyseRequest) -> dict:
    """
    Fast tier + heavy tier together — identical to what /api/analyse has
    always returned. Backs /api/analyse, kept unchanged for any existing
    caller (the Compare tab's useComparison.js relies on this exact shape),
    and /api/analyse-full, fired in the background right after the summary
    resolves.
    """
    portfolio_prices, benchmark_prices = _fetch_and_check(req)
    m = compute_all_metrics(
        prices=portfolio_prices,
        weights=req.weights,
        portfolio_value=req.portfolio_value,
        benchmark_prices=benchmark_prices if req.show_benchmark else None,
        rolling_window=req.rolling_window,
        include_heavy=True,
    )
    result = _serialize_fast_tier(m, req, benchmark_prices)
    result.update(_serialize_heavy_tier(m, req))
    return result


def _handle_analyse_errors(fn, *args):
    """Shared exception → HTTP mapping for every /api/analyse* variant, so
    the three endpoints below can't drift out of sync on error handling."""
    try:
        return fn(*args)
    except HTTPException:
        raise
    except TickerNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except TwelveDataRateLimitError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Unable to fetch data for: {', '.join(e.failed_tickers)}. "
                "The market data provider's rate limit may have been reached. Please try again in a minute."
            ),
        )
    except TwelveDataAuthError:
        logger.error("Twelve Data rejected the API key (401) in /api/analyse — check TWELVEDATA_API_KEY in the environment")
        raise HTTPException(status_code=503, detail=GENERIC_ERROR_DETAIL)
    except Exception as e:
        logger.exception("Unhandled error in analyse: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_DETAIL)


@app.post("/api/analyse")
@limiter.limit("20/minute")
# Plain `def` — see /api/fundamentals's comment above. These three all
# funnel through _fetch_and_check -> fetch_with_benchmark (data_fetcher.py),
# a blocking Twelve Data fetch, plus genuinely CPU-heavy synchronous work
# (compute_all_metrics' Monte Carlo/frontier simulation) that would also
# monopolize the event loop even if the network call weren't there.
def analyse(request: Request, req: AnalyseRequest):
    # Unchanged behaviour, still the full response — kept so nothing already
    # calling this directly (useComparison.js's Compare tab) breaks. New
    # callers should use /api/analyse-summary + /api/analyse-full instead.
    return _handle_analyse_errors(_compute_full_analysis, req)


@app.post("/api/analyse-summary")
@limiter.limit("20/minute")
def analyse_summary(request: Request, req: AnalyseRequest):
    return _handle_analyse_errors(_compute_summary_analysis, req)


@app.post("/api/analyse-full")
@limiter.limit("20/minute")
def analyse_full(request: Request, req: AnalyseRequest):
    return _handle_analyse_errors(_compute_full_analysis, req)