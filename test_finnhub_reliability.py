"""
test_finnhub_reliability.py
----------------------------
Regression tests for the Finnhub reliability fixes: event-loop blocking,
stock-detail/fundamentals caching, transient-vs-permanent failure handling,
the shared throttle, and /api/health's Redis reporting.

Everything here runs against mocked Finnhub responses (requests.get is
patched in every test — nothing here ever makes a real HTTP call) and a
fake in-memory Redis stand-in, per the request that prompted these fixes:
"Test against mocked Finnhub responses ... rather than live production."

Uses the stdlib `unittest` rather than pytest — no test framework was
already a dependency of this project, and stdlib is enough for what's
being verified here.

Run: venv/Scripts/python.exe -m unittest test_finnhub_reliability -v
"""

import inspect
import logging
import time
import unittest
from unittest.mock import patch, Mock

import requests
from fastapi.testclient import TestClient

import api
import cache
import stock_detail_route as sdr

# This environment's own .env only defines TWELVEDATA_API_KEY (confirmed —
# FINNHUB_API_KEY is unset here), and stock_detail's route hard-fails with
# a 500 before ever attempting a Finnhub call if it's falsy. Patched at
# import time, for the whole test run: every test in this file mocks
# requests.get anyway, so the key's actual value is never used for a real
# call, only checked for truthiness.
sdr.FINNHUB_API_KEY = "test-key"


# ─────────────────────────────────────────────────────────────────────────
# Test doubles
# ─────────────────────────────────────────────────────────────────────────

class FakeRedis:
    """
    Minimal in-memory stand-in for the real redis-py client — just enough
    of .get/.setex/.ping for cache.py's own cache_get/cache_set/is_available
    to work unmodified against it. Patched onto cache._client (not onto
    cache_get/cache_set themselves) so both api.py's `from cache import
    cache_get` binding and stock_detail_route.py's `@cached` decorator (which
    resolves cache_get/cache_set from cache.py's own module globals at call
    time) go through the exact same fake store, rather than needing two
    separate patches that could silently drift out of sync.
    """
    def __init__(self):
        self.store = {}  # key -> (raw_bytes, expire_at_monotonic | None)

    def get(self, key):
        entry = self.store.get(key)
        if entry is None:
            return None
        value, expire_at = entry
        if expire_at is not None and time.monotonic() > expire_at:
            del self.store[key]
            return None
        return value

    def setex(self, key, ttl, value):
        self.store[key] = (value, time.monotonic() + ttl)

    def ping(self):
        return True

    def ttl_of(self, key):
        """Test helper, not part of the real redis-py API surface — lets a
        test assert *which* TTL bucket a value landed in (the ~60s failure
        bucket vs. the 24h success bucket) without sleeping for real."""
        entry = self.store.get(key)
        if entry is None:
            return None
        return entry[1] - time.monotonic()


def make_response(status_code=200, json_data=None):
    resp = Mock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    if status_code >= 400 and status_code not in (401, 429):
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status_code} error")
    else:
        resp.raise_for_status.return_value = None
    return resp


QUOTE_OK    = {"c": 150.25, "d": 1.5, "dp": 1.01}
QUOTE_ZERO  = {"c": 0, "d": None, "dp": None}
PROFILE_OK  = {"name": "Apple Inc", "finnhubIndustry": "Technology", "marketCapitalization": 3_000_000}
METRIC_OK   = {"metric": {"peTTM": 30.5, "beta": 1.2, "52WeekHigh": 200, "52WeekLow": 100}}


def route_by_path(app, path):
    for r in app.routes:
        if getattr(r, "path", None) == path:
            return r.endpoint
    raise AssertionError(f"route {path} not found")


# ─────────────────────────────────────────────────────────────────────────
# 1. Every route touching blocking I/O or heavy compute is a plain `def`
# ─────────────────────────────────────────────────────────────────────────

class RouteIsSyncTests(unittest.TestCase):
    """Item 1: confirms the actual mechanism of the fix, not just its
    symptom — a route that's still `async def` would still block the event
    loop on a slow Finnhub/Twelve Data call no matter how everything else
    below behaves."""

    def test_stock_detail_is_sync(self):
        self.assertFalse(inspect.iscoroutinefunction(sdr.stock_detail))

    def test_api_routes_are_sync(self):
        for path in ["/api/health", "/api/validate", "/api/fundamentals",
                     "/api/stress-test", "/api/analyse",
                     "/api/analyse-summary", "/api/analyse-full"]:
            with self.subTest(path=path):
                self.assertFalse(inspect.iscoroutinefunction(route_by_path(api.app, path)),
                                  f"{path} is still async def")


# ─────────────────────────────────────────────────────────────────────────
# 2. /stock-detail/{ticker} — partial data, timeouts, 429s, not-found
# ─────────────────────────────────────────────────────────────────────────

class StockDetailPartialDataTests(unittest.TestCase):
    def setUp(self):
        self.fake_redis = FakeRedis()
        self._client_patch = patch.object(cache, "_client", self.fake_redis)
        self._client_patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self._client_patch.stop()

    @patch("requests.get")
    def test_all_three_succeed(self, mock_get):
        mock_get.side_effect = [
            make_response(200, QUOTE_OK),
            make_response(200, PROFILE_OK),
            make_response(200, METRIC_OK),
        ]
        r = self.client.get("/stock-detail/AAPL")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["price"], 150.25)
        self.assertEqual(body["company_name"], "Apple Inc")
        self.assertEqual(body["pe_ratio"], 30.5)

    @patch("requests.get")
    def test_profile_and_metric_timeout_still_returns_price(self, mock_get):
        """Item 6: 'a drawer with price and profile but no metrics beats an
        error' — here it's price with NO profile and NO metrics, an even
        more degraded case, which should still succeed with 200."""
        def side_effect(url, params, timeout):
            if "quote" in url:
                return make_response(200, QUOTE_OK)
            raise requests.exceptions.ReadTimeout("Read timed out.")
        mock_get.side_effect = side_effect

        r = self.client.get("/stock-detail/AAPL")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["price"], 150.25)
        self.assertIsNone(body["company_name"])
        self.assertIsNone(body["pe_ratio"])

    @patch("requests.get")
    def test_quote_times_out_but_profile_succeeds(self, mock_get):
        """The less obvious partial case: the headline number (price) is
        the one that's missing, not an enhancement — still 200, not a hard
        error, per the same 'return whatever arrived' instruction."""
        def side_effect(url, params, timeout):
            if "quote" in url:
                raise requests.exceptions.ReadTimeout("Read timed out.")
            if "profile2" in url:
                return make_response(200, PROFILE_OK)
            return make_response(200, METRIC_OK)
        mock_get.side_effect = side_effect

        r = self.client.get("/stock-detail/AAPL")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIsNone(body["price"])
        self.assertEqual(body["company_name"], "Apple Inc")

    @patch("requests.get")
    def test_all_three_timeout_returns_error_not_hang(self, mock_get):
        mock_get.side_effect = requests.exceptions.ReadTimeout("Read timed out.")
        start = time.monotonic()
        r = self.client.get("/stock-detail/AAPL")
        elapsed = time.monotonic() - start
        self.assertEqual(r.status_code, 500)
        # Bounded, not "eventually" — three independent calls, each mocked
        # to raise instantly, so this should return in well under a second,
        # not the 15-30s a real timeout chain could have taken pre-fix.
        self.assertLess(elapsed, 2.0)

    @patch("requests.get")
    def test_all_three_rate_limited_returns_503(self, mock_get):
        mock_get.return_value = make_response(429)
        r = self.client.get("/stock-detail/AAPL")
        self.assertEqual(r.status_code, 503)
        self.assertIn("rate limit", r.json()["detail"].lower())

    @patch("requests.get")
    def test_genuinely_invalid_ticker_is_404(self, mock_get):
        mock_get.return_value = make_response(200, QUOTE_ZERO)
        r = self.client.get("/stock-detail/NOTATICKER")
        self.assertEqual(r.status_code, 404)

    @patch("requests.get")
    def test_finnhub_timeout_reduced_to_5s(self, mock_get):
        """Item 5 — confirms the actual timeout value passed to requests,
        not just that a timeout error is handled somewhere."""
        mock_get.return_value = make_response(200, QUOTE_OK)
        sdr._get_quote.__wrapped__("AAPL") if hasattr(sdr._get_quote, "__wrapped__") else sdr._finnhub_get("quote", {"symbol": "AAPL"})
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["timeout"], 5)


# ─────────────────────────────────────────────────────────────────────────
# 3. stock-detail caching (item 2) — quote 60s, profile/metric 24h
# ─────────────────────────────────────────────────────────────────────────

class StockDetailCachingTests(unittest.TestCase):
    def setUp(self):
        self.fake_redis = FakeRedis()
        self._client_patch = patch.object(cache, "_client", self.fake_redis)
        self._client_patch.start()

    def tearDown(self):
        self._client_patch.stop()

    @patch("requests.get")
    def test_quote_cached_across_calls(self, mock_get):
        mock_get.return_value = make_response(200, QUOTE_OK)
        sdr._get_quote("AAPL")
        sdr._get_quote("AAPL")
        self.assertEqual(mock_get.call_count, 1, "second call should be served from cache")

    @patch("requests.get")
    def test_profile_and_metric_cached_across_calls(self, mock_get):
        mock_get.side_effect = [make_response(200, PROFILE_OK), make_response(200, METRIC_OK)]
        sdr._get_profile("AAPL")
        sdr._get_metric("AAPL")
        sdr._get_profile("AAPL")
        sdr._get_metric("AAPL")
        self.assertEqual(mock_get.call_count, 2, "profile+metric should each be fetched once, then cached")

    @patch("requests.get")
    def test_quote_ttl_is_60s_profile_ttl_is_24h(self, mock_get):
        mock_get.side_effect = [make_response(200, QUOTE_OK), make_response(200, PROFILE_OK)]
        sdr._get_quote("AAPL")
        sdr._get_profile("AAPL")
        quote_key  = [k for k in self.fake_redis.store if "finnhub_quote" in k][0]
        profile_key = [k for k in self.fake_redis.store if "finnhub_profile" in k][0]
        self.assertLessEqual(self.fake_redis.ttl_of(quote_key), 60)
        self.assertGreater(self.fake_redis.ttl_of(profile_key), 3600)  # much more than an hour

    @patch("requests.get")
    def test_quote_failure_is_not_cached(self, mock_get):
        """Only successes are cached for stock-detail (unlike fundamentals,
        which gets the two-tier treatment) — a failed quote should retry
        on the very next call, not get stuck."""
        mock_get.side_effect = requests.exceptions.ReadTimeout("Read timed out.")
        with self.assertRaises(requests.exceptions.ReadTimeout):
            sdr._get_quote("AAPL")
        mock_get.side_effect = [make_response(200, QUOTE_OK)]
        result = sdr._get_quote("AAPL")
        self.assertEqual(result["c"], 150.25)


# ─────────────────────────────────────────────────────────────────────────
# 4. /api/fundamentals two-tier caching (item 3 + item 4)
# ─────────────────────────────────────────────────────────────────────────

class FundamentalsCachingTests(unittest.TestCase):
    def setUp(self):
        self.fake_redis = FakeRedis()
        self._client_patch = patch.object(cache, "_client", self.fake_redis)
        self._client_patch.start()

    def tearDown(self):
        self._client_patch.stop()

    @patch("requests.get")
    def test_success_cached_24h_not_1h(self, mock_get):
        mock_get.side_effect = [make_response(200, QUOTE_OK), make_response(200, PROFILE_OK), make_response(200, METRIC_OK)]
        api._fetch_ticker_fundamentals("AAPL")
        key = "varense:fundamentals:v3:AAPL"
        ttl = self.fake_redis.ttl_of(key)
        self.assertGreater(ttl, 23 * 3600, "should be cached for ~24h (DAY), not the old 1h")
        # Second call must not touch Finnhub again.
        call_count_before = mock_get.call_count
        api._fetch_ticker_fundamentals("AAPL")
        self.assertEqual(mock_get.call_count, call_count_before)

    @patch("requests.get")
    def test_timeout_cached_briefly_and_retried_on_every_call_otherwise(self, mock_get):
        """The exact bug this fixes: before this change, a ticker that
        timed out was NEVER cached and hit Finnhub fresh on every single
        request. Confirms both halves — it's cached at all (call count
        doesn't grow within the window) and the TTL is the short bucket,
        not the 24h one (so it recovers quickly, doesn't get stuck for a
        day behind one bad timeout)."""
        mock_get.side_effect = requests.exceptions.ReadTimeout("Read timed out.")
        with self.assertRaises(requests.exceptions.ReadTimeout):
            api._fetch_ticker_fundamentals("MSFT")
        # _fetch_ticker_fundamentals_raw is unchanged, linear code (fetches
        # quote, then profile, then metric) — it aborts on quote's own
        # timeout without ever attempting profile/metric. Unlike
        # stock-detail (item 6), fundamentals was never asked to fetch the
        # three independently; only its caching behaviour changed here.
        calls_after_first_failure = mock_get.call_count
        self.assertEqual(calls_after_first_failure, 1, "aborts at quote, never reaches profile/metric")

        # Immediately retrying should NOT hit Finnhub again — served from
        # the brief failure cache instead.
        with self.assertRaises(Exception):
            api._fetch_ticker_fundamentals("MSFT")
        self.assertEqual(mock_get.call_count, calls_after_first_failure,
                          "a second request within the failure window must not re-hit Finnhub")

        key = "varense:fundamentals:v3:MSFT"
        ttl = self.fake_redis.ttl_of(key)
        self.assertLessEqual(ttl, 60, "transient failures must use the short ~60s bucket")
        self.assertLess(ttl, 3600, "must not accidentally land in the 24h success bucket")

    @patch("requests.get")
    def test_rate_limit_cached_briefly(self, mock_get):
        mock_get.return_value = make_response(429)
        with self.assertRaises(sdr.FinnhubRateLimitError):
            api._fetch_ticker_fundamentals("GOOGL")
        calls_after_first = mock_get.call_count
        with self.assertRaises(sdr.FinnhubRateLimitError):
            api._fetch_ticker_fundamentals("GOOGL")
        self.assertEqual(mock_get.call_count, calls_after_first, "429 must be cached briefly too")

    @patch("requests.get")
    def test_not_found_cached_24h(self, mock_get):
        """A genuinely bad ticker (Finnhub responds, price is zero) is
        cached at the SAME long TTL as a success — it's not going to start
        existing on retry, so there's no reason to keep re-asking Finnhub
        about it every 60 seconds the way a real transient failure should."""
        mock_get.return_value = make_response(200, QUOTE_ZERO)
        with self.assertRaises(ValueError):
            api._fetch_ticker_fundamentals("NOTATICKER")
        key = "varense:fundamentals:v3:NOTATICKER"
        ttl = self.fake_redis.ttl_of(key)
        self.assertGreater(ttl, 23 * 3600)

        calls_before = mock_get.call_count
        with self.assertRaises(ValueError):
            api._fetch_ticker_fundamentals("NOTATICKER")
        self.assertEqual(mock_get.call_count, calls_before)

    @patch("requests.get")
    def test_fundamentals_route_still_returns_error_shape_for_failed_ticker(self, mock_get):
        """End-to-end through the actual route, not just the cached helper
        function directly — confirms the route's existing per-ticker error
        response shape is unaffected by the caching rewrite."""
        def side_effect(url, params, timeout):
            if "AAPL" in params.get("symbol", ""):
                if "quote" in url:
                    return make_response(200, QUOTE_OK)
                if "profile2" in url:
                    return make_response(200, PROFILE_OK)
                return make_response(200, METRIC_OK)
            raise requests.exceptions.ReadTimeout("Read timed out.")
        mock_get.side_effect = side_effect

        client = TestClient(api.app)
        r = client.get("/api/fundamentals", params={"tickers": "AAPL,MSFT"})
        self.assertEqual(r.status_code, 200)
        results = {row["ticker"]: row for row in r.json()["tickers"]}
        self.assertNotIn("error", results["AAPL"])
        self.assertIn("error", results["MSFT"])


class FundamentalsTransientFieldTests(unittest.TestCase):
    """The distinction the frontend request depends on: a transient failure
    (timeout/429/auth) must be tagged `transient: True` so Sector Exposure
    knows it's worth auto-retrying and shows "Data unavailable", while a
    genuinely invalid ticker is `transient: False` so it's never retried and
    reads as permanently unclassified instead."""

    def setUp(self):
        self.fake_redis = FakeRedis()
        self._client_patch = patch.object(cache, "_client", self.fake_redis)
        self._client_patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self._client_patch.stop()

    @patch("requests.get")
    def test_timeout_is_tagged_transient_true(self, mock_get):
        mock_get.side_effect = requests.exceptions.ReadTimeout("Read timed out.")
        r = self.client.get("/api/fundamentals", params={"tickers": "MU"})
        row = r.json()["tickers"][0]
        self.assertEqual(row["ticker"], "MU")
        self.assertIn("error", row)
        self.assertIs(row["transient"], True)

    @patch("requests.get")
    def test_rate_limit_is_tagged_transient_true(self, mock_get):
        mock_get.return_value = make_response(429)
        r = self.client.get("/api/fundamentals", params={"tickers": "MU"})
        row = r.json()["tickers"][0]
        self.assertIs(row["transient"], True)

    @patch("requests.get")
    def test_not_found_is_tagged_transient_false(self, mock_get):
        mock_get.return_value = make_response(200, QUOTE_ZERO)
        r = self.client.get("/api/fundamentals", params={"tickers": "NOTATICKER"})
        row = r.json()["tickers"][0]
        self.assertIs(row["transient"], False)

    @patch("requests.get")
    def test_successful_fetch_and_etf_have_no_transient_field_at_all(self, mock_get):
        """A success (real stock or an ETF, both no `error` key) shouldn't
        carry a `transient` field either — it's meaningless outside the
        error case, and its *absence* is itself part of how the frontend
        tells "this worked" apart from "this failed permanently"."""
        etf_profile = {"name": "SPDR S&P 500", "finnhubIndustry": None, "marketCapitalization": 400_000}
        mock_get.side_effect = [make_response(200, QUOTE_OK), make_response(200, etf_profile), make_response(200, METRIC_OK)]
        r = self.client.get("/api/fundamentals", params={"tickers": "SPY"})
        row = r.json()["tickers"][0]
        self.assertNotIn("error", row)
        self.assertNotIn("transient", row)
        self.assertTrue(row["is_fund"])
        self.assertEqual(row["sector"], "Unknown")


# ─────────────────────────────────────────────────────────────────────────
# 5. Shared Finnhub throttle (item 7)
# ─────────────────────────────────────────────────────────────────────────

class ThrottleTests(unittest.TestCase):
    def setUp(self):
        # Swap in small, fast-to-test values rather than the real 60/60s —
        # the mechanism being tested (does a call past the limit queue
        # instead of firing immediately) doesn't depend on the specific
        # numbers, and this test shouldn't take a real minute to run.
        self._orig_limit = sdr.FINNHUB_RATE_LIMIT
        self._orig_window = sdr.FINNHUB_RATE_WINDOW
        sdr.FINNHUB_RATE_LIMIT = 3
        sdr.FINNHUB_RATE_WINDOW = 1.0
        sdr._finnhub_call_times.clear()

    def tearDown(self):
        sdr.FINNHUB_RATE_LIMIT = self._orig_limit
        sdr.FINNHUB_RATE_WINDOW = self._orig_window
        sdr._finnhub_call_times.clear()

    @patch("time.sleep")
    def test_burst_past_limit_queues_instead_of_firing_immediately(self, mock_sleep):
        for _ in range(3):
            sdr._throttle_finnhub()
        mock_sleep.assert_not_called()

        sdr._throttle_finnhub()
        mock_sleep.assert_called_once()
        waited = mock_sleep.call_args[0][0]
        self.assertGreater(waited, 0)
        self.assertLessEqual(waited, sdr.FINNHUB_RATE_WINDOW)

    def test_throttle_is_shared_across_fundamentals_and_stock_detail(self):
        """Item 7 says "one shared limiter" — confirms it's literally the
        same module-level state both call paths go through, not two
        independent copies that could each individually stay under the
        limit while the combined real call rate exceeds it."""
        self.assertIs(sdr._finnhub_get, api._finnhub_get)


# ─────────────────────────────────────────────────────────────────────────
# 6. /api/health reports Redis reachability (item 8)
# ─────────────────────────────────────────────────────────────────────────

class HealthEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    @patch("api.redis_is_available", return_value=True)
    def test_health_reports_redis_up(self, _mock):
        r = self.client.get("/api/health")
        self.assertEqual(r.json(), {"status": "ok", "redis": True})

    @patch("api.redis_is_available", return_value=False)
    def test_health_reports_redis_down_but_status_still_ok(self, _mock):
        """Redis is a soft dependency by design (cache.py fails open) — the
        app is genuinely fine with it down, just uncached, so overall
        `status` must stay "ok" even when `redis` is False."""
        r = self.client.get("/api/health")
        self.assertEqual(r.json(), {"status": "ok", "redis": False})


# ─────────────────────────────────────────────────────────────────────────
# Currencies and revenue growth that can't be trusted
# ─────────────────────────────────────────────────────────────────────────

# TSM as production returned it in Dec 2026: a USD quote beside TWD figures.
TSM = (
    {"c": 355.35, "d": 1.0, "dp": 0.3},
    {"name": "Taiwan Semiconductor", "finnhubIndustry": "Semiconductors", "currency": "TWD", "ticker": "2330.TW", "exchange": "TAIWAN STOCK EXCHANGE", "marketCapitalization": 54_198_639.257812},
    {"metric": {"epsTTM": 98.25, "52WeekHigh": 2590, "52WeekLow": 1415, "psTTM": 10.96, "revenueGrowthTTMYoy": 30.0}},
)


class CurrencyAndGrowthTests(unittest.TestCase):
    def setUp(self):
        # No throttle: these make more fake calls than it lets through in a minute.
        for patcher in (patch.object(cache, "_client", FakeRedis()), patch.object(sdr, "_throttle_finnhub")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fundamentals(self, quote, profile, metric):
        with patch("requests.get", side_effect=[make_response(200, x) for x in (quote, profile, metric)]):
            return api._fetch_ticker_fundamentals_raw("X")

    def drawer(self, quote, profile, metric, ticker):
        with patch.object(sdr, "FINNHUB_API_KEY", "test"), \
             patch("requests.get", side_effect=[make_response(200, x) for x in (quote, profile, metric)]):
            return TestClient(api.app).get(f"/stock-detail/{ticker}").json()

    def growth(self, percent, industry="Technology"):
        return self.fundamentals(
            QUOTE_OK, {**PROFILE_OK, "finnhubIndustry": industry},
            {"metric": {"psTTM": 5, "revenueGrowthTTMYoy": percent}})

    def test_non_usd_figures_carry_their_currency(self):
        self.assertEqual(self.fundamentals(*TSM)["currency"], "TWD")
        d = self.drawer(*TSM, "TSM")
        self.assertEqual((d["currency"], d["market_cap"], d["price"], d["listing"]),
                         ("TWD", 54_198_639_257_812, 355.35, "2330.TW"))

    def test_market_cap_never_enters_the_score(self):
        quote, profile, metric = TSM
        usd = self.fundamentals(quote, {**profile, "exchange": "NASDAQ NMS - GLOBAL MARKET", "marketCapitalization": 1}, metric)
        self.assertEqual(self.fundamentals(*TSM)["vg_score"], usd["vg_score"])
        self.assertEqual(usd["vg_score"], round(10.96 / 30, 3))

    def test_currency_follows_the_listing_not_the_accounts(self):
        nyse = "NEW YORK STOCK EXCHANGE, INC."
        for ticker, exchange, files, expected in [
            ("BABA", nyse, "CNY", "USD"),
            ("SPOT", nyse, "EUR", "USD"),
            ("BRK.A", nyse, "USD", "USD"),
            ("AAPL", "NASDAQ NMS - GLOBAL MARKET", "USD", "USD"),
            ("2330.TW", "TAIWAN STOCK EXCHANGE", "TWD", "TWD"),
            ("SHEL.L", "LONDON STOCK EXCHANGE", "USD", "GBP"),
            ("ULVR.L", "LONDON STOCK EXCHANGE", "EUR", "GBP"),
            ("ASML.AS", "NYSE EURONEXT - EURONEXT AMSTERDAM", "EUR", "EUR"),
            ("NOVO B.CO", "OMX NORDIC EXCHANGE COPENHAGEN A/S", "DKK", "DKK"),
            ("ABC.XX", "SOMEWHERE ELSE", "USD", None),
        ]:
            with self.subTest(ticker):
                self.assertEqual(sdr.market_currency({"ticker": ticker, "exchange": exchange, "currency": files}), expected)
        self.assertIsNone(sdr.market_currency(None))

    def test_baba_has_a_usd_market_cap_and_cny_eps(self):
        d = self.drawer(
            {"c": 85.02, "d": 0, "dp": 0},
            {"name": "Alibaba", "ticker": "BABA", "exchange": "NEW YORK STOCK EXCHANGE, INC.", "currency": "CNY",
             "finnhubIndustry": "Retail", "marketCapitalization": 208370.456},
            {"metric": {"52WeekHigh": 181.1, "52WeekLow": 80.96, "epsTTM": 5.9724}}, "BABA")
        self.assertEqual((d["currency"], d["eps_currency"], d["listing"], d["week_52_high"]), ("USD", "CNY", "BABA", 181.1))
        self.assertEqual((d["eps"], d["week_52_low"]), (5.9724, 80.96))

    def test_another_listings_per_share_figures_are_hidden(self):
        per_share = ("eps", "week_52_high", "week_52_low", "avg_volume")
        metric = {"metric": {"52WeekHigh": 894950, "52WeekLow": 698000, "epsTTM": 53755.24,
                             "10DayAverageTradingVolume": 0.00018, "peTTM": 15.85, "beta": 0.27}}
        def detail(asked, listing, exchange="NEW YORK STOCK EXCHANGE, INC."):
            profile = {"name": "Co", "ticker": listing, "exchange": exchange, "currency": "USD",
                       "finnhubIndustry": "Financial Services", "marketCapitalization": 1_222_034}
            return self.drawer({"c": 577, "d": 0, "dp": 0}, profile, metric, asked)

        for asked, listing, exchange in [("BRK.B", "BRK.A", "NEW YORK STOCK EXCHANGE, INC."),
                                         ("GOOG", "GOOGL", "NASDAQ NMS - GLOBAL MARKET"),
                                         ("TSM", "2330.TW", "TAIWAN STOCK EXCHANGE")]:
            with self.subTest(asked):
                d = detail(asked, listing, exchange)
                self.assertEqual([d[k] for k in per_share], [None] * 4)
                self.assertEqual((d["market_cap"], d["pe_ratio"], d["beta"], d["listing"]), (1_222_034_000_000, 15.85, 0.27, listing))
        for asked, listing in [("BRK.A", "BRK.A"), ("BF-B", "BF.B")]:
            with self.subTest(asked):
                d = detail(asked, listing)
                self.assertEqual([d[k] for k in per_share], [53755.24, 894950, 698000, 180])

        # No profile: the listing can't be confirmed.
        self.assertEqual([self.drawer(QUOTE_OK, {}, metric, "AAPL")[k] for k in per_share], [None] * 4)

    def test_london_range_is_converted_from_pence(self):
        d = self.drawer(
            {"c": 95.54, "d": 0, "dp": 0},
            {"name": "Shell", "ticker": "SHEL.L", "exchange": "LONDON STOCK EXCHANGE", "currency": "USD",
             "finnhubIndustry": "Energy", "marketCapitalization": 201_200},
            {"metric": {"52WeekHigh": 4110, "52WeekLow": 2554, "epsTTM": 5.76}}, "SHEL.L")
        self.assertEqual((d["currency"], d["eps_currency"], d["week_52_high"], d["week_52_low"]), ("GBP", "USD", 41.1, 25.54))

    def test_us_company_is_unchanged(self):
        f = self.fundamentals(QUOTE_OK, {**PROFILE_OK, "currency": "USD", "exchange": "NASDAQ NMS - GLOBAL MARKET"}, METRIC_OK)
        self.assertEqual((f["currency"], f["market_cap"]), ("USD", 3_000_000_000_000))

    def test_bank_growth_is_missing_whatever_its_size(self):
        for percent in (108.98, 47.44, 5):
            f = self.growth(percent, "Banking")
            self.assertEqual((f["rev_growth"], f["vg_score"], f["rev_growth_dropped"]), (None, None, "bank"))
            self.assertFalse(any("growth" in p for p in f["positives"]))
        self.assertEqual(self.growth(14.76, "Financial Services")["rev_growth"], 0.1476)

    def test_bank_has_no_revenue_based_metrics(self):
        metrics = {"metric": {
            "psTTM": 2.9, "grossMarginTTM": 80, "netProfitMarginTTM": -33, "revenueGrowthTTMYoy": 109,
            "roeTTM": 17.9, "beta": 1.06, "totalDebt/totalEquityAnnual": 3}}
        bank = self.fundamentals(QUOTE_OK, {**PROFILE_OK, "finnhubIndustry": "Banking"}, metrics)
        for key in ("ps_ratio", "gross_margin", "profit_margin", "rev_growth", "vg_score"):
            self.assertIsNone(bank[key], key)
        self.assertEqual([f["title"] for f in bank["flags"]], ["Very high leverage"])
        self.assertEqual(bank["positives"], [])
        self.assertEqual((bank["roe"], bank["beta"], bank["debt_equity"]), (0.179, 1.06, 300))
        # The reason is given even when Finnhub sends no growth figure at all.
        no_growth = {"metric": {k: v for k, v in metrics["metric"].items() if k != "revenueGrowthTTMYoy"}}
        self.assertEqual(self.fundamentals(QUOTE_OK, {**PROFILE_OK, "finnhubIndustry": "Banking"}, no_growth)["rev_growth_dropped"], "bank")
        other = self.fundamentals(QUOTE_OK, {**PROFILE_OK, "finnhubIndustry": "Financial Services"}, metrics)
        self.assertEqual((other["ps_ratio"], other["gross_margin"], other["profit_margin"]), (2.9, 0.8, -0.33))

    def test_implausible_growth_is_missing_and_real_growth_is_kept(self):
        for percent in (200.1, 5000, -100.1):
            f = self.growth(percent)
            self.assertEqual((f["rev_growth"], f["vg_score"], f["rev_growth_dropped"]), (None, None, "implausible"))
            self.assertEqual(f["flags"], [])
        for percent in (195, 125.9, -99):
            f = self.growth(percent)
            self.assertEqual((f["rev_growth"], f["rev_growth_dropped"]), (round(percent / 100, 4), None))


# ─────────────────────────────────────────────────────────────────────────
# 7. cache.py logs hits, misses, and connection failures (item 8)
# ─────────────────────────────────────────────────────────────────────────

class CacheLoggingTests(unittest.TestCase):
    def test_miss_then_hit_are_both_logged(self):
        fake = FakeRedis()
        with patch.object(cache, "_client", fake):
            with self.assertLogs("cache", level="INFO") as log:
                cache.cache_get("some:key")
            self.assertTrue(any("miss" in m for m in log.output))

            cache.cache_set("some:key", {"x": 1}, 60)
            with self.assertLogs("cache", level="INFO") as log:
                cache.cache_get("some:key")
            self.assertTrue(any("hit" in m for m in log.output))

    def test_connection_failure_is_logged_and_url_not_leaked(self):
        with patch.object(cache, "redis") as mock_redis_module:
            # redis-py's real connection errors name the host, so the fake does too.
            mock_redis_module.from_url.side_effect = ConnectionError("Error 111 connecting to myhost:6379")
            with patch.object(cache, "REDIS_URL", "rediss://user:supersecret@myhost:6379/0"):
                with self.assertLogs("cache", level="WARNING") as log:
                    cache._connect()
                joined = " ".join(log.output)
                self.assertIn("ConnectionError", joined)
                self.assertNotIn("supersecret", joined, "password must never reach the logs")
                self.assertNotIn("myhost", joined, "host must never reach the logs")

    def test_health_failure_path_does_not_leak_url(self):
        """/api/health -> is_available() -> _connect() on a dead Redis: the
        response body and the logs must carry neither the host nor the password."""
        with patch.object(cache, "_client", None), patch.object(cache, "redis") as mock_redis_module:
            mock_redis_module.from_url.side_effect = ConnectionError("Error 111 connecting to myhost:6379")
            with patch.object(cache, "REDIS_URL", "rediss://default:supersecret@myhost:6379"):
                with self.assertLogs("cache", level="WARNING") as log:
                    r = TestClient(api.app).get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok", "redis": False})
        everything = r.text + " ".join(log.output)
        self.assertNotIn("myhost", everything)
        self.assertNotIn("supersecret", everything)

    def test_is_available_reflects_live_ping_not_stale_state(self):
        fake = FakeRedis()
        with patch.object(cache, "_client", fake):
            self.assertTrue(cache.is_available())

        broken = Mock()
        broken.ping.side_effect = Exception("connection reset")
        with patch.object(cache, "_client", broken):
            self.assertFalse(cache.is_available())


# ─────────────────────────────────────────────────────────────────────────
# Tickers and API keys stay out of the server log
# ─────────────────────────────────────────────────────────────────────────

class LogPrivacyTests(unittest.TestCase):
    def assertClean(self, text):
        for secret in ("AAPL", "MSFT", "test-key", "td-key"):
            self.assertNotIn(secret, text)

    def test_access_log_has_no_tickers(self):
        # uvicorn's own message format and arguments.
        def line(path):
            r = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                                  ("1.2.3.4:5", "GET", path, "1.1", 200), None)
            self.assertTrue(logging.getLogger("uvicorn.access").filter(r))
            return r.getMessage()
        self.assertEqual(line("/api/fundamentals?tickers=AAPL,MSFT"), '1.2.3.4:5 - "GET /api/fundamentals HTTP/1.1" 200')
        self.assertEqual(line("/stock-detail/AAPL"), '1.2.3.4:5 - "GET /stock-detail HTTP/1.1" 200')
        self.assertEqual(line("/api/health"), '1.2.3.4:5 - "GET /api/health HTTP/1.1" 200')

    def test_failed_finnhub_calls_log_no_url(self):
        # What requests really says: the whole URL.
        real = requests.ConnectionError("Max retries exceeded with url: /api/v1/quote?symbol=AAPL&token=test-key")
        with patch.object(cache, "_client", None), patch("stock_detail_route.requests.get", side_effect=real), \
             self.assertLogs(level="INFO") as log:
            client = TestClient(api.app)
            client.get("/api/fundamentals?tickers=AAPL")
            client.get("/stock-detail/AAPL")
        # The formatter adds the traceback, so check that as well.
        fmt = logging.Formatter()
        ours = [fmt.format(r) for r in log.records if r.name in ("api", "stock_detail_route", "cache")]
        self.assertTrue(any("ConnectionError" in m for m in ours))
        self.assertClean("\n".join(ours))

    def test_failed_twelve_data_calls_log_no_url(self):
        import twelvedata_utils as td
        real = requests.ConnectionError("Max retries exceeded with url: /time_series?symbol=AAPL&apikey=td-key")
        with patch.object(td, "TWELVEDATA_API_KEY", "td-key"), patch.object(td.time, "sleep"), \
             patch.object(td.requests, "get", side_effect=real), self.assertLogs("twelvedata_utils") as log, \
             self.assertRaises(td.TwelveDataRateLimitError):
            td.time_series_batch(["AAPL"])
        self.assertClean(" ".join(log.output))

    def test_a_price_fetch_prints_nothing(self):
        import contextlib, io
        import data_fetcher
        import price_store
        batch = {"AAPL": {"status": "ok", "values": [{"datetime": "2024-01-02", "close": "1"}]}}
        out = io.StringIO()
        with patch.object(cache, "_client", None), patch.object(price_store, "time_series_batch", return_value=batch), \
             patch.dict(price_store._memory, clear=True), \
             contextlib.redirect_stdout(out):
            data_fetcher.fetch_closing_prices(["AAPL"], "2024-01-01", "2024-01-03")
        self.assertEqual(out.getvalue(), "")

    def test_cache_log_has_no_ticker(self):
        with patch.object(cache, "_client", FakeRedis()), self.assertLogs("cache", level="INFO") as log:
            cache.cache_get("varense:fundamentals:v3:AAPL")
        self.assertClean(" ".join(log.output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    unittest.main(verbosity=2)
