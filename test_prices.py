"""
Shared price histories (price_store.py), the credit counter (twelvedata_credits.py) and
what the API says when the credits are gone. Twelve Data, Redis and the clock are fakes.
Run: python -m unittest test_prices
"""

import logging
import threading
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests
from fastapi.testclient import TestClient
from pandas.tseries.holiday import USFederalHolidayCalendar

import api
import cache
import data_fetcher
import price_store
import twelvedata_credits as credits
import twelvedata_utils as td

T3 = ["AAPL", "MSFT", "GOOGL"]
TRADING_DAYS = pd.bdate_range("2004-01-01", "2029-12-31").difference(USFederalHolidayCalendar().holidays("2004", "2030"))


class FakeRedis:
    def __init__(self, clock):
        self.clock, self.data, self.lock = clock, {}, threading.Lock()

    def _live(self, key):
        value, expires = self.data.get(key, (None, None))
        return None if value is None or (expires and expires <= self.clock.time()) else value

    def get(self, key):
        return self._live(key)

    def setex(self, key, ttl, value):
        self.data[key] = (value, self.clock.time() + ttl)

    def set(self, key, value, nx=False, ex=None):
        with self.lock:
            if nx and self._live(key) is not None:
                return None
            self.data[key] = (value, self.clock.time() + ex)
            return True

    def incrby(self, key, n):
        with self.lock:
            value = int(self._live(key) or 0) + n
            self.data[key] = (value, self.data.get(key, (0, None))[1])
            return value

    def expire(self, key, ttl):
        self.data[key] = (self.data[key][0], self.clock.time() + ttl)

    def delete(self, key):
        self.data.pop(key, None)

    def ping(self):
        return True


class DeadRedis:
    """Connected at startup, gone now: every call fails."""
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise ConnectionError("Error 111 connecting to redis-host:6379")
        return fail


class Clock:
    """Stands in for the time module. Sleeping moves it on at once."""
    def __init__(self, text):
        self.now = datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class FakeTwelveData:
    """Prices on trading days that never end before the fake now, like the real thing: the end date is
    left out, and only the newest 5,000 rows come back."""
    def __init__(self, clock):
        self.clock, self.requests, self.first, self.rescale = clock, [], {}, {}
        self.answer = None   # replaces the next answers when set
        self.delay = 0
        self.lock = threading.Lock()

    def prices(self, ticker):
        today = pd.Timestamp(self.clock.time(), unit="s").normalize()
        days = TRADING_DAYS[TRADING_DAYS <= today]
        steps = np.random.default_rng(sum(map(ord, ticker))).normal(0.0004, 0.012, 9000)[:len(days)]
        closes = pd.Series(np.exp(np.cumsum(steps)) * 50, index=days).round(5) * self.rescale.get(ticker, 1)
        return closes[self.first.get(ticker, "2004"):]

    def get(self, url, params, timeout):
        symbols = params["symbol"].split(",")
        with self.lock:
            self.requests.append(symbols)
        time.sleep(self.delay)
        if self.answer:
            return self.answer(symbols)
        body = {}
        for t in symbols:
            if t.startswith("BAD"):
                body[t] = {"status": "error", "code": 404, "message": f"**symbol** {t} not found"}
                continue
            s = self.prices(t)
            if "end_date" in params:
                s = s[s.index < params["end_date"]]
            s = s.iloc[-params["outputsize"]:]
            body[t] = {"status": "ok", "values": [{"datetime": f"{d:%Y-%m-%d}", "close": str(v)} for d, v in s[::-1].items()]}
        return Mock(status_code=200, json=lambda: body if len(symbols) > 1 else body[symbols[0]])

    @property
    def credits(self):
        return sum(map(len, self.requests))


class PriceCase(unittest.TestCase):
    now = "2026-12-28 23:00:05"   # a Monday, after New York's close

    def setUp(self):
        self.clock = Clock(self.now)
        self.redis = FakeRedis(self.clock)
        self.td = FakeTwelveData(self.clock)
        for p in (
            patch.object(cache, "_client", self.redis),
            patch.object(credits, "time", self.clock), patch.object(price_store, "time", self.clock),
            patch.object(td, "time", self.clock), patch.object(td, "TWELVEDATA_API_KEY", "td-key"),
            patch.object(td.requests, "get", self.td.get), patch.object(api.limiter, "enabled", False),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.new_process()
        self.addCleanup(self.new_process)
        self.client = TestClient(api.app)

    def new_process(self):
        """What a restart forgets."""
        price_store._memory.clear()
        price_store._inflight.clear()
        credits._local.clear()

    def post(self, path, tickers=T3, start="2025-12-28", end="2026-12-28"):
        n = len(tickers)
        body = {"tickers": tickers, "weights": [1 / n] * n}
        if path != "stress-test":
            body |= {"start_date": start, "end_date": end}
        return self.client.post(f"/api/{path}", json=body)

    def run_page(self, tickers=T3):
        for path in ("analyse-summary", "analyse-full", "stress-test"):
            r = self.post(path, tickers)
            self.assertEqual(r.status_code, 200, r.text)

    def used(self, n):
        """n credits already gone this minute."""
        credits.spend(n, [])


class SharedCacheTests(PriceCase):
    def test_a_run_costs_one_credit_per_ticker(self):
        self.run_page(T3)
        self.assertEqual(self.td.requests, [[*T3, "SPY"]])
        self.run_page(T3)
        self.assertEqual(self.td.credits, 4)

    def test_five_stocks_fit_in_one_minute(self):
        self.run_page([*T3, "NVDA", "AMZN"])
        self.assertEqual(self.td.credits, 6)
        self.assertEqual(self.clock.slept, [])

    def test_another_order_period_or_benchmark_fetches_only_what_is_new(self):
        self.run_page(T3)
        self.assertEqual(self.post("analyse", ["GOOGL", "AAPL"], start="2016-12-28").status_code, 200)
        self.assertEqual(self.td.credits, 4)
        self.post("analyse", ["aapl ", "NVDA"])
        self.assertEqual(self.td.requests[1:], [["NVDA"]])

    def test_checking_tickers_uses_the_same_histories(self):
        r = self.client.post("/api/validate", json={"tickers": ["AAPL", "BADX"]})
        self.assertEqual(r.json(), {"valid": ["AAPL"], "invalid": ["BADX"]})
        self.post("analyse", ["AAPL"])
        self.assertEqual(self.td.requests, [["AAPL", "BADX"], ["SPY"]])

    def test_a_restart_reads_redis(self):
        self.run_page()
        self.new_process()
        self.run_page()
        self.assertEqual(self.td.credits, 4)

    def test_prices_match_a_direct_request_for_the_period(self):
        got = data_fetcher.fetch_closing_prices(T3, "2020-02-01", "2020-04-01")
        want = pd.concat([self.td.prices(t)["2020-02-01":"2020-03-31"].rename(t) for t in T3], axis=1)
        pd.testing.assert_frame_equal(got, want, check_freq=False, check_index_type=False, check_exact=False, rtol=1e-15)
        self.assertNotIn(pd.Timestamp("2020-04-01"), got.index)   # Twelve Data leaves the end date out

    def test_an_unknown_ticker_is_named_and_not_paid_for_twice(self):
        for _ in range(2):
            r = self.post("analyse", ["AAPL", "BADX"])
            self.assertEqual(r.status_code, 404)
            self.assertIn("'BADX' could not be found", r.json()["detail"])
        self.assertEqual(self.td.credits, 3)

    def test_a_period_before_the_listing_says_so(self):
        self.td.first["ARM"] = "2023-09-14"
        r = self.post("analyse", ["AAPL", "ARM"], "2018-01-01", "2020-01-01")
        self.assertEqual(r.status_code, 400)
        self.assertIn("no prices for ARM", r.json()["detail"])

    def test_price_dates(self):
        self.td.first["ARM"] = "2023-09-14"
        for path in ("analyse", "analyse-summary", "analyse-full"):
            dates = self.post(path, ["AAPL", "ARM"], "2021-12-28").json()["price_dates"]
            self.assertEqual(dates["ARM"], {"first": "2023-09-14", "last": "2026-12-28"})
            self.assertEqual(list(dates), ["AAPL", "ARM"])


class TradingDayTests(PriceCase):
    now = "2026-12-28 18:00:05"   # 13:00 in New York: the market is open

    def last(self, ticker):
        return str(data_fetcher.fetch_closing_prices([ticker], "2026-12-01", "2027-01-10").index[-1].date())

    def test_an_unfinished_day_is_never_shared(self):
        self.assertEqual(self.last("AAPL"), "2026-12-24")

    def test_new_prices_are_fetched_after_the_close(self):
        self.last("AAPL")
        self.clock.sleep(3.9 * 3600)
        self.assertEqual((self.last("AAPL"), self.td.credits), ("2026-12-24", 1))
        self.clock.sleep(0.2 * 3600)
        self.assertEqual((self.last("AAPL"), self.td.credits), ("2026-12-28", 2))


class SimultaneousTests(PriceCase):
    def together(self, *calls):
        start, results = threading.Barrier(len(calls)), [None] * len(calls)

        def run(i, call):
            start.wait()
            try:
                results[i] = call()
            except Exception as e:
                results[i] = e
        threads = [threading.Thread(target=run, args=x) for x in enumerate(calls)]
        [t.start() for t in threads]
        [t.join(20) for t in threads]
        self.assertFalse(any(t.is_alive() for t in threads))
        return results

    def load(self, *tickers):
        return lambda: data_fetcher.fetch_closing_prices(list(tickers), "2026-01-01", "2026-12-28")

    def test_a_ticker_two_requests_need_is_fetched_once(self):
        self.td.delay = 0.2
        a, b, c = self.together(self.load("AAPL", "MSFT"), self.load("MSFT", "GOOGL"), self.load("GOOGL", "AAPL"))
        self.assertEqual(sorted(t for r in self.td.requests for t in r), sorted(T3))
        pd.testing.assert_series_equal(a["MSFT"], b["MSFT"])
        pd.testing.assert_series_equal(b["GOOGL"], c["GOOGL"])

    def test_ten_visitors_cost_the_same_as_one(self):
        self.td.delay = 0.2
        self.together(*[self.load(*T3)] * 10)
        self.assertEqual(self.td.credits, 3)

    def test_a_failure_reaches_everyone_waiting_with_their_own_tickers(self):
        self.td.delay = 0.2
        self.td.answer = lambda symbols: Mock(status_code=401)
        a, b = self.together(self.load("AAPL", "MSFT"), self.load("AAPL"))
        self.assertIsInstance(a, td.TwelveDataAuthError)
        self.assertIsInstance(b, td.TwelveDataAuthError)
        self.assertEqual(price_store._inflight, {})

        self.td.answer = lambda symbols: Mock(status_code=500, json=lambda: {"status": "error", "code": 500})
        a, b = self.together(self.load("AAPL", "MSFT"), self.load("AAPL"))
        self.assertEqual([sorted(a.failed_tickers), b.failed_tickers], [["AAPL", "MSFT"], ["AAPL"]])

    def test_another_process_holding_the_ticker_is_waited_for(self):
        with patch.object(price_store, "time", time), patch.object(self.redis, "clock", time):
            # The other process has the lock, and saves its result a moment later.
            self.assertTrue(cache.cache_add("varense:prices-lock:AAPL", 60))
            history = price_store.History(np.array(["2026-12-24", "2026-12-25"], "datetime64[D]"), np.array([1.0, 2.0]), False)

            def other():
                time.sleep(0.3)
                cache.cache_set("varense:prices:v1:AAPL", (time.time() + 60, history), 60)
                cache.cache_delete("varense:prices-lock:AAPL")
            got, _ = self.together(self.load("AAPL"), other)
        self.assertEqual((got["AAPL"].tolist(), self.td.credits), ([1.0, 2.0], 0))


class CreditTests(PriceCase):
    def test_a_short_wait_is_waited_out(self):
        self.used(6)
        self.clock.now += 45   # ten seconds to the next minute
        self.assertEqual(self.post("analyse-summary").status_code, 200)
        self.assertEqual(self.clock.slept, [11])

    def test_a_long_wait_is_a_busy_answer_with_the_right_time(self):
        self.used(6)
        self.clock.now += 20
        r = self.post("analyse-summary")
        self.assertEqual((r.status_code, r.headers["Retry-After"], r.json()["limit"], r.json()["retry_after"]), (503, "36", "minute", 36))
        self.assertEqual((self.td.credits, self.clock.slept), (0, []))
        self.clock.now += 36
        self.assertEqual(self.post("analyse-summary").status_code, 200)

    def test_a_refused_run_uses_no_credits(self):
        self.used(6)
        self.post("analyse-summary")                             # needs 4
        self.assertEqual(self.post("analyse", ["AAPL"]).status_code, 200)   # needs 2

    def test_the_stress_test_is_refused_the_same_way(self):
        self.used(8)
        r = self.post("stress-test")
        self.assertEqual((r.status_code, r.headers["Retry-After"], r.json()["limit"]), (503, "56", "minute"))

    def test_the_daily_limit(self):
        cache.cache_set_count(credits._key("day", self.clock.time()), 797, 86400)
        r = self.post("analyse-summary")
        self.assertEqual((r.status_code, r.json()["limit"], self.td.credits), (503, "day", 0))
        self.assertEqual(int(r.headers["Retry-After"]), 3600 - 5 + 1)   # midnight UTC
        self.assertNotIn("seconds", r.json()["detail"])
        self.clock.now += 3600
        self.assertEqual(self.post("analyse-summary").status_code, 200)

    def test_cached_stocks_still_work_when_the_credits_are_gone(self):
        self.run_page()
        credits.mark_used_up("You have run out of API credits for the day.")
        self.run_page()

    def test_twelve_data_itself_says_the_minute_is_used_up(self):
        def full(symbols):
            return Mock(status_code=429, json=lambda: {"code": 429, "status": "error",
                "message": "You have run out of API credits for the current minute. 9 API credits were used, with the current limit being 8."})
        self.td.answer = full
        r = self.post("analyse-summary")
        self.assertEqual((r.status_code, r.json()["limit"], r.headers["Retry-After"]), (503, "minute", "56"))
        self.assertEqual(len(self.td.requests), 1)   # not asked again before the credits are back
        self.td.answer = None
        self.assertEqual(self.post("analyse-summary").status_code, 503)
        self.assertEqual(len(self.td.requests), 1)

    def test_twelve_data_itself_says_the_day_is_used_up(self):
        self.td.answer = lambda symbols: Mock(status_code=429, json=lambda: {"code": 429, "status": "error",
            "message": "You have run out of API credits for the day. 801 API credits were used, with the current limit being 800."})
        self.assertEqual(self.post("analyse-summary").json()["limit"], "day")

    def test_part_of_a_batch_can_be_refused(self):
        ok = self.td.get
        def partly(symbols):
            self.td.answer = None
            body = ok("", {"symbol": ",".join(symbols), "outputsize": 5000}, 1).json()
            self.td.requests.pop()
            return Mock(status_code=200, json=lambda: body | {"SPY": {"code": 429, "status": "error", "message": "out of credits for the current minute"}})
        self.td.answer = partly
        self.assertEqual(self.post("analyse-summary").json()["limit"], "minute")
        self.clock.now += 60
        self.assertEqual(self.post("analyse-summary").status_code, 200)
        self.assertEqual(self.td.requests, [[*T3, "SPY"], ["SPY"]])

    def test_more_tickers_than_a_minute_allows_come_in_groups(self):
        nine = [f"T{i}" for i in range(9)]
        self.assertEqual(self.post("stress-test", nine).status_code, 503)
        self.assertEqual(self.td.requests, [nine[:8]])
        self.clock.now += 60
        self.assertEqual(self.post("stress-test", nine).status_code, 200)
        self.assertEqual(self.td.requests, [nine[:8], nine[8:]])

    def test_a_timeout_is_tried_again_and_isnt_called_a_limit(self):
        self.td.answer = Mock(side_effect=requests.Timeout("apikey=td-key"))
        r = self.post("analyse", ["AAPL"])
        self.assertEqual((r.status_code, r.json()["limit"], r.json()["retry_after"]), (503, "provider", None))
        self.assertNotIn("Retry-After", r.headers)
        self.assertEqual((self.td.credits, self.clock.slept), (4, [8]))

    def test_two_requests_cant_both_take_the_last_credits(self):
        results = []
        def take():
            results.append(credits._reserve(5, self.clock.time()))
        threads = [threading.Thread(target=take) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertLessEqual(results.count(None), 1)
        self.assertLessEqual(int(self.redis.get(credits._key("minute", self.clock.time()))), 8)


class NoRedisTests(PriceCase):
    def test_everything_works_and_costs_the_same(self):
        for client in (None, DeadRedis()):
            with self.subTest(client=client), patch.object(cache, "_client", client):
                self.new_process()
                self.td.requests.clear()
                self.run_page()
                self.run_page()
                self.assertEqual(self.td.credits, 4)

    def test_the_limits_still_hold(self):
        with patch.object(cache, "_client", None):
            self.used(6)
            self.assertEqual(self.post("analyse").json()["limit"], "minute")

    def test_redis_failing_mid_minute_keeps_the_count(self):
        self.used(6)
        with patch.object(cache, "_client", DeadRedis()):
            self.assertEqual(self.post("analyse").json()["limit"], "minute")


class LongHistoryTests(PriceCase):
    now = "2028-03-15 23:00:05"   # 5,000 rows no longer reach back to October 2007

    def test_the_2008_window_is_still_complete(self):
        got = data_fetcher.fetch_closing_prices(["AAPL"], "2007-10-01", "2028-03-15")
        want = self.td.prices("AAPL")["2007-10-01":"2028-03-14"]
        self.assertGreater(len(want), 5000)
        self.assertEqual(got.index.tolist(), want.index.tolist())
        np.testing.assert_allclose(got["AAPL"], want, rtol=1e-12)
        scenario = self.post("stress-test").json()["scenarios"][0]
        self.assertEqual((scenario["excluded_tickers"], scenario["max_drawdown"] is None), ([], False))

    def test_only_the_stress_test_pays_for_the_older_part(self):
        self.post("analyse-summary")
        self.assertEqual(self.td.credits, 4)
        self.clock.now += 60
        self.post("stress-test")
        self.post("stress-test")
        self.assertEqual(self.td.credits, 7)

    def test_the_older_part_is_kept_and_follows_a_split(self):
        self.post("stress-test", ["AAPL"])
        self.assertEqual(self.td.credits, 2)
        self.clock.now += 29 * 86400
        self.td.rescale["AAPL"] = 0.25
        got = data_fetcher.fetch_closing_prices(["AAPL"], "2007-10-01", "2028-04-10")
        self.assertEqual(self.td.credits, 3)
        np.testing.assert_allclose(got["AAPL"], self.td.prices("AAPL")["2007-10-01":"2028-04-09"], rtol=1e-12)

    def test_a_stock_listed_later_has_no_older_part(self):
        self.td.first["ARM"] = "2023-09-14"
        self.post("stress-test", ["ARM"])
        self.assertEqual(self.td.credits, 1)


class LogTests(PriceCase):
    def test_no_ticker_or_key_is_ever_logged(self):
        answers = [
            None,
            Mock(side_effect=requests.ConnectionError("url: /time_series?symbol=AAPL,MSFT&apikey=td-key")),
            lambda s: Mock(status_code=401),
            lambda s: Mock(status_code=429, json=lambda: {"code": 429, "message": "AAPL: no credits for the day"}),
            lambda s: Mock(status_code=200, json=lambda: {t: {"status": "ok", "values": [{"datetime": "x", "close": t}]} for t in s}),
        ]
        with self.assertLogs(level="DEBUG") as log:
            for client in (self.redis, None, DeadRedis()):
                for answer in answers:
                    self.new_process()
                    self.redis.data.clear()
                    self.td.answer = answer
                    with patch.object(cache, "_client", client):
                        for path in ("analyse", "stress-test"):
                            self.post(path)
                        self.client.post("/api/validate", json={"tickers": T3})
        fmt = logging.Formatter()
        text = "\n".join(fmt.format(r) for r in log.records if r.name not in ("httpx", "asyncio"))
        self.assertIn("Twelve Data", text)
        for secret in (*T3, "SPY", "td-key", "redis-host"):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
