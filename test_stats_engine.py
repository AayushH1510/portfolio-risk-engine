"""
test_stats_engine.py
--------------------
Tests for the maths in stats_engine.py and how api.py serialises it. Runs on
synthetic returns only: no network, no API keys.

Run: venv/Scripts/python.exe -m unittest test_stats_engine -v
"""

import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

import api
from api import _serialize_monte_carlo
from stats_engine import compute_diversification_score, compute_monte_carlo, compute_sortino_ratio, compute_stress_scenario


def synthetic_returns(n_days=250, n_assets=3, seed=7, mean=0.0005, vol=0.012):
    rng = np.random.default_rng(seed)
    assets = pd.DataFrame(
        rng.normal(mean, vol, (n_days, n_assets)),
        columns=[f"T{i}" for i in range(n_assets)],
    )
    weights = [1 / n_assets] * n_assets
    return assets.dot(weights), assets, weights


class SortinoTests(unittest.TestCase):
    """Shortfalls below the target, squared and averaged over every day."""

    def test_matches_the_textbook_formula(self):
        r = pd.Series([0.02, -0.01, 0.0, 0.015, -0.03, 0.001])
        rf = 0.045
        daily = rf / 252
        downside = (sum(min(x - daily, 0) ** 2 for x in r) / len(r) * 252) ** 0.5
        annual = (1 + r).prod() ** (252 / len(r)) - 1
        self.assertAlmostEqual(compute_sortino_ratio(r, rf), (annual - rf) / downside, places=9)

    def test_good_days_count_as_days(self):
        # The same bad days among more good ones is less downside risk.
        bad = [-0.01, -0.02]
        few, many = pd.Series(bad + [0.01] * 4), pd.Series(bad + [0.01] * 40)
        self.assertGreater(compute_sortino_ratio(many, 0.0), compute_sortino_ratio(few, 0.0))

    def test_one_bad_day_still_counts(self):
        self.assertTrue(np.isfinite(compute_sortino_ratio(pd.Series([0.01, 0.01, -0.02, 0.01]))))

    def test_no_shortfall_gives_zero(self):
        self.assertEqual(compute_sortino_ratio(pd.Series([0.01, 0.02, 0.01])), 0.0)


class CorrelationLabelTests(unittest.TestCase):
    def label(self, corr):
        m = pd.DataFrame([[1, corr], [corr, 1]], columns=["A", "B"])
        return compute_diversification_score(m)

    def test_limits_follow_the_two_decimals_shown(self):
        for corr, label in [(-0.4, "Low"), (0.29, "Low"), (0.30, "Moderate"), (0.604, "Moderate"), (0.61, "High")]:
            self.assertEqual(self.label(corr)["label"], f"{label} correlation", corr)

    def test_average_and_score_are_both_returned(self):
        d = self.label(0.19)
        self.assertEqual((d["avg_pairwise_corr"], d["score"]), (0.19, 81))
        self.assertEqual(self.label(-0.2)["avg_pairwise_corr"], -0.2)


class MonteCarloBandTests(unittest.TestCase):
    BANDS = ("p5", "p25", "p50", "p75", "p95")

    def runs(self):
        """A few portfolios and scenarios, including a losing one and the
        univariate fallback (a single asset)."""
        for seed, n_assets, mean, scenario in [
            (1, 3, 0.0005, "base"),
            (2, 5, -0.002, "bear"),
            (3, 2, 0.001, "bull"),
            (4, 1, 0.0, "base"),
        ]:
            port, assets, weights = synthetic_returns(n_assets=n_assets, seed=seed, mean=mean)
            np.random.seed(seed)
            yield compute_monte_carlo(port, assets, weights, portfolio_value=10_000, scenario=scenario)

    def test_bands_are_ordered_on_every_day(self):
        for mc in self.runs():
            bands = mc["percentile_bands"]
            for lower, upper in zip(self.BANDS, self.BANDS[1:]):
                self.assertTrue(
                    np.all(bands[lower] <= bands[upper]),
                    f"{lower} above {upper} on some day ({mc['scenario']})",
                )

    def test_bands_have_one_value_per_day_and_start_at_the_portfolio_value(self):
        for mc in self.runs():
            for key in self.BANDS:
                band = mc["percentile_bands"][key]
                self.assertEqual(len(band), mc["n_days"] + 1)
                self.assertEqual(band[0], mc["portfolio_value"])

    def test_each_band_ends_on_its_summary_figure(self):
        for mc in self.runs():
            bands = mc["percentile_bands"]
            self.assertEqual(bands["p5"][-1], mc["p5_final"])
            self.assertEqual(bands["p50"][-1], mc["p50_final"])
            self.assertEqual(bands["p95"][-1], mc["p95_final"])

    def test_final_values_have_one_entry_per_simulation(self):
        for mc in self.runs():
            self.assertEqual(len(mc["final_values"]), mc["n_simulations"])
            served = _serialize_monte_carlo(mc)
            self.assertEqual(len(served["final_values"]), mc["n_simulations"])

    def test_serialised_bands_keep_order_and_summary_figures(self):
        for mc in self.runs():
            served = _serialize_monte_carlo(mc)
            bands = served["percentile_bands"]
            self.assertEqual(set(bands), set(self.BANDS))
            for lower, upper in zip(self.BANDS, self.BANDS[1:]):
                self.assertTrue(all(a <= b for a, b in zip(bands[lower], bands[upper])))
            self.assertEqual(bands["p5"][-1], served["p5_final"])
            self.assertEqual(bands["p50"][-1], served["p50_final"])
            self.assertEqual(bands["p95"][-1], served["p95_final"])


class StressScenarioTests(unittest.TestCase):
    """The loss is peak to trough inside the window; recovery is trough back to that peak."""

    @staticmethod
    def run_scenario(columns, crash_days, weights=None):
        dates = pd.bdate_range("2020-01-01", periods=len(next(iter(columns.values()))))
        prices = pd.DataFrame(columns, index=dates, dtype=float)
        tickers = list(columns)
        result = compute_stress_scenario(
            prices, "2020-01-01", dates[crash_days - 1].strftime("%Y-%m-%d"),
            tickers, weights or [1 / len(tickers)] * len(tickers),
        )
        return result, [d.strftime("%Y-%m-%d") for d in dates]

    def test_loss_is_peak_to_trough_not_start_to_end(self):
        # Rises to 120, falls to 60, ends the window at 90.
        r, d = self.run_scenario({"A": [100, 120, 80, 60, 90, 110, 120, 130]}, 5)
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertAlmostEqual(r["window_return"], -0.1)
        self.assertEqual((r["peak_date"], r["trough_date"]), (d[1], d[3]))
        self.assertEqual(r["recovery_days"], 3)

    def test_first_day_can_be_the_peak(self):
        # Recovery has to reach 100 again, not the second day's 90.
        r, d = self.run_scenario({"A": [100, 90, 50, 90, 95, 100]}, 3)
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertEqual(r["peak_date"], d[0])
        self.assertEqual(r["recovery_days"], 3)

    def test_worst_fall_is_not_always_at_the_lowest_point(self):
        # 100 to 60 is 40%; the later fall from 200 to 100 is 50% but ends higher.
        r, d = self.run_scenario({"A": [100, 60, 200, 100, 150, 200]}, 4)
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertEqual((r["peak_date"], r["trough_date"]), (d[2], d[3]))
        self.assertEqual(r["recovery_days"], 2)

    def test_trough_after_the_window_is_ignored(self):
        r, _ = self.run_scenario({"A": [100, 80, 90, 20, 100]}, 3)
        self.assertAlmostEqual(r["max_drawdown"], -0.2)

    def test_never_recovered(self):
        r, _ = self.run_scenario({"A": [100, 50, 60, 99]}, 3)
        self.assertIsNone(r["recovery_days"])

    def test_no_fall(self):
        r, _ = self.run_scenario({"A": [100, 110, 120, 130]}, 3)
        self.assertEqual((r["max_drawdown"], r["recovery_days"]), (0.0, 0))

    def test_weights_are_rebalanced_daily_and_worst_day_matches(self):
        r, _ = self.run_scenario({"A": [100, 50, 50], "B": [100, 100, 50]}, 3, [0.5, 0.5])
        self.assertAlmostEqual(r["max_drawdown"], 0.75 * 0.75 - 1)
        self.assertAlmostEqual(r["worst_day"], -0.25)

    def test_missing_ticker_is_left_out_and_reweighted(self):
        nan = float("nan")
        r, _ = self.run_scenario({"A": [100, 50, 100], "B": [nan, nan, 10]}, 2, [0.2, 0.8])
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertEqual(r["excluded_tickers"], ["B"])
        r, _ = self.run_scenario({"B": [nan, nan, 10]}, 2)
        self.assertIsNone(r)

    def test_ticker_listed_partway_does_not_shorten_the_window(self):
        nan = float("nan")
        a = [100, 50] + [80] * 20
        # B arrives after A's fall. Kept in, it would hide that fall.
        r, d = self.run_scenario({"A": a, "B": [nan] * 10 + [10] * 12}, 20)
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertEqual((r["peak_date"], r["excluded_tickers"]), (d[0], ["B"]))
        r, _ = self.run_scenario({"B": [nan] * 10 + [10] * 12}, 20)
        self.assertIsNone(r)

    def test_ticker_that_stops_trading_partway_is_left_out(self):
        nan = float("nan")
        r, _ = self.run_scenario({"A": [100, 50] + [80] * 20, "B": [10] * 10 + [nan] * 12}, 20)
        self.assertAlmostEqual(r["max_drawdown"], -0.5)
        self.assertEqual(r["excluded_tickers"], ["B"])


class StressEndpointTests(unittest.TestCase):
    """The windows the endpoint replays, and what it asks the price provider for."""

    @staticmethod
    def run_endpoint(prices, tickers):
        from fastapi.testclient import TestClient
        with patch.object(api, "fetch_closing_prices", return_value=prices) as fetch:
            res = TestClient(api.app).post("/api/stress-test", json={
                "tickers": tickers, "weights": [1 / len(tickers)] * len(tickers), "portfolio_value": 10000,
            })
        return res.json()["scenarios"], fetch

    @staticmethod
    def prices():
        dates = pd.bdate_range("2007-10-01", "2023-12-29")
        a = pd.Series(100.0, index=dates)
        a.loc["2007-10-10":] = 90.0     # peak before 10 Oct 2007
        a.loc["2009-03-09":] = 40.0     # low on 9 Mar 2009
        a.loc["2014-06-02":] = 100.0    # back at the peak more than five years on
        return pd.DataFrame({"A": a, "V": pd.Series(10.0, index=dates).loc["2008-03-19":]})

    def test_2008_window_holds_the_market_peak_and_low(self):
        s2008, fetch = self.run_endpoint(self.prices(), ["A"])
        s2008 = s2008[0]
        self.assertEqual(s2008["period"], "2007-10-01 to 2009-03-31")
        self.assertEqual((s2008["max_drawdown"], s2008["peak_date"], s2008["trough_date"]), (-0.6, "2007-10-01", "2009-03-09"))
        # One request covers every window: one credit per ticker.
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.kwargs["start_date"], "2007-10-01")

    def test_recovery_is_found_however_late_it_comes(self):
        scenarios, _ = self.run_endpoint(self.prices(), ["A"])
        self.assertEqual(scenarios[0]["recovery_days"], len(pd.bdate_range("2009-03-09", "2014-06-02")) - 1)

    def test_prices_are_asked_for_up_to_today(self):
        # A recovery is searched to the last price there is (rows past 5,000: test_prices.py).
        _, fetch = self.run_endpoint(self.prices(), ["A"])
        self.assertEqual(fetch.call_args.kwargs["end_date"], date.today().isoformat())

    def test_holding_listed_partway_gets_no_figure_of_its_own(self):
        scenarios, _ = self.run_endpoint(self.prices(), ["V"])
        self.assertIsNone(scenarios[0]["max_drawdown"])
        self.assertEqual(scenarios[0]["excluded_tickers"], ["V"])
        self.assertIsNotNone(scenarios[1]["max_drawdown"])
        scenarios, _ = self.run_endpoint(self.prices(), ["A", "V"])
        self.assertEqual((scenarios[0]["max_drawdown"], scenarios[0]["excluded_tickers"]), (-0.6, ["V"]))


if __name__ == "__main__":
    unittest.main()
