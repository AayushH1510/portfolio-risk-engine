"""
test_stats_engine.py
--------------------
Tests for the maths in stats_engine.py and how api.py serialises it. Runs on
synthetic returns only: no network, no API keys.

Run: venv/Scripts/python.exe -m unittest test_stats_engine -v
"""

import unittest

import numpy as np
import pandas as pd

from api import _serialize_monte_carlo
from stats_engine import compute_diversification_score, compute_monte_carlo


def synthetic_returns(n_days=250, n_assets=3, seed=7, mean=0.0005, vol=0.012):
    rng = np.random.default_rng(seed)
    assets = pd.DataFrame(
        rng.normal(mean, vol, (n_days, n_assets)),
        columns=[f"T{i}" for i in range(n_assets)],
    )
    weights = [1 / n_assets] * n_assets
    return assets.dot(weights), assets, weights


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


if __name__ == "__main__":
    unittest.main()
