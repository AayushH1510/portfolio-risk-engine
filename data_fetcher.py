"""
data_fetcher.py
---------------
The app's price tables: closing prices for some tickers between two dates, cut from the
shared histories in price_store.py. The rest of the app never touches Twelve Data directly.

The benchmark default is SPY (the S&P 500 ETF): the raw index (^GSPC) isn't on Twelve
Data's free plan.
"""

from datetime import datetime

import numpy as np
import pandas as pd

from price_store import NOT_FOUND, History, get_histories
from twelvedata_utils import TickerNotFoundError, TwelveDataAuthError, TwelveDataRateLimitError

# Below this many rows there isn't enough data for a real analysis.
MIN_ROWS = 5


class NoPricesInPeriodError(Exception):
    """A real ticker without a single price between the two dates, such as a later listing."""
    def __init__(self, tickers: list[str]):
        self.tickers = tickers
        super().__init__("No prices in the requested period")


def _normalise(tickers: list[str]) -> list[str]:
    return [t.strip().upper() for t in tickers]


def _raise_failures(found: dict) -> None:
    errors = {t: h for t, h in found.items() if isinstance(h, Exception)}
    missing = [t for t, h in found.items() if isinstance(h, str) and h == NOT_FOUND]
    for e in errors.values():
        if not isinstance(e, TwelveDataRateLimitError):
            raise e
    if errors:
        # Only what is certain is blamed on the ticker, and only once every failure is.
        # The reason that takes longest to clear is the one worth telling.
        worst = max(errors.values(), key=lambda e: e.retry_at or 0)
        raise TwelveDataRateLimitError([*errors, *missing], worst.limit, worst.retry_at)
    if missing:
        raise TickerNotFoundError(missing)


def load_prices(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Daily closing prices, adjusted for splits and dividends, from `start_date` up to but not
    including `end_date` (default today): one column per ticker, one row per trading day.

    Also {ticker: {"first", "last"}}: the dates of its first and last price, whatever the period.
    A stock with a very long record starts at the first price held, at least 5,000 trading
    days ago.
    """
    tickers = _normalise(tickers)
    start = np.datetime64(pd.Timestamp(start_date), "D")
    end = np.datetime64(pd.Timestamp(end_date or datetime.today().strftime("%Y-%m-%d")), "D")

    found = get_histories(tickers, start)
    _raise_failures(found)

    columns, dates = {}, {}
    for t in dict.fromkeys(tickers):
        h: History = found[t]
        inside = (h.dates >= start) & (h.dates < end)
        columns[t] = pd.Series(h.closes[inside], index=pd.DatetimeIndex(h.dates[inside].astype("datetime64[us]")), name=t)
        dates[t] = {"first": str(h.dates[0]), "last": str(h.dates[-1])} if len(h.dates) else {"first": None, "last": None}

    if empty := [t for t, s in columns.items() if s.empty]:
        raise NoPricesInPeriodError(empty)
    return pd.concat(columns.values(), axis=1).sort_index(), dates


def fetch_closing_prices(tickers: list[str], start_date: str, end_date: str | None = None) -> pd.DataFrame:
    return load_prices(tickers, start_date, end_date)[0]


def fetch_with_benchmark(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
    benchmark: str = "SPY",   # S&P 500 proxy, see the module docstring
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Portfolio prices and benchmark prices as separate tables."""
    prices = fetch_closing_prices([*tickers, benchmark], start_date, end_date)
    return prices[_normalise(tickers)], prices[_normalise([benchmark])]


def validate_tickers(tickers: list[str]) -> tuple[list[str], list[str]]:
    """
    (valid, invalid): valid means it has a price in the last seven days. Reads the same shared
    histories, so a check followed by an analysis costs nothing extra. When Twelve Data can't
    be reached nothing is confirmed, and those tickers count as invalid.
    """
    tickers = _normalise(tickers)
    week_ago = np.datetime64(datetime.today().date(), "D") - 7
    found = get_histories(tickers, week_ago)

    def is_valid(t):
        h = found[t]
        return isinstance(h, History) and len(h.dates) > 0 and h.dates[-1] >= week_ago

    return [t for t in tickers if is_valid(t)], [t for t in tickers if not is_valid(t)]


# ─── Quick test — run this file directly to check it works ───────────────────

if __name__ == "__main__":

    # Test 1: basic fetch
    prices = fetch_closing_prices(
        tickers=["AAPL", "MSFT", "GOOGL"],
        start_date="2023-01-01",
    )
    print("\n--- Closing prices (first 5 rows) ---")
    print(prices.head())
    print(f"\nShape: {prices.shape}  ({prices.shape[0]} trading days x {prices.shape[1]} tickers)")

    # Test 2: validation
    print("\n--- Ticker validation ---")
    valid, invalid = validate_tickers(["AAPL", "FAKEXYZ", "TSLA"])
    print(f"Valid:   {valid}")
    print(f"Invalid: {invalid}")

    # Test 3: fetch with benchmark
    print("\n--- Portfolio + benchmark ---")
    port, bench = fetch_with_benchmark(
        tickers=["AAPL", "MSFT"],
        start_date="2023-01-01",
    )
    print("Portfolio columns:", port.columns.tolist())
    print("Benchmark columns:", bench.columns.tolist())
