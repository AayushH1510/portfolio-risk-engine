"""
twelvedata_utils.py
--------------------
The HTTP side of Twelve Data, the source of every historical price: request, retry and
error types. It doesn't know what a closing price is; price_store.py does, and
twelvedata_credits.py counts the credits.

It replaced yfinance in Sept 2026: Yahoo's rate limiting on Render's address made valid
tickers come back empty, which looked the same as tickers that don't exist. Twelve Data
says which it is:
  - TickerNotFoundError: Twelve Data said so itself (404, "not found").
  - TwelveDataRateLimitError: out of credits, a timeout, or anything else that isn't
    proof of a bad ticker. When in doubt it is this one.
  - TwelveDataAuthError: 401, or no API key set. Never the visitor's fault either.
"""

import logging
import os
import time

import requests

from twelvedata_credits import TwelveDataRateLimitError, limit_error, mark_used_up, spend

logger = logging.getLogger(__name__)

TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY")
TWELVEDATA_BASE = "https://api.twelvedata.com"

MAX_ROWS = 5000  # the most rows per symbol in one response; the newest are kept
ATTEMPTS = 2
RETRY_BACKOFF_SECONDS = 8  # after a timeout or a dropped connection


class TickerNotFoundError(Exception):
    """Raised only when Twelve Data explicitly confirmed a symbol doesn't exist."""
    def __init__(self, missing_tickers: list[str]):
        self.missing_tickers = missing_tickers
        if len(missing_tickers) == 1:
            message = (
                f"The ticker '{missing_tickers[0]}' could not be found. "
                "Please check the symbol and try again."
            )
        else:
            tickers_str = ", ".join(f"'{t}'" for t in missing_tickers)
            message = (
                f"These tickers could not be found: {tickers_str}. "
                "Please check the symbols and try again."
            )
        super().__init__(message)


class TwelveDataAuthError(Exception):
    """Raised on HTTP 401, or when TWELVEDATA_API_KEY isn't set at all."""


def time_series_batch(symbols: list[str], end_date: str | None = None) -> dict:
    """
    The newest MAX_ROWS daily closes of each symbol, before `end_date` if there is one
    (Twelve Data leaves out the end date itself). One credit per symbol, whatever the
    number of rows, so there is nothing to gain from asking for less.

    Returns {"AAPL": {"status": "ok", "values": [...]}, "FAKE": {"status": "error", "code": 404, ...}}.
    Raises TwelveDataAuthError or TwelveDataRateLimitError when the whole request failed.
    """
    if not TWELVEDATA_API_KEY:
        raise TwelveDataAuthError()

    params = {
        "symbol": ",".join(symbols),
        "interval": "1day",
        "outputsize": MAX_ROWS,
        "adjust": "all",   # splits and dividends
        "apikey": TWELVEDATA_API_KEY,
    }
    if end_date:
        params["end_date"] = end_date

    for attempt in range(1, ATTEMPTS + 1):
        spend(len(symbols), symbols)
        try:
            resp = requests.get(f"{TWELVEDATA_BASE}/time_series", params=params, timeout=45)
            if resp.status_code == 401:
                raise TwelveDataAuthError()
            # No raise_for_status(): one unknown symbol on its own comes back as a real 404,
            # with the same error object a batch holds under that symbol's name.
            body = resp.json()
        except (requests.exceptions.RequestException, ValueError) as e:
            # The class name only: the message holds the whole URL, API key and tickers included.
            logger.warning("Twelve Data request failed (%s)", type(e).__name__)
            if attempt == ATTEMPTS:
                raise TwelveDataRateLimitError(symbols) from None
            time.sleep(RETRY_BACKOFF_SECONDS)
            continue

        if resp.status_code == 429 or body.get("code") == 429:
            # spend() counts this minute as full now, so the next attempt waits or gives up.
            limit = mark_used_up(str(body.get("message", "")))
            if attempt == ATTEMPTS:
                raise limit_error(limit, symbols)
            continue
        break

    # Twelve Data answers one symbol with a bare object and several with one per symbol. An
    # error about the whole request is a bare object too: every symbol failed the same way.
    if len(symbols) == 1 or ("status" in body and not any(s in body for s in symbols)):
        return {s: body for s in symbols}
    return body
