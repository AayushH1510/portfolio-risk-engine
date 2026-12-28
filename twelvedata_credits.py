"""
twelvedata_credits.py
---------------------
Counts Twelve Data credits before they are spent. The free plan allows 8 a minute
and 800 a day, shared by every visitor; one symbol in a request costs one credit.
Twelve Data restores the minute's credits at the start of each clock minute and the
day's at midnight UTC, so the counts are kept per clock minute and per UTC day.

The counts live in Redis. Without Redis this process keeps its own, which is exact
while the app runs as a single process.
"""

import logging
import math
import threading
import time
from datetime import datetime, timezone

from cache import cache_incr, cache_set_count

logger = logging.getLogger(__name__)

CREDITS_PER_MINUTE = 8
CREDITS_PER_DAY = 800
# The longest a visitor's request is held for the next minute's credits.
MAX_WAIT_SECONDS = 15
# Added to every wait, for clocks that differ slightly from Twelve Data's.
MARGIN_SECONDS = 1

MINUTE, DAY = "minute", "day"
_LIMITS = {MINUTE: CREDITS_PER_MINUTE, DAY: CREDITS_PER_DAY}
_LENGTH = {MINUTE: 60, DAY: 86400}

_local: dict[str, int] = {}
_local_lock = threading.Lock()


class TwelveDataRateLimitError(Exception):
    """
    Prices couldn't be fetched, and the tickers aren't to blame. `limit` is "minute" or
    "day" when the plan's credits are used up, None when Twelve Data failed in some other
    way. `retry_at` (Unix time) is when the credits come back.
    """
    def __init__(self, failed_tickers: list[str], limit: str | None = None, retry_at: float | None = None):
        self.failed_tickers = failed_tickers
        self.limit = limit
        self.retry_at = retry_at
        # No tickers: an unhandled exception's message ends up in the server log.
        super().__init__(f"Twelve Data: {f'no credits left this {limit}' if limit else 'request failed'}")

    @property
    def retry_after(self) -> int | None:
        return None if self.retry_at is None else max(1, math.ceil(self.retry_at - time.time()))


def _key(limit: str, now: float) -> str:
    stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d" if limit == DAY else "%Y-%m-%dT%H:%M")
    return f"varense:twelvedata:{'calls' if limit == DAY else 'minute'}:{stamp}"


def _reset_at(limit: str, now: float) -> float:
    return (now // _LENGTH[limit] + 1) * _LENGTH[limit] + MARGIN_SECONDS


def _add(limit: str, n: int, now: float) -> int:
    """Add n to a count and return it: Redis's if there is one, otherwise this process's."""
    key = _key(limit, now)
    with _local_lock:
        for old in [k for k in _local if k not in (_key(MINUTE, now), _key(DAY, now))]:
            del _local[old]
        _local[key] = mine = _local.get(key, 0) + n
    shared = cache_incr(key, ttl=_LENGTH[limit] + 3600, by=n)
    return mine if shared is None else shared


def _reserve(n: int, now: float) -> str | None:
    """Take n credits, or none at all and return the limit that is in the way."""
    for limit in (DAY, MINUTE):
        count = _add(limit, n, now)
        if count > _LIMITS[limit]:
            _add(limit, -n, now)
            if limit == MINUTE:
                _add(DAY, -n, now)
            return limit
        if limit == DAY:
            used = count
    if used >= CREDITS_PER_DAY * 0.8:
        logger.warning("Twelve Data credits today: %d/%d", used, CREDITS_PER_DAY)
    elif used % 50 < n:
        logger.info("Twelve Data credits today: %d/%d", used, CREDITS_PER_DAY)
    return None


def spend(n: int, tickers: list[str]) -> None:
    """
    Take n credits (at most a minute's worth), waiting for the next minute if it is close.
    Raises TwelveDataRateLimitError when it isn't, or when the day's are gone.
    """
    give_up = time.time() + MAX_WAIT_SECONDS
    while limit := _reserve(n, now := time.time()):
        retry_at = _reset_at(limit, now)
        if limit == DAY or retry_at > give_up:
            logger.warning("Twelve Data: no credits left this %s", limit)
            raise TwelveDataRateLimitError(tickers, limit, retry_at)
        time.sleep(retry_at - now)


def mark_used_up(message: str) -> str:
    """
    Twelve Data itself said the credits are gone (HTTP 429), so something else used the same
    key. Fill our count to match, and return which limit it was.
    """
    limit = DAY if "for the day" in message.lower() else MINUTE
    now = time.time()
    key = _key(limit, now)
    with _local_lock:
        _local[key] = max(_local.get(key, 0), _LIMITS[limit])
    cache_set_count(key, _LIMITS[limit], ttl=_LENGTH[limit] + 3600)
    logger.warning("Twelve Data says this %s's credits are used up", limit)
    return limit


def limit_error(limit: str, tickers: list[str]) -> TwelveDataRateLimitError:
    return TwelveDataRateLimitError(tickers, limit, _reset_at(limit, time.time()))
