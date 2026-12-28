"""
price_store.py
--------------
One price history per ticker, shared by every endpoint and every visitor.

Each ticker is fetched once per trading day, as far back as one request reaches, and
callers cut out the days they need. Twelve Data's prices don't depend on the range asked
for, so a cut gives exactly the figures a request for those days would.

Kept in Redis and in this process's memory. Memory saves a round trip, and carries the
app when Redis is down.
"""

import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from datetime import datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

from cache import cache_add, cache_delete, cache_get, cache_set
from twelvedata_credits import CREDITS_PER_MINUTE, TwelveDataRateLimitError, limit_error, mark_used_up
from twelvedata_utils import MAX_ROWS, time_series_batch

HOUR = 60 * 60
DAY = 24 * HOUR

NEW_YORK = ZoneInfo("America/New_York")
PRICES_FINAL_HOUR = 17  # New York time, an hour after the close

# Fewer rows than this is a stock listed days ago or a bad answer. Either way, ask again soon.
MIN_ROWS_TO_KEEP = 5

# The part of a history older than the newest MAX_ROWS. It never gains a day, so it is kept
# far longer. The overlap has to outlast it: the newest rows start one day later every day.
OLDER_TTL = 30 * DAY
OLDER_OVERLAP = np.timedelta64(90, "D")

LOCK_SECONDS = 120  # longer than a fetch with its retry
MEMORY_TICKERS = 100  # about 80 KB each

NOT_FOUND = "not found"


class History(NamedTuple):
    dates: np.ndarray    # datetime64[D], oldest first
    closes: np.ndarray   # adjusted for splits and dividends
    truncated: bool      # more rows may exist before the first one


_memory: OrderedDict = OrderedDict()   # key -> (expiry, value)
_inflight: dict[str, Future] = {}
_lock = threading.Lock()


# ─── Trading days ─────────────────────────────────────────────────────────────

def _last_final_day() -> np.datetime64:
    """The newest day whose close can't change any more. Today's price while the market is
    open would differ between tickers fetched at different times."""
    now = datetime.fromtimestamp(time.time(), NEW_YORK)
    return np.datetime64((now - timedelta(hours=PRICES_FINAL_HOUR)).date(), "D")


def _next_prices_at() -> float:
    now = datetime.fromtimestamp(time.time(), NEW_YORK)
    due = now.replace(hour=PRICES_FINAL_HOUR, minute=0, second=0, microsecond=0)
    return (due if now < due else due + timedelta(days=1)).timestamp()


# ─── Cache ────────────────────────────────────────────────────────────────────

def _lookup(key: str):
    with _lock:
        entry = _memory.get(key)
    if entry is None:
        entry = cache_get(key)
    if entry is None or entry[0] <= time.time():
        return None
    _remember(key, entry)
    return entry[1]


def _remember(key: str, entry) -> None:
    with _lock:
        _memory[key] = entry
        _memory.move_to_end(key)
        while len(_memory) > MEMORY_TICKERS:
            _memory.popitem(last=False)


def _save(key: str, value, expires: float) -> None:
    _remember(key, (expires, value))
    cache_set(key, (expires, value), max(1, int(expires - time.time())))


# ─── One fetch per ticker at a time ───────────────────────────────────────────

def _shared(kind: str, tickers: list[str], fetch) -> dict:
    """
    {ticker: value or exception}, from the cache or from fetch(tickers) for the ones it
    doesn't hold. A ticker that another request is fetching already is waited for instead.
    """
    keys = {t: f"varense:{kind}:v1:{t}" for t in tickers}
    found = {t: v for t in keys if (v := _lookup(keys[t])) is not None}
    mine, waiting = {}, {}
    with _lock:
        for t in keys:
            if t in found:
                continue
            if keys[t] in _inflight:
                waiting[t] = _inflight[keys[t]]
            else:
                waiting[t] = mine[t] = _inflight[keys[t]] = Future()
    try:
        if mine:
            _fill(keys, mine, fetch)
    finally:
        with _lock:
            for t, future in mine.items():
                del _inflight[keys[t]]
                if not future.done():   # _fill itself failed
                    future.set_result(TwelveDataRateLimitError([t]))
    # Our own fetch is finished before we wait for anyone else's, so two requests
    # can't end up waiting for each other.
    return found | {t: future.result() for t, future in waiting.items()}


def _fill(keys: dict, mine: dict, fetch) -> None:
    """Settle every future in `mine`. The Redis lock does for other processes what
    _inflight does in this one; two overlap during a deploy."""
    locks = {t: keys[t].replace(":v1:", "-lock:") for t in mine}
    todo, give_up = list(mine), time.time() + LOCK_SECONDS
    while todo:
        ready, held = [], []
        for t in todo:
            locked = cache_add(locks[t], LOCK_SECONDS)
            # After taking the lock: the previous holder may have just finished.
            value = _lookup(keys[t])
            if value is not None:
                mine[t].set_result(value)
                if locked:
                    cache_delete(locks[t])
            elif locked or time.time() > give_up:
                ready.append(t)
            else:
                held.append(t)
        if ready:
            results = fetch(ready)
            for t in ready:
                value, expires = results[t]
                if expires:
                    _save(keys[t], value, expires)
                cache_delete(locks[t])
                mine[t].set_result(value)
        todo = held
        if held:
            time.sleep(0.5)


# ─── Fetching ─────────────────────────────────────────────────────────────────

def _fetch(tickers: list[str], end_date: str | None, expires: float) -> dict:
    """{ticker: (value, expiry)}. A failure is returned, not raised, and has no expiry:
    the tickers fetched before it are still worth keeping."""
    results = {}
    for i in range(0, len(tickers), CREDITS_PER_MINUTE):
        group = tickers[i:i + CREDITS_PER_MINUTE]
        try:
            batch = time_series_batch(group, end_date)
            results.update({t: _read(t, batch.get(t) or {}, expires) for t in group})
        except Exception as e:
            results.update({t: (e, None) for t in tickers[i:]})
            break
    return results


def _read(ticker: str, entry: dict, expires: float) -> tuple:
    message = str(entry.get("message") or "")
    if entry.get("code") == 404 and "not found" in message.lower():
        return NOT_FOUND, time.time() + HOUR
    if entry.get("code") == 429:
        return limit_error(mark_used_up(message), [ticker]), None
    rows = entry.get("values") if entry.get("status") == "ok" else None
    if not rows:
        return TwelveDataRateLimitError([ticker]), None

    dates = np.array([r["datetime"][:10] for r in rows], dtype="datetime64[D]")
    closes = np.array([float(r["close"]) for r in rows])
    order = np.argsort(dates)
    order = order[dates[order] <= _last_final_day()]
    history = History(dates[order], closes[order], len(rows) >= MAX_ROWS)
    return history, expires if len(order) >= MIN_ROWS_TO_KEEP else time.time() + HOUR


def _with_older_rows(recent: History, older: History) -> History:
    """Join the two parts. A dividend or split since `older` was fetched has rescaled every
    price before it, by the ratio seen on the days both parts hold."""
    _, a, b = np.intersect1d(recent.dates, older.dates, return_indices=True)
    scale = np.median(recent.closes[a] / older.closes[b]) if len(a) else 1.0
    before = older.dates < recent.dates[0]
    return History(np.concatenate([older.dates[before], recent.dates]),
                   np.concatenate([older.closes[before] * scale, recent.closes]), older.truncated)


def get_histories(tickers: list[str], start: np.datetime64) -> dict:
    """{ticker: History, NOT_FOUND or an exception}, going back to `start` where there are prices."""
    found = _shared("prices", tickers, lambda ts: _fetch(ts, None, _next_prices_at()))

    # One request stops at MAX_ROWS. From about August 2027 that no longer reaches the 2008 window.
    short = {t: h for t, h in found.items() if isinstance(h, History) and h.truncated and h.dates[0] > start}
    if short:
        end = str(max(h.dates[0] for h in short.values()) + OLDER_OVERLAP)
        older = _shared("prices-older", list(short), lambda ts: _fetch(ts, end, time.time() + OLDER_TTL))
        for t, h in older.items():
            found[t] = _with_older_rows(short[t], h) if isinstance(h, History) else h
    return found
