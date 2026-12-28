"""
log_privacy.py
--------------
Keeps tickers out of uvicorn's access log, which writes the visitor's address and the
full path of every request: /api/fundamentals?tickers=AAPL,MSFT, /stock-detail/AAPL.
"""

import logging


def hide_tickers(record: logging.LogRecord) -> bool:
    """A filter for the "uvicorn.access" logger. Its args are (client, method, path, http version, status)."""
    if isinstance(record.args, tuple) and len(record.args) == 5:
        client, method, path, *rest = record.args
        path = str(path).partition("?")[0]
        if path.startswith("/stock-detail/"):
            path = "/stock-detail"
        record.args = (client, method, path, *rest)
    return True
