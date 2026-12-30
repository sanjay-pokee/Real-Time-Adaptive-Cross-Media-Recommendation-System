"""What the title and people lookups share: a patient connection, a cache that expires, and TMDB itself."""

from __future__ import annotations

import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMAGES = "https://image.tmdb.org/t/p"
CACHE_SECONDS = 24 * 60 * 60
CACHE_ITEMS = 5000


class LookupUnavailable(RuntimeError):
    """The service could not be asked. Never carries the request, whose URL may hold a key."""


class TimedCache:
    """Answers kept for a day, the oldest dropped first when it is full."""

    def __init__(self, seconds: float = CACHE_SECONDS, items: int = CACHE_ITEMS):
        self.seconds = seconds
        self.items = items
        self._kept: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            kept = self._kept.get(key)
        return kept[1] if kept and time.monotonic() - kept[0] < self.seconds else None

    def put(self, key: str, value: Any) -> Any:
        with self._lock:
            if len(self._kept) >= self.items:
                self._kept.pop(next(iter(self._kept)))
            self._kept[key] = (time.monotonic(), value)
        return value


def new_session(patient: bool = False) -> requests.Session:
    """`patient` is for recording in bulk: told to slow down, it waits as long as it was asked to."""
    session = requests.Session()
    session.headers["User-Agent"] = "catalogue-lookup/1.0"
    # These services reset the odd connection; a quick second try is enough for
    # someone waiting for a page, who is not made to wait out a rate limit.
    session.mount("https://", HTTPAdapter(pool_maxsize=32, max_retries=Retry(
        total=8 if patient else 2, backoff_factor=1 if patient else 0.3, status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=patient,
    )))
    return session


def fetch_json(session: requests.Session, url: str, params: dict[str, Any], timeout: float = 5) -> dict[str, Any]:
    """The answer as JSON, or {} when the page does not exist."""
    try:
        response = session.get(url, params=params, timeout=timeout)
        if response.status_code == 404:
            return {}
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        # "from None": the original message quotes the URL, API key included.
        raise LookupUnavailable("Could not reach the service this comes from.") from None


def tmdb_image(path: str | None, size: str) -> str:
    return f"{TMDB_IMAGES}/{size}{path}" if path else ""
