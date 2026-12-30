"""What TMDB knows about one film or show: where to watch it legally, its logo, trailer and cast.

Asked once when someone opens a title, never while ranking: a slow or missing
answer from TMDB must not slow a search down. TMDB gets this data from
JustWatch, which has to be credited wherever it is shown.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://api.themoviedb.org/3"
IMAGES = "https://image.tmdb.org/t/p"
CAST_MEMBERS = 12
CACHE_SECONDS = 24 * 60 * 60
CACHE_ITEMS = 5000

_TMDB_ID = re.compile(r"(movie:tmdb_api|show:tmdb_tv_api):(\d+)")
_TMDB_KIND = {"movie:tmdb_api": "movie", "show:tmdb_tv_api": "tv"}

# TMDB's offer types, grouped the way a viewer thinks about them.
_GROUPS = (
    ("stream", "Stream", ("flatrate",)),
    ("free", "Free", ("free", "ads")),
    ("rent_buy", "Rent or buy", ("rent", "buy")),
)
# "Amazon Prime Video" and "Amazon Prime Video with Ads" are one service to a viewer.
_AD_TIER = re.compile(r"\s+(free\s+)?with ads$", re.IGNORECASE)
# A service sold as an add-on inside another one ("Crunchyroll Amazon Channel").
_ADD_ON = re.compile(r"\s+(amazon|apple tv) channel$", re.IGNORECASE)


class WatchUnavailable(RuntimeError):
    """TMDB could not be asked. Never carries the request, whose URL holds the key."""


def tmdb_reference(global_id: str) -> tuple[str, str] | None:
    """("movie" | "tv", TMDB id) for a catalogue id, or None when it is not a film or show."""
    match = _TMDB_ID.fullmatch(global_id)
    return (_TMDB_KIND[match.group(1)], match.group(2)) if match else None


def group_offers(country_offers: dict[str, Any]) -> list[dict[str, Any]]:
    """TMDB's offers for one country as Stream / Free / Rent or buy, each service listed once."""
    groups = []
    seen: set[str] = set()
    for kind, label, sources in _GROUPS:
        offers = [offer for source in sources for offer in country_offers.get(source) or []]
        providers = []
        named = [(_AD_TIER.sub("", str(offer.get("provider_name") or "").strip()), offer) for offer in offers]
        # Add-ons last, so the service itself is the one kept.
        named.sort(key=lambda pair: (bool(_ADD_ON.search(pair[0])), pair[1].get("display_priority", 999)))
        for name, offer in named:
            # "Sony Liv" and "Sonyliv Amazon Channel" are spelled differently by TMDB.
            service = re.sub(r"\W", "", _ADD_ON.sub("", name)).lower()
            if not service or service in seen:
                continue
            seen.add(service)
            logo = offer.get("logo_path")
            providers.append({"name": name, "logo_url": f"{IMAGES}/w92{logo}" if logo else ""})
        if providers:
            groups.append({"kind": kind, "label": label, "providers": providers})
    return groups


def title_logo(images: dict[str, Any]) -> str:
    """The title in its own lettering, in English. SVGs are skipped: TMDB cannot resize them."""
    logos = [logo for logo in images.get("logos") or [] if str(logo.get("file_path", "")).endswith(".png")]
    logos.sort(key=lambda logo: (logo.get("iso_639_1") != "en", -(logo.get("vote_average") or 0)))
    return f"{IMAGES}/w500{logos[0]['file_path']}" if logos else ""


def official_trailer(videos: dict[str, Any]) -> str:
    """The YouTube id of the studio's trailer (a teaser if that is all there is)."""
    found = [
        video for video in videos.get("results") or []
        if video.get("site") == "YouTube" and video.get("type") in ("Trailer", "Teaser") and video.get("official")
    ]
    found.sort(key=lambda video: (video["type"] != "Trailer", str(video.get("published_at") or "")))
    return str(found[0].get("key") or "") if found else ""


def cast_members(credits: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "name": person["name"],
            "role": person.get("character") or "",
            "photo_url": f"{IMAGES}/w185{person['profile_path']}" if person.get("profile_path") else "",
        }
        for person in (credits.get("cast") or [])[:CAST_MEMBERS] if person.get("name")
    ]


class WatchLookup:
    def __init__(self, api_key: str | None, country: str = "IN", session: requests.Session | None = None):
        self.api_key = api_key
        self.country = country.upper()
        self._session = session or self._new_session()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _new_session() -> requests.Session:
        session = requests.Session()
        # TMDB resets the odd connection; a quick second try is enough.
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"],
            respect_retry_after_header=False,
        )))
        return session

    def options(self, global_id: str) -> dict[str, Any] | None:
        """Where to watch this title, or None when it is not a film or show."""
        reference = tmdb_reference(global_id)
        if reference is None:
            return None
        with self._lock:
            cached = self._cache.get(global_id)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]

        details = self._fetch(*reference)
        offers = ((details.get("watch/providers") or {}).get("results") or {}).get(self.country) or {}
        answer = {
            "global_id": global_id,
            "country": self.country,
            "link": offers.get("link") or "",
            "groups": group_offers(offers),
            "logo_url": title_logo(details.get("images") or {}),
            "trailer_key": official_trailer(details.get("videos") or {}),
            "tagline": details.get("tagline") or "",
            "runtime": details.get("runtime") or None,
            "seasons": details.get("number_of_seasons") or None,
            "cast": cast_members(details.get("credits") or {}),
        }
        with self._lock:
            if len(self._cache) >= CACHE_ITEMS:
                self._cache.pop(next(iter(self._cache)))
            self._cache[global_id] = (time.monotonic(), answer)
        return answer

    def _fetch(self, kind: str, tmdb_id: str) -> dict[str, Any]:
        if not self.api_key:
            raise WatchUnavailable("Set TMDB_API_KEY to show where a title can be watched.")
        try:
            response = self._session.get(
                f"{API}/{kind}/{tmdb_id}",
                params={
                    "api_key": self.api_key,
                    "append_to_response": "watch/providers,images,videos,credits",
                    "include_image_language": "en,null",
                },
                timeout=5,
            )
            if response.status_code == 404:  # removed from TMDB since the catalogue was built
                return {}
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            # "from None": the original message quotes the URL, API key included.
            raise WatchUnavailable("Could not reach TMDB for where to watch this.") from None
