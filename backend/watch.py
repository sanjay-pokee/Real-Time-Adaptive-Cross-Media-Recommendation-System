"""What TMDB knows about one film or show: where to watch it legally, its logo, trailer, facts, studios and cast.

Asked once when someone opens a title, never while ranking: a slow or missing
answer from TMDB must not slow a search down. TMDB gets this data from
JustWatch, which has to be credited wherever it is shown.
"""

from __future__ import annotations

import re
from typing import Any

import requests

from backend.web_lookup import TMDB_API, LookupUnavailable, TimedCache, fetch_json, new_session, tmdb_image

CAST_MEMBERS = 16
STUDIOS = 6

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


class WatchUnavailable(LookupUnavailable):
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
            providers.append({"name": name, "logo_url": tmdb_image(offer.get("logo_path"), "w92")})
        if providers:
            groups.append({"kind": kind, "label": label, "providers": providers})
    return groups


def title_logo(images: dict[str, Any]) -> str:
    """The title in its own lettering, in English. SVGs are skipped: TMDB cannot resize them."""
    logos = [logo for logo in images.get("logos") or [] if str(logo.get("file_path", "")).endswith(".png")]
    logos.sort(key=lambda logo: (logo.get("iso_639_1") != "en", -(logo.get("vote_average") or 0)))
    return tmdb_image(logos[0]["file_path"], "w500") if logos else ""


def official_trailer(videos: dict[str, Any]) -> str:
    """The YouTube id of the studio's trailer (a teaser if that is all there is)."""
    found = [
        video for video in videos.get("results") or []
        if video.get("site") == "YouTube" and video.get("type") in ("Trailer", "Teaser") and video.get("official")
    ]
    found.sort(key=lambda video: (video["type"] != "Trailer", str(video.get("published_at") or "")))
    return str(found[0].get("key") or "") if found else ""


def _person(person: dict[str, Any], role: str) -> dict[str, str]:
    return {
        "ref": f"tmdb:{person['id']}" if person.get("id") else "",
        "name": person["name"],
        "role": role,
        "photo_url": tmdb_image(person.get("profile_path"), "w185"),
    }


def cast_members(credits: dict[str, Any]) -> list[dict[str, str]]:
    named = [person for person in credits.get("cast") or [] if person.get("name")]
    return [_person(person, person.get("character") or "") for person in named[:CAST_MEMBERS]]


def makers(details: dict[str, Any]) -> list[dict[str, str]]:
    """Who directed a film, or created a show."""
    crew = (details.get("credits") or {}).get("crew") or []
    directors = [_person(person, "Director") for person in crew if person.get("job") == "Director" and person.get("name")]
    creators = [_person(person, "Creator") for person in details.get("created_by") or [] if person.get("name")]
    return (creators or directors)[:3]


def studios(details: dict[str, Any]) -> list[dict[str, str]]:
    """The channel a show is made for, then who produced it. Those with a logo first, as TMDB orders them."""
    found = [("network", entry) for entry in details.get("networks") or []]
    found += [("company", entry) for entry in details.get("production_companies") or []]
    listed: dict[str, dict[str, str]] = {}
    for kind, entry in found:
        # Netflix the channel is also listed as Netflix the company.
        if entry.get("id") and entry.get("name"):
            listed.setdefault(entry["name"], {
                "ref": f"{kind}:{entry['id']}", "name": entry["name"], "logo_url": tmdb_image(entry.get("logo_path"), "w300"),
                "country": entry.get("origin_country") or "",
            })
    return sorted(listed.values(), key=lambda studio: not studio["logo_url"])[:STUDIOS]


def original_language(details: dict[str, Any]) -> str:
    code = details.get("original_language") or ""
    spoken = {entry.get("iso_639_1"): entry.get("english_name") for entry in details.get("spoken_languages") or []}
    return spoken.get(code) or {"en": "English", "cn": "Cantonese"}.get(code, code)


class WatchLookup:
    def __init__(self, api_key: str | None, country: str = "IN", session: requests.Session | None = None):
        self.api_key = api_key
        self.country = country.upper()
        self._session = session or new_session()
        self._cache = TimedCache()

    def options(self, global_id: str) -> dict[str, Any] | None:
        """Where to watch this title, or None when it is not a film or show."""
        reference = tmdb_reference(global_id)
        if reference is None:
            return None
        cached = self._cache.get(global_id)
        if cached is not None:
            return cached

        details = self._fetch(*reference)
        offers = ((details.get("watch/providers") or {}).get("results") or {}).get(self.country) or {}
        return self._cache.put(global_id, {
            "global_id": global_id,
            "country": self.country,
            "link": offers.get("link") or "",
            "groups": group_offers(offers),
            "logo_url": title_logo(details.get("images") or {}),
            "trailer_key": official_trailer(details.get("videos") or {}),
            "tagline": details.get("tagline") or "",
            "runtime": details.get("runtime") or None,
            "seasons": details.get("number_of_seasons") or None,
            "episodes": details.get("number_of_episodes") or None,
            "status": details.get("status") or "",
            "language": original_language(details),
            "budget": details.get("budget") or None,
            "revenue": details.get("revenue") or None,
            "made_by": makers(details),
            "studios": studios(details),
            "cast": cast_members(details.get("credits") or {}),
        })

    def _fetch(self, kind: str, tmdb_id: str) -> dict[str, Any]:
        if not self.api_key:
            raise WatchUnavailable("Set TMDB_API_KEY to show where a title can be watched.")
        try:
            return fetch_json(self._session, f"{TMDB_API}/{kind}/{tmdb_id}", {
                "api_key": self.api_key,
                "append_to_response": "watch/providers,images,videos,credits",
                "include_image_language": "en,null",
            })
        except LookupUnavailable:
            raise WatchUnavailable("Could not reach TMDB for where to watch this.") from None
