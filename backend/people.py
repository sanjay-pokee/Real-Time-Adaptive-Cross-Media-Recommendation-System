"""The people and studios behind a title: actors, directors, authors, musicians, and who produced it.

Films and shows come from TMDB. Authors come from Open Library, which also says
which Wikipedia article is theirs. Musicians have only a name in the catalogue,
so their article is looked for by name and used only when it is about a musician.

A page lists titles of this catalogue alone, under the viewer's own age limit.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import requests

from backend.audience import AudienceContext
from backend.qdrant_recommender import QdrantRecommender, drop_duplicate_works
from backend.suggest import normalize
from backend.web_lookup import TMDB_API, LookupUnavailable, TimedCache, fetch_json, new_session, tmdb_image

OPEN_LIBRARY = "https://openlibrary.org"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
# Wikipedia gives at most this many introductions per request.
ARTICLES_PER_REQUEST = 20
PAGE_ITEMS = 60
STUDIO_PAGES = 3

_TMDB_PERSON = re.compile(r"tmdb:(\d+)")
_AUTHOR = re.compile(r"author:(OL\d+A)")
_ARTIST = re.compile(r"artist:(.{1,120})")
_STUDIO = re.compile(r"(company|network):(\d+)")
_WORK = re.compile(r"\w+:openlibrary_api:(OL\d+W)")

_JOBS = {"Acting": "Actor", "Directing": "Director", "Writing": "Writer", "Production": "Producer",
         "Sound": "Composer", "Camera": "Cinematographer", "Editing": "Editor", "Creator": "Creator"}
# A job is named on someone's page once they have done it this often, and a fifth as often as their main one.
JOB_CREDITS = 3
_AS_THEMSELVES = re.compile(r"\b(self|himself|herself|themselves|archive footage)\b", re.IGNORECASE)

_MUSICAL = re.compile(
    r"\b(singer|songwriter|rapper|musicians?|bands?|duo|trio|quartet|djs?|disc jockey|record producers?|composer|orchestra"
    r"|vocalist|guitarist|pianist|drummer|bassist|violinist|recording artist|supergroup|choir"
    r"|(boy|girl|music|musical|vocal|pop|rock|rap|hip[- ]hop|electronic|folk|k-pop) (group|project|act|collective))\b",
    re.IGNORECASE,
)
NAME_FORMS = 5


def article_names(name: str) -> list[str]:
    """What an article about this musician could be called, plainest first."""
    if re.search(r"[|#<>\[\]{}]", name):  # not allowed in an article's name, and "|" separates them
        return []
    if name.isupper() and len(name) > 3:  # "NAYEON" is written "Nayeon" there
        plain = name.title()
        return [name, plain, f"{plain} (musician)", f"{plain} (singer)", f"{plain} (band)"]
    return [name, f"{name} (musician)", f"{name} (singer)", f"{name} (band)", f"{name} (rapper)"]


def _chunks(values: list, size: int) -> Iterable[list]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def first_paragraphs(text: str, limit: int = 1500) -> str:
    """The start of a biography, ended at a sentence."""
    text = re.sub(r"\n{2,}", "\n\n", text.replace("\r", "")).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind(".\n"))
    return cut[:end + 1] if end > limit // 2 else cut.rsplit(" ", 1)[0] + "…"


def screen_jobs(person: dict[str, Any]) -> list[str]:
    """What they are known for, then what else they do regularly: "Actor", "Producer"."""
    credits = person.get("combined_credits") or {}
    done: dict[str, int] = {"Acting": sum(not _AS_THEMSELVES.search(c.get("character") or "") for c in credits.get("cast") or [])}
    for credit in credits.get("crew") or []:
        done[credit.get("department") or ""] = done.get(credit.get("department") or "", 0) + 1
    known_for = person.get("known_for_department") or ""
    enough = max(JOB_CREDITS, done.get(known_for, 0) / 5)
    regular = sorted((d for d, n in done.items() if n >= enough and d != known_for), key=lambda d: -done[d])
    return [_JOBS[department] for department in (known_for, *regular) if department in _JOBS][:3]


def screen_credits(person: dict[str, Any]) -> list[str]:
    """Catalogue ids of what they made, best known and most theirs first."""
    credits = person.get("combined_credits") or {}
    weights: dict[str, float] = {}

    def add(credit: dict[str, Any], share: float) -> None:
        source = {"movie": "movie:tmdb_api", "tv": "show:tmdb_tv_api"}.get(credit.get("media_type"))
        if source and credit.get("id"):
            key = f"{source}:{credit['id']}"
            weights[key] = max(weights.get(key, 0.0), (credit.get("vote_count") or 0) * share + share)

    for credit in credits.get("cast") or []:
        share = 1 / (1 + (credit.get("order") or 0) / 4)
        if credit.get("media_type") == "tv":
            # A guest in one episode of a famous show is not known for it.
            share = min(1.0, (credit.get("episode_count") or 1) / 10)
        add(credit, share * (0.01 if _AS_THEMSELVES.search(credit.get("character") or "") else 1))
    acts = person.get("known_for_department") == "Acting"
    for credit in credits.get("crew") or []:
        main = credit.get("job") in ("Director", "Creator", "Screenplay", "Writer", "Original Music Composer")
        add(credit, (0.5 if acts else 1) if main else 0.1)
    return sorted(weights, key=lambda key: -weights[key])


def _not_kept(_key: str, person: dict[str, Any]) -> dict[str, Any]:
    """In place of the cache for an incomplete answer, so that the next visit asks again."""
    return person


class PeopleLookup:
    def __init__(self, api_key: str | None, session: requests.Session | None = None):
        self.api_key = api_key
        self._session = session or new_session()
        self._cache = TimedCache()

    # ---- films and shows: TMDB ----
    def _tmdb(self, path: str, **params: Any) -> dict[str, Any]:
        if not self.api_key:
            raise LookupUnavailable("Set TMDB_API_KEY to show who made a title.")
        return fetch_json(self._session, f"{TMDB_API}/{path}", {"api_key": self.api_key, **params})

    def _screen_person(self, tmdb_id: str) -> dict[str, Any] | None:
        person = self._tmdb(f"person/{tmdb_id}", append_to_response="combined_credits,external_ids")
        if not person.get("name"):
            return None
        ids = person.get("external_ids") or {}
        links = [
            ("IMDb", person.get("imdb_id") and f"https://www.imdb.com/name/{person['imdb_id']}/"),
            ("Instagram", ids.get("instagram_id") and f"https://www.instagram.com/{ids['instagram_id']}/"),
            ("X", ids.get("twitter_id") and f"https://x.com/{ids['twitter_id']}"),
        ]
        return {
            "ref": f"tmdb:{tmdb_id}",
            "kind": "screen",
            "name": person["name"],
            "jobs": screen_jobs(person),
            "photo_url": tmdb_image(person.get("profile_path"), "h632"),
            "born": person.get("birthday") or "",
            "died": person.get("deathday") or "",
            "place": person.get("place_of_birth") or "",
            "bio": first_paragraphs(person.get("biography") or ""),
            "source": {"name": "TMDB", "url": f"https://www.themoviedb.org/person/{tmdb_id}"},
            "links": [{"name": name, "url": url} for name, url in links if url],
            "credits": screen_credits(person),
        }

    def studio(self, ref: str) -> dict[str, Any] | None:
        """A production company or a television channel, with the ids of its best-known titles."""
        match = _STUDIO.fullmatch(ref)
        if not match:
            return None
        cached = self._cache.get(ref)
        if cached is not None:
            return cached
        kind, tmdb_id = match.groups()
        about = self._tmdb(f"{kind}/{tmdb_id}")
        if not about.get("name"):
            return None
        filters = {"with_companies" if kind == "company" else "with_networks": tmdb_id, "sort_by": "vote_count.desc"}
        votes: dict[str, int] = {}
        for media, source in (("movie", "movie:tmdb_api"), ("tv", "show:tmdb_tv_api"))[kind == "network":]:
            for page in range(1, STUDIO_PAGES + 1):
                found = self._tmdb(f"discover/{media}", page=page, **filters)
                votes.update({f"{source}:{entry['id']}": entry.get("vote_count") or 0 for entry in found.get("results") or []})
                if page >= (found.get("total_pages") or 0):
                    break
        return self._cache.put(ref, {
            "ref": ref,
            "kind": "Studio" if kind == "company" else "Channel",
            "name": about["name"],
            "logo_url": tmdb_image(about.get("logo_path"), "w300"),
            "country": about.get("origin_country") or "",
            "credits": sorted(votes, key=lambda key: -votes[key]),
        })

    # ---- books: Open Library, then Wikipedia ----
    def _open_library(self, keys: list[str]) -> dict[str, Any]:
        """Several works or authors in one request."""
        found = fetch_json(self._session, f"{OPEN_LIBRARY}/api/get_many", {"keys": json.dumps(keys)}, timeout=12)
        return found.get("result") or {}

    def _articles(self, titles: list[str]) -> dict[str, dict[str, Any]]:
        """Wikipedia's introduction and photograph for each title that has an article."""
        articles: dict[str, dict[str, Any]] = {}
        for some in _chunks(titles, ARTICLES_PER_REQUEST):
            query = fetch_json(self._session, WIKIPEDIA_API, {
                "action": "query", "format": "json", "formatversion": 2, "redirects": 1, "titles": "|".join(some),
                "prop": "extracts|pageimages|description|info", "exintro": 1, "explaintext": 1,
                "exlimit": ARTICLES_PER_REQUEST, "piprop": "thumbnail", "pithumbsize": 500, "pilimit": 50, "inprop": "url",
            }, timeout=8).get("query") or {}
            pages = {page["title"]: page for page in query.get("pages") or [] if not page.get("missing")}
            moved = {step["from"]: step["to"] for step in [*(query.get("normalized") or []), *(query.get("redirects") or [])]}
            for title in some:
                name = title
                for _ in range(3):
                    name = moved.get(name, name)
                if name in pages:
                    articles[title] = pages[name]
        return articles

    def _wikipedia_titles(self, wikidata_ids: list[str]) -> dict[str, str]:
        titles = {}
        for some in _chunks(wikidata_ids, 50):
            found = fetch_json(self._session, WIKIDATA_API, {
                "action": "wbgetentities", "format": "json", "ids": "|".join(some), "props": "sitelinks", "sitefilter": "enwiki",
            }, timeout=8)
            for key, entity in (found.get("entities") or {}).items():
                title = ((entity.get("sitelinks") or {}).get("enwiki") or {}).get("title")
                if title:
                    titles[key] = title
        return titles

    @staticmethod
    def _from_article(article: dict[str, Any]) -> dict[str, Any]:
        photo = str((article.get("thumbnail") or {}).get("source") or "").split("?")[0]
        about = {"photo_url": photo} if photo else {}
        text = first_paragraphs(article.get("extract") or "")
        if text:
            about |= {"bio": text, "source": {"name": "Wikipedia", "url": article.get("fullurl") or ""}}
        return about

    def authors(self, keys: list[str], whole: bool = False) -> dict[str, dict[str, Any]]:
        """Open Library author keys ("OL79034A") to who they are. `whole` fails rather than go without Wikipedia."""
        known = {key: self._cache.get(f"author:{key}") for key in keys}
        missing = [key for key, person in known.items() if person is None]
        if missing:
            found = self._open_library([f"/authors/{key}" for key in missing])
            entries = {key: found.get(f"/authors/{key}") or {} for key in missing}
            wikidata = {key: (entry.get("remote_ids") or {}).get("wikidata") for key, entry in entries.items()}
            keep = self._cache.put
            try:
                titles = self._wikipedia_titles([value for value in wikidata.values() if value])
                articles = self._articles(list(titles.values()))
            except LookupUnavailable:
                if whole:
                    raise
                titles, articles, keep = {}, {}, _not_kept  # Open Library alone still says who they are
            for key, entry in entries.items():
                if not entry.get("name"):
                    continue
                bio = entry.get("bio") or ""
                photo = next((number for number in entry.get("photos") or [] if number and number > 0), None)
                page = f"{OPEN_LIBRARY}/authors/{key}"
                known[key] = keep(f"author:{key}", {
                    "ref": f"author:{key}",
                    "kind": "author",
                    "name": entry["name"],
                    "jobs": ["Author"],
                    "photo_url": f"https://covers.openlibrary.org/a/id/{photo}-L.jpg" if photo else "",
                    "born": entry.get("birth_date") or "",
                    "died": entry.get("death_date") or "",
                    "place": "",
                    "bio": first_paragraphs(bio.get("value", "") if isinstance(bio, dict) else bio),
                    "source": {"name": "Open Library", "url": page},
                    "links": [{"name": "Open Library", "url": page}],
                    **self._from_article(articles.get(titles.get(wikidata[key] or "", ""), {})),
                })
        return {key: person for key, person in known.items() if person is not None}

    def authors_of(self, works: list[str]) -> dict[str, list[str]]:
        """Open Library work keys ("OL893414W") to their authors' keys."""
        found = self._open_library([f"/works/{work}" for work in works])
        authors = {}
        for work in works:
            listed = (found.get(f"/works/{work}") or {}).get("authors") or []
            named = [entry.get("author") for entry in listed if isinstance(entry, dict)]
            keys = [author.get("key", "") if isinstance(author, dict) else str(author or "") for author in named]
            authors[work] = [key.rsplit("/", 1)[-1] for key in keys if key][:3]
        return authors

    # ---- music: Wikipedia by name ----
    def artists(self, names: list[str], whole: bool = False) -> dict[str, dict[str, Any]]:
        """Each name to who they are. One without an article about a musician keeps the name alone.
        `whole` fails rather than go without Wikipedia."""
        known = {name: self._cache.get(f"artist:{name}") for name in names}
        missing = [name for name, person in known.items() if person is None]
        for some in _chunks(missing, ARTICLES_PER_REQUEST // NAME_FORMS):
            forms = {name: article_names(name) for name in some}
            keep = self._cache.put
            try:
                articles = self._articles([title for titles in forms.values() for title in titles])
            except LookupUnavailable:
                if whole:
                    raise
                articles, keep = {}, _not_kept  # their songs can still be shown
            for name, titles in forms.items():
                article = next((
                    articles[title] for title in titles
                    if title in articles and _MUSICAL.search(articles[title].get("description") or "")
                ), {})
                known[name] = keep(f"artist:{name}", {
                    "ref": f"artist:{name}", "kind": "artist", "name": name, "jobs": ["Musician"], "photo_url": "",
                    "born": "", "died": "", "place": "", "bio": "", "source": None, "links": [],
                    **self._from_article(article),
                })
        return known

    # ---- one person, and who made one title ----
    def person(self, ref: str) -> dict[str, Any] | None:
        """Who this is, or None when nobody has this reference."""
        if match := _TMDB_PERSON.fullmatch(ref):
            cached = self._cache.get(ref)
            if cached is None:
                cached = self._screen_person(match.group(1))
                if cached is not None:
                    self._cache.put(ref, cached)
            return cached
        if match := _AUTHOR.fullmatch(ref):
            return self.authors([match.group(1)]).get(match.group(1))
        if match := _ARTIST.fullmatch(ref):
            return self.artists([match.group(1)]).get(match.group(1))
        return None

    def credits(self, global_id: str, content_type: str, creators: str) -> list[dict[str, Any]]:
        """The authors of a book or the musicians on a song; films and shows list theirs in WatchLookup."""
        if match := _WORK.fullmatch(global_id):
            keys = self.authors_of([match.group(1)])[match.group(1)]
            people = self.authors(keys)
            return [people[key] for key in keys if key in people]
        if content_type == "music":
            names = list(dict.fromkeys(name.strip() for name in creators.split(",") if name.strip()))[:3]
            people = self.artists(names)
            return [people[name] for name in names]
        return []


def plain_name(name: str) -> str:
    """"J.K. Rowling" and "J. K. Rowling" are one person."""
    return re.sub(r"\W", "", normalize(name))


def ids_by_name(recommender: QdrantRecommender, name: str, content_type: str) -> list[str]:
    """Catalogue ids credited to this name, best known first."""
    cached = getattr(recommender, "_credits_by_name", None)
    if cached is None or cached[0] != len(recommender.catalog):
        index: dict[tuple[str, str], list[int]] = {}
        types = recommender.catalog["content_type"].fillna("").astype(str).str.lower()
        for position, (kind, creators) in enumerate(zip(types, recommender.catalog["creators"].fillna("").astype(str), strict=True)):
            if kind in ("book", "finance", "music"):
                for creator in creators.split(","):
                    if key := plain_name(creator):
                        index.setdefault(("music" if kind == "music" else "book", key), []).append(position)
        cached = (len(recommender.catalog), index)
        recommender._credits_by_name = cached
    positions = np.array(cached[1].get((content_type, plain_name(name)), []), dtype=int)
    ids = recommender.catalog["global_id"].astype(str)
    order = np.argsort(-recommender._prominence_array()[positions], kind="stable")
    return [ids.iat[int(position)] for position in positions[order]]


def titles_by(recommender: QdrantRecommender, person: dict[str, Any]) -> list[str]:
    if person["kind"] == "screen":
        return person["credits"]
    return ids_by_name(recommender, person["name"], "music" if person["kind"] == "artist" else "book")


def page_items(recommender: QdrantRecommender, ids: list[str], audience: AudienceContext) -> dict[str, Any]:
    """The titles on a person's or studio's page, and how many are kept back because no age is set."""
    positions = recommender._catalog_position()
    held = [gid for gid in ids if gid in positions]
    items = drop_duplicate_works(recommender._catalog_items(held, None, audience, PAGE_ITEMS * 2))[:PAGE_ITEMS]
    hidden = 0
    if audience.age is None and not audience.safe_mode:
        allowed = recommender.eligible_mask(audience)
        hidden = sum(not allowed[positions[gid]] for gid in held)
    return {"items": items, "hidden": int(hidden)}
