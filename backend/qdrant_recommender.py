"""Qdrant-backed semantic recommendation search.

Qdrant is the production vector backend. Build the collection with:
    python -m embeddings.build_qdrant_collection
"""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from backend.audience import (
    AudienceContext,
    build_eligibility_filter,
    explain_ineligibility,
    is_eligible,
    item_min_age,
    item_risk_tier,
)
from backend.domains import normalize_content_type
from backend.ema_recommender import EMAEmbeddingStore
from backend.graph_recommender import GraphEmbeddingStore
from backend.kg_graph import COVERAGE_IGNORE
from backend.knowledge_graph import CatalogKnowledgeGraph, load_franchises
from backend.languages import LanguageRequest, language_words, parse_language
from backend.mysql_store import MySQLStore
from backend.plot_index import PlotIndex
from backend.prominence import compute_prominence
from backend.purchase_links import PurchaseLinks
from backend.query_vocabulary import QueryVocabulary
from backend.row_text import RowText
from backend.settings import Settings, get_settings, query_instruction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "data" / "processed" / "content_catalog.csv"
EMBEDDING_INDEX_PATH = PROJECT_ROOT / "embeddings" / "content_embedding_index.csv"
EMBEDDING_MODEL = get_settings().embedding_model

RESULT_COLUMNS = [
    "global_id",
    "content_type",
    "source",
    "source_id",
    "title",
    "description",
    "creators",
    "categories",
    "release_date",
    "popularity",
    "rating",
    # Cover art where the source dataset carries one. Empty for movies and
    # music, whose datasets ship no artwork column.
    "image_url",
    # The wide 16:9 still, for the detail view's banner. Movies only.
    "backdrop_url",
    # Audience metadata: carried through so a client can show why an item
    # qualified, and so the constraint evaluation can re-check the filter.
    "domain",
    "maturity",
    "audience_min_age",
    "risk_tier",
    # What it was made in ("ta"), and its title there: "La casa de papel" for Money Heist.
    "language",
    "original_title",
]


# The "pick a few things you like" step offers one item per (type, genre). A
# spread of tastes teaches the profile more than the most popular items would:
# by TMDb popularity those are mostly this year's releases. Genres whose top
# item is mislabelled are left out - Spotify files a Brazilian funk remix
# under "edm", and the top "biography" is a German edition.
STARTER_GENRES = {
    "movie": ["action", "comedy", "horror", "animation", "science fiction", "romance", "thriller", "documentary"],
    "show": ["drama", "comedy", "crime", "anime", "sci-fi & fantasy"],
    "book": ["fantasy", "romance", "mystery", "science fiction", "self-help"],
    "music": ["pop", "rap", "rock", "r&b"],
}
# Ratings are on a different scale per source - TMDb 0-10, books 1-5 - and
# music has none, so each type gets its own floor or no floor at all.
STARTER_MIN_RATING = {"movie": 6.5, "show": 7.0, "book": 3.5}
# Where popularity is ranked together with rating. TMDb popularity is
# "trending now", so alone it offers this year's releases over Jaws and The
# Dark Knight; book ratings come from a handful of votes, so blending them in
# surfaces obscure titles instead.
STARTER_BLEND_RATING = {"movie", "show"}

# Knowledge-graph candidates added to the vector pool per request.
ENTITY_CANDIDATES = 150
# A genre of at least this many items is a topic, even if a title is called the same.
TOPIC_GENRE_ITEMS = 100
# A subject or series of this many comes before a little-known title of the same name.
SUBJECT_ITEMS = 5
# The best known title of that name still stands here at the latest, for whoever wants it.
NAMESAKE_PLACE = 5
# An artist named like a larger subject has to be better known than a title has.
ARTIST_SUBJECT_ITEMS = 20
ARTIST_KNOWN = 0.7

# Where the rest of a named story stands: under the exact title, above what
# is only like it. A film's own series is worth a little more than its wider world.
TITLE_SCORE = 1.30
STORY_SCORE = 1.15
STORY_SERIES_BONUS = 0.05
# Most of a page the rest of a title's story may take.
STORY_SHARE = 0.6
# A title that is also a subject ("zombie", "halloween") brings its series only
# when it is at least this well known.
STORY_KNOWN = 0.6

# Synopsis-only neighbours added to the pool per request (backend/plot_index.py).
PLOT_CANDIDATES = 150

# Most a user's category and content-type affinity may move an item, either way.
PREFERENCE_CAP = 0.15

# A one-word query used in more catalogue rows than this is a common word, not a name.
COMMON_WORD_ROWS = 500

# For a one-word creator query, what matching a whole name ("NOLAN") is worth over
# matching one word of a name ("Christopher Nolan"), in prominence units.
WHOLE_NAME_BONUS = 0.15
# The one person a word of a name most likely means, "rahman" A.R. Rahman, is worth as much
# when they have at least this many times the work of the next one.
CLEAR_LEAD = 2.0
# Words that lead to a name: "songs by anirudh", "movies starring tom hanks".
NAME_LINKS = {"by", "of", "with", "starring", "featuring", "feat", "ft", "directed", "written", "composed", "sung"}

# What "more like this" may return when no content type is asked for. Films and
# shows answer each other and books are often their source; music and products
# stay within their own type.
MEDIUM_FAMILY = {
    "movie": {"movie", "show", "book"},
    "show": {"show", "movie", "book"},
    "book": {"book", "movie", "show"},
    "music": {"music"},
    "health": {"health"},
    "industrial": {"industrial"},
    "finance": {"finance"},
}

# A word in the query that names a kind of item. One such word ("books about
# AI") restricts the search to that type; two different ones leave it open.
TYPE_WORDS = {
    "movie": "movie", "movies": "movie", "film": "movie", "films": "movie",
    "show": "show", "shows": "show", "series": "show", "tv": "show",
    "book": "book", "books": "book", "novel": "book", "novels": "book",
    "song": "music", "songs": "music", "music": "music", "track": "music", "tracks": "music",
}
# Words that may stand before "like" in "something like X" without changing it.
LIKE_FILLERS = {"something", "anything", "more", "stuff", "things", "other", "some", "any", "good", "great", "best"}
# In a sentence ("a drummer with an abusive music teacher") a type word asks for that type only
# where a request would have it: ending the search, or before one of these words...
ASKED_BEFORE = {"about", "after", "and", "based", "by", "featuring", "for", "from", "in", "like", "of", "on", "or", "set",
                "similar", "starring", "that", "to", "where", "which", "who", "whose", "with", "without"}
# ...and not as a thing in the story: "wins a quiz on tv", "writes a book", "a reality tv show".
NOT_ASKED_AFTER = {"on", "in", "into", "about", "of", "the", "this"}
OWNED = {"a", "an", "his", "her", "their", "my", "its"}
REQUEST_WORDS = {"a", "an", "the", "i", "me", "want", "need", "to", "watch", "read", "find", "give", "show", "recommend", "suggest",
                 "looking", "for", "what", "whats", "is", "was", "that", "this", "some", "any", "please", "good", "great", "best"}
SENTENCE_WORDS = 5
LISTENING_WORDS = {"album", "albums", "anthem", "ballad", "beat", "beats", "listen", "listening", "lyrics", "melodies", "melody",
                   "playlist", "remix", "tune", "tunes", "vibes"}
# Words that ask for quality or recency, not a topic: "best 90s movies" is a browse.
BROWSE_WORDS = {"the", "top", "popular", "famous", "classic", "classics", "a", "an",
                "old", "new", "newest", "latest", "recent", "released", "made", "hit", "hits"}
# "new movies" and "latest tamil songs" mean this year's and last year's.
NEW_WORDS = {"new", "newest", "latest", "recent"}
_INITIALS_APART = re.compile(r"(?<=\b[a-z]) (?=[a-z]\b)")
_LIKE_PATTERN = re.compile(r"^(?:(?P<before>.*?)\s+)?(?:like|similar to)\s+(?P<target>.+)$")


def _asks_for_type(words: list[str], place: int) -> bool:
    """Whether the type word at ``place`` says what is wanted, rather than being part of the story told."""
    if len(words) < SENTENCE_WORDS:
        return True
    first = place
    while first and words[first - 1] in TYPE_WORDS:   # "tv show"
        first -= 1
    before = words[:first]
    if all(word in REQUEST_WORDS for word in before):  # "i want a movie", "the book where"
        return True
    after = words[place + 1:]
    if after and after[0] not in ASKED_BEFORE and after[0] not in TYPE_WORDS:
        return False                                   # "music teacher"
    opening = next((n for n, word in enumerate(before) if word not in REQUEST_WORDS), len(before))
    near = before[max(opening, len(before) - 2):]      # what follows "i want to watch a"
    return bool(before) and before[-1] not in NOT_ASKED_AFTER and not OWNED & set(near)


def parse_query_intent(query: str) -> tuple[str | None, str | None]:
    """(content type the query asks for, title it asks for more of), either may be None.

    "books about artificial intelligence" -> ("book", None)
    "movies like inception"               -> ("movie", "inception")
    "similar to the dark knight"          -> (None, "the dark knight")
    "i like dogs"                         -> (None, None): "i" is not a type word.
    "young drummer with an abusive music teacher" -> (None, None): no song is asked for.
    """
    text = _tokenize_lookup_text(query)
    words = text.split()
    types = {TYPE_WORDS[word] for place, word in enumerate(words) if word in TYPE_WORDS and _asks_for_type(words, place)}
    intent = next(iter(types)) if len(types) == 1 else None

    target = None
    match = _LIKE_PATTERN.match(text)
    if match:
        before = (match.group("before") or "").split()
        if all(word in TYPE_WORDS or word in LIKE_FILLERS for word in before):
            target = match.group("target").strip() or None
    return intent, target


# Release-year phrases. A decade or a year with a preposition is unambiguous;
# a bare year before a type word ("1984 book") may be a title and is checked
# against the catalogue first.
_PREPOSITION = r"(?:(?:from|in|of|during)\s+)?(?:the\s+)?"
_DECADE_NUMBER = re.compile(rf"\b{_PREPOSITION}(?P<year>(?:19|20)?\d0)\s*['’]?\s*s\b")
_DECADE_WORD = re.compile(
    rf"\b{_PREPOSITION}(?P<word>twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b"
)
DECADE_WORDS = {"twenties": 1920, "thirties": 1930, "forties": 1940, "fifties": 1950,
                "sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990}
_YEAR = r"(?P<year>19\d{2}|20[0-2]\d)"
_YEAR_AFTER = re.compile(rf"\b(?P<op>since|after)\s+{_YEAR}\b")
_YEAR_BEFORE = re.compile(rf"\bbefore\s+{_YEAR}\b")
_YEAR_IN = re.compile(rf"\b(?:from|in|of|released in|made in)\s+{_YEAR}\b")
_TYPED = "|".join(sorted(TYPE_WORDS, key=len, reverse=True))
_YEAR_TYPED = re.compile(rf"\b{_YEAR}\s+(?=(?:{_TYPED})\b)")
_TYPED_YEAR = re.compile(rf"\b(?P<type>{_TYPED}|dramas?)\s+{_YEAR}\s*$")
LATEST_YEAR = 2100


def parse_year_range(query: str) -> tuple[tuple[int, int] | None, str, bool]:
    """(first year, last year) the query asks for, the query without that phrase, and
    whether the phrase was a bare year that might be a title instead.

    "90s movies"               -> ((1990, 1999), "movies", False)
    "sci-fi from the 1980s"    -> ((1980, 1989), "sci-fi", False)
    "songs from 2010"          -> ((2010, 2010), "songs", False)
    "tamil movies 2024"        -> ((2024, 2024), "tamil movies", False)
    "1984 book"                -> ((1984, 1984), "book", True)  - may be Orwell's 1984
    "2012"                     -> (None, "2012", False)         - a bare year is a title
    """
    text = str(query or "")
    lowered = text.lower()

    def cut(match: re.Match) -> str:
        return " ".join((lowered[: match.start()] + " " + lowered[match.end():]).split())

    match = _DECADE_NUMBER.search(lowered)
    if match:
        digits = match.group("year")
        start = int(digits) if len(digits) == 4 else (2000 + int(digits) if int(digits) <= 20 else 1900 + int(digits))
        return (start, start + 9), cut(match), False
    match = _DECADE_WORD.search(lowered)
    if match:
        start = DECADE_WORDS[match.group("word")]
        return (start, start + 9), cut(match), False
    match = _YEAR_AFTER.search(lowered)
    if match:
        year = int(match.group("year"))
        return (year + (match.group("op") == "after"), LATEST_YEAR), cut(match), False
    match = _YEAR_BEFORE.search(lowered)
    if match:
        return (0, int(match.group("year")) - 1), cut(match), False
    match = _YEAR_IN.search(lowered)
    if match:
        year = int(match.group("year"))
        return (year, year), cut(match), False
    match = _YEAR_TYPED.search(lowered)
    if match:
        year = int(match.group("year"))
        return (year, year), cut(match), True
    match = _TYPED_YEAR.search(lowered)
    if match:
        # "movie 2012" may be the film of that name; "movies 2012" is that year's.
        year = int(match.group("year"))
        singular = match.group("type") in TYPE_WORDS and match.group("type") + "s" in TYPE_WORDS
        return (year, year), " ".join(lowered[: match.start("year")].split()), singular
    return None, text, False


_SETTING_CUE = re.compile(r"\b(?:set|takes? place|taking place|growing up|grew up|living|lives|life)\s+(?:in|during)\b")
# A query with more topic words than this around a decade is describing a story.
SETTING_DESCRIPTION_WORDS = 4


def is_period_setting(query: str, without_years: str) -> bool:
    """Whether a decade or year in the query is when a story is set, not when it came out.

    "a movie set in the 80s" says so; "group of kids in the 80s search for their
    missing friend" is a plot description, and a period inside one is its setting.
    "sci-fi movies from the 80s" and "90s movies" are release filters.
    """
    if _SETTING_CUE.search(str(query or "").lower()):
        return True
    topic = [
        word for word in _tokenize_lookup_text(without_years).split()
        if word not in COVERAGE_IGNORE and word not in LIKE_FILLERS and word not in BROWSE_WORDS and len(word) > 1
    ]
    return len(topic) > SETTING_DESCRIPTION_WORDS


# Words the sentence encoder does not know, rewritten before encoding. "rom com"
# embedded close to Latin pop songs and budgeting software; "romantic comedy"
# lands on The Proposal and Love Actually.
EMBEDDING_REWRITES = (
    (re.compile(r"\brom[\s-]?coms?\b", re.IGNORECASE), "romantic comedy"),
    (re.compile(r"\bsci[\s-]?fi\b", re.IGNORECASE), "science fiction"),
    (re.compile(r"\bzom[\s-]?coms?\b", re.IGNORECASE), "zombie comedy"),
    (re.compile(r"\bdocos?\b", re.IGNORECASE), "documentary"),
    (re.compile(r"\banimes?\b", re.IGNORECASE), "anime japanese animation"),
)


def embedding_text(query: str) -> str:
    """The query as the sentence encoder should see it."""
    text = str(query or "")
    for pattern, replacement in EMBEDDING_REWRITES:
        text = pattern.sub(replacement, text)
    return text


def _is_product_brand(item: dict) -> bool:
    """A creator hit on an Amazon listing names a brand, not a person."""
    return str(item.get("source", "")).startswith("amazon")


class Only(NamedTuple):
    """What a query's wording limits its results to besides their type: "90s movies", "tamil songs"."""

    years: tuple[int, int] | None = None
    languages: tuple[str, ...] | None = None


def _meets(item: Any, only: Only | None) -> bool:
    if only is None:
        return True
    if only.languages is not None and str(item.get("language", "") or "") not in only.languages:
        return False
    if only.years is None:
        return True
    match = re.match(r"\s*(\d{4})", str(item.get("release_date", "") or ""))
    return bool(match) and only.years[0] <= int(match.group(1)) <= only.years[1]


def _same_work_key(item: Any) -> tuple[str, str, str, str]:
    """(type, title, first creator, year): two rows with the same key are copies of one work.

    Music ignores the year, since a single and its album release differ by
    months; a director's remake under the same title does not.
    """
    creators = _split_creators(item.get("creators", ""))
    content_type = str(item.get("content_type", ""))
    year = "" if content_type == "music" else str(item.get("release_date", "") or "")[:4]
    return (
        content_type,
        _tokenize_lookup_text(item.get("title", "")),
        _tokenize_lookup_text(creators[0]) if creators else "",
        year,
    )


def drop_duplicate_works(results: list[dict[str, Any]], seed: Any = None) -> list[dict[str, Any]]:
    """Keep the first of several copies of one work, and none of the seed's copies.

    Spotify lists a song once per release: "Shape of You" by Ed Sheeran is in
    the catalogue twice, so "more like Shape of You" returned Shape of You.
    A cover by another artist, or a film and its book, is a different work.
    """
    seen = {_same_work_key(seed)} if seed is not None else set()
    kept = []
    for item in results:
        key = _same_work_key(item)
        if not key[1] or key not in seen:
            kept.append(item)
            seen.add(key)
    return kept


@dataclass
class QdrantRecommender:
    catalog_path: Path = CATALOG_PATH
    embedding_index_path: Path = EMBEDDING_INDEX_PATH
    embedding_model: str = EMBEDDING_MODEL
    settings: Settings = get_settings()

    def __post_init__(self) -> None:
        self._assert_artifacts_exist()
        # low_memory=False is required, not cosmetic. The default reads the file in
        # chunks and types each chunk independently, so a run of rows whose
        # release_date is a bare year - the finance books are contiguous - comes
        # back as float64 and every "2010" becomes 2010.0. That reached the Qdrant
        # payload and 500'd every finance query on response validation.
        self.catalog = pd.read_csv(self.catalog_path, low_memory=False)
        self.embedding_index = pd.read_csv(self.embedding_index_path, low_memory=False)
        self.client = self._load_qdrant_client()
        self.model = self._load_model()
        self.graph_store = self._load_graph_store()
        self.ema_store = self._load_ema_store()
        self.purchase_links = PurchaseLinks.load(Path(self.settings.purchase_links_path))
        self.knowledge_graph = CatalogKnowledgeGraph(self.catalog, load_franchises(self.settings.franchise_links_path))
        self._validate_artifacts()

    def recommend(
        self,
        query: str,
        top_k: int = 10,
        content_type: str | None = None,
        user_id: str | None = None,
        audience: AudienceContext | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # "90s movies", "sci-fi from the 1980s": the years filter the results
        # and leave the query. Not when the query is a title ("That '70s Show")
        # or the bare year is one ("1984 book" is Orwell).
        years, without_years, bare_year = parse_year_range(query)
        if years is not None and is_period_setting(query, without_years):
            # "kids in the 80s search for their missing friend" is Stranger
            # Things (2016): the decade is when the story happens. Searched as
            # a release filter, the show could never be found.
            years = None
        if years is not None:
            year_type = parse_query_intent(without_years)[0]
            if self._has_exact_title(query):
                years = None
            elif bare_year and self._has_exact_title(str(years[0]), content_type or year_type):
                # "1984 book" names Orwell's novel: search that title, among books.
                query, content_type, years = str(years[0]), content_type or year_type, None
            else:
                query = without_years
        # "tamil movies", "sad hindi songs": the language filters in the same way.
        asked = self._language_asked(query, content_type)
        if asked is not None:
            query, content_type = asked.rest, content_type or asked.kind
        intent_type, like_target = parse_query_intent(query)
        if years is None and not self._content_words(query):
            words = set(_tokenize_lookup_text(query).split())
            if words & NEW_WORDS and (asked is not None or intent_type):
                years = (date.today().year - 1, LATEST_YEAR)
        only = None if years is None and asked is None else Only(years, asked.languages if asked else None)

        # "movies like Inception" asks for what resembles Inception, not for
        # titles containing the word. Searched as text it returned Inception
        # itself, then Blow-Up, Waist Deep and Attack of the Killer Tomatoes;
        # answered through the item-similarity path it returns Tenet,
        # Interstellar, Memento and The Prestige.
        if like_target:
            seed = self._find_title(like_target, preferred_type=content_type or intent_type)
            if seed is not None:
                results = self.recommend_from_item(
                    seed["global_id"],
                    top_k=top_k,
                    content_type=content_type or intent_type,
                    user_id=user_id,
                    audience=audience,
                    only=only,
                )
                for item in results:
                    item["similar_to"] = seed["title"]
                return results
            # No such title: "movies like dream manipulation" describes what
            # is wanted. Search that, in the type asked for; searching the whole
            # sentence served any popular film for "movies like asdfqwer".
            query = like_target
        elif asked is None:
            # The query names a title this viewer may not see ("The Godfather"
            # is 18+; a profile with no age stops at 13+). Searched as text, a
            # bare title carries no topic, so the page filled with popular
            # PG-13 films the profile liked: Inception, Michael, Batman Begins.
            # What the viewer can see that is most like the title answers better,
            # and the API says why the title itself is missing.
            # A genre is not such a title: "horror" went to the 18+ film
            # "#Horror", and every viewer without an age got Epic and Hackers.
            # Nor is a title from outside the chosen domain: "calculator" in
            # Finance is also a film, no finance item is like a film, and the
            # page came back empty.
            hidden, visible = self.hidden_titles(query, content_type, audience)
            if (
                hidden
                and not visible
                and str(hidden[0]["content_type"]) in audience.allowed_content_types
                and self._knowledge_graph().graph.genre_size(query) < TOPIC_GENRE_ITEMS
            ):
                results = self.recommend_from_item(
                    str(hidden[0]["global_id"]),
                    top_k=top_k,
                    content_type=content_type,
                    user_id=user_id,
                    audience=audience,
                    only=only,
                )
                for item in results:
                    item["similar_to"] = str(hidden[0]["title"])
                return results

        if only is not None and not self._content_words(query):
            # "90s movies" and "tamil songs" name no topic: the best known of them.
            likes, dislikes = self._tastes(user_id)
            bought = self._bought_close(likes, dislikes)
            results = self._browse(content_type or intent_type, audience, only, max(top_k * 3, top_k), bought)
            if not results and asked is not None and set(_tokenize_lookup_text(query).split()) & NEW_WORDS:
                # A language with nothing from this year or last: its best known.
                results = self._browse(content_type or intent_type, audience, only._replace(years=None), max(top_k * 3, top_k), bought)
            results = self._personalize_results(results, len(results), user_id)
            results = self._graph_rerank(results, user_id)
            results = self._ema_rerank(results, user_id)
            results = self._knowledge_graph_rerank(query, results, user_id, likes=likes)
            results = self._purchase_rerank(results, bought, likes)
            return drop_duplicate_works(results)[:top_k]

        name, alone = self._name_beside_type(query) if intent_type else ("", False)
        if name:
            content_type = content_type or intent_type
            query = name if alone else query

        # Retrieval is hybrid. Names and titles are found directly - a pure
        # vector search cannot find a title: "F1" embeds to a vector with
        # essentially no intent in it, so its nearest neighbours were a Punjabi
        # song and an aromatherapy necklace while the film sat in the catalogue.
        # A query that is a name or a title is navigational, so those hits sit
        # above everything else; topical matches compete on relevance below.
        named_most = top_k if alone else min(5, top_k)
        person_results = self._search_person_matches(
            name or query,
            top_k=named_most if only is None else len(self.catalog),  # what is asked for may be far down
            content_type=content_type,
            audience=audience,
        )
        lexical_results = self._search_lexical_matches(
            query,
            top_k=max(3, top_k // 2),
            content_type=content_type,
            audience=audience,
        )
        # A creator hit and a title hit can be the same row; the creator match is
        # the more specific claim, so it wins.
        person_ids = {item["global_id"] for item in person_results if _meets(item, only)}
        lexical_results = [
            item for item in lexical_results if item["global_id"] not in person_ids
        ]

        names_a_title = any(int(item.get("match_tier", 9)) <= 1 for item in lexical_results)
        if names_a_title:
            # The query is a title. "interstellar" is a film; an electronics brand
            # of that name is not what was asked for, and neither is a stranger
            # whose name merely contains "batman".
            person_results = [
                item
                for item in person_results
                if not _is_product_brand(item) and int(item.get("match_tier", 0)) == 0
            ]
        query_words = _tokenize_lookup_text(query).split()
        if len(query_words) == 1 and self._query_vocabulary().rows.get(query_words[0], 0) > COMMON_WORD_ROWS:
            # A single common word is not a name. "love" is in 6,670 rows, so
            # "Love and Rockets" and "Love Harder" matched it as creators and
            # took the page; "nolan" is in 14 and still finds Christopher Nolan.
            person_results = [item for item in person_results if int(item.get("match_tier", 0)) == 0]
        if not name and person_results and self._names_a_subject(query, ARTIST_SUBJECT_ITEMS):
            # "queen" is the band. "cricket" is the game, not a rapper few know by that name.
            known = self._prominence_by_id()
            if max(known.get(str(item["global_id"]), 0.0) for item in person_results) < ARTIST_KNOWN:
                person_results = [item for item in person_results if _is_product_brand(item)]
        if content_type is None and intent_type and not names_a_title:
            # "books about artificial intelligence" wants books. A query that is
            # itself a title ("Scary Movie", "The Book Thief") keeps every type.
            content_type = intent_type
            person_results = [item for item in person_results if item.get("content_type") == intent_type]
            lexical_results = [item for item in lexical_results if item.get("content_type") == intent_type]
        person_results = [item for item in person_results if _meets(item, only)][:named_most]
        lexical_results = [item for item in lexical_results if _meets(item, only)]

        weights = self._weights()
        prominence = self._prominence_by_id()
        # The other parts of the story the query names. By text alone "A Knight of
        # the Seven Kingdoms" reached Kingdom of Heaven and The Lord of the Rings
        # first, and Game of Thrones, the story it belongs to, came 14th.
        story = self._same_story_items(query, content_type, audience, top_k, only)
        story_ids = {str(item["global_id"]) for item in story}
        # Only an exact title is navigational. A title that merely starts with or
        # contains the query competes on relevance: "time travel" put the Cars
        # short "Time Travel Mater" first, ahead of every time-travel film.
        navigational = person_results + [
            item for item in lexical_results if int(item.get("match_tier", 0)) == 0
        ]
        named_ids = {str(item["global_id"]) for item in navigational}
        navigational += [item for item in story if str(item["global_id"]) not in named_ids]
        topical = [item for item in lexical_results if int(item.get("match_tier", 0)) >= 1]
        for item in navigational:
            popularity = prominence.get(str(item["global_id"]), 0.0)
            item["match_score"] = float(item["score"])
            item["semantic_score"] = None
            item["popularity_score"] = round(popularity, 6)
            item["score"] = float(item["score"]) + weights["popularity"] * popularity
        navigational.sort(key=lambda item: item["score"], reverse=True)
        nav_ids = {str(item["global_id"]) for item in navigational}

        likes, dislikes = self._tastes(user_id)
        bought = self._bought_close(likes, dislikes)
        if any(item.get("match_kind") == "title" for item in navigational):
            bought = {}  # a title was typed in: nothing other people bought belongs above it
        elif navigational:
            bought = {gid: score for gid, score in bought.items() if gid in nav_ids}  # only among that person's work
        elif bought:
            # "Criminals books" wants criminals. Readers of the same books bought other good ones
            # too, and lifting those put seven books on the page that have none. And as with the
            # graph's liked items, a described plot leaves less to taste than "thriller movies".
            graph = self._knowledge_graph().graph
            share, on_topic = graph.query_coverage(query), graph.carrying(query, bought) or set()
            bought = {gid: share * score for gid, score in bought.items() if gid in on_topic and share > 0}

        search_k = max(top_k * 3, top_k + len(nav_ids))
        pool: list[dict[str, Any]] = []
        query_vector = None
        if self._query_vocabulary().has_known_word(_tokenize_lookup_text(query).split()):
            query_vector = self.model.encode(
                [self._query_instruction() + embedding_text(query)],
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)[0]
            # A wide pool, not just the page: Inception sits 3,151st by raw
            # cosine for "mind bending sci-fi thriller", behind titles whose
            # names echo the words. Only a pool this deep lets the reranker see it.
            pool_size = max(weights["pool"], search_k)
            pool = self._search_vector(query_vector, pool_size, content_type, audience, only)
            pool = [item for item in pool if str(item["global_id"]) not in nav_ids and _meets(item, only)]
        # else: not one word of the query appears anywhere in the catalogue, so
        # its nearest vectors are arbitrary and would be served as if they
        # answered it - see backend/query_vocabulary.py. Creator and title
        # matches found above still stand.

        if query_vector is not None:
            seen = nav_ids | {str(item["global_id"]) for item in pool}
            extra = [item for item in topical if str(item["global_id"]) not in seen]
            seen |= {str(item["global_id"]) for item in extra}
            # Items carrying an entity the query names ("time travel", "heist",
            # "zombie apocalypse") however their synopsis is worded.
            extra += [
                item
                for item in self._entity_candidate_items(
                    query, content_type, audience, weights["entity_pool"], only=only, bought=bought
                )
                if str(item["global_id"]) not in seen
            ]
            seen |= {str(item["global_id"]) for item in extra}
            # Films, shows and books whose synopsis alone reads like the query
            # ("man relives the same day over and over" -> Groundhog Day).
            extra += [
                item
                for item in self._plot_candidate_items(query_vector, content_type, audience, weights["plot_pool"], only)
                if str(item["global_id"]) not in seen
            ]
            cosines = self._cosines(query_vector, [str(item["global_id"]) for item in extra])
            for item in extra:
                item["score"] = cosines.get(str(item["global_id"]), 0.0)
            pool += extra
            # Relevance is the closer of the two views of an item: the full
            # text, or the synopsis alone where there is one.
            plot = self._plot_index()
            if plot is not None:
                synopsis = plot.cosines(query_vector, [str(item["global_id"]) for item in pool])
                for item in pool:
                    plot_cosine = synopsis.get(str(item["global_id"]))
                    if plot_cosine is not None and plot_cosine > float(item.get("score", 0.0) or 0.0):
                        item["score"] = plot_cosine
        else:
            pool = [item for item in topical if str(item["global_id"]) not in nav_ids]
            for item in pool:
                item["score"] = 0.0

        if content_type is None and asked is None and self._tells_a_story(query):
            # All that is known of a song is its title, artist and genre, so a sentence only ever
            # meets its title: "Attention" led for "new girl at school joins the popular clique".
            linked = self._knowledge_graph().graph.carrying(query, [str(item["global_id"]) for item in pool]) or set()
            pool = [item for item in pool if item.get("content_type") != "music" or str(item["global_id"]) in linked]

        # The cut has to know what the user likes. Without it, a page's worth of
        # candidates was fixed first and taste could only reorder those: the item
        # a user went on to buy was often gone before their likes were read.
        knowledge = self._knowledge_graph()
        graph_weight, path_share = knowledge.weighing(query, likes, weights["kg"], weights["kg_liked"])
        graph_scores = knowledge.graph.quick_scores(
            query, [str(item["global_id"]) for item in pool], seed_ids=likes, path_share=path_share
        )
        taste = {gid: graph_weight * score for gid, score in graph_scores.items()}
        for gid, score in bought.items():
            taste[gid] = taste.get(gid, 0.0) + weights["purchase"] * score
        ranked = self._rank_candidates(pool, keep=search_k, prominence=prominence, extra=taste)
        results = navigational + ranked
        results = self._personalize_results(results, search_k, user_id)
        results = self._graph_rerank(results, user_id)
        results = self._ema_rerank(results, user_id)
        results = self._knowledge_graph_rerank(query, results, user_id, likes=likes)
        results = self._purchase_rerank(results, bought, likes)
        for item in results:
            if str(item["global_id"]) in story_ids:
                item.update(item.pop("story_link", {}))
        if story and names_a_title:
            # Taste may reorder the story, but not put any of it above the title typed in.
            typed = [item for item in results if item.get("match_kind") == "title" and item.get("match_tier") == 0]
            first = next((n for n, item in enumerate(results) if item.get("match_kind") == "franchise"), 0)
            late = [item for item in typed[:1] if results.index(item) > first]
            for item in late:
                results.remove(item)
                results.insert(first, item)
        return self._with_namesake(query, drop_duplicate_works(results), content_type, audience, only)[:top_k]

    def _with_namesake(
        self,
        query: str,
        results: list[dict[str, Any]],
        content_type: str | None,
        audience: AudienceContext | None,
        only: Only | None,
    ) -> list[dict[str, Any]]:
        """The results with a title called exactly ``query`` on the first page, where a subject came before it."""
        tokens = _tokenize_lookup_text(query)
        if not tokens or "title" not in self.catalog.columns:
            return results
        called = self._titles_called(tokens)
        if not called.any() or self._title_matches(tokens).any():
            return results
        rows = np.flatnonzero(called)
        rows = rows[np.argsort(-self._prominence_array()[rows], kind="stable")]
        ids = self.catalog["global_id"].iloc[rows].astype(str).tolist()
        found = [item for item in self._catalog_items(ids, content_type, audience, len(ids)) if _meets(item, only)]
        if not found:
            return results
        place = next((n for n, item in enumerate(results) if item["global_id"] == found[0]["global_id"]), len(results))
        if place < NAMESAKE_PLACE:
            return results
        above = results[: NAMESAKE_PLACE - 1]
        namesake = results[place] if place < len(results) else found[0] | {"semantic_score": None}
        namesake |= {"score": above[-1]["score"] if above else TITLE_SCORE, "match_kind": "title", "match_tier": 0}
        return above + [namesake] + [item for item in results[NAMESAKE_PLACE - 1:] if item is not namesake]

    def _same_story_items(
        self,
        query: str,
        content_type: str | None,
        audience: AudienceContext | None,
        top_k: int,
        only: Only | None = None,
    ) -> list[dict[str, Any]]:
        """Items of the franchise a query names, by its own name ("marvel") or by one of its titles.

        A title's own series comes first (Iron Man 2 for "iron man"), then the wider world it is
        set in, each by how well known the item is. After a title they fill at most
        ``STORY_SHARE`` of the page, so there is room for what is merely like it; a franchise
        searched by name may fill all of it.
        """
        graph = self._knowledge_graph().graph
        named = graph.franchises_named(query) or graph.franchises_named(" ".join(self._content_words(query)))
        title = self._find_title(query)
        if title is not None and (title["match_tier"] != 0 or title["content_type"] not in MEDIUM_FAMILY):
            title = None
        seed_id = title["global_id"] if title else ""
        prominence = self._prominence_by_id()
        if self._is_subject(query) and prominence.get(seed_id, 0.0) < STORY_KNOWN:
            # "zombie" is a subject and "fate" an everyday word. That an obscure film
            # or an anime series goes by it does not make its sequels the answer.
            return []
        own = graph.franchises_of(seed_id)
        # "The Lord of the Rings" is a book of Middle-earth and the name of three films:
        # what goes by the searched name counts as the title's own series.
        series = set(named) | set(own[:1])
        franchises = sorted(series, key=lambda entity: graph.degree[entity]) + [entity for entity in own if entity not in series]
        members = graph.franchise_members(franchises)
        if seed_id:
            members.pop(graph.item_index[seed_id], None)
        if not members:
            return []

        franchise_of = {str(graph.item_ids[row]): entity for row, entity in members.items()}
        points = {
            gid: STORY_SCORE + (STORY_SERIES_BONUS if entity in series else 0.0)
            for gid, entity in franchise_of.items()
        }
        popularity = self._weights()["popularity"]
        ordered = sorted(points, key=lambda gid: -(points[gid] + popularity * prominence.get(gid, 0.0)))
        items = [item for item in self._catalog_items(ordered, content_type, audience, len(ordered)) if _meets(item, only)]
        items = drop_duplicate_works(items, seed=self.catalog.iloc[self._catalog_position()[seed_id]] if seed_id else None)
        items = items[: top_k if named and not title else math.ceil(top_k * STORY_SHARE)]
        # The title itself was asked for, so however famous the rest is, it stays just below.
        ceiling = TITLE_SCORE + popularity * prominence.get(seed_id, 0.0) if title else math.inf
        for place, item in enumerate(items, 1):
            gid = str(item["global_id"])
            name = re.sub(r" (?:Collection|universe)$", "", str(graph.entity_names[franchise_of[gid]]))
            path = [{"node": str(item["title"]), "type": "item"}, {"edge": "PART_OF"}]
            text = f"Part of {name}"
            if title:
                path += [{"node": name, "type": "franchise"}, {"edge": "PART_OF"},
                         {"node": title["title"], "type": "item", "selected": True}]
                text += f", like {title['title']}"
            else:
                path += [{"node": name, "type": "franchise", "in_query": True}]
            item["story_link"] = {"kg_path": path, "kg_explanation": text}
            known = popularity * prominence.get(gid, 0.0)
            item["score"] = min(points[gid] + known, ceiling - 0.04 - 0.01 * place) - known
            item["match_kind"] = "franchise"
            item["match_tier"] = 1
        return items

    def recommend_from_item(
        self,
        global_id: str,
        top_k: int = 10,
        content_type: str | None = None,
        user_id: str | None = None,
        audience: AudienceContext | None = None,
        only: Only | None = None,
        close_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Items most like ``global_id``.

        ``close_only`` drops candidates with no knowledge-graph link to the seed
        whose cosine is below ``SIMILAR_MIN_COSINE``, and may return fewer than
        ``top_k`` or none. The "Find similar" drawer sets it when the viewer picks
        a type, where the nearest ten of that type can all be unrelated.
        """
        if not global_id.strip():
            raise ValueError("global_id cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        catalog_matches = self.catalog[self.catalog["global_id"] == global_id]
        if catalog_matches.empty:
            raise ValueError(f"Unknown global_id: {global_id}")
        seed = catalog_matches.iloc[0]

        weights = self._weights()
        prominence = self._prominence_by_id()
        vector = self._item_vector(global_id, str(seed.get("embedding_text", "")))
        search_k = max(top_k * 3, top_k + 1)

        # Two candidate sources. Text neighbours alone are dominated by the
        # title: "Titanic" returned the Titanic miniseries, Titanic II and
        # Titanic 666. Knowledge-graph neighbours share the director, cast,
        # franchise and keywords, which is what "more like this" means.
        pool = self._search_vector(vector, max(weights["pool"], search_k), content_type, audience, only)
        pool = [item for item in pool if item["global_id"] != global_id]
        seen = {global_id} | {str(item["global_id"]) for item in pool}
        neighbours = [
            item
            for item in self._similar_candidate_items(global_id, content_type, audience, weights["entity_pool"])
            if str(item["global_id"]) not in seen
        ]
        cosines = self._cosines(vector, [str(item["global_id"]) for item in neighbours])
        for item in neighbours:
            item["score"] = cosines.get(str(item["global_id"]), 0.0)
        pool += neighbours

        if content_type is None:
            # Films and shows answer each other, and books are often their
            # source; a song or a lighter is not "more like" a film.
            family = MEDIUM_FAMILY.get(str(seed.get("content_type", "")))
            if family:
                pool = [item for item in pool if str(item.get("content_type", "")) in family]
        pool = [item for item in pool if _meets(item, only)]
        # Another copy of the seed (a song's single and album release) is not "more like" it.
        pool = drop_duplicate_works(pool, seed=seed)

        graph = self._knowledge_graph().graph
        paths = graph.score("", [str(item["global_id"]) for item in pool], seed_ids=[global_id], seed_role="selected")
        if close_only:
            # Asked for songs like Inception, the nearest ten songs by text were
            # Lucid Dream, Cinderella and Simulation Swarm: the closest of a type,
            # not close. Keep what the graph can explain or what reads close;
            # an empty list says more than a padded one.
            floor = weights["similar_floor"]
            pool = [
                item
                for item in pool
                if (paths.get(str(item["global_id"])) or {}).get("kg_explanation")
                or float(item.get("score") or 0.0) >= floor
            ]
        ranked = self._rank_candidates(
            pool,
            keep=search_k,
            prominence=prominence,
            extra={gid: weights["kg_similar"] * hit["kg_score"] for gid, hit in paths.items()},
        )
        results = self._personalize_results(ranked, search_k, user_id)
        results = self._graph_rerank(results, user_id)
        results = self._ema_rerank(results, user_id)
        results = self._knowledge_graph_rerank(
            "",
            results,
            user_id,
            seed_ids=[global_id],
            seed_role="selected",
            kg_weight=weights["kg_similar"],
        )
        for item in results:
            # The client multiplies kg_score by its default weight; this path weighs it more.
            item["signal_weights"] = {"kg": weights["kg_similar"]}
        return results[:top_k]

    # ------------------------------------------------- titles the viewer can't see
    def eligible_mask(self, audience: AudienceContext) -> np.ndarray:
        """Per catalogue row, whether this viewer may see it: ``is_eligible`` for the whole catalogue at once.

        Autocomplete runs on every keystroke, so the per-row ages and risk tiers
        are worked out once and each request is three array comparisons.
        """
        cached = getattr(self, "_eligibility_columns", None)
        if cached is None or len(cached[0]) != len(self.catalog):
            rows = self.catalog.to_dict("records")
            registry = audience.registry
            cached = (
                np.array([item_min_age(row, registry) for row in rows], dtype=np.int32),
                np.array([item_risk_tier(row, registry) for row in rows], dtype=np.int32),
                self.catalog["content_type"].fillna("").astype(str).str.strip().str.lower().to_numpy(),
            )
            self._eligibility_columns = cached
        min_age, risk_tier, content_types = cached
        mask = (min_age <= audience.effective_age) & (risk_tier <= audience.max_risk_tier)
        if audience.domain is not None:
            mask &= np.isin(content_types, list(audience.allowed_content_types))
        return mask

    def hidden_titles(
        self,
        query: str,
        content_type: str | None,
        audience: AudienceContext | None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Items titled exactly ``query`` that the audience filter withholds (those of the chosen
        domain first, then most established first), and whether any item with that exact title is
        still visible."""
        if audience is None or "title" not in getattr(self, "catalog", pd.DataFrame()).columns:
            return [], True
        tokens = _tokenize_lookup_text(query)
        if not tokens:
            return [], True
        mask = self._title_matches(tokens)
        normalized_type = normalize_content_type(content_type)
        if normalized_type is not None:
            mask &= self.catalog["content_type"] == normalized_type
        if not mask.any():
            return [], True
        items = [
            {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
            for row in self.catalog[mask].to_dict("records")
        ]
        hidden = [item for item in items if not is_eligible(item, audience)]
        prominence = self._prominence_by_id()
        in_domain = audience.allowed_content_types
        hidden.sort(
            key=lambda item: (item["content_type"] not in in_domain, -prominence.get(str(item["global_id"]), 0.0))
        )
        return hidden, len(hidden) < len(items)

    def hidden_title_notice(
        self,
        query: str,
        content_type: str | None,
        audience: AudienceContext | None,
        results: list[dict[str, Any]] | None = None,
    ) -> str | None:
        """One sentence for the UI when the title searched for exists but this viewer may not see it."""
        hidden, _ = self.hidden_titles(query, content_type, audience)
        if not hidden or audience is None:
            return None
        first = hidden[0]
        minimum = item_min_age(first, audience.registry)
        kinds = {str(item.get("content_type", "")) for item in hidden}
        label = str(first.get("content_type", "")) if len(hidden) == 1 else (
            f"{len(hidden)} {next(iter(kinds))}s" if len(kinds) == 1 else f"{len(hidden)} items"
        )
        reason = explain_ineligibility(first, audience) or ""
        if reason.startswith("content type"):
            why = "it is outside the selected domain"
        elif reason.startswith("risk tier"):
            why = "it is above the risk level allowed here"
        elif audience.safe_mode:
            why = f"safe mode is on, so results stop at {audience.effective_age}+"
        elif audience.age is None:
            why = f"no age is set for this profile, so results stop at {audience.effective_age}+. Set an age in Filters to see it"
        else:
            why = f"this profile's age is {audience.age}"
        similar = bool(results) and str(results[0].get("similar_to") or "") == str(first.get("title", ""))
        tail = " Showing similar titles you can see." if similar else ""
        return f"“{first.get('title')}” ({label}, {minimum}+) is hidden: {why}.{tail}"

    # ------------------------------------------------------- ranking helpers
    def _query_instruction(self) -> str:
        """Prefix for a search query (BGE's retrieval instruction); items are encoded without one."""
        settings = getattr(self, "settings", None)
        return query_instruction(settings) if settings is not None else ""

    def _weights(self) -> dict[str, float]:
        settings = getattr(self, "settings", None)
        return {
            "kg": float(getattr(settings, "kg_weight", 0.2)),
            "kg_similar": float(getattr(settings, "kg_similar_weight", 0.8)),
            "kg_liked": float(getattr(settings, "kg_liked_weight", 0.3)),
            "purchase": float(getattr(settings, "purchase_weight", 0.45)),
            "popularity": float(getattr(settings, "popularity_weight", 0.3)),
            "similar_floor": float(getattr(settings, "similar_min_cosine", 0.63)),
            "pool": int(getattr(settings, "candidate_pool", 300)),
            "entity_pool": ENTITY_CANDIDATES,
            "plot_pool": PLOT_CANDIDATES,
        }

    def _rank_candidates(
        self,
        pool: list[dict[str, Any]],
        keep: int,
        prominence: dict[str, float],
        extra: dict[str, float],
    ) -> list[dict[str, Any]]:
        """Score each candidate cosine + popularity, order by that plus ``extra``, keep the best.

        ``extra`` is what the final reranks will add (knowledge graph, purchases), so
        the pool is cut in the same order the page will be ranked in.
        """
        popularity_weight = self._weights()["popularity"]
        for item in pool:
            cosine = float(item.get("score", 0.0) or 0.0)
            popularity = prominence.get(str(item["global_id"]), 0.0)
            item["semantic_score"] = round(cosine, 6)
            item["popularity_score"] = round(popularity, 6)
            item["score"] = cosine + popularity_weight * popularity
        pool.sort(
            key=lambda item: item["score"] + extra.get(str(item["global_id"]), 0.0),
            reverse=True,
        )
        return pool[:keep]

    def _prominence_array(self) -> np.ndarray:
        """Prominence per catalogue row (see backend/prominence.py), built once."""
        cached = getattr(self, "_prominence_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached
        settings = getattr(self, "settings", None)
        exports = {}
        if settings is not None:
            exports = {
                "movies": Path(getattr(settings, "tmdb_movies_path", "")),
                "shows": Path(getattr(settings, "tmdb_shows_path", "")),
            }
        values = compute_prominence(self.catalog.reset_index(drop=True), exports)
        self._prominence_cache = values
        return values

    def _standing(self, bought: dict[str, float] | None) -> np.ndarray:
        """Per catalogue row, what its prominence adds to a score, and with ``bought`` the purchases too."""
        weights = self._weights()
        standing = self._prominence_array() * weights["popularity"]
        if bought:
            positions = self._catalog_position()
            known = [(positions[gid], score) for gid, score in bought.items() if gid in positions]
            if known:
                rows, scores = zip(*known)
                standing[list(rows)] += weights["purchase"] * np.array(scores)
        return standing

    def _prominence_by_id(self) -> dict[str, float]:
        cached = getattr(self, "_prominence_ids_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached
        values = self._prominence_array()
        cached = dict(zip(self.catalog["global_id"].astype(str), values.tolist())) if len(self.catalog) else {}
        self._prominence_ids_cache = cached
        return cached

    def _catalog_position(self) -> dict[str, int]:
        cached = getattr(self, "_catalog_position_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached
        cached = {gid: pos for pos, gid in enumerate(self.catalog["global_id"].astype(str))} if len(self.catalog) else {}
        self._catalog_position_cache = cached
        return cached

    def _knowledge_graph(self) -> CatalogKnowledgeGraph:
        if not hasattr(self, "knowledge_graph"):
            self.knowledge_graph = CatalogKnowledgeGraph(self.catalog)
        return self.knowledge_graph

    def _catalog_items(
        self,
        global_ids: list[str],
        content_type: str | None,
        audience: AudienceContext | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Catalogue rows as result items, through the same eligibility gate as Qdrant."""
        normalized_content_type = normalize_content_type(content_type)
        positions = self._catalog_position()
        items: list[dict[str, Any]] = []
        for gid in global_ids:
            position = positions.get(gid)
            if position is None:
                continue
            row = self.catalog.iloc[position]
            item = {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
            if normalized_content_type is not None and item.get("content_type") != normalized_content_type:
                continue
            # These rows bypass Qdrant, so the eligibility rule is applied here.
            if audience is not None and not is_eligible(item, audience):
                continue
            items.append(item)
            if len(items) >= limit:
                break
        return items

    def _entity_candidate_items(
        self,
        query: str,
        content_type: str | None,
        audience: AudienceContext | None,
        limit: int,
        only: Only | None = None,
        bought: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        graph = self._knowledge_graph().graph
        bonus = self._standing(bought)
        allowed = self._only_mask(only) if only is not None else None
        if allowed is not None and len(allowed) != len(graph.item_ids):
            allowed = None
        pairs = graph.entity_candidates(query, limit * 4, bonus=bonus, allowed=allowed)
        return self._catalog_items([gid for gid, _ in pairs], content_type, audience, limit)

    def _plot_index(self) -> PlotIndex | None:
        """Synopsis vectors, loaded on first use; None when they have not been built."""
        if not hasattr(self, "_plot_index_cache"):
            settings = getattr(self, "settings", None)
            index = None
            if settings is not None and getattr(settings, "plot_embeddings_path", None):
                try:
                    index = PlotIndex.load(
                        Path(settings.plot_embeddings_path), Path(settings.plot_embedding_index_path)
                    )
                except (OSError, ValueError, KeyError) as exc:
                    print(f"Plot index not loaded: {exc}", file=sys.stderr)
                    index = None
            self._plot_index_cache = index
        return self._plot_index_cache

    def _plot_candidate_items(
        self,
        query_vector: np.ndarray,
        content_type: str | None,
        audience: AudienceContext | None,
        limit: int,
        only: Only | None = None,
    ) -> list[dict[str, Any]]:
        plot = self._plot_index()
        if plot is None or limit <= 0:
            return []
        rows = self._catalog_rows_of("plot", plot.global_ids)
        allowed = None
        if only is not None or normalize_content_type(content_type) is not None:
            allowed = self._row_filter(rows, content_type, only)
        # Chosen in the order the page is ranked in. A half-remembered story is rarely close to
        # the synopsis: Interstellar is 14,467th for "dad leaves his daughter to find a new
        # planet", so among the closest 100 alone it never met the prominence that lifts it.
        standing = np.where(rows >= 0, self._standing(None)[np.maximum(rows, 0)], 0.0)
        pairs = plot.search(query_vector, limit * 2, allowed=allowed, bonus=standing.astype(np.float32))
        return self._catalog_items([gid for gid, _ in pairs], content_type, audience, limit)

    def _release_years(self) -> np.ndarray:
        """Release year per catalogue row, 0 when unknown, built once."""
        cached = getattr(self, "_release_years_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached
        dates = self.catalog.get("release_date", pd.Series("", index=self.catalog.index)).astype(str)
        years = pd.to_numeric(dates.str.extract(r"^\s*(\d{4})", expand=False), errors="coerce").fillna(0)
        cached = years.astype(np.int32).to_numpy()
        self._release_years_cache = cached
        return cached

    def _languages(self) -> pd.Series:
        """Language code per catalogue row, "" when unknown, built once."""
        cached = getattr(self, "_languages_cache", None)
        if cached is None or len(cached) != len(self.catalog):
            codes = self.catalog.get("language", pd.Series("", index=self.catalog.index)).fillna("").astype(str)
            cached = self._languages_cache = codes.astype("category")
        return cached

    def _only_mask(self, only: Only) -> np.ndarray:
        """Per catalogue row, whether it meets what the query limits its results to."""
        mask = np.ones(len(self.catalog), dtype=bool)
        if only.years is not None:
            released = self._release_years()
            mask &= (released >= only.years[0]) & (released <= only.years[1])
        if only.languages is not None:
            mask &= self._languages().isin(only.languages).to_numpy()
        return mask

    def _language_asked(self, query: str, content_type: str | None) -> LanguageRequest | None:
        """The language a query filters by, or None when it names none the catalogue has or is a title.

        "indian" is a film of 1996 that few know and "spanish movie" a parody: only a
        well-known title of that name is taken for one.
        """
        graph = self._knowledge_graph().graph
        words = _tokenize_lookup_text(query).split()
        asked = parse_language(words, TYPE_WORDS, graph.topic_size)
        if asked is None:
            return None
        title = self._find_title(query)
        if title is not None and title["match_tier"] == 0:
            if self._prominence_by_id().get(title["global_id"], 0.0) >= STORY_KNOWN:
                return None
        rows = self._only_mask(Only(languages=asked.languages))
        kind = normalize_content_type(content_type or asked.kind)
        if kind is not None:
            rows &= self.catalog["content_type"].eq(kind).to_numpy()
        return asked if rows.any() else None

    def _catalog_rows_of(self, name: str, global_ids: np.ndarray) -> np.ndarray:
        """Catalogue row of each id in another index (-1 when absent), cached per index."""
        caches = self.__dict__.setdefault("_catalog_rows_cache", {})
        cached = caches.get(name)
        if cached is not None and len(cached) == len(global_ids):
            return cached
        positions = self._catalog_position()
        cached = np.array([positions.get(str(gid), -1) for gid in global_ids], dtype=np.int64)
        caches[name] = cached
        return cached

    def _row_filter(
        self,
        catalog_rows: np.ndarray,
        content_type: str | None,
        only: Only | None,
    ) -> np.ndarray:
        """Per entry of another index: in the catalogue, of ``content_type``, and what ``only`` asks for."""
        known = catalog_rows >= 0
        allowed = known.copy()
        if only is not None:
            allowed[known] &= self._only_mask(only)[catalog_rows[known]]
        normalized_type = normalize_content_type(content_type)
        if normalized_type is not None:
            types = self.catalog["content_type"].astype(str).to_numpy()
            allowed[known] &= types[catalog_rows[known]] == normalized_type
        return allowed

    def _title_matches(self, tokens: str) -> pd.Series:
        """Per catalogue row, whether a search for ``tokens`` asks for this title.

        A little-known title does not answer for a subject or a series of the same name:
        "marvel" is Iron Man before it is a film of 1969 called Marvel.
        """
        called = self._titles_called(tokens)
        if called.any() and self._names_a_subject(tokens):
            called = called & (self._prominence_array() >= STORY_KNOWN)
        return pd.Series(called, index=self.catalog.index)

    def _names_a_subject(self, text: str, items: int = SUBJECT_ITEMS) -> bool:
        """Whether at least ``items`` titles belong to a genre, plot keyword or series of this name."""
        return self._knowledge_graph().graph.topic_size(text, ("genre", "keyword", "franchise")) >= items

    def _titles_called(self, tokens: str) -> np.ndarray:
        """Per catalogue row, whether ``tokens`` is its title, with or without a leading article,
        or its title in the language it was made in ("la casa de papel" is Money Heist).

        "odyssey" means The Odyssey: compared letter by letter it only matched two
        songs, which took the top of the page. A word that is also a subject ("heist",
        "wedding") reaches just the well-known titles this way, not every film called
        The Wedding.
        """
        titles = self._row_text("title")
        exact = titles.holding(f" {tokens} ").alone
        named = self._row_text("original").holding(f" {tokens} ").alone
        for article in ("the", "a", "an"):
            named |= titles.holding(f" {article} {tokens} ").alone
        named &= ~exact
        if named.any() and self._is_subject(tokens):
            named &= self._prominence_array() >= STORY_KNOWN
        return exact | named

    def _row_text(self, name: str) -> RowText:
        """One of the lookup haystacks as a single text to search, built once."""
        caches = self.__dict__.setdefault("_row_text_cache", {})
        cached = caches.get(name)
        if cached is None or len(cached) != len(self.catalog):
            rows = {"title": self._title_haystack, "original": self._original_titles, "creator": self._creator_haystack,
                    "keyword": self._keyword_haystack, "fulltext": self._fulltext_haystack}[name]
            cached = caches[name] = RowText(rows())
        return cached

    def _is_subject(self, text: str) -> bool:
        """Whether a query is an everyday word or a topic, so that a title of the same name proves little."""
        words = _tokenize_lookup_text(text).split()
        if len(words) == 1 and self._query_vocabulary().rows.get(words[0], 0) > COMMON_WORD_ROWS:
            return True
        return self._knowledge_graph().graph.topic_size(text) >= TOPIC_GENRE_ITEMS

    def _has_exact_title(self, text: str, content_type: str | None = None) -> bool:
        tokens = _tokenize_lookup_text(text)
        if not tokens or "title" not in self.catalog.columns:
            return False
        exact = self._title_matches(tokens)
        normalized_type = normalize_content_type(content_type)
        if normalized_type is not None:
            exact &= self.catalog["content_type"] == normalized_type
        return bool(exact.any())

    @staticmethod
    def _tells_a_story(query: str) -> bool:
        """Whether a query is a sentence about what happens, and not a wish for something to listen to."""
        words = _tokenize_lookup_text(query).split()
        return len(words) >= SENTENCE_WORDS and not LISTENING_WORDS & set(words)

    @staticmethod
    def _content_words(query: str) -> list[str]:
        """The words of a query that say what it is about, not what kind or how good."""
        words = re.sub(r"\b(top|best) \d{1,3}\b", r"\1", _tokenize_lookup_text(query)).split()
        return [
            word for word in words if word not in TYPE_WORDS and word not in LIKE_FILLERS and word not in BROWSE_WORDS
        ]

    def _browse(
        self,
        content_type: str | None,
        audience: AudienceContext | None,
        only: Only,
        limit: int,
        bought: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """The most established items that meet ``only``, of one type when given, and those ``bought`` lifts."""
        mask = self._only_mask(only)
        normalized_type = normalize_content_type(content_type)
        if normalized_type is not None:
            mask &= self.catalog["content_type"].astype(str).to_numpy() == normalized_type
        if audience is not None:
            mask &= self.eligible_mask(audience)
        rows = np.flatnonzero(mask)
        if not rows.size:
            return []
        prominence = self._prominence_array()[rows]
        if normalized_type is None and only.languages is not None:
            # "tamil" alone: some of everything. A song's popularity and a film's votes are
            # different scales, so each type is measured against its own best.
            types = self.catalog["content_type"].astype(str).iloc[rows].to_numpy()
            best = pd.Series(prominence).groupby(types).transform("max").to_numpy()
            prominence = prominence / np.maximum(best, 1e-9)
        weight = self._weights()["popularity"]
        lifted = self._standing(bought)[rows] - self._standing(None)[rows] if bought else 0.0
        order = np.argsort(-(weight * prominence + lifted), kind="stable")[: limit * 4]
        ids = self.catalog["global_id"].astype(str).to_numpy()[rows[order]].tolist()
        items = self._catalog_items(ids, content_type, audience, limit)
        standing = dict(zip(ids, prominence[order].tolist()))
        for item in items:
            popularity = standing[str(item["global_id"])]
            item["semantic_score"] = None
            item["popularity_score"] = round(popularity, 6)
            item["score"] = weight * popularity
        return items

    def _similar_candidate_items(
        self,
        global_id: str,
        content_type: str | None,
        audience: AudienceContext | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        graph = self._knowledge_graph().graph
        bonus = self._prominence_array() * self._weights()["popularity"]
        pairs = graph.similar_items(global_id, limit * 4, bonus=bonus)
        return self._catalog_items([gid for gid, _ in pairs], content_type, audience, limit)

    def _cosines(self, vector: np.ndarray, global_ids: list[str]) -> dict[str, float]:
        """Cosine between ``vector`` and stored item embeddings (normalised), where known."""
        store = getattr(self, "ema_store", None)
        if store is None or vector is None:
            return {}
        out: dict[str, float] = {}
        for gid in global_ids:
            item_vector = store.get_item_vector(gid)
            if item_vector is not None:
                out[gid] = float(np.dot(item_vector, vector))
        return out

    def _item_vector(self, global_id: str, fallback_text: str) -> np.ndarray:
        """The stored embedding of an item, or its text encoded now when none is loaded."""
        store = getattr(self, "ema_store", None)
        if store is not None:
            stored = store.get_item_vector(global_id)
            if stored is not None:
                return np.asarray(stored, dtype=np.float32)
        return self.model.encode(
            [fallback_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)[0]

    def _find_title(self, text: str, preferred_type: str | None = None) -> dict[str, Any] | None:
        """The catalogue item a phrase like "inception" names: exact title, else title prefix.

        Among several ("Inception" is a film and a song), the requested type
        wins, then the most established item.
        """
        tokens = _tokenize_lookup_text(text)
        if not tokens:
            return None
        candidates = self.catalog[self._title_matches(tokens)]
        tier = 0
        if candidates.empty:
            candidates = self.catalog[self._row_text("title").holding(f" {tokens} ").at_start]
            tier = 1
        if candidates.empty:
            return None
        prominence = self._prominence_array()
        positions = self._catalog_position()
        best = max(
            candidates.to_dict("records"),
            key=lambda row: (
                preferred_type is not None and row.get("content_type") == preferred_type,
                prominence[positions[str(row["global_id"])]],
            ),
        )
        return {
            "global_id": str(best["global_id"]),
            "title": str(best.get("title", "")),
            "content_type": str(best.get("content_type", "")),
            "match_tier": tier,
        }

    def correct_query(self, query: str) -> str | None:
        """The query with near-miss typos fixed, or None when it needs none.

        Kept apart from recommend() so the caller can tell the user what was
        searched instead and offer the query exactly as typed.
        """
        words = _tokenize_lookup_text(query).split()
        vocabulary = self._query_vocabulary()
        corrected = vocabulary.correct(words)
        if corrected is None:
            return None

        # A word seen in a single row may be that row's whole title or name -
        # a song called "Blxt" - so a query that already finds one as typed is
        # left alone. Unseen words cannot be, so the scan is skipped for them.
        replaced = [word for word, fixed in zip(words, corrected) if word != fixed]
        if any(vocabulary.rows.get(word, 0) for word in replaced):
            phrase = f" {' '.join(words)} "
            if phrase in self._row_text("title") or phrase in self._row_text("creator"):
                return None
        return " ".join(corrected)

    def starter_items(self) -> list[dict[str, Any]]:
        """Well-known items across genres, for a new account to pick from.

        Per (type, genre), the best-known item with cover art and a decent
        rating that the unknown-age default may see - a new account has not
        said how old it is. The catalogue does not change while the process
        runs, so this is worked out once.
        """
        cached = getattr(self, "_starter_items_cache", None)
        if cached is not None:
            return cached

        catalog = self.catalog
        audience = AudienceContext()
        images = catalog.get("image_url", pd.Series("", index=catalog.index)).fillna("").astype(str)
        genres_per_row = (
            catalog["categories"].fillna("").astype(str).str.lower().str.split(",")
            .map(lambda parts: {part.strip() for part in parts})
        )
        popularity = pd.to_numeric(catalog.get("popularity", 0), errors="coerce").fillna(0)
        rating = pd.to_numeric(
            catalog.get("rating", pd.Series(float("nan"), index=catalog.index)), errors="coerce"
        )

        picks: list[dict[str, Any]] = []
        chosen: set[Any] = set()
        for content_type, genres in STARTER_GENRES.items():
            candidates = (catalog["content_type"] == content_type) & images.ne("")
            if content_type in STARTER_MIN_RATING:
                candidates &= rating.ge(STARTER_MIN_RATING[content_type])
            standing = popularity[candidates].rank(pct=True)
            if content_type in STARTER_BLEND_RATING:
                standing = standing + rating[candidates].rank(pct=True)
            ranked = standing.sort_values(ascending=False, kind="stable").index
            for genre in genres:
                for index in ranked:
                    if index in chosen or genre not in genres_per_row[index]:
                        continue
                    row = catalog.loc[index]
                    item = {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
                    if not is_eligible(item, audience):
                        continue
                    chosen.add(index)
                    picks.append({**item, "genre": genre})
                    break

        self._starter_items_cache = picks
        return picks

    def warm_up(self) -> None:
        """Build the lookup tables now rather than inside the first search.

        Each is built on first use and reused after. Together they take several
        seconds, which the first search used to pay on top of its own work -
        close to the frontend's 15 s timeout once the vocabulary was added.
        """
        self._query_vocabulary()
        self._keyword_haystack()
        self._popularity_rank()
        self._prominence_by_id()
        self._catalog_position()
        self._release_years()
        self._languages()
        self._title_haystack()
        self._original_titles()
        for name in ("title", "original", "creator", "keyword", "fulltext"):
            self._row_text(name)
        self.eligible_mask(AudienceContext())  # per-row ages for autocomplete
        plot = self._plot_index()
        if plot is not None:
            self._catalog_rows_of("plot", plot.global_ids)
        store_index = getattr(getattr(self, "ema_store", None), "index", None)
        if store_index is not None:
            self._catalog_rows_of("store", store_index["global_id"].astype(str).to_numpy())
        graph = self.knowledge_graph.graph  # typed entity graph, about 3 s
        graph._relations_by_entity()
        graph._row_norms()

    def _query_vocabulary(self) -> QueryVocabulary:
        """Word counts over the catalogue, for typo and noise detection; built once."""
        cached = getattr(self, "_query_vocabulary_cache", None)
        if cached is not None and cached.catalog_rows == len(self.catalog):
            return cached

        vocabulary = QueryVocabulary.build(
            self._fulltext_haystack(),
            self._title_haystack(),
            self._creator_haystack(),
            known=language_words(),
        )
        self._query_vocabulary_cache = vocabulary
        return vocabulary

    def _search_vector(
        self,
        vector: np.ndarray,
        top_k: int,
        content_type: str | None,
        audience: AudienceContext | None = None,
        only: Only | None = None,
    ) -> list[dict[str, Any]]:
        normalized_content_type = normalize_content_type(content_type)
        in_memory = self._search_memory(vector, top_k, normalized_content_type, audience, only)
        if in_memory is not None:
            return in_memory
        if only is not None:
            # Its payload has no numeric year, so what the query limits to is picked out afterwards.
            nearest = self._search_vector(vector, top_k * 10, content_type, audience)
            return [item for item in nearest if _meets(item, only)][:top_k]
        query_filter = self._build_qdrant_filter(normalized_content_type, audience)

        try:
            points = self.client.search(
                collection_name=self.settings.qdrant_collection,
                query_vector=vector.tolist(),
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        except AttributeError:
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=vector.tolist(),
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            points = getattr(response, "points", response)
        except Exception as exc:
            raise RuntimeError(
                "Could not query Qdrant. Start Qdrant, build the collection, and check "
                "QDRANT_PATH or QDRANT_URL/QDRANT_COLLECTION."
            ) from exc

        results: list[dict[str, Any]] = []
        for point in points:
            payload = getattr(point, "payload", {}) or {}
            item = {column: _clean_value(payload.get(column, "")) for column in RESULT_COLUMNS}
            item["score"] = float(getattr(point, "score", 0.0))
            results.append(item)
        return results

    def _search_memory(
        self,
        vector: np.ndarray,
        top_k: int,
        content_type: str | None,
        audience: AudienceContext | None,
        only: Only | None = None,
    ) -> list[dict[str, Any]] | None:
        """The same exact search over the embeddings already in memory, or None to ask Qdrant.

        Qdrant's local mode has no payload index: it tests the age and type rules
        in Python on every point, 1.9 s of a 2.2 s search at 120,000 items. Here
        the rules are the ready-made ``eligible_mask``. They still apply before
        anything is ranked. A Qdrant server indexes its payload, so it is asked,
        except for what ``only`` limits: that is searched here, so a decade or a
        language gets a full page however rare it is.
        """
        store = getattr(self, "ema_store", None)
        in_process = bool(getattr(getattr(self, "settings", None), "qdrant_path", None)) or only is not None
        if store is None or not in_process or not len(self.catalog):
            return None
        rows = self._catalog_rows_of("store", store.index["global_id"].astype(str).to_numpy())
        allowed = self._row_filter(rows, content_type, only)
        if audience is not None:
            allowed &= self.eligible_mask(audience)[rows]
        count = min(top_k, int(allowed.sum()))
        if count == 0:
            return []

        unit = np.asarray(vector, dtype=np.float32)
        unit = unit / max(float(np.linalg.norm(unit)), 1e-12)
        scores = np.where(allowed, store.embeddings @ unit, -np.inf)
        top = np.argpartition(-scores, count - 1)[:count]
        top = top[np.argsort(-scores[top], kind="stable")]

        results = []
        for row, score in zip(self.catalog.iloc[rows[top]].to_dict("records"), scores[top]):
            item = {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
            item["score"] = float(score)
            results.append(item)
        return results

    def _search_person_matches(
        self,
        query: str,
        top_k: int,
        content_type: str | None,
        audience: AudienceContext | None = None,
    ) -> list[dict[str, Any]]:
        """Return catalog rows whose creator/cast/director list matches query."""
        normalized_content_type = normalize_content_type(content_type)
        q_norm = _normalize_lookup_text(query)
        if len(q_norm) < 2 or "creators" not in self.catalog.columns:
            return []

        catalog = self.catalog
        of_type = np.ones(len(catalog), dtype=bool)
        if normalized_content_type is not None:
            of_type = catalog["content_type"].eq(normalized_content_type).to_numpy()

        # Vectorised, because this runs on every /recommend call before the
        # vector search does. Row-by-row iteration over the catalogue cost 15-49 s
        # per request at 106,332 rows - past the frontend's 15 s timeout, so a live
        # search failed outright. It was merely slow at the old 48,294.
        #
        # Each row's names are pre-joined as "\nname1\nname2\n", so the three
        # match tiers below are substring tests on one string. The delimiter is
        # safe: _normalize_lookup_text collapses all whitespace via
        # " ".join(str.split()), so a normalized name cannot contain a newline.
        # Matched against the padded haystack above, so every tier lands on a
        # whole word: the full name, a name beginning with the query, or the
        # query appearing as a complete word within a name ("nolan" in
        # "christopher nolan", but not "inception" inside "skinception").
        q_tokens = _name_tokens(q_norm)
        if not q_tokens:
            return []
        found = self._row_text("creator").holding(f" {q_tokens} ")

        # Two tiers: the whole name, or a word of it. A name that starts with the
        # query is no stronger a match than one that ends with it: "nolan" means
        # Christopher Nolan at least as often as Nolan North, and prominence
        # orders the partial matches below.
        ranks = np.full(len(catalog), 3)
        ranks[found.anywhere & of_type] = 1
        ranks[found.alone & of_type] = 0
        # An Amazon "creator" is a brand. Brands reuse ordinary words - "LOVE
        # GOOD FATS", "Safe Space" - so only the brand's full name may match;
        # otherwise searching "love" listed cookies and orthotics as creator hits.
        matched = np.flatnonzero(ranks < 3)
        if "source" in catalog.columns:
            brand = catalog["source"].iloc[matched].astype(str).str.startswith("amazon").to_numpy()
            matched = matched[~(brand & (ranks[matched] > 0))]
        if not len(matched):
            return []

        # Within a tier, the most established work first. TMDb's "popularity" is
        # a trending figure, so ordering by it put Riddick and Truth or Dare
        # (an actor named Nolan) ahead of Inception for the query "nolan".
        prominence = self._prominence_by_id()
        # One word is a surname as often as a whole name. For "nolan" an R&B
        # artist called NOLAN matched the whole name and outranked every
        # Christopher Nolan film; between one-word matches the whole name only
        # earns a bonus, and how established the work is decides.
        one_word = len(q_tokens.split()) == 1
        haystack = self._creator_haystack().iloc[matched]
        lead = self._likeliest_name(q_tokens, haystack) if one_word else ""
        rows: list[tuple[int, float, str, dict[str, Any]]] = []
        for row, match_rank, names in zip(
            catalog.iloc[matched].to_dict("records"), ranks[matched].tolist(), haystack
        ):
            item = {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
            # This path reads the catalog directly instead of going through
            # Qdrant, so the eligibility gate has to be applied here too.
            if audience is not None and not is_eligible(item, audience):
                continue
            popularity = _safe_float(row.get("popularity"), 0.0)
            rating = _safe_float(row.get("rating"), 0.0)
            item["score"] = 1.2 - (match_rank * 0.1) + min(popularity, 250.0) / 10000.0
            item["semantic_score"] = None
            item["match_kind"] = "creator"
            item["match_tier"] = int(match_rank)
            established = prominence.get(str(item.get("global_id", "")), 0.0) + rating / 1000.0
            if one_word:
                established += WHOLE_NAME_BONUS * (match_rank == 0 or bool(lead) and lead in names)
            rows.append((
                0 if one_word else int(match_rank),
                -established,
                str(item.get("title", "")).casefold(),
                item,
            ))

        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        return [item for _, _, _, item in rows[:top_k]]

    def _likeliest_name(self, word: str, haystack: pd.Series) -> str:
        """Whom one word of a name means: who has by far the most established work of all who bear it, or ""."""
        prominence = self._prominence_by_id()
        works: Counter = Counter()
        for gid, names in zip(self.catalog.loc[haystack.index, "global_id"].astype(str), haystack):
            for name in {name for name in names.split("\n") if f" {word} " in name}:
                works[name] += prominence.get(gid, 0.0)
        first, second = (works.most_common(2) + [("", 0.0), ("", 0.0)])[:2]
        return f"\n{first[0]}\n" if first[1] >= CLEAR_LEAD * second[1] and first[0] else ""

    def _name_beside_type(self, query: str) -> tuple[str, bool]:
        """Whose work a query asks for, and whether it asks for nothing else.

        "songs by anirudh" and "anirudh songs" give ("anirudh", True), "sad songs by arijit singh"
        ("arijit singh", False) and "rain songs" ("", False): the words must be part of a creator's
        name more often than they are anything else, unless they are a whole name after "by".
        """
        words = _tokenize_lookup_text(query).split()
        link = max((place for place, word in enumerate(words) if word in NAME_LINKS), default=-1)
        before, after = words[: link + 1], words[link + 1:]
        told = [word for word in after if word not in TYPE_WORDS and word not in BROWSE_WORDS]
        name = _name_tokens(" ".join(told))
        if len(name) < 3 or self._has_exact_title(query):
            return "", False
        bearers = int(self._row_text("creator").holding(f" {name} ").anywhere.sum())
        uses = min(self._query_vocabulary().rows.get(word, 0) for word in name.split())
        if not bearers or bearers < uses / 2 and not (len(told) > 1 and words[link] in ("by", "starring") and link >= 0):
            return "", False
        rest = [word for word in before if word not in TYPE_WORDS and word not in BROWSE_WORDS and word not in NAME_LINKS]
        return name, not rest

    def _creator_haystack(self) -> pd.Series:
        """Normalized creator names per row, newline-delimited, built once.

        The catalogue is loaded at startup and not mutated, so this is computed on
        first use and reused for the life of the process rather than being
        recomputed per request.
        """
        cached = getattr(self, "_creator_haystack_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached

        # Each name is newline-delimited *and* space-padded: "\n john sturges \n".
        # The newlines anchor a whole-name match, the spaces anchor a whole-word
        # one. Without the spaces a bare substring test matched "inception"
        # inside the brand "Skinception", which then ranked a scar cream as a
        # creator hit for the film Inception.
        haystack = self.catalog["creators"].map(
            lambda value: (
                "\n"
                + "\n".join(
                    f" {_name_tokens(name)} " for name in _split_creators(value)
                )
                + "\n"
            )
            if _split_creators(value)
            else ""
        )
        self._creator_haystack_cache = haystack
        return haystack

    def _title_haystack(self) -> pd.Series:
        """Normalized title per row, newline-delimited, built once.

        Same shape and the same reasoning as :meth:`_creator_haystack`: one
        pass over the catalogue at first use, reused for the life of the process.
        """
        cached = getattr(self, "_title_haystack_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached

        haystack = self.catalog["title"].map(
            lambda value: " " + _tokenize_lookup_text(value) + " "
        )
        self._title_haystack_cache = haystack
        return haystack

    def _original_titles(self) -> pd.Series:
        """Original title per row, written like :meth:`_title_haystack`, "" where there is none."""
        cached = getattr(self, "_original_titles_cache", None)
        if cached is None or len(cached) != len(self.catalog):
            titles = self.catalog.get("original_title", pd.Series("", index=self.catalog.index)).fillna("").astype(str)
            cached = self._original_titles_cache = titles.map(lambda title: f" {_tokenize_lookup_text(title)} " if title else "")
        return cached

    def _keyword_haystack(self) -> pd.Series:
        """Title plus categories, for token matching on a descriptive query.

        Punctuation becomes whitespace and the whole string is space-padded, so
        a token can be matched as `" token "` and only ever hits a whole word.
        Without that, a bare substring test matches inside anything: "f1" found
        an ULAB Erlenmeyer flask because the sequence appears in its product
        code, and ranked it second for the query "F1".
        """
        cached = getattr(self, "_keyword_haystack_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached

        titles = self.catalog["title"].fillna("").astype(str)
        categories = self.catalog.get(
            "categories", pd.Series("", index=self.catalog.index)
        ).fillna("").astype(str)
        haystack = (titles + " " + categories).map(
            lambda value: " " + _tokenize_lookup_text(value) + " "
        )
        self._keyword_haystack_cache = haystack
        return haystack

    def _fulltext_haystack(self) -> pd.Series:
        """Title, categories and description, for topical keyword queries.

        Title and categories alone cannot answer "racing". It is not a TMDb
        genre, so it appears in no category, and the racing films whose titles
        omit the word - F1, Rush, Ford v Ferrari, Gran Turismo - were
        unreachable by keyword. Their descriptions say it plainly: F1's opens
        "Racing legend Sonny Hayes is coaxed out of retirement". Indexing the
        description is what turns a topic word into a usable query.

        Built with vectorised pandas string operations rather than a per-row
        Python function: descriptions total 58 million characters and one
        Amazon row runs to 83,711, so a per-character loop is not viable. This
        way it is ~2 s at startup and 57 MB resident.

        Descriptions are truncated to 1,000 characters. The topic of an item is
        established in its opening lines; the tail of an Amazon listing is
        specifications and boilerplate, and indexing all 58 million characters
        would cost memory to make matches *worse*.
        """
        cached = getattr(self, "_fulltext_haystack_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached

        def column(name: str) -> pd.Series:
            return (
                self.catalog.get(name, pd.Series("", index=self.catalog.index))
                .fillna("")
                .astype(str)
            )

        combined = (
            column("title") + " " + column("categories") + " "
            + column("description").str.slice(0, 1000)
        ).str.lower()
        # Accents are dropped before punctuation is. NFKD splits "í" into "i"
        # plus a combining mark, and the mark alone matched [^a-z0-9], so
        # "película" was indexed as two words, "peli cula", that no query - which
        # strips the mark - could ever match.
        combined = (
            combined.str.normalize("NFKD")
            .str.replace(r"[̀-ͯ]", "", regex=True)
            .str.replace(r"[^a-z0-9]+", " ", regex=True)
        )
        haystack = " " + combined.str.strip() + " "
        self._fulltext_haystack_cache = haystack
        return haystack

    def _popularity_rank(self) -> pd.Series:
        """Within-content-type popularity percentile, built once.

        `popularity` means a different quantity per source: Amazon ships review
        counts that peak near 294,000, TMDb a float that peaks near 800, Spotify
        a 0-100 index. Ordering a mixed set of lexical hits by the raw number
        therefore returns Amazon rows for every query regardless of relevance.
        A within-type percentile is comparable across sources; the raw value is
        not.
        """
        cached = getattr(self, "_popularity_rank_cache", None)
        if cached is not None and len(cached) == len(self.catalog):
            return cached

        numeric = pd.to_numeric(
            self.catalog.get("popularity", 0), errors="coerce"
        ).fillna(0)
        ranked = numeric.groupby(
            self.catalog["content_type"].astype(str)
        ).rank(pct=True).fillna(0.0)
        self._popularity_rank_cache = ranked
        return ranked

    def _search_lexical_matches(
        self,
        query: str,
        top_k: int,
        content_type: str | None,
        audience: AudienceContext | None = None,
    ) -> list[dict[str, Any]]:
        """Title and keyword matches, which semantic retrieval alone cannot find.

        Retrieval used to be purely a cosine search over SBERT embeddings, with
        one lexical escape hatch that matched the `creators` column only. Titles
        were never matched at all, so "Christopher Nolan" worked and "F1" did
        not: a two-character query carries almost no semantic signal, and its
        nearest vectors are effectively arbitrary. Searching "F1" returned a
        Punjabi song, a 3D-printer pad and an aromatherapy necklace, while the
        2025 film *F1* sat in the catalogue the whole time.

        Four tiers, most exact first, so an exact title always outranks a title
        that merely contains the words:

          0  the whole query is the title
          1  the title starts with the query
          2  the title contains the query
          3  every token of the query appears in the title or its categories

        Tier 3 is what makes a descriptive keyword query work - "space
        adventure" matches an item whose categories carry both words - without
        letting a single common token drag in the whole catalogue.
        """
        normalized_content_type = normalize_content_type(content_type)
        q_norm = _normalize_lookup_text(query)
        if len(q_norm) < 1:
            return []

        popularity_rank = self._popularity_rank()
        catalog = self.catalog
        of_type = np.ones(len(catalog), dtype=bool)
        if normalized_content_type is not None:
            of_type = catalog["content_type"].eq(normalized_content_type).to_numpy()

        # Whole words throughout, via the space-padded tokenized haystack. A bare
        # substring test is far too loose on a short query: "F1" matched
        # FORMUFIT F1144WT, a Tacwise nail gun pack and a PVC ball valve, all of
        # which carry the sequence inside a product code, and they took the
        # three places behind the film.
        q_tokens = _tokenize_lookup_text(q_norm)
        if not q_tokens:
            return []
        exact = self._title_matches(q_tokens).to_numpy()
        in_title = self._row_text("title").holding(f" {q_tokens} ")

        # Tier 3: every meaningful token present. Tokens of one character are
        # dropped - they match almost everything and carry no intent - but the
        # whole query is still matched verbatim by tiers 0-2, so a genuinely
        # short title like "1" or "F1" is reachable there.
        tokens = [token for token in _tokenize_lookup_text(q_norm).split() if len(token) > 1]
        if tokens:
            # Space-padded, so a token matches a whole word rather than any
            # occurrence of the characters inside a longer one.
            in_keywords = self._row_text("keyword").holding_all([f" {token} " for token in tokens], among=of_type)

            # Prose needs the whole phrase, not the tokens scattered through it.
            # Requiring each token independently anywhere in 1,000 characters of
            # description matched a CPAP hose for "time travel", because its
            # listing happens to contain both "travel" and "time". A title or a
            # genre is a handful of words, so independent tokens are safe there;
            # a synopsis is not.
            in_fulltext = self._row_text("fulltext").holding(f" {q_tokens} ").anywhere
        else:
            in_keywords = in_fulltext = np.zeros(len(catalog), dtype=bool)

        ranks = np.full(len(catalog), 9)
        # Tier 4 before tier 3, so the stronger signal overwrites it: a word in
        # the title or the genre says more about an item than the same word
        # buried in its synopsis.
        for rank, rows in ((4, in_fulltext), (3, in_keywords), (2, in_title.anywhere), (1, in_title.at_start), (0, exact)):
            ranks[rows] = rank
        matched = (ranks < 9) & of_type
        if not matched.any():
            return []

        # Cap the scan: a common token can match tens of thousands of rows, and
        # only the strongest handful ever reach the caller.
        candidates = catalog[matched]
        candidate_ranks = pd.Series(ranks[matched], index=candidates.index)
        candidate_pop = popularity_rank[matched]

        # Tiers 2-4 order together, by popularity, rather than strictly by tier.
        #
        # Strict tier order let any title containing the word beat every
        # description match, however weak: searching "racing" returned Racing
        # Extinction - a documentary about species loss - above F1, Rush and
        # Ford v Ferrari, because those three do not have the word in the
        # title. Exact and prefix hits stay ahead of everything, since someone
        # typing a full title wants that title; below them, "the word appears
        # somewhere" is one band and prominence decides the order.
        order = pd.DataFrame(
            {
                "band": candidate_ranks.clip(upper=2),
                "rank": candidate_ranks,
                "pop": candidate_pop,
            }
        ).sort_values(["band", "pop"], ascending=[True, False])
        order = order.head(max(top_k * 6, 60))

        rows: list[dict[str, Any]] = []
        for index in order.index:
            row = candidates.loc[index]
            item = {column: _clean_value(row.get(column, "")) for column in RESULT_COLUMNS}
            # Read straight from the catalogue rather than through Qdrant, so the
            # eligibility gate has to be applied here the same way the creator
            # path applies it.
            if audience is not None and not is_eligible(item, audience):
                continue
            match_rank = int(order.loc[index, "rank"])
            # Above the semantic band (cosine tops out near 1.0) so an exact
            # title wins, but tiered so a weaker lexical match does not outrank
            # a strong one.
            item["score"] = TITLE_SCORE - (match_rank * 0.06)
            if match_rank == 0 and self._title_haystack().loc[index] != f" {q_tokens} ":
                item["score"] -= 0.05  # "game of thrones" is the show before "A Game of Thrones"
            item["semantic_score"] = None
            item["match_kind"] = "title" if match_rank <= 2 else "keyword"
            item["match_tier"] = match_rank
            rows.append(item)
            if len(rows) >= top_k:
                break
        return rows

    def _personalize_results(
        self,
        results: list[dict[str, Any]],
        top_k: int,
        user_id: str | None,
    ) -> list[dict[str, Any]]:
        if not user_id:
            return results[:top_k]

        try:
            profile = MySQLStore(self.settings).get_user_preference_profile(user_id)
        except Exception:
            return results[:top_k]

        category_weights = profile["category_weights"]
        content_type_weights = profile["content_type_weights"]
        positive_ids = profile["positive_ids"]
        negative_ids = profile["negative_ids"]

        reranked = []
        for item in results:
            score = float(item.get("score", 0.0))
            affinity = 0.0
            for category in _split_categories(item.get("categories")):
                affinity += min(category_weights.get(category, 0.0), 3.0) * 0.035

            content_type = str(item.get("content_type", "")).lower()
            affinity += min(content_type_weights.get(content_type, 0.0), 3.0) * 0.02

            # Capped. A film's categories now carry its TMDb keywords too, so an
            # item could collect fifteen matching categories and +0.7 - more than
            # its whole relevance - and taste alone put Lightyear on a page for
            # "christopher nolan". Taste reorders close calls; it does not decide.
            bonus = max(-PREFERENCE_CAP, min(PREFERENCE_CAP, affinity))

            # Not a repeat when the viewer typed its title.
            if item.get("global_id") in positive_ids and not (item.get("match_kind") == "title" and item.get("match_tier") == 0):
                bonus -= 0.15
            if item.get("global_id") in negative_ids:
                bonus -= 0.35

            personalized = dict(item)
            personalized["score"] = score + bonus
            personalized["preference_bonus"] = bonus
            reranked.append(personalized)

        reranked.sort(key=lambda item: item["score"], reverse=True)
        return reranked[:top_k]
    def _graph_rerank(
        self,
        results: list[dict[str, Any]],
        user_id: str | None,
    ) -> list[dict[str, Any]]:
        if not user_id or self.graph_store is None:
            return results
        return self.graph_store.rerank(
            user_id,
            results,
            graph_weight=self.settings.lightgcn_weight,
        )

    def _ema_rerank(
        self,
        results: list[dict[str, Any]],
        user_id: str | None,
    ) -> list[dict[str, Any]]:
        if not user_id or self.ema_store is None:
            return results
        try:
            user_vector = MySQLStore(self.settings).get_user_ema_vector(user_id)
        except Exception:
            return results
        return self.ema_store.rerank(
            user_vector,
            results,
            ema_weight=self.settings.ema_weight,
        )

    def _tastes(self, user_id: str | None) -> tuple[set[str], set[str]]:
        """What the user currently likes, and what they dislike."""
        if not user_id:
            return set(), set()
        try:
            profile = MySQLStore(self.settings).get_user_preference_profile(user_id)
            return set(profile["positive_ids"]), set(profile["negative_ids"])
        except Exception:
            return set(), set()

    def _liked_ids(self, user_id: str | None) -> set[str]:
        """Items the user currently likes: the seeds of the graph paths."""
        return self._tastes(user_id)[0]

    def _bought_close(self, likes: set[str], dislikes: set[str]) -> dict[str, float]:
        """What people buy close to these likes, without what this user has rated already."""
        store = getattr(self, "purchase_links", None)
        return store.scores(likes, leave_out=likes | dislikes) if store is not None and likes else {}

    def _purchase_rerank(
        self,
        results: list[dict[str, Any]],
        bought: dict[str, float],
        likes: set[str],
    ) -> list[dict[str, Any]]:
        """Add the purchases to each score, and the title of the like behind most of it."""
        if not bought:
            return results
        weight = self._weights()["purchase"]
        positions, titles = self._catalog_position(), self.catalog["title"]
        reranked = []
        for item in results:
            score = bought.get(str(item["global_id"]))
            if score:
                like = positions.get(self.purchase_links.behind(likes, str(item["global_id"])) or "")
                item = item | {"purchase_score": round(score, 6), "score": float(item.get("score", 0.0)) + weight * score,
                               "purchase_with": str(titles.iloc[like]) if like is not None else None}
            reranked.append(item)
        reranked.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        return reranked

    def _knowledge_graph_rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        user_id: str | None,
        *,
        seed_ids: list[str] | None = None,
        seed_role: str = "liked",
        kg_weight: float | None = None,
        likes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """``likes``: the user's liked items when the caller has read them already."""
        knowledge_graph = self._knowledge_graph()

        user_profile: dict[str, Any] = {}
        if user_id:
            try:
                user_profile = MySQLStore(self.settings).get_user_profile_preferences(user_id)
            except Exception:
                user_profile = {}
        if seed_ids is not None:
            seeds = set(seed_ids)
        else:
            seeds = self._liked_ids(user_id) if likes is None else likes
        return knowledge_graph.rerank(
            query,
            results,
            user_profile=user_profile,
            kg_weight=self._weights()["kg"] if kg_weight is None else kg_weight,
            seed_ids=seeds,
            seed_role=seed_role,
            liked_weight=self._weights()["kg_liked"] if seed_ids is None else None,
        )

    def _build_qdrant_filter(
        self,
        content_type: str | None,
        audience: AudienceContext | None = None,
    ):
        """Compile the request's constraints into one pre-search filter.

        With an audience, the age and risk gates go into the vector query itself,
        so an ineligible item is never retrieved and no downstream reranker can
        promote it back. Without one, behaviour is unchanged: a plain
        content_type match, or no filter at all.
        """
        if audience is not None:
            return build_eligibility_filter(audience, content_type)

        if content_type is None:
            return None
        try:
            from qdrant_client.models import FieldCondition, Filter, MatchValue
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is required. Install with: pip install qdrant-client"
            ) from exc
        return Filter(
            must=[
                FieldCondition(
                    key="content_type",
                    match=MatchValue(value=content_type),
                )
            ]
        )

    def _load_qdrant_client(self):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is required for the Qdrant backend.\n"
                "Install it with: pip install qdrant-client"
            ) from exc

        if self.settings.qdrant_path:
            return QdrantClient(path=self.settings.qdrant_path)

        return QdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
        )
    def _load_graph_store(self) -> GraphEmbeddingStore | None:
        try:
            return GraphEmbeddingStore(Path(self.settings.lightgcn_artifact_path))
        except FileNotFoundError:
            return None
        except Exception:
            return None

    def _load_ema_store(self) -> EMAEmbeddingStore | None:
        try:
            return EMAEmbeddingStore(
                Path(self.settings.content_embeddings_path),
                Path(self.settings.content_embedding_index_path),
            )
        except FileNotFoundError:
            return None
        except ValueError:
            return None
    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for query embeddings.\n"
                "Install project dependencies, then try again."
            ) from exc

        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

        print(f"Loading query embedding model on {device}: {self.embedding_model}")
        try:
            return SentenceTransformer(
                self.embedding_model,
                device=device,
                local_files_only=True,
            )
        except TypeError:
            return SentenceTransformer(self.embedding_model, device=device)
        except Exception as local_exc:
            print(
                "Local model cache load failed; trying Hugging Face download...",
                file=sys.stderr,
            )
            try:
                return SentenceTransformer(self.embedding_model, device=device)
            except Exception as remote_exc:
                raise RuntimeError(
                    "Could not load the query embedding model from local cache or Hugging Face. "
                    "Run once with internet access, or set HF_HUB_OFFLINE=1 if cached."
                ) from remote_exc

    def _assert_artifacts_exist(self) -> None:
        missing = [
            path
            for path in [self.catalog_path, self.embedding_index_path]
            if not path.exists()
        ]
        if missing:
            formatted = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "Missing recommender artifact(s):\n"
                f"{formatted}\n"
                "Run: python -m preprocessing.build_content_catalog; "
                "python -m embeddings.build_embeddings; "
                "python -m embeddings.build_qdrant_collection"
            )

    def _validate_artifacts(self) -> None:
        if len(self.catalog) != len(self.embedding_index):
            raise ValueError(
                f"Catalog rows ({len(self.catalog)}) do not match "
                f"embedding index rows ({len(self.embedding_index)})."
            )
        # Queries encoded by one model searched against items encoded by
        # another return confident nonsense, so a mismatch stops startup.
        if "embedding_model" in self.embedding_index.columns:
            stored = set(self.embedding_index["embedding_model"].dropna().astype(str))
            if stored and stored != {self.embedding_model}:
                raise ValueError(
                    f"Item vectors were built with {sorted(stored)} but EMBEDDING_MODEL is "
                    f"{self.embedding_model}. Rebuild: python -m embeddings.build_embeddings; "
                    "python -m embeddings.build_plot_embeddings; python -m embeddings.build_qdrant_collection; "
                    "python -m scripts.rebuild_ema_profiles"
                )


def _clean_value(value: Any) -> Any:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _split_categories(value: Any) -> list[str]:
    text = str(value or "").lower()
    return [part.strip() for part in text.split(",") if part.strip()]

def _split_creators(value: Any) -> list[str]:
    text = str(_clean_value(value) or "")
    return [part.strip() for part in text.split(",") if part.strip()]


def _tokenize_lookup_text(text: Any) -> str:
    """Normalized text with punctuation reduced to single spaces.

    Token matching pads a token with spaces to force a whole-word hit, which
    only works if punctuation is not glued to the word: "Action, Drama" has to
    become "action drama" or the token "action" never matches " action ".
    """
    normalized = _normalize_lookup_text(text)
    return " ".join(
        "".join(char if char.isalnum() else " " for char in normalized).split()
    )


def _name_tokens(text: Any) -> str:
    """As above, with initials together: "A.R. Rahman", "A R Rahman" and "AR Rahman" are one name."""
    return _INITIALS_APART.sub("", _tokenize_lookup_text(text))


def _normalize_lookup_text(text: Any) -> str:
    decomposed = unicodedata.normalize("NFKD", str(_clean_value(text) or ""))
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(without_marks.casefold().split())


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default
