"""What the front page shows before anyone searches: a hero, and rows of pictures.

Nothing here ranks by meaning. A row is "the best-known items of this type and
genre that this viewer may see", read from tables built once, so the page opens
without waiting for the encoder or for Qdrant. The one personal part, "Because
you liked ...", is the live engine's own "more like this" and is asked for
separately, so it can arrive after the rest is already on screen.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from backend.audience import AudienceContext
from backend.languages import INDIAN, NAMES, language_name
from backend.qdrant_recommender import QdrantRecommender, drop_duplicate_works

ROW_ITEMS = 18
HERO_ITEMS = 6
# The hero changes daily, but only among titles nearly everyone has heard of.
HERO_POOL = 60
# Best-known items kept per (type, genre); an age limit then thins them out.
POOL_ITEMS = 500
# Two or three pictures in a full-width row read as something broken.
FEWEST_IN_ROW = 5
VISUAL_TYPES = ("movie", "show")
# The types whose items are in a language.
LANGUAGE_TYPES = ("movie", "show", "music", "book")
FROM_ELSEWHERE = tuple(code for code in NAMES if code != "en")


@dataclass(frozen=True)
class Row:
    title: str
    content_type: str
    genre: str | None = None
    # Only items from the newest year the catalogue has for this type.
    newest: bool = False
    # Shown with large position numbers.
    ranked: bool = False
    # Only items made in one of these. Empty takes every item.
    languages: tuple[str, ...] = ()


HOME_ROWS = (
    Row("Top 10 films", "movie", ranked=True),
    Row("Top 10 shows", "show", ranked=True),
    Row("New films", "movie", newest=True),
    Row("Worlds beyond ours", "movie", "science fiction"),
    Row("Songs everyone knows", "music"),
    Row("Indian cinema", "movie", languages=INDIAN),
    Row("Crime you can't switch off", "show", "crime"),
    Row("Books people keep talking about", "book"),
    Row("Songs from India", "music", languages=INDIAN),
    Row("Korean dramas", "show", "drama", languages=("ko",)),
    Row("Animated and wonderful", "movie", "animation"),
    Row("Laugh out loud", "movie", "comedy"),
    Row("Anime", "show", "anime"),
    Row("Health and home", "health"),
    Row("Tools for the job", "industrial"),
    Row("Better with money", "finance", "personal finance"),
)

TYPE_ROWS = {
    "movie": (
        Row("Top 10 films", "movie", ranked=True),
        Row("New films", "movie", newest=True),
        Row("Indian cinema", "movie", languages=INDIAN),
        Row("Edge of your seat", "movie", "action"),
        Row("Far from Hollywood", "movie", languages=FROM_ELSEWHERE),
        Row("Worlds beyond ours", "movie", "science fiction"),
        Row("Laugh out loud", "movie", "comedy"),
        Row("Animated and wonderful", "movie", "animation"),
        Row("Love stories", "movie", "romance"),
        Row("Lights on for these", "movie", "horror"),
        Row("Based on a true story", "movie", "based on true story"),
        Row("Real life", "movie", "documentary"),
    ),
    "show": (
        Row("Top 10 shows", "show", ranked=True),
        Row("New shows", "show", newest=True),
        Row("Crime you can't switch off", "show", "crime"),
        Row("Korean dramas", "show", "drama", languages=("ko",)),
        Row("Indian shows", "show", languages=INDIAN),
        Row("Sci-fi and fantasy", "show", "sci-fi & fantasy"),
        Row("Comfort comedies", "show", "sitcom"),
        Row("Anime", "show", "anime"),
        Row("One season, one story", "show", "miniseries"),
        Row("Real life", "show", "documentary"),
    ),
    "book": (
        Row("Books people keep talking about", "book", ranked=True),
        Row("Written in another language", "book", languages=FROM_ELSEWHERE),
        Row("Fantasy", "book", "fantasy"),
        Row("Science fiction", "book", "science fiction"),
        Row("Mysteries", "book", "mystery"),
        Row("Romance", "book", "romance"),
        Row("Lives worth reading", "book", "biography"),
        Row("The mind", "book", "psychology"),
        Row("Building a business", "book", "entrepreneurship"),
    ),
    "music": (
        Row("Songs everyone knows", "music", ranked=True),
        Row("New songs", "music", newest=True),
        Row("Songs from India", "music", languages=INDIAN),
        Row("Far from the English charts", "music", languages=FROM_ELSEWHERE),
        Row("Pop", "music", "pop"),
        Row("Hip hop and rap", "music", "rap"),
        Row("Rock", "music", "rock"),
        Row("R&B", "music", "r&b"),
        Row("Latin", "music", "latin"),
        Row("Electronic", "music", "edm"),
    ),
    "health": (
        Row("Most reviewed", "health"),
        Row("Vitamins", "health", "vitamins"),
        Row("Massage and recovery", "health", "massage tools & equipment"),
        Row("Oral care", "health", "oral care"),
        Row("Sports nutrition", "health", "sports nutrition"),
        Row("Around the house", "health", "household supplies"),
    ),
    "industrial": (
        Row("Most reviewed", "industrial"),
        Row("Measure and inspect", "industrial", "measure & inspect"),
        Row("3D printing", "industrial", "additive manufacturing products"),
        Row("Laboratory", "industrial", "lab & scientific products"),
        Row("Electrical", "industrial", "industrial electrical"),
        Row("Safety", "industrial", "occupational health & safety products"),
    ),
    "finance": (
        Row("Better with money", "finance", "personal finance"),
        Row("Investing", "finance", "investing"),
        Row("Money and tax software", "finance", "software"),
        Row("Property", "finance", "real estate investment"),
        Row("Running a small business", "finance", "small business"),
    ),
}


def language_rows(language: str, content_type: str | None = None) -> tuple[Row, ...]:
    """The rows of one language's page, or of one type on it."""
    name, only = language_name(language), (language,)
    rows = (
        Row(f"Top 10 {name} films", "movie", ranked=True, languages=only),
        Row(f"{name} songs everyone knows", "music", languages=only),
        Row(f"New {name} films", "movie", newest=True, languages=only),
        Row(f"{name} shows", "show", languages=only),
        Row(f"New {name} songs", "music", newest=True, languages=only),
        Row(f"Written in {name}", "book", languages=only),
        Row("Edge of your seat", "movie", "action", languages=only),
        Row("Love stories", "movie", "romance", languages=only),
        Row("Laugh out loud", "movie", "comedy", languages=only),
        Row("Hard to guess", "movie", "thriller", languages=only),
        Row("Lights on for these", "movie", "horror", languages=only),
        Row(f"New {name} shows", "show", newest=True, languages=only),
        Row("Comfort comedies", "show", "comedy", languages=only),
        Row("Crime you can't switch off", "show", "crime", languages=only),
        Row("Real life", "movie", "documentary", languages=only),
    )
    return tuple(row for row in rows if content_type in (None, row.content_type))


class BrowseTables:
    """Catalogue positions by type, genre and language, best known first."""

    def __init__(self, recommender: QdrantRecommender):
        catalog = recommender.catalog

        def text(column: str) -> pd.Series:
            if column not in catalog.columns:
                return pd.Series("", index=catalog.index)
            return catalog[column].fillna("").astype(str).str.strip()

        self.types = text("content_type").str.lower().to_numpy()
        self.languages = text("language").to_numpy()
        self.genres = ("," + text("categories").str.lower().str.replace(r"\s*,\s*", ",", regex=True) + ",").to_numpy()
        self.has_cover = text("image_url").ne("").to_numpy()
        self.has_photo = text("backdrop_url").ne("").to_numpy()
        self.years = text("release_date").str.slice(0, 4).to_numpy()
        self.order = np.argsort(-recommender._prominence_array(), kind="stable")
        self._pools: dict[Row, np.ndarray] = {}

    def pool(self, row: Row) -> np.ndarray:
        cached = self._pools.get(row)
        if cached is not None:
            return cached
        of_type = (self.types == row.content_type) & self.has_cover
        if row.languages:
            of_type &= np.isin(self.languages, row.languages)
        if row.newest:
            years = self.years[of_type]
            this_year = str(date.today().year)
            newest = max((year for year in np.unique(years) if year.isdigit() and year <= this_year), default="")
            of_type &= (self.years == newest) & (newest != "")
        found = self.order[of_type[self.order]]
        if row.genre:
            wanted = f",{row.genre},"
            found = found[[wanted in genres for genres in self.genres[found]]]
        if row.content_type == "finance":
            # Open Library files novels about debt under "finance"; a shelf of them helps nobody.
            found = found[["fiction," not in genres.replace("nonfiction,", "") for genres in self.genres[found]]]
        self._pools[row] = found[:POOL_ITEMS]
        return self._pools[row]


def _tables(recommender: QdrantRecommender) -> BrowseTables:
    cached = getattr(recommender, "_browse_tables", None)
    if cached is None or len(cached.types) != len(recommender.catalog):
        cached = BrowseTables(recommender)
        recommender._browse_tables = cached
    return cached


def warm_up(recommender: QdrantRecommender) -> None:
    tables = _tables(recommender)
    for rows in (HOME_ROWS, *TYPE_ROWS.values()):
        for row in rows:
            tables.pool(row)


def _items(recommender: QdrantRecommender, positions: np.ndarray, audience: AudienceContext, limit: int) -> list[dict]:
    ids = recommender.catalog["global_id"].astype(str)
    chosen = [ids.iat[int(position)] for position in positions]
    return drop_duplicate_works(recommender._catalog_items(chosen, None, audience, limit * 2))[:limit]


def languages(recommender: QdrantRecommender, audience: AudienceContext, content_type: str | None = None) -> list[dict[str, Any]]:
    """The languages with enough here for a page of their own, most titles first.

    ``types`` are the kinds of title that fill a row there, ``titles`` how many there are of
    the kind asked for, or of all four.
    """
    tables = _tables(recommender)
    held = recommender.eligible_mask(audience) & tables.has_cover & (tables.languages != "") & (tables.languages != "en")
    counts: dict[str, dict[str, int]] = {}
    for kind in LANGUAGE_TYPES:
        for code, count in zip(*np.unique(tables.languages[held & (tables.types == kind)], return_counts=True)):
            if language_name(str(code)):
                counts.setdefault(str(code), {})[kind] = int(count)
    listed = []
    for code, by_type in counts.items():
        types = [kind for kind, count in by_type.items() if count >= FEWEST_IN_ROW]
        if content_type in types or content_type is None and types:
            titles = by_type[content_type] if content_type else sum(by_type.values())
            listed.append({"code": code, "name": language_name(code), "titles": titles, "types": types})
    return sorted(listed, key=lambda entry: (-entry["titles"], entry["code"]))


def hero_items(
    recommender: QdrantRecommender, audience: AudienceContext, content_type: str | None = None, today: date | None = None,
    language: str | None = None,
) -> list[dict[str, Any]]:
    """Today's hero: well-known titles, with a wide photo when their type has one."""
    tables = _tables(recommender)
    allowed = recommender.eligible_mask(audience)
    if content_type is None or content_type in VISUAL_TYPES:
        wanted = [content_type] if content_type else list(VISUAL_TYPES)
        usable = np.isin(tables.types, wanted) & tables.has_photo
    else:
        usable = np.zeros(len(tables.types), dtype=bool)
        first = language_rows(language, content_type) if language else TYPE_ROWS[content_type]
        usable[tables.pool(first[0])] = True
    if language:
        usable &= tables.languages == language
    best = tables.order[(usable & allowed)[tables.order]][:HERO_POOL]
    if not best.size:
        return []
    picker = random.Random(f"{today or date.today()}|{content_type or ''}{language or ''}")
    picked = np.array(picker.sample(best.tolist(), min(HERO_ITEMS * 2, best.size)))
    return _items(recommender, picked, audience, HERO_ITEMS)


def browse_rows(
    recommender: QdrantRecommender, audience: AudienceContext, content_type: str | None = None, language: str | None = None
) -> list[dict[str, Any]]:
    """The rows for the front page, for one type or for one language. An item appears in one unranked row only."""
    tables = _tables(recommender)
    allowed = recommender.eligible_mask(audience)
    shown: set[str] = set()
    rows = []
    if language:
        wanted = language_rows(language, content_type)
    else:
        wanted = TYPE_ROWS[content_type] if content_type else HOME_ROWS
    for row in wanted:
        pool = tables.pool(row)
        pool = pool[allowed[pool]]
        limit = 10 if row.ranked else ROW_ITEMS
        items = _items(recommender, pool[: limit * 6], audience, limit * 3)
        if not row.ranked:
            items = [item for item in items if item["global_id"] not in shown]
        items = items[:limit]
        if len(items) < FEWEST_IN_ROW:
            continue
        shown.update(item["global_id"] for item in items)
        rows.append({"title": row.title, "content_type": row.content_type, "ranked": row.ranked, "items": items})
    return rows


def because_you_liked(
    recommender: QdrantRecommender,
    user_id: str,
    audience: AudienceContext,
    content_type: str | None = None,
    limit: int = 2,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """The engine's "more like this" for a few of this person's likes, a different pair each day."""
    positions = recommender._catalog_position()
    tables = _tables(recommender)
    allowed = recommender.eligible_mask(audience)
    liked = sorted(
        gid for gid in recommender._liked_ids(user_id)
        if gid in positions and allowed[positions[gid]] and tables.has_cover[positions[gid]]
        and (content_type is None or tables.types[positions[gid]] == content_type)
    )
    random.Random(f"{today or date.today()}|{user_id}").shuffle(liked)
    # A film and a song say more about someone than two films, so spread the types first.
    first_of_type, rest, types = [], [], set()
    for gid in liked:
        kind = tables.types[positions[gid]]
        (rest if kind in types else first_of_type).append(gid)
        types.add(kind)

    rows = []
    shown: set[str] = set()
    for gid in (first_of_type + rest)[: limit * 2]:
        seed = recommender._catalog_items([gid], None, audience, 1)
        results = recommender.recommend_from_item(gid, top_k=ROW_ITEMS, user_id=user_id, audience=audience)
        items = [item for item in results if item.get("image_url") and item["global_id"] not in shown]
        if not seed or len(items) < 5:
            continue
        shown.update(item["global_id"] for item in items)
        rows.append({
            "title": f"Because you liked {seed[0]['title']}",
            "content_type": seed[0]["content_type"],
            "ranked": False,
            "seed": seed[0],
            "items": items,
        })
        if len(rows) == limit:
            break
    return rows
