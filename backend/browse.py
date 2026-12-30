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
from backend.qdrant_recommender import QdrantRecommender, drop_duplicate_works

ROW_ITEMS = 18
HERO_ITEMS = 6
# The hero changes daily, but only among titles nearly everyone has heard of.
HERO_POOL = 60
# Best-known items kept per (type, genre); an age limit then thins them out.
POOL_ITEMS = 500
VISUAL_TYPES = ("movie", "show")


@dataclass(frozen=True)
class Row:
    title: str
    content_type: str
    genre: str | None = None
    # Only items from the newest year the catalogue has for this type.
    newest: bool = False
    # Shown with large position numbers.
    ranked: bool = False


HOME_ROWS = (
    Row("Top 10 films", "movie", ranked=True),
    Row("Top 10 shows", "show", ranked=True),
    Row("New films", "movie", newest=True),
    Row("Worlds beyond ours", "movie", "science fiction"),
    Row("Songs everyone knows", "music"),
    Row("Crime you can't switch off", "show", "crime"),
    Row("Books people keep talking about", "book"),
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
        Row("Edge of your seat", "movie", "action"),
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
        Row("Sci-fi and fantasy", "show", "sci-fi & fantasy"),
        Row("Comfort comedies", "show", "sitcom"),
        Row("Anime", "show", "anime"),
        Row("One season, one story", "show", "miniseries"),
        Row("Real life", "show", "documentary"),
    ),
    "book": (
        Row("Books people keep talking about", "book", ranked=True),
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


class BrowseTables:
    """Catalogue positions by type and genre, best known first."""

    def __init__(self, recommender: QdrantRecommender):
        catalog = recommender.catalog

        def text(column: str) -> pd.Series:
            if column not in catalog.columns:
                return pd.Series("", index=catalog.index)
            return catalog[column].fillna("").astype(str).str.strip()

        self.types = text("content_type").str.lower().to_numpy()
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
        if row.newest:
            years = self.years[of_type]
            this_year = str(date.today().year)
            newest = max((year for year in np.unique(years) if year.isdigit() and year <= this_year), default="")
            of_type &= (self.years == newest) & (newest != "")
        if row.genre:
            wanted = f",{row.genre},"
            of_type &= np.fromiter((wanted in genres for genres in self.genres), dtype=bool, count=len(self.genres))
        if row.content_type == "finance":
            # Open Library files novels about debt under "finance"; a shelf of them helps nobody.
            of_type &= np.fromiter(("fiction," not in genres.replace("nonfiction,", "") for genres in self.genres),
                                   dtype=bool, count=len(self.genres))
        self._pools[row] = self.order[of_type[self.order]][:POOL_ITEMS]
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


def hero_items(
    recommender: QdrantRecommender, audience: AudienceContext, content_type: str | None = None, today: date | None = None
) -> list[dict[str, Any]]:
    """Today's hero: well-known titles, with a wide photo when their type has one."""
    tables = _tables(recommender)
    allowed = recommender.eligible_mask(audience)
    if content_type is None or content_type in VISUAL_TYPES:
        wanted = [content_type] if content_type else list(VISUAL_TYPES)
        usable = np.isin(tables.types, wanted) & tables.has_photo
    else:
        usable = np.zeros(len(tables.types), dtype=bool)
        usable[tables.pool(TYPE_ROWS[content_type][0])] = True
    best = tables.order[(usable & allowed)[tables.order]][:HERO_POOL]
    if not best.size:
        return []
    picker = random.Random(f"{today or date.today()}|{content_type or ''}")
    picked = np.array(picker.sample(best.tolist(), min(HERO_ITEMS * 2, best.size)))
    return _items(recommender, picked, audience, HERO_ITEMS)


def browse_rows(
    recommender: QdrantRecommender, audience: AudienceContext, content_type: str | None = None
) -> list[dict[str, Any]]:
    """The rows for the front page, or for one type. An item appears in one unranked row only."""
    tables = _tables(recommender)
    allowed = recommender.eligible_mask(audience)
    shown: set[str] = set()
    rows = []
    for row in TYPE_ROWS[content_type] if content_type else HOME_ROWS:
        pool = tables.pool(row)
        pool = pool[allowed[pool]]
        limit = 10 if row.ranked else ROW_ITEMS
        items = _items(recommender, pool[: limit * 6], audience, limit * 3)
        if not row.ranked:
            items = [item for item in items if item["global_id"] not in shown]
        items = items[:limit]
        # Two or three pictures in a full-width row read as something broken.
        if len(items) < 5:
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
