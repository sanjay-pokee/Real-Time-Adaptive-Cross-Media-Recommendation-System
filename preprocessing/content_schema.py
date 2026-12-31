"""Shared schema definitions for the unified content catalog."""

from dataclasses import dataclass
from typing import Optional


# Ordered list of all columns in content_catalog.csv.
CONTENT_COLUMNS = [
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
    "image_url",
    "metadata_text",
    "embedding_text",
    "text_hash",
]

# Audience metadata derived after normalization by preprocessing.audience_tagging.
# Kept separate from CONTENT_COLUMNS so the per-dataset normalizers stay unaware
# of it: they emit the base schema, the audience pass appends these.
AUDIENCE_COLUMNS = ["domain", "maturity", "audience_min_age", "risk_tier"]

# Artwork attached after normalization, for the same reason as the audience
# columns: it is keyed by ids that only exist once a row has been normalized.
#
# `image_url` in CONTENT_COLUMNS is the portrait cover - a 2:3 movie poster, an
# album sleeve, a book jacket. `backdrop_url` is the landscape still, which is a
# different picture and not a crop of the first, so a detail view can show a wide
# banner without stretching a poster to fit. Only movies have one; every other
# source ships nothing equivalent, and those rows carry an empty string.
MEDIA_COLUMNS = ["backdrop_url"]

# The language a film, show, song or book was made in, as an ISO 639 code (the names are in
# backend/languages.py), and its title there where that differs: "La casa de papel" for Money
# Heist. Empty for products, and wherever the source does not say.
LANGUAGE_COLUMNS = ["language", "original_title"]

# The full on-disk catalog schema.
CATALOG_COLUMNS = CONTENT_COLUMNS + AUDIENCE_COLUMNS + MEDIA_COLUMNS + LANGUAGE_COLUMNS

# Columns that must always be present and non-empty for a valid row.
REQUIRED_NON_EMPTY = ["global_id", "title", "embedding_text", "text_hash"]


def make_global_id(content_type: str, source: str, source_id: str) -> str:
    """Build the stable primary key: {content_type}:{source}:{source_id}."""
    return f"{content_type}:{source}:{source_id}"


@dataclass(frozen=True)
class ContentRecord:
    global_id: str
    content_type: str
    source: str
    source_id: str
    title: str
    description: str
    creators: str
    categories: str
    release_date: Optional[str]
    popularity: Optional[float]
    rating: Optional[float]
    image_url: str
    metadata_text: str
    embedding_text: str
    text_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "global_id": self.global_id,
            "content_type": self.content_type,
            "source": self.source,
            "source_id": self.source_id,
            "title": self.title,
            "description": self.description,
            "creators": self.creators,
            "categories": self.categories,
            "release_date": self.release_date,
            "popularity": self.popularity,
            "rating": self.rating,
            "image_url": self.image_url,
            "metadata_text": self.metadata_text,
            "embedding_text": self.embedding_text,
            "text_hash": self.text_hash,
        }
