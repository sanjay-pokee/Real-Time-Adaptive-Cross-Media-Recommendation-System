"""What someone keeps: the titles they liked, saved, put off for later or finished, latest first."""

from __future__ import annotations

from typing import Any

from backend.audience import AudienceContext
from backend.qdrant_recommender import QdrantRecommender

# The shelves of the library page, and the button that puts a title on each.
SHELVES = {"liked": "like", "saved": "bookmark", "watch_later": "watch_later", "finished": "complete"}
SHELF_ITEMS = 300


def shelves(recommender: QdrantRecommender, kept: dict[str, list[str]], audience: AudienceContext) -> dict[str, dict[str, Any]]:
    """Each shelf's titles this viewer may see, and how many are kept back because no age is set."""
    positions = recommender._catalog_position()
    allowed = recommender.eligible_mask(audience)
    ask_age = audience.age is None and not audience.safe_mode
    filled = {}
    for shelf, event in SHELVES.items():
        held = [gid for gid in kept.get(event, []) if gid in positions]
        filled[shelf] = {
            "items": recommender._catalog_items(held, None, audience, SHELF_ITEMS),
            "hidden": sum(not allowed[positions[gid]] for gid in held) if ask_age else 0,
        }
    return filled
