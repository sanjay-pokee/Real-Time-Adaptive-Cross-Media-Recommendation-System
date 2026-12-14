"""Entities parsed from Amazon metadata for the people-aware knowledge graph."""

from __future__ import annotations

import pandas as pd

from models.graph.kg_entities import linked_item_entities, store_brand, store_credits

# Store strings as they appear in the Amazon Reviews 2023 metadata.
CAST_AWAY = ("Tom Hanks  (Actor),     Helen Hunt  (Actor),     Robert Zemeckis  (Director)    "
             "&                   0                  more   Rated:    PG-13    Format: DVD")
FORREST_GUMP = ("Tom Hanks  (Actor),     Robin Wright  (Actor),     Robert Zemeckis  (Director)    "
                "&                   0                  more   Rated:    PG-13    Format: Blu-ray")
COMPILATION = "Various  (Actor),     N/A  (Director)    Format: DVD"


def test_placeholder_credits_link_nothing():
    assert store_credits(COMPILATION) == []
    assert store_credits("Various Artists (Actor), Jane Roe (Director)") == [("jane roe", "DIRECTED_BY")]


def test_store_brand_only_for_brands():
    assert store_brand("Nature Made") == "nature made"
    assert store_brand("  3M  ") == "3m"
    assert store_brand(CAST_AWAY) == ""
    assert store_brand(COMPILATION) == ""
    assert store_brand("Format: DVD") == ""
    assert store_brand("Unknown") == ""
    assert store_brand(None) == ""


def test_two_films_meet_through_their_people_not_the_credit_line():
    meta = pd.DataFrame({
        "categories": ["Movies & TV, Drama", "Movies & TV, Comedy, Drama", "Movies & TV, Kids & Family",
                       "Movies & TV, Comedy"],
        "store": [CAST_AWAY, FORREST_GUMP, COMPILATION, "Disney"],
    })
    cast_away, gump, compilation, disney = linked_item_entities(meta)
    shared = cast_away & gump
    assert {"STARS@person:tom hanks", "DIRECTED_BY@person:robert zemeckis", "IN_GENRE@cat:drama"} <= shared
    assert "STARS@person:helen hunt" in cast_away - gump
    # "Movies & TV" is on every item (and so are its halves): a domain label, dropped.
    assert not any(e.endswith(("movies & tv", ":movies", ":tv")) for e in cast_away | gump | compilation)
    # "Kids & Family" is kept, and split.
    assert {"IN_GENRE@cat:kids & family", "IN_GENRE@cat:kids", "IN_GENRE@cat:family"} <= compilation
    assert not any("person:" in e or "store:" in e for e in compilation)
    assert "MADE_BY@store:disney" in disney


def test_brand_products_keep_their_brand():
    meta = pd.DataFrame({
        "categories": ["Health & Household, Vitamins", "Health & Household, Vitamins, Fish Oil",
                       "Health & Household, Oral Care", "Health & Household, Oral Care, Floss"],
        "store": ["Nature Made", "Nature Made", "Colgate", "Oral-B"],
    })
    first, second, third, _ = linked_item_entities(meta)
    assert "MADE_BY@store:nature made" in first & second
    assert "IN_GENRE@cat:vitamins" in first & second
    assert third == {"IN_GENRE@cat:oral care", "MADE_BY@store:colgate"}
