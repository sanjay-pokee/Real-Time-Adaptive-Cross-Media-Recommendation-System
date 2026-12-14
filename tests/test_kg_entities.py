"""Person entities parsed from Amazon metadata for the people-aware knowledge graph."""

from __future__ import annotations

import pandas as pd
import torch

from models.graph.evaluate_hybrid_ablation import item_entities, typed_entity_matrix
from models.graph.kg_entities import store_credits, with_people

# Store strings as they appear in the Amazon Reviews 2023 metadata.
CAST_AWAY = ("Tom Hanks  (Actor),     Helen Hunt  (Actor),     Robert Zemeckis  (Director)    "
             "&                   0                  more   Rated:    PG-13    Format: DVD")
FORREST_GUMP = ("Tom Hanks  (Actor),     Robin Wright  (Actor),     Robert Zemeckis  (Director)    "
                "&                   0                  more   Rated:    PG-13    Format: Blu-ray")
COMPILATION = "Various  (Actor),     N/A  (Director)    Format: DVD"


def metadata(categories: list[str], stores: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"categories": categories, "store": stores, "main_category": ["Main"] * len(stores)})


def first_two_overlap(entities: list[set[str]]) -> float:
    """Typed-graph dot product of the first two items' weighted entity rows."""
    rows = typed_entity_matrix(entities, torch.device("cpu"))[0].to_dense()
    return float(rows[0] @ rows[1])


def test_placeholder_credits_link_nothing():
    assert store_credits(COMPILATION) == []
    assert store_credits("Various Artists (Actor), Jane Roe (Director)") == [("jane roe", "DIRECTED_BY")]
    assert store_credits("Peter Ackroyd (Author)   Format: Kindle Edition") == [("peter ackroyd", "WRITTEN_BY")]


def test_two_films_meet_through_their_people():
    meta = metadata(["Movies & TV, Drama", "Movies & TV, Comedy", "Movies & TV, Drama"],
                    [CAST_AWAY, FORREST_GUMP, COMPILATION])
    paper = item_entities(meta)
    people = with_people(paper, meta["store"])
    cast_away, gump, compilation = people
    # The paper's entities stay; the people come on top.
    assert paper[0] <= cast_away and paper[1] <= gump
    assert {"STARS@person:tom hanks", "DIRECTED_BY@person:robert zemeckis"} <= cast_away & gump
    assert "STARS@person:helen hunt" in cast_away - gump
    # Without people the two films share only the domain labels: their credit lines differ.
    assert paper[0] & paper[1] == {"cat:movies & tv", "main:main"}
    # "Various" and "N/A" credit no one.
    assert compilation == paper[2]
    assert first_two_overlap(people) > first_two_overlap(paper)


def test_items_without_credits_keep_the_paper_entities():
    meta = metadata(["Health & Household, Vitamins", "Health & Household, Vitamins, Fish Oil"],
                    ["Nature Made", "WobbleWorks (HK) Ltd"])
    paper = item_entities(meta)
    assert with_people(paper, meta["store"]) == paper
