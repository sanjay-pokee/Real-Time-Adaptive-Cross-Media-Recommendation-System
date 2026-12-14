"""Cross-domain benchmark: shared users, leak-free split and the entities that bridge domains."""

from __future__ import annotations

import pandas as pd
import pytest

from models.graph.evaluate_cross_domain import (
    DOMAIN_COLUMN,
    bridge_stats,
    cross_item_entities,
    genre_labels,
    select_shared_users,
    split_cross_domain,
    store_credits,
)
from models.graph.evaluate_hybrid_ablation import typed_entity_matrix


# Store strings as they appear in the Amazon Reviews 2023 metadata.
MOVIE_STORE = ("Clint Eastwood  (Actor),     Bernadette Peters  (Actor),     Buddy Van Horn  (Director)    "
               "&                   0                  more   Rated:    PG-13    Format: DVD")
INVERTED_STORE = "Bill, Kristina  (Actor),     Rocks, Paddy  (Actor),     Cope, Moyna  (Director)    Format: DVD"
BOOK_STORE = "Marcus Luttrell (Author),  James D. Hornfischer"
KINDLE_STORE = "Remington Kane (Author)   Format: Kindle Edition"


def test_store_credits_movies_and_books():
    assert store_credits(MOVIE_STORE) == [
        ("clint eastwood", "STARS"), ("bernadette peters", "STARS"), ("buddy van horn", "DIRECTED_BY"),
    ]
    assert store_credits(INVERTED_STORE) == [
        ("kristina bill", "STARS"), ("paddy rocks", "STARS"), ("moyna cope", "DIRECTED_BY"),
    ]
    # A name without a role is skipped; the format tail never becomes a person.
    assert store_credits(BOOK_STORE) == [("marcus luttrell", "WRITTEN_BY")]
    assert store_credits(KINDLE_STORE) == [("remington kane", "WRITTEN_BY")]


def test_store_credits_skip_other_roles_and_empty_values():
    assert store_credits("Sandra Wilde (Editor)") == []
    assert store_credits("Rated:    NR    Format: Unknown Binding") == []
    assert store_credits(None) == []
    assert store_credits("") == []


def test_genre_labels_split_compound_labels():
    labels = genre_labels("Books, Children's Books, Science Fiction & Fantasy")
    assert {"books", "children's books", "science fiction & fantasy", "science fiction", "fantasy"} <= labels
    # The metadata joins categories with ", ", which also splits "Arts, Entertainment, and Culture".
    assert "culture" in genre_labels("Arts, Entertainment, and Culture")


def test_cross_entities_bridge_a_film_and_a_book():
    meta = pd.DataFrame({
        "categories": [
            "Movies & TV, Science Fiction", "Movies & TV, Drama",
            "Books, Science Fiction & Fantasy", "Books, Literature & Fiction",
        ],
        "store": [
            "Denis Villeneuve (Director), Frank Herbert (Writer)  Format: Blu-ray",
            "Clint Eastwood (Actor)", "Frank Herbert (Author)", "Peter Ackroyd (Author)",
        ],
    })
    domains = ["source", "source", "target", "target"]
    entities = cross_item_entities(meta, domains)
    # "Movies & TV" and "Books" are on every item of their domain: domain markers, dropped.
    assert not any("movies & tv" in e for e in entities[0])
    assert not any("cat:books" in e for e in entities[2])
    assert "WRITTEN_BY@person:frank herbert" in entities[0]
    assert "WRITTEN_BY@person:frank herbert" in entities[2]
    assert "IN_GENRE@cat:science fiction" in entities[0] & entities[2]
    stats = bridge_stats(entities, domains)
    assert stats["shared_people"] == 1 and stats["shared_genres"] == 1
    assert stats["source_items_on_a_shared_entity"] == 1
    assert stats["target_items_on_a_shared_entity"] == 1

    # In the typed graph the film and the book now score against each other.
    by_entity, _, _, num_entities = typed_entity_matrix(entities, __import__("torch").device("cpu"))
    dense = by_entity.to_dense().numpy()
    assert num_entities == 2  # only the two shared nodes have degree >= 2
    assert (dense[0] @ dense[2]) > 0


def _frame(rows):
    return pd.DataFrame(rows, columns=["user_id", "entity_id", "timestamp", DOMAIN_COLUMN])


def test_shared_users_need_both_domains():
    source = _frame([("u1", f"m{i}", i, "source") for i in range(3)]
                    + [("u2", f"m{i}", i, "source") for i in range(3)])
    target = _frame([("u1", f"b{i}", 10 + i, "target") for i in range(5)]
                    + [("u3", f"b{i}", 10 + i, "target") for i in range(5)])
    joint = select_shared_users(source, target, min_source=2, min_target=5, min_item=1, max_users=0, seed=0)
    assert set(joint["user_id"]) == {"u1"}
    assert set(joint[DOMAIN_COLUMN]) == {"source", "target"}


def test_split_drops_source_events_after_the_first_held_out_target_event():
    rows = [("u", f"b{i}", t, "target") for i, t in enumerate([10, 20, 30, 40, 50, 60])]
    rows += [("u", "m_early", 5, "source"), ("u", "m_mid", 45, "source"), ("u", "m_late", 55, "source")]
    frame = _frame(rows)
    train, val, test, source = split_cross_domain(frame)
    assert list(test["entity_id"]) == ["b4", "b5"]
    assert list(val["entity_id"]) == ["b3"]          # held out from t=40 on
    assert list(source["entity_id"]) == ["m_early"]  # 45 and 55 come after it
    _, _, _, everything = split_cross_domain(frame, source_all=True)
    assert len(everything) == 3
    assert set(train["entity_id"]) == {"b0", "b1", "b2"}


@pytest.mark.parametrize("store", ["", "Format: DVD", "&  0  more"])
def test_store_credits_never_invents_people(store):
    assert store_credits(store) == []
