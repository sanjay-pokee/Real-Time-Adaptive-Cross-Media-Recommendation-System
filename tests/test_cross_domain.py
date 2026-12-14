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


# ---------------------------------------------------------------------------
# Gated setting
# ---------------------------------------------------------------------------

def _context(item_text, user_graph, item_graph, entities, exclude=None):
    import torch

    from models.graph.evaluate_hybrid_ablation import Context

    cpu = torch.device("cpu")
    by_entity, by_item, norms, _ = typed_entity_matrix(entities, cpu)
    n = item_text.shape[0]
    return Context(
        device=cpu, item_text=item_text, has_text=torch.ones(n, dtype=torch.bool),
        user_graph=user_graph, item_graph=item_graph, item_by_entity=by_entity, entity_by_item=by_item,
        entities_per_item=torch.zeros(n), popularity=torch.zeros(n), kg_mode="typed", typed_norms=norms,
        exclude=exclude,
    )


def _gated_fixture():
    """Three books and two films; the joint space orders them m0, b0, b1, m1, b2."""
    import numpy as np
    import torch

    from models.graph.evaluate_cross_domain import GatedContext

    gen = torch.Generator().manual_seed(0)
    joint_order = ["m0", "b0", "b1", "m1", "b2"]
    books = ["b0", "b1", "b2"]
    columns = np.array([joint_order.index(b) for b in books])
    text = torch.nn.functional.normalize(torch.randn(5, 8, generator=gen), dim=1)
    entities = {"b0": {"WRITTEN_BY@person:a", "IN_GENRE@cat:x"}, "b1": {"WRITTEN_BY@person:a"},
                "b2": {"IN_GENRE@cat:x"}, "m0": {"DIRECTED_BY@person:a"}, "m1": {"IN_GENRE@cat:x"}}
    target = _context(text[columns], torch.randn(2, 4, generator=gen), torch.randn(3, 4, generator=gen),
                      [entities[b] for b in books])
    joint = _context(text, torch.randn(2, 4, generator=gen), torch.randn(5, 4, generator=gen),
                     [entities[i] for i in joint_order],
                     exclude=torch.tensor([i.startswith("m") for i in joint_order]))
    item_of = np.full(5, -1)
    item_of[columns] = np.arange(3)
    ctx = GatedContext(target=target, joint=joint, target_columns=torch.as_tensor(columns),
                       target_item_of=item_of, target_row_of=np.array([1, 0]), weights={})
    # Joint user row 0 is target row 1: b0, then the film m0, then b1.
    return ctx, columns, [np.array([1, 0, 2])], [np.array([0, 1])]


def test_gated_at_zero_is_the_target_setting_and_at_one_the_both_setting():
    import torch

    from models.graph.evaluate_cross_domain import GATED_SIGNALS, gated_signals
    from models.graph.evaluate_hybrid_ablation import batch_signals

    ctx, columns, joint_history, target_history = _gated_fixture()
    target, _ = batch_signals([1], target_history, ctx.target)
    joint, joint_seen = batch_signals([0], joint_history, ctx.joint)

    ctx.weights = {name: 0.0 for name in GATED_SIGNALS}
    signals, seen = gated_signals([0], joint_history, ctx)
    assert torch.equal(seen, joint_seen)
    for name in ("sem", *GATED_SIGNALS):
        assert torch.equal(signals[name][:, columns], target[name]), name

    ctx.weights = {name: 1.0 for name in GATED_SIGNALS}
    signals, _ = gated_signals([0], joint_history, ctx)
    for name in GATED_SIGNALS:
        assert torch.equal(signals[name], joint[name]), name
    # The semantic query stays the latest book, never the film.
    assert torch.equal(signals["sem"][:, columns], target["sem"])

    ctx.weights = {"ema": 0.5, "graph": 0.25, "kg": 0.1}
    signals, _ = gated_signals([0], joint_history, ctx)
    expected = 0.75 * target["graph"] + 0.25 * joint["graph"][:, columns]
    assert torch.allclose(signals["graph"][:, columns], expected)


def test_source_weight_ties_go_to_ignoring_the_source(monkeypatch):
    import numpy as np
    import torch

    import models.graph.evaluate_cross_domain as cross

    ctx, _, joint_history, _ = _gated_fixture()
    # Every weight scores alike: the source history must then be ignored.
    monkeypatch.setattr(cross, "per_user_metrics", lambda scores, mask: {"ndcg@20": torch.ones(scores.shape[0])})
    chosen, board = cross.choose_source_weights(["u"], {"u": 0}, {"u": joint_history[0]}, {"u": np.array([4])},
                                                ctx, 8)
    assert chosen == {name: 0.0 for name in cross.GATED_SIGNALS}
    assert set(board["kg"]) == {str(w) for w in cross.SOURCE_WEIGHTS}


def test_history_buckets_group_users_by_target_items():
    import numpy as np

    from models.graph.evaluate_cross_domain import history_buckets

    sizes = np.array([3, 3, 4, 5, 8, 25])
    target = np.array([0.1, 0.2, 0.0, 0.0, 0.3, 0.5])
    rows = history_buckets(sizes, {"target": target, "gated": target + 0.1}, upper_bounds=(3, 5, 9, 19, None))
    assert [(r["history"], r["users"]) for r in rows] == [("up to 3", 2), ("4-5", 2), ("6-9", 1), ("20+", 1)]
    assert rows[0]["ndcg@20"]["target"] == pytest.approx(0.15)
    assert rows[0]["ndcg@20"]["gated"] == pytest.approx(0.25)
    assert 0.0 < rows[1]["p_gated"] <= 1.0


def test_markdown_reads_two_and_three_setting_reports():
    from models.graph.evaluate_cross_domain import markdown

    def report(settings):
        cell = {"ndcg@20": 0.05, "recall@20": 0.1}
        out = {
            "data": {"shared_users": 10, "target_train": 20, "target_val": 10, "target_test": 20,
                     "source_history": 30, "knowledge_graph_bridges": {}},
            "protocol": {"source_history": "before", "graph_scoring": "dot", "kg_mode": "typed", "encoder": "m"},
            "domains": {"source": "Movies", "target": "Books"},
            "settings": {s: {} for s in settings},
            "results": {"S+E+G+K": {s: cell for s in settings}},
        }
        for s in settings[1:]:
            out[f"wilcoxon_{s}_vs_target_ndcg@20"] = {"S+E+G+K": 0.5}
        return out

    old = markdown(report(["target", "both"]))
    assert "| S+E+G+K | 0.0500 | 0.0500 | +0.0% | 5.0e-01 | 0.1000 | 0.1000 |" in old
    new = report(["target", "both", "gated"])
    new["settings"]["gated"]["source_weights"] = {"ema": 0.1, "graph": 0.0, "kg": 0.25}
    new["by_target_history"] = [{"history": "up to 3", "users": 5, "ndcg@20": {"target": 0.04, "both": 0.04,
                                 "gated": 0.05}, "p_both": 1.0, "p_gated": 0.01}]
    text = markdown(new)
    assert "EMA 0.1, LightGCN 0, KG 0.25" in text
    assert "| up to 3 | 5 | 0.0400 | 0.0400 | +0.0% | 1.0e+00 | 0.0500 | +25.0% | 1.0e-02 |" in text
