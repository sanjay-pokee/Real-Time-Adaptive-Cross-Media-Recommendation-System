"""Learned knowledge graph, per-user fusion gate and the popularity-controlled benchmark (CPU, no downloads)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from models.graph.evaluate_hybrid_ablation import (
    Context,
    batch_signals,
    combine,
    entity_matrix,
    per_user_metrics,
    split_train_val_test,
    typed_entity_matrix,
    typed_kg_scores,
)
from models.graph.evaluate_learned_fusion import (
    FEATURES,
    FULL,
    FULL_NEARBY,
    GATE_NEARBY,
    GLOBAL_NEARBY,
    NEARBY,
    NEARBY_STEPS,
    NEARBY_SYSTEMS,
    SIGNALS,
    STEPS,
    SYSTEMS,
    Bench,
    GATE,
    GLOBAL,
    build_pool,
    fuse,
    grid_search,
    kg_training_cases,
    label,
    pool_error,
    pool_ndcg,
    system_gaps,
    weight_grid,
)
from models.graph.learned_fusion import FusionGate, LearnedKG, history_mask, train_gate, train_kg
from models.graph.nearby import Nearby, nearby_counts

CPU = torch.device("cpu")
_ENTITIES = [
    {"store:acme", "cat:tools", "main:industrial"},
    {"store:acme", "cat:lab", "main:industrial"},
    {"cat:tools", "main:industrial", "DIRECTED_BY@person:x", "STARS@person:x"},
    {"cat:tools", "cat:lab", "main:industrial", "STARS@person:x"},
    {"cat:lab", "store:solo"},
]


def _bench(num_items: int = 60, num_users: int = 12, seed: int = 0) -> tuple[Bench, dict, dict]:
    rng = np.random.default_rng(seed)
    entities = [{f"cat:{rng.integers(6)}", f"store:{rng.integers(15)}", f"main:{rng.integers(2)}"} for _ in range(num_items)]
    text = torch.nn.functional.normalize(torch.as_tensor(rng.normal(size=(num_items, 16)), dtype=torch.float32), dim=1)
    users = torch.as_tensor(rng.normal(size=(num_users, 8)), dtype=torch.float32)
    items = torch.as_tensor(rng.normal(size=(num_items, 8)), dtype=torch.float32)
    overlap = entity_matrix(entities, CPU)
    popularity = torch.as_tensor(rng.integers(1, 6, num_items), dtype=torch.float32).log1p()
    ctx = Context(device=CPU, item_text=text, has_text=torch.ones(num_items, dtype=torch.bool), user_graph=users,
                  item_graph=items, item_by_entity=overlap[0], entity_by_item=overlap[1], entities_per_item=overlap[2],
                  popularity=popularity)
    norm = torch.nn.functional.normalize
    bench = Bench(ctx=ctx, user_cosine=norm(users, dim=1), item_cosine=norm(items, dim=1),
                  typed=typed_entity_matrix(entities, CPU)[:3], kg=LearnedKG(entities, CPU),
                  popularity=popularity / popularity.max(),
                  item_order=torch.as_tensor(rng.random(num_items), dtype=torch.float32),
                  user_order=torch.as_tensor(rng.random(num_users), dtype=torch.float32))
    histories, targets = {}, {}
    for u in range(num_users):
        picked = rng.choice(num_items, size=5, replace=False)
        histories[str(u)], targets[str(u)] = picked[:4], picked[4:]
    return bench, histories, targets


def test_untrained_graph_is_the_typed_score():
    seen = torch.tensor([[True, False, False, False, False], [False, True, True, False, False]])
    expected = typed_kg_scores(seen, *typed_entity_matrix(_ENTITIES, CPU)[:3])
    kg = LearnedKG(_ENTITIES, CPU, structure=False)
    assert "IN_DOMAIN" not in kg.relations
    torch.testing.assert_close(kg(seen).detach(), expected, atol=1e-5, rtol=1e-4)


def test_every_graph_weight_can_learn():
    kg = LearnedKG(_ENTITIES, CPU)
    assert kg.relations == ("DIRECTED_BY", "STARS", "MADE_BY", "IN_GENRE", "IN_DOMAIN")
    seen = history_mask([np.array([0, 3]), np.array([1, 2])], 5, CPU)
    kg(seen).square().sum().backward()
    assert torch.isfinite(kg.log_relation.grad).all() and torch.isfinite(kg.shape.grad).all()
    assert (kg.log_relation.grad != 0).all()


def test_training_finds_the_relation_that_predicts():
    # The next item always shares the brand; the category is noise.
    rng = np.random.default_rng(0)
    entities = [{f"store:{i // 4}", f"cat:{rng.integers(8)}"} for i in range(80)]
    cases = [rng.permutation(np.arange(4 * b, 4 * b + 4))[:3] for b in rng.integers(0, 20, 300)]
    kg = LearnedKG(entities, CPU)
    before = kg.describe()
    losses = train_kg(kg, [c[:2] for c in cases], np.array([c[2] for c in cases]), torch.zeros(80), epochs=6, batch_size=64)
    after = kg.describe()
    assert losses[-1] < losses[0]
    assert after["MADE_BY"] / after["IN_GENRE"] > before["MADE_BY"] / before["IN_GENRE"]


def test_graph_training_uses_only_training_items():
    histories, targets = kg_training_cases({"a": np.array([3, 1, 2]), "b": np.array([7])})
    assert [h.tolist() for h in histories] == [[3, 1]] and targets.tolist() == [2]


def test_popularity_no_longer_decides_ties():
    bench, histories, _ = _bench()
    signals, seen = bench.signals([0, 1], [histories["0"], histories["1"]])
    flat = {**signals, "Ko": torch.ones_like(signals["Ko"])}  # every item tied
    top = fuse(flat, ("Ko",), torch.ones(1), seen).topk(10, dim=1).indices
    assert top[0].tolist() != top[1].tolist()  # the order differs by user
    # The older benchmark ranks the same tie by popularity.
    old, old_seen = batch_signals([0, 1], [histories["0"], histories["1"]], bench.ctx)
    old_top = combine({**old, "kg": torch.ones_like(old["kg"])}, {"kg": 1.0}, old_seen).topk(10, dim=1).indices
    popularity = bench.ctx.popularity
    assert popularity[old_top].mean() > popularity[top].mean()


def test_pool_ranks_like_the_whole_catalogue():
    bench, histories, targets = _bench()
    users, rows = list(histories), {u: int(u) for u in histories}
    pool = build_pool(users, rows, histories, targets, bench, batch_size=5, top=60)
    tests = [(s, w) for s in SYSTEMS for w in weight_grid(len(s))[:: max(1, len(weight_grid(len(s))) // 5)]]
    assert pool_error(users, rows, histories, targets, bench, pool, tests, batch_size=5) < 1e-6
    assert pool.features.shape == (len(users), len(FEATURES)) and torch.isfinite(pool.features).all()


def test_grid_search_matches_scoring_one_weighting_at_a_time():
    bench, histories, targets = _bench()
    users, rows = list(histories), {u: int(u) for u in histories}
    pool = build_pool(users, rows, histories, targets, bench, batch_size=12, top=60)
    system = ("S", "G", "P")
    grid, scores = grid_search(system_gaps(pool, system, CPU), pool.valid, max_cells=5000)
    assert scores.shape == (len(users), 49)
    signals, seen = bench.signals([rows[u] for u in users], [histories[u] for u in users])
    relevant = history_mask([targets[u] for u in users], bench.ctx.num_items, CPU)
    for c in (0, 20, 48):
        exact = per_user_metrics(fuse(signals, system, torch.as_tensor(grid[c]), seen), relevant)["ndcg@20"]
        np.testing.assert_allclose(scores[:, c].float().numpy(), exact.numpy(), atol=1e-3)


def test_gate_starts_at_the_global_weights():
    base = torch.tensor([1.0, 0.2, 0.8])
    weights = FusionGate(base, 4)(torch.randn(5, 4))
    torch.testing.assert_close(weights.detach(), base.expand(5, 3))


def test_gate_learns_which_signal_each_group_needs():
    # Group A's held-out item is ranked by signal 0, group B's by signal 1; the feature says which.
    gen = torch.Generator().manual_seed(0)
    group = torch.arange(400) % 2
    gaps = torch.rand(400, 50, 3, generator=gen) - 0.3  # last column: tie-break
    gaps[group == 0, :, 0] -= 0.6
    gaps[group == 1, :, 1] -= 0.6
    features, valid = (group * 2.0 - 1.0).unsqueeze(1), torch.ones(400, 50, dtype=torch.bool)
    base = torch.tensor([1.0, 1.0])
    scores = {}
    for personal in (False, True):
        gate = train_gate(gaps[..., :-1], valid, features, base, l2=1e-4, personal=personal, steps=150)
        scores[personal] = float(pool_ndcg(gaps, valid, gate(features).unsqueeze(1).detach()).mean())
        if not personal:
            assert not gate.coef.any()
    assert scores[True] > scores[False] + 0.05
    weights = gate(features).detach()
    assert (weights[group == 0, 0] > weights[group == 0, 1]).all() and (weights[group == 1, 1] > weights[group == 1, 0]).all()


def test_steps_compare_systems_that_run():
    names = {label(s) for s in SYSTEMS} | {GATE, GLOBAL}
    assert set(itertools.chain.from_iterable(STEPS)) <= names
    names |= {label(s) for s in NEARBY_SYSTEMS} | {GATE_NEARBY, GLOBAL_NEARBY}
    assert set(itertools.chain.from_iterable(NEARBY_STEPS)) <= names
    assert set(itertools.chain.from_iterable(SYSTEMS)) == set(SIGNALS) and set(FULL) <= set(SIGNALS)


def test_weight_grid_keeps_every_signal():
    grid = weight_grid(3)
    assert grid.shape == (49, 3) and (grid[:, 0] == 1).all() and (grid > 0).all()
    assert weight_grid(1).tolist() == [[1.0]]


@pytest.mark.parametrize("own", [False, True])
def test_pool_ndcg_counts_items_above(own):
    gaps = torch.tensor([[[0.5, 0.0], [-0.5, 0.0], [0.0, 1.0]]])  # one above, one below, one tie lost
    weights = torch.ones(1, 1, 1) if own else torch.ones(1, 1)
    assert pool_ndcg(gaps, torch.ones(1, 3, dtype=torch.bool), weights).item() == pytest.approx(1 / np.log2(4))
    assert pool_ndcg(gaps, torch.tensor([[False, True, True]]), weights).item() == pytest.approx(1 / np.log2(3))


@pytest.mark.parametrize("nearby", [False, True])
def test_whole_run_from_files(tmp_path, monkeypatch, nearby):
    """Files in, report out: every system is tested, and the per-user scores match the report."""
    import json

    import pandas as pd

    import models.graph.evaluate_learned_fusion as bench

    monkeypatch.setattr(bench, "GATE_GRID", ((0.03, 1e-2),))
    if nearby:  # six signals: 2 ** 5 weightings are enough here
        monkeypatch.setattr(bench, "RATIO_GRID", (0.2, 1.6))
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    rng = np.random.default_rng(0)
    rows = [(f"u{u:03d}", f"i{i:02d}", "like", 1.0, 1000 * u + t)
            for u in range(90) for t, i in enumerate(rng.choice(60, size=9, replace=False))]
    frame = pd.DataFrame(rows, columns=["user_id", "entity_id", "event_type", "event_value", "timestamp"])
    frame.to_parquet(tmp_path / "prepared.parquet")
    items = [f"i{i:02d}" for i in range(60)]
    pd.DataFrame({
        "parent_asin": items, "title": items, "description": "", "categories": [f"cat {rng.integers(5)}" for _ in items],
        "store": [f"brand {rng.integers(12)}" for _ in items], "main_category": [f"main {rng.integers(3)}" for _ in items],
    }).to_csv(tmp_path / "meta.csv", index=False)
    train = split_train_val_test(frame)[0]
    known = sorted(train["entity_id"].unique())
    np.savez(tmp_path / "graph.npz", users=rng.normal(size=(90, 8)).astype(np.float32),
             items=rng.normal(size=(len(known), 8)).astype(np.float32),
             user_ids=np.array(sorted(train["user_id"].unique())), item_ids=np.array(known), raw=np.array(True))
    vectors = rng.normal(size=(len(known), 16)).astype(np.float32)
    np.savez(tmp_path / "vectors.npz", vectors=vectors / np.linalg.norm(vectors, axis=1, keepdims=True),
             item_ids=np.array(known), encoder=np.array("test"))
    bench.run(bench.parse_args([
        "--dataset", str(tmp_path / "prepared.parquet"), "--metadata", str(tmp_path / "meta.csv"),
        "--graph-cache", str(tmp_path / "graph.npz"), "--vector-cache", str(tmp_path / "vectors.npz"),
        "--encoder", "test", "--factorial", "--kg-epochs", "1",
        "--report", str(tmp_path / "out" / "r.json"), "--per-user-out", str(tmp_path / "out" / "u.npz"),
        *(["--nearby"] if nearby else []),
    ]))
    report = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    combinations = {"+".join(c) for n in range(1, 6) for c in itertools.combinations(FULL, n)}
    expected = combinations | {label(s) for s in SYSTEMS} | {GATE, GLOBAL}
    if nearby:
        expected |= {label(s) for s in NEARBY_SYSTEMS} | {GATE_NEARBY, GLOBAL_NEARBY}
        assert len(report["gate_nearby"]["features"]) == len(FEATURES) + 1
    assert set(report["results"]) == expected
    assert len(report["paired_ndcg@20"]) == len(STEPS) + nearby * len(NEARBY_STEPS) and report["protocol"]["pool_error_ndcg@20"] < 1e-4
    assert sum(row["users"] for row in report["by_history"]) == report["protocol"]["test_users"] == 90
    with np.load(tmp_path / "out" / "u.npz") as stored:
        for name, metrics in report["results"].items():
            assert stored[f"ndcg20_{name}"].mean() == pytest.approx(metrics["ndcg@20"], abs=1e-6)


def test_nearby_counts_weigh_closeness_and_stay_within_a_user():
    counts = nearby_counts([np.array([0, 1, 2]), np.array([3, 0])], 5, window=2).toarray()
    assert counts[0, 1] == counts[1, 0] == counts[1, 2] == counts[0, 3] == 1.0
    assert counts[0, 2] == counts[2, 0] == 0.5  # two purchases apart
    assert counts[2, 3] == 0.0  # the end of one user and the start of the next
    assert not counts[4].any()
    assert nearby_counts([np.array([0, 1, 2])], 3, window=1).toarray()[0, 2] == 0.0


def test_nearby_signal_favours_the_latest_purchase():
    pairs = [np.array(p) for p in [(0, 1)] * 6 + [(2, 3)] * 6 + [(5, 6)]]
    signal = Nearby(pairs, 8)
    scores = signal([np.array([0, 2]), np.array([2, 0]), np.array([7])], CPU)
    assert scores[0, 3] > scores[0, 1] > 0 and scores[1, 1] > scores[1, 3] > 0
    assert not scores[2].any() and scores.shape == (3, 8)  # nothing is known about item 7


def test_nearby_pool_and_features():
    bench, histories, targets = _bench()
    plain = bench.signals([0], [histories["0"]])[0]
    bench.nearby = Nearby(list(histories.values()), bench.ctx.num_items)
    users, rows = list(histories), {u: int(u) for u in histories}
    signals = bench.signals([0], [histories["0"]])[0]
    assert set(signals) == set(plain) | {NEARBY}
    for name, values in plain.items():
        torch.testing.assert_close(signals[name], values)
    pool = build_pool(users, rows, histories, targets, bench, batch_size=5, top=60)
    grid = weight_grid(len(FULL_NEARBY))
    tests = [(FULL_NEARBY, w) for w in grid[:: len(grid) // 5]] + [((NEARBY,), np.ones(1, dtype=np.float32)), (FULL, weight_grid(5)[7])]
    assert pool_error(users, rows, histories, targets, bench, pool, tests, batch_size=5) < 1e-6
    assert pool.features.shape == (len(users), len(FEATURES) + 1)
