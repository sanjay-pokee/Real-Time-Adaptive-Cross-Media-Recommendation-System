"""The new-items benchmark: its split, the predicted vectors and the graph carried over to unseen items."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from models.graph import evaluate_new_items as bench
from models.graph.learned_fusion import LearnedKG
from models.graph.splits import DAY, split_by_date, split_new_items

CPU = torch.device("cpu")


def purchases(users: int = 60, seed: int = 0) -> pd.DataFrame:
    """A hundred days of purchases; items n0..n9 appear on day 78, m0..m9 on day 90."""
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(users):
        for day in rng.choice(76, size=8, replace=False):
            rows.append((f"u{user}", f"i{rng.integers(40)}", int(day) * DAY + user))
        rows.append((f"u{user}", f"n{user % 10}", 80 * DAY + user))
        rows.append((f"u{user}", f"m{user % 10}", 95 * DAY + user))
    return pd.DataFrame(rows, columns=["user_id", "entity_id", "timestamp"])


def test_targets_are_items_without_a_training_interaction():
    split, for_val, for_test = split_new_items(purchases())
    seen = set(split.train["entity_id"])
    assert len(split.val) and len(split.test)
    assert not seen & set(split.val["entity_id"]) and not seen & set(split.test["entity_id"])
    assert set(for_val) <= set(for_test) and not seen & set(for_test)
    assert not any(item.startswith("m") for item in for_val)          # not out yet while the weights are tuned
    merged = split.test_history.merge(split.test, on="user_id", suffixes=("", "_target"))
    assert (merged["timestamp"] <= merged["timestamp_target"]).all()


def test_the_days_and_the_training_data_are_those_of_the_date_split():
    frame = purchases()
    old, (new, *_) = split_by_date(frame), split_new_items(frame)
    pd.testing.assert_frame_equal(old.train, new.train)
    assert (old.about["val_from"], old.about["test_from"]) == (new.about["val_from"], new.about["test_from"])


def test_any_signal_can_lead_and_any_can_be_left_out():
    grid = bench.weightings(3).tolist()
    assert all(max(row) == 1 for row in grid) and len(grid) == len(set(map(tuple, grid))) == 3 * 6 ** 2
    assert [1.0, 0.0, 0.0] in grid and [0.0, 0.0, 1.0] in grid
    assert bench.weightings(1).tolist() == [[1.0]]


def test_a_neighbour_mean_leaves_the_item_itself_out():
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [4.0, 4.0]])
    # Items 0, 1 and the new item 3 share an entity; item 2 has one of its own.
    linked = torch.sparse_coo_tensor(torch.tensor([[0, 1, 3, 2], [0, 0, 0, 1]]), torch.ones(4), (4, 2))
    means, known = bench.neighbour_means(vectors, linked)
    assert known.tolist() == [True, True, False, True]
    np.testing.assert_allclose(means.numpy(), [[0, 1], [1, 0], [0, 0], [0.5, 0.5]], atol=1e-6)


def test_vectors_that_follow_from_the_content_are_predicted_for_new_items():
    draw = np.random.default_rng(3)
    content = torch.as_tensor(draw.normal(size=(500, 6)), dtype=torch.float32)
    truth = content @ torch.as_tensor(draw.normal(size=(6, 4)), dtype=torch.float32)
    nothing = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (500, 1))
    found, about = bench.predicted_vectors(truth[:400], content, nothing, seed=1)
    assert about["explained_on_held_out_items"] > 0.99 and about["new_items_with_a_neighbour"] == 0
    np.testing.assert_allclose(found[400:].numpy(), truth[400:].numpy(), atol=0.05)


def test_learned_graph_weights_carry_over_to_new_items():
    old = [{"DIRECTED_BY@person:a", "HAS_GENRE@genre:x"}, {"DIRECTED_BY@person:a", "HAS_GENRE@genre:x"}]
    trained = LearnedKG(old, CPU)
    with torch.no_grad():
        trained.log_relation += torch.tensor([0.7, -0.2])[: len(trained.relations)]
        trained.shape *= 0.5
    graph = bench.carried_over(trained, [*old, {"DIRECTED_BY@person:a"}], CPU)
    assert graph.num_items == 3 and trained.describe() == pytest.approx(graph.describe())
    scores = graph(torch.tensor([[True, False, False]]))
    assert scores[0, 2] > 0                                             # never trained on, still reached


def test_the_whole_benchmark_runs(tmp_path):
    frame = purchases()
    frame.assign(event_type="like", event_value=1.0).to_parquet(tmp_path / "prepared_toy.parquet")
    ids = sorted(frame["entity_id"].unique())
    # Ten brands, each with old and new items.
    meta = pd.DataFrame({"parent_asin": ids, "title": ids, "categories": "", "description": "", "store": [f"b{int(i[1:]) % 10}" for i in ids],
                         "main_category": "", "details": ""})
    meta.to_csv(tmp_path / "toy.csv", index=False)
    vectors = np.random.default_rng(0).normal(size=(len(ids), 8)).astype(np.float32)
    np.savez(tmp_path / "audio.npz", item_ids=np.array(ids), vectors=vectors, encoder=np.array("toy audio"))
    np.savez(tmp_path / "graph.npz", raw=np.array(True), **toy_graph(split_new_items(frame)[0].train))
    report = bench.run(bench.parse_args([
        "--dataset", str(tmp_path / "prepared_toy.parquet"), "--metadata", str(tmp_path / "toy.csv"),
        "--graph-cache", str(tmp_path / "graph.npz"), "--item-vectors", str(tmp_path / "audio.npz"),
        "--report", str(tmp_path / "report.json"), "--kg-epochs", "1",
    ]))
    assert report["encoder"] == "toy audio" and report["protocol"]["test_users"] == 60
    assert set(report["results"]) == {"S", "E", "K", "C", "S+E", "S+E+K", "S+E+C", "S+E+K+C", "random"}
    assert json.loads((tmp_path / "report.json").read_text())["results"] == report["results"]
    assert 0 < report["results"]["random"]["ndcg@20"] < 1


def toy_graph(train: pd.DataFrame) -> dict[str, np.ndarray]:
    draw = np.random.default_rng(1)
    users, items = sorted(train["user_id"].unique()), sorted(train["entity_id"].unique())
    return {"users": draw.normal(size=(len(users), 8)).astype(np.float32), "items": draw.normal(size=(len(items), 8)).astype(np.float32),
            "user_ids": np.array(users), "item_ids": np.array(items)}
