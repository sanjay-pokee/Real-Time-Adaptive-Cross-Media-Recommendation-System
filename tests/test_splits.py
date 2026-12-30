"""The split by calendar date, and both benchmarks run on it (CPU, no downloads)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import models.graph.evaluate_baselines as baseline_bench
import models.graph.evaluate_learned_fusion as fusion_bench
from models.graph.baselines import BaselineConfig
from models.graph.evaluate_hybrid_ablation import split_train_val_test
from models.graph.splits import DAY, MIN_TRAIN, future_share, split_interactions
from scripts import compare_baselines

COLUMNS = ["user_id", "entity_id", "event_type", "event_value", "timestamp"]


def _frame(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame([(u, i, "like", 1.0, t) for u, i, t in rows], columns=COLUMNS)


def _random(users: int = 90, items: int = 60, days: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Every user buys nine items, on random days, in a random row order."""
    rng = np.random.default_rng(seed)
    rows = [(f"u{u:03d}", f"i{i:02d}", int(t)) for u in range(users)
            for i, t in zip(rng.choice(items, size=9, replace=False), rng.integers(0, days * DAY, 9))]
    return _frame([rows[i] for i in rng.permutation(len(rows))])


def _seconds(day: str) -> int:
    return int(pd.Timestamp(day).timestamp())


def test_date_split_by_hand_for_every_user():
    frame = _random()
    split = split_interactions(frame, "date")
    val_from, test_from = _seconds(split.about["val_from"]), _seconds(split.about["test_from"])
    assert split.train["timestamp"].max() < val_from < test_from
    assert len(split.train) == (frame["timestamp"] < val_from).sum()
    known = set(split.train["entity_id"])
    evaluated = {"val": 0, "test": 0}
    for user, rows in frame.sort_values("timestamp").groupby("user_id"):
        warm = (rows["timestamp"] < val_from).sum() >= MIN_TRAIN
        for name, history, targets, start, end in (
            ("val", split.val_history, split.val, val_from, test_from),
            ("test", split.test_history, split.test, test_from, np.inf),
        ):
            period = rows[(rows["timestamp"] >= start) & (rows["timestamp"] < end) & rows["entity_id"].isin(known)]
            got_target = targets[targets["user_id"] == user]["entity_id"].tolist()
            got_history = history[history["user_id"] == user]["entity_id"].tolist()
            if not warm or period.empty:
                assert got_target == got_history == []
                continue
            target = period.iloc[-1]
            assert got_target == [target["entity_id"]]
            assert got_history == rows[rows["timestamp"] < target["timestamp"]]["entity_id"].tolist()
            evaluated[name] += 1
    assert min(evaluated.values()) > 30


def test_history_reaches_past_the_cut_but_training_does_not():
    background = [(f"b{n}", f"i{n % 4}", n * DAY) for n in range(100)]
    split = split_interactions(_frame([*background, ("a", "i0", 0), ("a", "i1", 5 * DAY),
                                       ("a", "i2", 97 * DAY), ("a", "i3", 98 * DAY)]), "date")
    mine = {name: getattr(split, name).query("user_id == 'a'")["entity_id"].tolist()
            for name in ("train", "val", "test_history", "test")}
    assert mine == {"train": ["i0", "i1"], "val": [], "test_history": ["i0", "i1", "i2"], "test": ["i3"]}


def test_new_users_and_new_items_are_counted_not_ranked():
    background = [(f"b{n}", f"i{n % 4}", n * DAY) for n in range(100)]
    late = [("a", "i0", 0), ("a", "i1", DAY), ("a", "i2", 97 * DAY), ("a", "unknown", 98 * DAY), ("late", "i1", 99 * DAY)]
    split = split_interactions(_frame([*background, *late]), "date")
    assert split.test["user_id"].tolist() == ["a"] and split.test["entity_id"].tolist() == ["i2"]
    period = split.about["test_interactions"]
    assert split.about["test_interactions_of_new_users"] == pytest.approx((period - 2) / period)
    assert split.about["test_interactions_with_new_items"] == pytest.approx(1 / 2)


def test_row_order_does_not_matter():
    frame = _random()
    first, second = (split_interactions(f, "date") for f in (frame, frame.sample(frac=1.0, random_state=1)))
    assert first.about == second.about
    for name in ("train", "val_history", "val", "test_history", "test"):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(second, name))


def test_last_out_is_the_split_of_the_paper():
    frame = _random()
    split, (train, val, test) = split_interactions(frame), split_train_val_test(frame)
    pd.testing.assert_frame_equal(split.train, train)
    pd.testing.assert_frame_equal(split.val_history, train)
    pd.testing.assert_frame_equal(split.val, val)
    pd.testing.assert_frame_equal(split.test_history, pd.concat([train, val]))
    pd.testing.assert_frame_equal(split.test, test)


def test_future_share_counts_training_after_the_users_own_test_item():
    frame = _random(users=20)
    train, _, test = split_train_val_test(frame)
    expected = [(train["timestamp"] > rows["timestamp"].min()).mean() for _, rows in test.groupby("user_id")]
    assert future_share(frame) == pytest.approx(np.mean(expected)) and np.mean(expected) > 0
    # One user after the other: nobody trains on the future.
    apart = _frame([(u, f"i{n}", (100 * k + n) * DAY) for k, u in enumerate("ab") for n in range(9)])
    assert future_share(apart[apart["user_id"] == "b"]) == 0.0


def test_unusable_input_is_refused():
    with pytest.raises(ValueError, match="too few days"):
        split_interactions(_frame([(f"u{n}", f"i{n}", n) for n in range(50)]), "date")
    with pytest.raises(ValueError, match="unknown split"):
        split_interactions(_random(), "random")


def _files(folder, frame: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    frame.to_parquet(folder / "prepared.parquet")
    items = sorted(frame["entity_id"].unique())
    pd.DataFrame({
        "parent_asin": items, "title": items, "description": "", "categories": [f"cat {rng.integers(5)}" for _ in items],
        "store": [f"brand {rng.integers(12)}" for _ in items], "main_category": [f"main {rng.integers(3)}" for _ in items],
    }).to_csv(folder / "meta.csv", index=False)


def test_both_benchmarks_rank_the_same_users_on_the_date_split(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion_bench, "GATE_GRID", ((0.03, 1e-2),))
    monkeypatch.setattr(fusion_bench.torch.cuda, "is_available", lambda: False)
    small = BaselineConfig(dim=8, batch_size=64, eval_every=1, max_epochs=1)
    monkeypatch.setattr(baseline_bench, "GRIDS", {"bpr_mf": (small, replace(small, dim=4)), "sasrec_ce": (small,)})
    frame = _random(users=150)
    _files(tmp_path, frame)
    split = split_interactions(frame, "date")
    rng = np.random.default_rng(0)

    def graph(path, train):
        users, items = sorted(train["user_id"].unique()), sorted(train["entity_id"].unique())
        np.savez(path, users=rng.normal(size=(len(users), 8)).astype(np.float32),
                 items=rng.normal(size=(len(items), 8)).astype(np.float32),
                 user_ids=np.array(users), item_ids=np.array(items), raw=np.array(True))

    # User 0 starts after the first day in one training set only, so the two graphs differ.
    graph(tmp_path / "date.npz", split.train)
    graph(tmp_path / "other.npz", split.train[split.train["user_id"] != "u000"])
    everything = sorted(frame["entity_id"].unique())
    np.savez(tmp_path / "vectors.npz", vectors=rng.normal(size=(len(everything), 16)).astype(np.float32),
             item_ids=np.array(everything), encoder=np.array("test"))
    data = ["--dataset", str(tmp_path / "prepared.parquet"), "--metadata", str(tmp_path / "meta.csv")]

    def ours(cache: str) -> dict:
        return fusion_bench.run(fusion_bench.parse_args([
            *data, "--split", "date", "--graph-cache", str(tmp_path / cache), "--vector-cache", str(tmp_path / "vectors.npz"),
            "--encoder", "test", "--kg-epochs", "1", "--report", str(tmp_path / "ours/toy_seed42.json"),
            "--per-user-out", str(tmp_path / "ours/toy_seed42.npz")]))

    with pytest.raises(ValueError, match="other data"):
        ours("other.npz")
    report = ours("date.npz")
    assert report["protocol"]["test_users"] == len(split.test) and report["protocol"]["val_users"] == len(split.val)
    assert report["protocol"]["test_from"] == split.about["test_from"]

    argv = [*data, "--domain", "toy", "--models", "bpr_mf", "sasrec_ce", "--seeds", "42",
            "--report-dir", str(tmp_path / "reports"), "--per-user-dir", str(tmp_path / "peruser")]
    baseline_bench.main([*argv, "--split", "date"])
    stored = json.loads((tmp_path / "reports/toy_bpr_mf_seed42.json").read_text(encoding="utf-8"))
    assert stored["protocol"]["split"] == report["protocol"]["split"]
    # Raises unless users and history lengths agree.
    compared = compare_baselines.main(["--ours", str(tmp_path / "ours"), "--baselines", str(tmp_path / "peruser"), "--domains", "toy"])
    assert set(compared["toy"]["ndcg@20"]) >= {"gate", "bpr_mf", "sasrec_ce"}
    # Results of one split are never taken for finished results of the other.
    with pytest.raises(ValueError, match="another split"):
        baseline_bench.main(argv)
