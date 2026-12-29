"""BPR-MF, SASRec and LightKG baselines, and their paired comparison (CPU, no downloads)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

import models.graph.baselines as baselines
import models.graph.evaluate_baselines as bench
from models.graph.baselines import GRIDS, MODELS, BaselineConfig, _rows, build, fit
from models.graph.evaluate_learned_fusion import GATE
from models.graph.lightgcn import LightGCN, build_normalized_adjacency
from scripts import compare_baselines

CPU = torch.device("cpu")
SMALL = BaselineConfig(dim=16, batch_size=64, learning_rate=0.01, eval_every=2, patience=5, max_epochs=20)


def _chains(num_users: int = 120, num_items: int = 40, length: int = 8, seed: int = 0):
    """Users walk round a ring of items, so the next item follows from the last one."""
    starts = np.random.default_rng(seed).integers(0, num_items, num_users)
    walks = [(s + np.arange(length + 1)) % num_items for s in starts]
    entities = [{f"store:{i // 4}", f"cat:{i % 5}", f"main:{i % 2}"} for i in range(num_items)]
    return [w[:-1] for w in walks], np.array([w[-1] for w in walks]), entities


def _hit_rate(model, histories, targets, k: int = 5) -> float:
    encode, items = model.vectors()
    scores = encode(list(range(len(histories))), histories) @ items.T
    for row, history in enumerate(histories):
        scores[row, history] = float("-inf")
    return float((scores.topk(k, dim=1).indices == torch.as_tensor(targets).unsqueeze(1)).any(dim=1).float().mean())


@pytest.mark.parametrize("name", MODELS)
def test_every_model_learns(name):
    histories, targets, entities = _chains()
    config = replace(SMALL, contrast=0.1 if name == "lightkg" else 0.0, dropout=0.1)
    model = build(name, histories, 40, config, CPU, entities).eval()
    before = _hit_rate(model, histories, targets)
    fitted = fit(model, lambda m: _hit_rate(m, histories, targets))
    assert _hit_rate(model, histories, targets) == pytest.approx(fitted["validation_ndcg@20"])  # best epoch restored
    assert fitted["validation_ndcg@20"] > before + 0.3
    assert fitted["curve"][-1]["loss"] < fitted["curve"][0]["loss"]


def test_same_seed_same_model():
    histories, _, entities = _chains()
    for name in MODELS:
        runs = []
        for _ in range(2):
            model = build(name, histories, 40, replace(SMALL, dropout=0.1, contrast=0.1, max_epochs=2), CPU, entities)
            fit(model, lambda m: 0.0)
            runs.append(model.vectors()[1].detach())
        torch.testing.assert_close(*runs)


def test_early_stopping_waits_for_patience_and_goes_back():
    histories, _, _ = _chains()
    model = build("bpr_mf", histories, 40, replace(SMALL, eval_every=1, patience=3, max_epochs=50), CPU)
    scores, seen = iter([0.1, 0.5, 0.4, 0.5, 0.3, 0.9]), []

    def validate(m):
        seen.append(m.item.weight.detach().clone())
        return next(scores)

    fitted = fit(model, validate)
    assert (fitted["best_epoch"], fitted["epochs"], len(seen)) == (2, 5, 5)
    torch.testing.assert_close(model.item.weight.detach(), seen[1])


def test_sasrec_never_looks_ahead_and_ignores_padding():
    histories, _, _ = _chains()
    model = build("sasrec_ce", histories, 40, SMALL, CPU).eval()
    padded = model.pad([np.array([1, 2, 3, 4]), np.array([7, 8])])
    assert padded.tolist() == [[1, 2, 3, 4], [40, 40, 7, 8]]
    changed = padded.clone()
    changed[0, 3] = 9
    a, b = model.encode(padded), model.encode(changed)
    torch.testing.assert_close(a[0, :3], b[0, :3])
    assert not torch.allclose(a[0, 3], b[0, 3])
    # A short history scores the same alone as beside a longer one.
    torch.testing.assert_close(model.encode(model.pad([np.array([7, 8])]))[0, -1], a[1, -1])
    assert torch.isfinite(a).all()


def test_sasrec_keeps_the_most_recent_items():
    histories, _, _ = _chains()
    model = build("sasrec", histories, 40, replace(SMALL, max_len=3), CPU).eval()
    assert model.pad([np.arange(6)]).tolist() == [[3, 4, 5]]
    encode, _ = model.vectors()
    torch.testing.assert_close(encode([0], [np.arange(6)]), encode([0], [np.array([3, 4, 5])]))


def test_lightkg_without_entities_starts_as_lightgcn():
    histories, _, _ = _chains()
    kg = build("lightkg", histories, 40, replace(SMALL, layers=3), CPU, [set() for _ in range(40)])
    gcn = LightGCN(len(histories), 40, SMALL.dim, 3)
    with torch.no_grad():
        gcn.user_embedding.weight.copy_(kg.user.weight)
        gcn.item_embedding.weight.copy_(kg.item.weight)
    users = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
    expected = gcn.propagate(build_normalized_adjacency(users, np.concatenate(histories), len(histories), 40, CPU))
    for got, want in zip(kg.propagate(), expected):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_lightkg_learns_a_scalar_for_each_relation_and_direction():
    histories, _, entities = _chains()
    model = build("lightkg", histories, 40, replace(SMALL, contrast=0.1), CPU, entities)
    assert model.relations == ("MADE_BY", "IN_GENRE", "IN_DOMAIN") and len(model.scale) == 8
    next(model.epoch(np.random.default_rng(0))).backward()
    assert (model.scale.grad != 0).all() and torch.isfinite(model.scale.grad).all()


def test_propagation_gradient_is_exact():
    histories, _, entities = _chains(num_users=6, num_items=12, length=4)
    model = build("lightkg", histories, 12, replace(SMALL, dim=4), CPU, entities)
    user, item = model.propagate()
    (user.square().sum() + (item ** 3).sum()).backward()

    # The same network with dense matrices, differentiated by PyTorch itself.
    copy = build("lightkg", histories, 12, replace(SMALL, dim=4), CPU, entities)
    user, item, entity, scale = copy.user.weight, copy.item.weight, copy.entity.weight, copy.scale
    users, items = [user], [item]
    for _ in range(copy.config.layers):
        new_item, new_entity = scale[1] * (copy.item_user.to_dense() @ user), 0
        for r, (to_item, to_entity) in enumerate(copy.item_entity):
            new_item = new_item + scale[2 + 2 * r] * (to_item.to_dense() @ entity)
            new_entity = new_entity + scale[3 + 2 * r] * (to_entity.to_dense() @ item)
        user, item, entity = scale[0] * (copy.user_item.to_dense() @ item), new_item, new_entity
        users.append(user)
        items.append(item)
    (torch.stack(users).mean(0).square().sum() + (torch.stack(items).mean(0) ** 3).sum()).backward()
    for got, want in zip(model.parameters(), copy.parameters()):
        torch.testing.assert_close(got.grad, want.grad, atol=1e-6, rtol=1e-4)


def test_contrast_counts_shared_neighbours():
    histories = [np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([4])]
    model = build("lightkg", histories, 5, SMALL, CPU, [set() for _ in range(5)])
    picked = torch.tensor([2, 0, 1, 0])
    dense = model.items_of.to_dense()
    torch.testing.assert_close(_rows(model.items_of, picked).to_dense(), dense[picked])
    inverse = (model.user_degree[picked].unsqueeze(1) * model.user_degree[picked].unsqueeze(0)).rsqrt()
    unit = torch.nn.functional.normalize(model.user.weight[picked], dim=1)
    similar = dense[picked] @ dense[picked].T * inverse
    expected = ((1 - inverse) * torch.exp((1 - similar) * (unit @ unit.T) / model.TEMPERATURE)).mean()
    torch.testing.assert_close(model._similarity(model.user, model.user_degree, model.items_of, picked, picked), expected)


def test_negatives_are_items_the_user_has_not_bought():
    histories, _, entities = _chains()
    model = build("lightkg", histories, 40, replace(SMALL, negatives=5), CPU, entities)
    triples = []
    model.loss = lambda users, items, negatives: triples.append((users, items, negatives))
    list(model.epoch(np.random.default_rng(0)))
    users, items, negatives = (torch.cat(t).numpy() for t in zip(*triples))
    assert len(users) == 5 * sum(len(h) for h in histories)
    assert all(i in histories[u] and n not in histories[u] for u, i, n in zip(users, items, negatives))


def test_grids_are_valid():
    assert set(GRIDS) == set(MODELS)
    for grid in GRIDS.values():
        assert len(set(grid)) == len(grid) >= 4


def _files(tmp_path):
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


def test_whole_run_from_files(tmp_path, monkeypatch):
    """Tune, test, resume, then pair with the hybrid's per-user scores."""
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench, "GRIDS", {m: (SMALL, replace(SMALL, dim=8)) for m in MODELS})
    _files(tmp_path)
    argv = ["--dataset", str(tmp_path / "prepared.parquet"), "--metadata", str(tmp_path / "meta.csv"), "--domain", "toy",
            "--seeds", "42", "43", "--report-dir", str(tmp_path / "reports"), "--per-user-dir", str(tmp_path / "peruser"),
            "--vectors-dir", str(tmp_path / "vectors"), "--max-epochs", "2"]
    bench.main(argv)
    for name in MODELS:
        first, second = (json.loads((tmp_path / f"reports/toy_{name}_seed{s}.json").read_text(encoding="utf-8")) for s in (42, 43))
        assert len(first["tuning"]) == 2 and second["tuning"] is None
        assert {**first["config"], "seed": 43} == second["config"]
        assert first["validation_ndcg@20"] == max(t["validation_ndcg@20"] for t in first["tuning"])
        with np.load(tmp_path / f"peruser/toy_{name}_seed42.npz") as stored:
            users, history = stored["users"], stored["history"]
            assert len(users) == first["protocol"]["test_users"] == 90 and (history == 7).all()
            assert stored[f"ndcg20_{name}"].mean() == pytest.approx(first["results"]["ndcg@20"], abs=1e-6)
        with np.load(tmp_path / f"vectors/toy_{name}_seed42_vectors.npz") as stored:
            assert len(stored["test_vectors"]) == 90 and stored["items"].shape[1] == stored["test_vectors"].shape[1]

    # A second start finds everything done and trains nothing.
    monkeypatch.setattr(bench, "fit", lambda *_: pytest.fail("trained again"))
    bench.main(argv)

    rng = np.random.default_rng(1)
    (tmp_path / "ours").mkdir()
    ours = {f"ndcg20_{n}": rng.random(90).astype(np.float32) for n in (GATE, "S+E+G+K+P", "G")}
    np.savez(tmp_path / "ours/toy_seed42.npz", users=users, history=history, **ours)
    argv = ["--ours", str(tmp_path / "ours"), "--baselines", str(tmp_path / "peruser"), "--domains", "toy",
            "--out", str(tmp_path / "comparison.json")]
    report = compare_baselines.main(argv)["toy"]
    assert report["seeds"] == [42] and set(report["ndcg@20"]) == {GATE, "S+E+G+K+P", "G", *MODELS}
    assert len(report["paired"]) == 2 * (1 + len(MODELS)) and all(s["p_holm"] >= s["p"] for s in report["paired"])
    np.savez(tmp_path / "ours/toy_seed42.npz", users=users[::-1], history=history, **ours)
    with pytest.raises(ValueError, match="same users"):
        compare_baselines.main(argv)


def test_validation_users_match_the_hybrid_benchmark(tmp_path):
    _files(tmp_path)
    data = bench.load_data(tmp_path / "prepared.parquet", tmp_path / "meta.csv")
    everyone = sorted(data.val_rel)
    assert data.val_users(0, 42) == everyone
    assert data.val_users(30, 43) == sorted(np.random.default_rng(43).choice(everyone, size=30, replace=False).tolist())
    assert [len(h) for h in data.histories] == [6] * 90 and data.item_ids == sorted(data.item_ids)


def test_out_of_memory_setting_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench, "GRIDS", {"bpr_mf": (replace(SMALL, dim=32), SMALL)})
    _files(tmp_path)
    real = baselines.fit

    def limited(model, validate):
        if model.config.dim == 32:
            raise torch.cuda.OutOfMemoryError("too big")
        return real(model, validate)

    monkeypatch.setattr(bench, "fit", limited)
    bench.main(["--dataset", str(tmp_path / "prepared.parquet"), "--metadata", str(tmp_path / "meta.csv"), "--domain", "toy",
                "--models", "bpr_mf", "--seeds", "42", "--report-dir", str(tmp_path / "r"), "--per-user-dir", str(tmp_path / "u"),
                "--max-epochs", "2"])
    report = json.loads((tmp_path / "r/toy_bpr_mf_seed42.json").read_text(encoding="utf-8"))
    assert report["config"]["dim"] == 16 and report["tuning"][0]["error"] == "out of GPU memory"


def test_holm_correction():
    assert compare_baselines.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
