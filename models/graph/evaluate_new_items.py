"""Recommending items nobody has bought yet: what text, audio and the knowledge graph are for.

After the cut of the date split, 43 to 47% of what known users buy are items that did not exist
in the training data. The models of the other benchmarks cannot rank them at all, and leave them
out. Here they are the only candidates (``splits.split_new_items``): a user's target is the last
such item they took in the period, ranked against every other one.

Signals, all known for an item on its first day:

* S, E  likeness of its text or audio to the last item, and to the user's running profile
* K     the learned knowledge graph, fitted on training items and applied to new ones
* C     LightGCN with the item's vector predicted from its content and its graph neighbours
        (ridge regression on the trained items), the usual way to extend such a model

``random`` is what drawing 20 items blindly would score. Weights are tuned on the validation
period, like everywhere else.

    python -m models.graph.evaluate_new_items --dataset <prepared.parquet> --metadata <benchmark.csv> \\
        --graph-cache <raw LightGCN embeddings of the date split> --report reports/benchmarks/journal/new_items/<name>.json

With ``--item-vectors`` S and E compare what songs sound like instead of what is written about them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from models.graph.evaluate_hybrid_ablation import (
    Context,
    _batches,
    _graph_embeddings,
    _index_rows,
    batch_signals,
    entity_matrix,
    graph_vectors,
    item_entities,
    item_texts,
    load_item_metadata,
    typed_entity_matrix,
)
from models.graph.evaluate_learned_fusion import (
    check_graph,
    free_gpu,
    grid_search,
    kg_training_cases,
    label,
    paired_steps,
    pool_ndcg,
    stored_vectors,
    text_vectors,
)
from models.graph.kg_entities import with_people
from models.graph.learned_fusion import LearnedKG, train_kg
from models.graph.lightgcn import LightGCNConfig
from models.graph.splits import split_new_items

SIGNALS = ("S", "E", "K", "C")
SYSTEMS = (("S",), ("E",), ("K",), ("C",), ("S", "E"), ("S", "E", "K"), ("S", "E", "C"), SIGNALS)
STEPS = (("S+E+K", "S+E"), ("S+E+C", "S+E"), ("S+E+K+C", "S+E+C"), ("S+E+K+C", "S+E"), ("S+E+K+C", "C"), ("S+E+K+C", "K"))
RATIOS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
PENALTIES = (1.0, 10.0, 100.0, 1000.0)
HELD_OUT = 0.1  # of the trained items, to choose the penalty


def weightings(size: int) -> np.ndarray:
    """The largest weight at 1 and every other at a part of it, so any signal can lead and any can be left out."""
    return np.array([(*rest[:lead], 1.0, *rest[lead:]) for lead in range(size) for rest in itertools.product(RATIOS, repeat=size - 1)],
                    dtype=np.float32)


def neighbour_means(vectors: torch.Tensor, linked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every item, the mean vector of the trained items it shares entities with, never its own.

    ``vectors`` are those of the first T items, ``linked`` the sparse N x E matrix of weighted
    entities. Also says which items have such a neighbour.
    """
    trained, linked = len(vectors), linked.coalesce()
    rows, cols = linked.indices()
    ours = rows < trained
    weight = linked.values()
    totals = torch.zeros(linked.shape[1], vectors.shape[1], device=vectors.device)
    totals.index_add_(0, cols[ours], weight[ours].unsqueeze(1) * vectors[rows[ours]])
    amounts = torch.zeros(linked.shape[1], device=vectors.device).index_add_(0, cols[ours], weight[ours])

    pulled = torch.sparse.mm(linked, torch.cat([totals, amounts.unsqueeze(1)], dim=1))
    own = torch.zeros(linked.shape[0], device=vectors.device).index_add_(0, rows, weight.square())[:trained]
    pulled[:trained] -= own.unsqueeze(1) * torch.cat([vectors, torch.ones(trained, 1, device=vectors.device)], dim=1)
    amount = pulled[:, -1]
    known = amount > 1e-4
    return torch.where(known.unsqueeze(1), pulled[:, :-1] / amount.clamp(min=1e-4).unsqueeze(1), 0.0), known


def predicted_vectors(vectors: torch.Tensor, content: torch.Tensor, linked: torch.Tensor, seed: int) -> tuple[torch.Tensor, dict]:
    """LightGCN vectors for all N items, from content and neighbours, fitted on the T trained ones."""
    means, known = neighbour_means(vectors, linked)
    inputs = torch.cat([content, means, known.float().unsqueeze(1), torch.ones(len(content), 1, device=content.device)], dim=1).double()
    goal = vectors.double()
    held = torch.as_tensor(np.random.default_rng(seed).random(len(vectors)) < HELD_OUT, device=vectors.device)

    def fit(rows: torch.Tensor, penalty: float) -> torch.Tensor:
        x = inputs[: len(vectors)][rows]
        return torch.linalg.solve(x.T @ x + penalty * torch.eye(x.shape[1], device=x.device, dtype=x.dtype), x.T @ goal[rows])

    spread = (goal[held] - goal[~held].mean(dim=0)).square().sum()
    explained = {p: float(1 - (inputs[: len(vectors)][held] @ fit(~held, p) - goal[held]).square().sum() / spread) for p in PENALTIES}
    best = max(explained, key=explained.get)
    everyone = torch.ones_like(held)
    return (inputs @ fit(everyone, best)).float(), {"penalty": best, "explained_on_held_out_items": explained[best],
                                                    "new_items_with_a_neighbour": float(known[len(vectors):].float().mean())}


def carried_over(trained: LearnedKG, entities: list[set[str]], device: torch.device) -> LearnedKG:
    """The same learned weights on a graph that also holds the new items."""
    graph = LearnedKG(entities, device)
    with torch.no_grad():
        for place, name in enumerate(graph.relations):
            if name in trained.relations:
                graph.log_relation[place] = trained.log_relation[trained.relations.index(name)]
        graph.shape.copy_(trained.shape)
    return graph


@torch.no_grad()
def gaps_of(users: list[str], histories: dict, targets: dict, user_rows: dict, ctx: Context, kg: LearnedKG,
            candidates: torch.Tensor, order: tuple[torch.Tensor, torch.Tensor], batch_size: int):
    """For each batch of users, every candidate's signals minus the target's (U x C x signals + tie), and which count."""
    place = torch.full((ctx.num_items,), -1, dtype=torch.long, device=ctx.device)
    place[candidates] = torch.arange(len(candidates), device=ctx.device)
    for batch in _batches(users, batch_size):
        rows = [user_rows[user] for user in batch]
        base, seen = batch_signals(rows, [histories[user] for user in batch], ctx)
        tie = (order[0].unsqueeze(0) + order[1][torch.as_tensor(rows, device=ctx.device)].unsqueeze(1)) % 1.0
        found = torch.stack([s[:, candidates] for s in (base["sem"], base["ema"], kg(seen), base["graph"], tie)], dim=2)
        goal = place[torch.as_tensor([int(targets[user][0]) for user in batch], device=ctx.device)]
        valid = ~seen[:, candidates]
        valid[torch.arange(len(batch)), goal] = False
        yield found - found[torch.arange(len(batch)), goal].unsqueeze(1), valid


def run(args: argparse.Namespace) -> dict:
    from models.graph.datasets import prepare_interactions

    clock = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - clock:6.0f}s] {message}", flush=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split, for_val, for_test = split_new_items(prepare_interactions(args.dataset))
    config = LightGCNConfig(embedding_dim=64, num_layers=3, learning_rate=0.001, weight_decay=0.0001,
                            epochs=60, batch_size=4096, seed=args.seed)
    user_raw, item_raw, user_ids, item_ids, _, raw = _graph_embeddings(split.train, config, args.graph_cache)
    user_ids, item_ids = [str(u) for u in user_ids], [str(i) for i in item_ids]
    check_graph(split.train, user_ids, item_ids)
    users, items, _ = graph_vectors(user_raw, item_raw, raw, "dot", device, args.seed)
    trained, all_ids = len(item_ids), [*item_ids, *for_test]
    user_rows, item_to_idx = {u: i for i, u in enumerate(user_ids)}, {it: i for i, it in enumerate(all_ids)}

    meta = load_item_metadata(args.metadata, all_ids)
    if args.item_vectors:
        vectors, described, encoder = stored_vectors(args.item_vectors, all_ids)
    else:
        texts, encoder = item_texts(meta), args.encoder
        vectors, described = text_vectors(texts, all_ids, encoder, device, args.vector_cache), [bool(t) for t in texts]
    entities = item_entities(meta)
    overlap = entity_matrix(entities, device)
    entities = with_people(entities, meta["store"])
    content = torch.as_tensor(vectors, device=device)
    log(f"data ready: {len(user_ids):,} users, {trained:,} trained and {len(for_test):,} new items")

    train_hist = _index_rows(split.train, item_to_idx)
    counts = np.zeros(trained, dtype=np.float32)
    np.add.at(counts, np.concatenate(list(train_hist.values())), 1)
    popular = torch.as_tensor(np.log1p(counts) / np.log1p(counts.max()), device=device)
    kg = LearnedKG(entities[:trained], device)
    train_kg(kg, *kg_training_cases(train_hist), popular, epochs=args.kg_epochs, seed=args.seed)
    free_gpu(device)
    kg = carried_over(kg, entities, device)
    item_graph, about_c = predicted_vectors(torch.as_tensor(items, device=device), content, typed_entity_matrix(entities, device)[0], args.seed)
    log(f"knowledge graph {kg.describe()}; predicted vectors {about_c}")

    draw = np.random.default_rng(args.seed)
    order = tuple(torch.as_tensor(draw.random(n), dtype=torch.float32, device=device) for n in (len(all_ids), len(user_ids)))
    ctx = Context(
        device=device, item_text=content, has_text=torch.as_tensor(described, device=device),
        user_graph=torch.as_tensor(users, device=device), item_graph=item_graph,
        item_by_entity=overlap[0], entity_by_item=overlap[1], entities_per_item=overlap[2],
        popularity=torch.zeros(len(all_ids), device=device),
    )
    columns = {system: [*(SIGNALS.index(name) for name in system), len(SIGNALS)] for system in SYSTEMS}

    def cases(history, targets, ids: list[str]):
        histories, wanted = _index_rows(history, item_to_idx), _index_rows(targets, item_to_idx)
        who = sorted(user for user in wanted if user in user_rows and user in histories)
        return who, histories, wanted, torch.as_tensor([item_to_idx[item] for item in ids], device=device)

    who, histories, wanted, candidates = cases(split.val_history, split.val, for_val)
    if args.val_users and len(who) > args.val_users:
        who = sorted(np.random.default_rng(args.seed).choice(who, size=args.val_users, replace=False).tolist())
    grids, sums = {}, {system: 0.0 for system in SYSTEMS}
    for gaps, valid in gaps_of(who, histories, wanted, user_rows, ctx, kg, candidates, order, args.eval_batch):
        for system in SYSTEMS:
            grids[system], scores = grid_search(gaps[..., columns[system]], valid, grid=weightings(len(system)))
            sums[system] = sums[system] + scores.float().sum(dim=0)
    weights = {system: grids[system][int(torch.as_tensor(sums[system]).argmax())] for system in SYSTEMS}
    val_scores = {label(system): float(torch.as_tensor(sums[system]).max()) / len(who) for system in SYSTEMS}
    log(f"tuned on {len(who):,} validation users: " + ", ".join(f"{name} {score:.4f}" for name, score in val_scores.items()))

    who_test, histories, wanted, candidates = cases(split.test_history, split.test, for_test)
    collected, choices = {system: [] for system in SYSTEMS}, []
    for gaps, valid in gaps_of(who_test, histories, wanted, user_rows, ctx, kg, candidates, order, args.eval_batch):
        choices.append((valid.sum(dim=1) + 1).cpu())
        for system in SYSTEMS:
            weight = torch.as_tensor(weights[system], device=device)[None]
            collected[system].append(pool_ndcg(gaps[..., columns[system]], valid, weight).squeeze(1).cpu())
    ndcg = {label(system): torch.cat(parts).numpy() for system, parts in collected.items()}
    choices = torch.cat(choices).float()
    blind = float((torch.minimum(choices, torch.tensor(20.0)) / choices).mean())
    ndcg_blind = float((sum(1.0 / np.log2(rank + 2.0) for rank in range(20)) / choices).mean())

    report = {
        "dataset": args.dataset.name, "seed": args.seed, "encoder": encoder,
        "protocol": {**split.about, "ties": "fixed random order per user", "val_users": len(who), "test_users": len(who_test),
                     "selected_by": "validation NDCG@20", "grid": RATIOS},
        "knowledge_graph": kg.describe(), "predicted_vectors": about_c,
        "weights": {label(system): [float(x) for x in w] for system, w in weights.items()},
        "validation_ndcg@20": val_scores,
        "results": {name: {"ndcg@20": float(v.mean()), "recall@20": float((v > 0).mean())} for name, v in ndcg.items()}
        | {"random": {"ndcg@20": ndcg_blind, "recall@20": blind}},
        "paired_ndcg@20": paired_steps(ndcg, STEPS),
        "seconds": time.perf_counter() - clock,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"{len(who_test):,} test users, {len(for_test):,} new items")
    for name, metrics in report["results"].items():
        print(f"  {name:8s} NDCG@20 {metrics['ndcg@20']:.4f}  Recall@20 {metrics['recall@20']:.4f}  {report['weights'].get(name, '')}")
    for step in report["paired_ndcg@20"]:
        print(f"  {step['new']:8s} vs {step['reference']:6s} {100 * (step['change'] or 0):+6.1f}%  p {step['p']:.1e}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, default=None, help="raw LightGCN embeddings of the date split; trained if missing")
    parser.add_argument("--vector-cache", type=Path, default=None, help="item text vectors (.npz), shared by seeds")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--item-vectors", type=Path, default=None, help="ready-made item vectors (.npz), e.g. from audio")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--val-users", type=int, default=5000, help="0 = all")
    parser.add_argument("--kg-epochs", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
