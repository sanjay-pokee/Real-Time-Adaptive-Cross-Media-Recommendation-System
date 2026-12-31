"""Popularity-controlled benchmark of the learned knowledge graph and per-user fusion.

Same split, LightGCN embeddings, text vectors and metrics as ``evaluate_hybrid_ablation``,
with two changes to the protocol:

* popularity is a signal of its own (P, log(1 + count) scaled to 0-1). The older benchmark
  used it to break ties, which handed it to any signal with many tied scores, above all
  the entity-overlap KG. Ties are now broken by a fixed random order per user.
* every system runs in one process on the same users, so all of them can be paired.

Signals: S semantic, E EMA, Gc / G LightGCN with cosine / dot-product scoring, Ko / Kt / K
the overlap, typed and learned knowledge graph, P popularity. Each system's global weights
come from a grid search on validation users; ``gate`` then adapts the full system's weights
to each user (``models.graph.learned_fusion``). The graph's own weights are fitted on
training interactions only.

``--nearby`` adds N, what others bought close to the user's own purchases
(``models.graph.nearby``), and a second gate that uses it. The systems without it still run,
so the two can be paired.

``--item-vectors`` takes ready-made item vectors instead of embedding the items' text. For
songs they come from the audio, so S and E are then what a song sounds like.

    python -m models.graph.evaluate_learned_fusion \\
        --dataset datasets/amazon/kaggle_dec14/prepared_industrial_and_scientific_0.parquet \\
        --metadata datasets/amazon/kaggle_dec14/Industrial_and_Scientific_benchmark.csv \\
        --graph-cache datasets/amazon/kaggle_dec14/graph_cache_industrial_and_scientific_seed42_raw.npz \\
        --report reports/benchmarks/journal/learned/industrial_and_scientific_seed42.json

``--split date`` cuts every user at the same calendar day instead (``models.graph.splits``).
It needs its own ``--graph-cache``: a graph trained on the other split has seen the test period.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.graph.evaluate_hybrid_ablation import (
    RATIO_GRID,
    Context,
    _batches,
    _graph_embeddings,
    _index_rows,
    _relevant_mask,
    batch_signals,
    embed_items,
    entity_matrix,
    graph_vectors,
    item_entities,
    item_texts,
    load_item_metadata,
    per_user_metrics,
    typed_entity_matrix,
    typed_kg_scores,
)
from models.graph.kg_entities import with_people
from models.graph.learned_fusion import FusionGate, LearnedKG, train_gate, train_kg
from models.graph.lightgcn import LightGCNConfig
from models.graph.nearby import Nearby
from models.graph.splits import SPLITS, split_interactions

SIGNALS = ("S", "E", "Gc", "G", "Ko", "Kt", "K", "P")
# Weight of the neutral tie-break: small enough to decide only ties, large enough to survive
# float32 rounding of a score of 3 or so (at 1e-5 many tied items came out exactly equal).
TIE = 1e-4
FULL = ("S", "E", "G", "K", "P")
# Systems compared on test users, each with its own validation-tuned global weights.
SYSTEMS: tuple[tuple[str, ...], ...] = (
    ("S",), ("E",), ("Gc",), ("G",), ("Ko",), ("Kt",), ("K",), ("P",),
    ("Gc", "P"), ("G", "P"), ("Ko", "P"), ("Kt", "P"), ("K", "P"),
    ("S", "E", "Gc", "Ko"),            # the ICMLDE paper's hybrid, ties now neutral
    ("S", "E", "Gc", "Ko", "P"),
    ("S", "E", "G", "Ko", "P"),
    ("S", "E", "G", "Kt", "P"),
    ("S", "G", "K", "P"),
    ("S", "E", "G", "K"),
    FULL,
)
GATE, GLOBAL = "gate", "trained global"
# (new, reference): one change at a time, from the paper's hybrid to the gated one.
STEPS = (
    ("S+E+Gc+Ko+P", "S+E+Gc+Ko"),
    ("G+P", "Gc+P"),
    ("S+E+G+Ko+P", "S+E+Gc+Ko+P"),
    ("Kt", "Ko"),
    ("S+E+G+Kt+P", "S+E+G+Ko+P"),
    ("K", "Kt"),
    ("S+E+G+K+P", "S+E+G+Kt+P"),
    ("S+E+G+K+P", "S+E+G+K"),
    ("S+E+G+K+P", "S+G+K+P"),
    (GLOBAL, "S+E+G+K+P"),
    (GATE, "S+E+G+K+P"),
    (GATE, GLOBAL),
    (GATE, "S+E+Gc+Ko+P"),
)
# With --nearby. N comes first: its weight is the 1 the other weights are relative to.
NEARBY = "N"
FULL_NEARBY = (NEARBY, *FULL)
GATE_NEARBY, GLOBAL_NEARBY = f"{GATE}+N", f"{GLOBAL}+N"
NEARBY_SYSTEMS: tuple[tuple[str, ...], ...] = (
    (NEARBY,), (NEARBY, "P"), (NEARBY, "G", "P"),
    (NEARBY, "G", "K", "P"),           # everything but the items' own text or audio
    FULL_NEARBY,
)
NEARBY_STEPS = (
    ("N+S+E+G+K+P", "N+G+K+P"),
    ("N+S+E+G+K+P", "S+E+G+K+P"),
    ("N+S+E+G+K+P", "N"),
    (GATE_NEARBY, "N+S+E+G+K+P"),
    (GATE_NEARBY, GLOBAL_NEARBY),
    (GATE_NEARBY, GATE),
)
FEATURES = ("log_history", "focus", "history_popularity", "text_share", "top_S", "top_E", "top_G", "top_K")
HISTORY_EDGES = (9, 12, 18, 30)
GATE_GRID = tuple(itertools.product((0.01, 0.03), (1e-3, 1e-2)))  # temperature, l2
POOL_TOP = 150


def label(system: tuple[str, ...]) -> str:
    return "+".join(system)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

@dataclass
class Bench:
    ctx: Context  # dot-product graph and overlap KG; batch_signals gives S, E, G, Ko
    user_cosine: torch.Tensor
    item_cosine: torch.Tensor
    typed: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    kg: LearnedKG
    popularity: torch.Tensor  # N, 0-1
    item_order: torch.Tensor  # N, one fixed random number per item
    user_order: torch.Tensor  # U, one per user
    nearby: Nearby | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return (*SIGNALS, NEARBY) if self.nearby else SIGNALS

    def signals(self, rows: list[int], histories: list[np.ndarray]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        base, seen = batch_signals(rows, histories, self.ctx)
        index = torch.as_tensor(rows, device=self.ctx.device)
        with torch.no_grad():
            learned = self.kg(seen)
        extra = {NEARBY: self.nearby(histories, self.ctx.device)} if self.nearby else {}
        return {
            **extra,
            "S": base["sem"], "E": base["ema"], "G": base["graph"], "Ko": base["kg"],
            "Gc": self.user_cosine[index] @ self.item_cosine.T,
            "Kt": typed_kg_scores(seen, *self.typed),
            "K": learned,
            "P": self.popularity.unsqueeze(0).expand(len(rows), -1),
            # A different order for every user, so no item is lucky everywhere.
            "tie": (self.item_order.unsqueeze(0) + self.user_order[index].unsqueeze(1)) % 1.0,
        }, seen


def fuse(signals: dict[str, torch.Tensor], system: tuple[str, ...], weights: torch.Tensor,
         seen: torch.Tensor) -> torch.Tensor:
    """Weighted sum of a system's signals; ``weights`` is S (one for all) or B x S (per user)."""
    scores = TIE * signals["tie"]
    for i, name in enumerate(system):
        weight = weights[:, i: i + 1] if weights.dim() == 2 else weights[i]
        scores = scores + weight * signals[name]
    return scores.masked_fill(seen, float("-inf"))


def user_features(signals: dict[str, torch.Tensor], seen: torch.Tensor, histories: list[np.ndarray],
                  ctx: Context, popularity: torch.Tensor) -> torch.Tensor:
    """B x F: what the ranker knows about a user when the request arrives. With N among the
    signals its column comes last, after ``FEATURES``."""
    mask = seen.float()
    count = mask.sum(dim=1)
    with_text = mask * ctx.has_text
    texts = with_text.sum(dim=1)
    mean_vector = (with_text @ ctx.item_text) / texts.clamp(min=1.0).unsqueeze(1)
    # How sure each signal is: the mean of its ten best unseen scores.
    top = [
        signals[name].masked_fill(seen, float("-inf")).topk(10, dim=1).values.mean(dim=1)
        for name in ("S", "E", "G", "K", NEARBY) if name in signals
    ]
    return torch.stack([
        torch.as_tensor([len(h) for h in histories], dtype=torch.float32, device=ctx.device).log(),
        mean_vector.norm(dim=1),  # 1 when every item says the same thing
        (mask @ popularity) / count,
        texts / count,
        *top,
    ], dim=1)


# ---------------------------------------------------------------------------
# Validation: candidate pool, weight grid, gate
# ---------------------------------------------------------------------------

@dataclass
class Pool:
    """Every validation user's strongest competitors, as gaps to the held-out item.

    The grid tries thousands of weightings, and only items near the top of one of them can
    push the held-out item out of the top 20. ``pool_error`` measures what is lost.
    """
    gaps: torch.Tensor  # U x M x (signals + tie)
    valid: torch.Tensor  # U x M
    features: torch.Tensor  # U x F
    names: tuple[str, ...] = SIGNALS


def _anchors(names: tuple[str, ...] = SIGNALS) -> list[dict[str, float]]:
    """Weightings whose top items make up the pool, besides each signal alone."""
    out = [{name: 1.0} for name in SIGNALS]
    out += [{name: 1.0, "P": p} for name in SIGNALS[:-1] for p in (0.05, 0.4)]
    for graph, kg in (("Gc", "Ko"), ("G", "Ko"), ("G", "Kt"), ("G", "K")):
        out += [
            {"S": 1.0, graph: 1.0, kg: 0.4},
            {"S": 1.0, "E": 0.4, graph: 0.4, kg: 0.4, "P": 0.2},
            {"S": 1.0, "E": 0.2, graph: 1.6, kg: 0.4, "P": 0.05},
            {"S": 0.2, "E": 0.2, graph: 1.0, kg: 1.0, "P": 0.2},
        ]
    if NEARBY in names:
        out += [{NEARBY: 1.0}, {NEARBY: 1.0, "P": 0.05}, {NEARBY: 1.0, "P": 0.4}]
        out += [{NEARBY: n, "S": 0.4, "E": 0.2, "G": g, "K": 0.4, "P": 0.1} for n in (0.4, 1.0) for g in (0.4, 1.6)]
    return out


def build_pool(users: list[str], user_rows: dict, histories: dict, targets: dict, bench: Bench,
               batch_size: int, top: int = POOL_TOP) -> Pool:
    anchors, names = _anchors(bench.names), (*bench.names, "tie")
    gaps, valids, features = [], [], []
    for batch in _batches(users, batch_size):
        hist = [histories[u] for u in batch]
        signals, seen = bench.signals([user_rows[u] for u in batch], hist)
        goal = torch.as_tensor([int(targets[u][0]) for u in batch], device=seen.device).unsqueeze(1)
        picked = []
        for weights in anchors:
            scores = fuse(signals, tuple(weights), torch.tensor(list(weights.values()), device=seen.device), seen)
            picked.append(scores.topk(min(top, scores.shape[1]), dim=1).indices)
        index = torch.cat(picked, dim=1).sort(dim=1).values
        keep = torch.ones_like(index, dtype=torch.bool)
        keep[:, 1:] = index[:, 1:] != index[:, :-1]
        keep &= (index != goal) & ~seen.gather(1, index)
        # Pack the kept items to the left so the padding can be cut off.
        order = keep.int().argsort(dim=1, descending=True, stable=True)
        width = int(keep.sum(dim=1).max())
        index, keep = index.gather(1, order)[:, :width], keep.gather(1, order)[:, :width]
        gap = torch.stack([signals[n].gather(1, index) - signals[n].gather(1, goal) for n in names], dim=2)
        gaps.append(gap.cpu())
        valids.append(keep.cpu())
        features.append(user_features(signals, seen, hist, bench.ctx, bench.popularity))
    width = max(g.shape[1] for g in gaps)
    return Pool(
        gaps=torch.cat([F.pad(g, (0, 0, 0, width - g.shape[1])) for g in gaps]),
        valid=torch.cat([F.pad(v, (0, width - v.shape[1])) for v in valids]),
        features=torch.cat(features),
        names=bench.names,
    )


def pool_ndcg(pool_gaps: torch.Tensor, valid: torch.Tensor, weights: torch.Tensor, k: int = 20) -> torch.Tensor:
    """NDCG@k of one held-out item. ``pool_gaps`` is U x M x (S + tie).

    ``weights`` C x S gives U x C (each weighting on each user); U x 1 x S gives U x 1
    (each user's own weighting).
    """
    tie = TIE * pool_gaps[..., -1:]
    if weights.dim() == 3:
        gap = torch.einsum("ums,ucs->umc", pool_gaps[..., :-1], weights) + tie
    else:
        gap = pool_gaps[..., :-1] @ weights.T + tie
    rank = ((gap > 0) & valid.unsqueeze(2)).sum(dim=1)
    return torch.where(rank < k, 1.0 / torch.log2(rank + 2.0), torch.zeros_like(rank, dtype=torch.float32))


def system_gaps(pool: Pool, system: tuple[str, ...], device: torch.device) -> torch.Tensor:
    return pool.gaps[..., [pool.names.index(s) for s in system] + [len(pool.names)]].to(device)


def weight_grid(size: int) -> np.ndarray:
    """First signal at 1, every other from the paper's ratio grid."""
    return np.array([(1.0, *rest) for rest in itertools.product(RATIO_GRID, repeat=size - 1)], dtype=np.float32)


def grid_search(
    gaps: torch.Tensor, valid: torch.Tensor, max_cells: int = 40_000_000, grid: np.ndarray | None = None
) -> tuple[np.ndarray, torch.Tensor]:
    """Every grid weighting's NDCG@20 per user: the grid and a U x C matrix (on the CPU)."""
    grid = weight_grid(gaps.shape[2] - 1) if grid is None else grid
    weights = torch.as_tensor(grid, device=gaps.device)
    step = max(1, max_cells // (gaps.shape[1] * len(grid)))
    scores = [
        pool_ndcg(gaps[s: s + step], valid[s: s + step], weights).half().cpu()
        for s in range(0, len(gaps), step)
    ]
    return grid, torch.cat(scores)


def folds(count: int, parts: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(count) % parts


def cross_validate_gate(gaps, valid, features, grid, grid_scores, seed: int, parts: int = 5) -> dict:
    """Held-out validation NDCG@20 of the tuned global weights, the same weights trained by
    gradient, and the per-user gate, for every setting of ``GATE_GRID``."""
    fold = folds(len(gaps), parts, seed)
    out = {"grid": np.zeros(len(gaps))}
    out.update({(personal, *setting): np.zeros(len(gaps)) for personal in (False, True) for setting in GATE_GRID})
    grid_scores = grid_scores.float()
    for part in range(parts):
        held = torch.as_tensor(np.flatnonzero(fold == part))
        rest = torch.as_tensor(np.flatnonzero(fold != part))
        best = int(grid_scores[rest].mean(dim=0).argmax())
        out["grid"][held.numpy()] = grid_scores[held, best].numpy()
        base = torch.as_tensor(grid[best], device=gaps.device)
        on_gpu = rest.to(gaps.device), held.to(gaps.device)
        for personal, (temperature, l2) in itertools.product((False, True), GATE_GRID):
            gate = train_gate(gaps[on_gpu[0]][..., :-1], valid[on_gpu[0]], features[on_gpu[0]], base, l2=l2,
                              personal=personal, temperature=temperature, seed=seed)
            out[(personal, temperature, l2)][held.numpy()] = gate_ndcg(
                gate, gaps, valid, features, on_gpu[1]).cpu().numpy()
    return out


@torch.no_grad()
def gate_ndcg(gate: FusionGate, gaps, valid, features, rows: torch.Tensor, step: int = 1024) -> torch.Tensor:
    return torch.cat([
        pool_ndcg(gaps[r], valid[r], gate(features[r]).unsqueeze(1)).squeeze(1) for r in rows.split(step)
    ])


@torch.no_grad()
def pool_error(users, user_rows, histories, targets, bench: Bench, pool: Pool, tests: list[tuple], batch_size: int) -> float:
    """Largest gap in mean NDCG@20 between the pool and the whole catalogue, over some weightings."""
    device, worst = bench.ctx.device, 0.0
    exact = {i: [] for i in range(len(tests))}
    for batch in _batches(users, batch_size):
        signals, seen = bench.signals([user_rows[u] for u in batch], [histories[u] for u in batch])
        mask = _relevant_mask(batch, targets, bench.ctx.num_items, device)
        for i, (system, weights) in enumerate(tests):
            scores = fuse(signals, system, torch.as_tensor(weights, device=device), seen)
            exact[i].append(per_user_metrics(scores, mask)["ndcg@20"].cpu())
    for i, (system, weights) in enumerate(tests):
        gaps = system_gaps(Pool(pool.gaps[: len(users)], pool.valid, pool.features, pool.names), system, device)
        approx = torch.cat([
            pool_ndcg(g, v.to(device), torch.as_tensor(weights, device=device)[None]).squeeze(1).cpu()
            for g, v in zip(gaps.split(512), pool.valid[: len(users)].split(512))
        ])
        worst = max(worst, abs(float(torch.cat(exact[i]).mean() - approx.mean())))
    return worst


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def text_vectors(texts: list[str], item_ids: list[str], encoder: str, device, cache: Path | None) -> np.ndarray:
    """Item text vectors in ``item_ids`` order, embedded once per domain and reused by every seed."""
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if str(stored["encoder"]) == encoder:
                row = {item: i for i, item in enumerate(stored["item_ids"].tolist())}
                if all(item in row for item in item_ids):
                    return stored["vectors"][[row[item] for item in item_ids]]
    vectors = embed_items(texts, encoder, device)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, vectors=vectors, item_ids=np.array(item_ids), encoder=np.array(encoder))
    return vectors


def stored_vectors(path: Path, item_ids: list[str]) -> tuple[np.ndarray, np.ndarray, str]:
    """Ready-made vectors in ``item_ids`` order at unit length, which items have one, and their name.

    The file holds ``item_ids``, ``vectors`` and ``encoder``. An item without a vector gets zeros.
    """
    with np.load(path, allow_pickle=False) as stored:
        row = {item: i for i, item in enumerate(stored["item_ids"].tolist())}
        table, name = stored["vectors"], str(stored["encoder"])
    found = np.array([item in row for item in item_ids])
    vectors = np.zeros((len(item_ids), table.shape[1]), dtype=np.float32)
    vectors[found] = table[[row[item] for item in item_ids if item in row]]
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12), found & (lengths[:, 0] > 0), name


def kg_training_cases(train_hist: dict[str, np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """(earlier items, last item) of every user, from training interactions only."""
    cases = [(items[:-1], items[-1]) for items in train_hist.values() if len(items) >= 2]
    return [c[0] for c in cases], np.array([c[1] for c in cases], dtype=np.int64)


def paired_steps(per_user: dict[str, np.ndarray], steps=STEPS) -> list[dict]:
    from scipy.stats import wilcoxon

    out = []
    for new, ref in steps:
        a, b = per_user[new].astype(np.float64), per_user[ref].astype(np.float64)
        diff = a - b
        out.append({
            "new": new, "reference": ref, "ndcg@20_new": float(a.mean()), "ndcg@20_reference": float(b.mean()),
            "change": float(a.mean() / b.mean() - 1) if b.mean() else None,
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
            "p": float(wilcoxon(a, b).pvalue) if np.any(diff) else 1.0,
        })
    return out


def by_history(per_user: dict[str, np.ndarray], lengths: np.ndarray, names: list[str]) -> list[dict]:
    bucket = np.digitize(lengths, HISTORY_EDGES)
    return [
        {"items": f"{int(lengths[bucket == b].min())}-{int(lengths[bucket == b].max())}", "users": int((bucket == b).sum()),
         **{n: float(per_user[n][bucket == b].mean()) for n in names}}
        for b in range(len(HISTORY_EDGES) + 1) if (bucket == b).any()
    ]


def check_graph(train: pd.DataFrame, user_ids: list[str], item_ids: list[str]) -> None:
    """Refuse cached embeddings of another training set: they may have seen the test items."""
    for column, ids in (("user_id", user_ids), ("entity_id", item_ids)):
        if set(train[column].astype(str).unique()) != set(ids):
            raise ValueError(f"the graph cache was trained on other data: its {column}s are not those of this "
                             "split's training set; pass a new --graph-cache")


def free_gpu(device: torch.device) -> None:
    """Hand cached blocks back, so a small card does not spill into system memory."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run(args: argparse.Namespace) -> dict:
    from models.graph.datasets import prepare_interactions

    clock = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - clock:6.0f}s] {message}", flush=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = split_interactions(prepare_interactions(args.dataset), args.split)
    train = split.train
    config = LightGCNConfig(embedding_dim=64, num_layers=3, learning_rate=0.001, weight_decay=0.0001,
                            epochs=60, batch_size=4096, seed=args.seed)
    user_raw, item_raw, user_ids, item_ids, _, raw = _graph_embeddings(train, config, args.graph_cache)
    user_ids, item_ids = [str(u) for u in user_ids], [str(i) for i in item_ids]
    check_graph(train, user_ids, item_ids)
    dot_user, dot_item, _ = graph_vectors(user_raw, item_raw, raw, "dot", device, args.seed)
    cos_user, cos_item, _ = graph_vectors(user_raw, item_raw, raw, "cosine", device, args.seed)
    user_rows = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {it: i for i, it in enumerate(item_ids)}

    meta = load_item_metadata(args.metadata, item_ids)
    if args.item_vectors:
        vectors, described, encoder = stored_vectors(args.item_vectors, item_ids)
    else:
        texts, encoder = item_texts(meta), args.encoder
        vectors, described = text_vectors(texts, item_ids, encoder, device, args.vector_cache), [bool(t) for t in texts]
    entities = item_entities(meta)
    overlap = entity_matrix(entities, device)
    entities = with_people(entities, meta["store"])
    typed = typed_entity_matrix(entities, device)
    log(f"data ready: {len(user_ids):,} users, {len(item_ids):,} items")

    counts = train["entity_id"].astype(str).map(item_to_idx).dropna().astype(int).value_counts()
    popularity = np.zeros(len(item_ids), dtype=np.float32)
    popularity[counts.index.to_numpy()] = np.log1p(counts.to_numpy())
    popular = torch.as_tensor(popularity / popularity.max(), device=device)

    train_hist = _index_rows(train, item_to_idx)
    val_hist = _index_rows(split.val_history, item_to_idx)
    val_rel = _index_rows(split.val, item_to_idx)
    test_hist = _index_rows(split.test_history, item_to_idx)
    test_rel = _index_rows(split.test, item_to_idx)

    kg = LearnedKG(entities, device)
    start_kg = kg.describe()
    losses = train_kg(kg, *kg_training_cases(train_hist), popular, epochs=args.kg_epochs, seed=args.seed)
    free_gpu(device)
    log(f"knowledge graph {start_kg} -> {kg.describe()}; loss per epoch {[round(x, 4) for x in losses]}")

    order = np.random.default_rng(args.seed)
    bench = Bench(
        ctx=Context(
            device=device,
            item_text=torch.as_tensor(vectors, device=device),
            has_text=torch.as_tensor(described, device=device),
            user_graph=torch.as_tensor(dot_user, device=device), item_graph=torch.as_tensor(dot_item, device=device),
            item_by_entity=overlap[0], entity_by_item=overlap[1], entities_per_item=overlap[2],
            popularity=torch.as_tensor(popularity, device=device),
        ),
        user_cosine=torch.as_tensor(cos_user, dtype=torch.float32, device=device),
        item_cosine=torch.as_tensor(cos_item, dtype=torch.float32, device=device),
        typed=typed[:3], kg=kg, popularity=popular,
        item_order=torch.as_tensor(order.random(len(item_ids)), dtype=torch.float32, device=device),
        user_order=torch.as_tensor(order.random(len(user_ids)), dtype=torch.float32, device=device),
        nearby=Nearby(list(train_hist.values()), len(item_ids)) if args.nearby else None,
    )

    # The same validation users as evaluate_hybrid_ablation draws for this seed.
    val_users = sorted(u for u in val_rel if u in user_rows and u in val_hist)
    if args.val_users and len(val_users) > args.val_users:
        val_users = sorted(np.random.default_rng(args.seed).choice(val_users, size=args.val_users, replace=False).tolist())
    pool = build_pool(val_users, user_rows, val_hist, val_rel, bench, args.eval_batch)
    log(f"validation pool: {len(val_users):,} users x {pool.gaps.shape[1]:,} candidates")

    systems = list(SYSTEMS)
    if args.factorial:
        systems += [c for n in range(1, len(FULL) + 1) for c in itertools.combinations(FULL, n) if c not in SYSTEMS]
    # (signals, number of user features, names of the trained global weights and of the gate)
    fusions = [(FULL, len(FEATURES), GLOBAL, GATE)]
    if args.nearby:
        systems += NEARBY_SYSTEMS
        fusions.append((FULL_NEARBY, len(FEATURES) + 1, GLOBAL_NEARBY, GATE_NEARBY))
    weights, val_scores, full_grids = {}, {}, {}
    for system in systems:
        gaps = system_gaps(pool, system, device)
        grid, scores = grid_search(gaps, pool.valid.to(device))
        mean = scores.float().mean(dim=0)
        best = int(mean.argmax())
        weights[label(system)] = grid[best]
        val_scores[label(system)] = float(mean[best])
        if any(system == fusion[0] for fusion in fusions):
            full_grids[system] = (grid, scores)
        del gaps
        free_gpu(device)
    log("validation NDCG@20: " + ", ".join(f"{name} {score:.4f}" for name, score in val_scores.items()))

    checked = [(s, weights[label(s)]) for s in systems]
    rng = np.random.default_rng(0)
    checked += [(s, rng.choice(weight_grid(len(s)))) for s in systems if len(s) >= 4 for _ in range(3)]
    error = pool_error(val_users[:2000], user_rows, val_hist, val_rel, bench, pool, checked, args.eval_batch)
    log(f"pool vs whole catalogue: NDCG@20 differs by at most {error:.1e} over {len(checked)} weightings")

    centre, spread = pool.features.mean(dim=0), pool.features.std(dim=0).clamp(min=1e-6)
    features = ((pool.features - centre) / spread).clamp(-4, 4)
    valid = pool.valid.to(device)
    gates, gate_settings, cv_grid = {}, {}, {}
    for signals_used, width, global_name, gate_name in fusions:
        gaps, seen_features = system_gaps(pool, signals_used, device), features[:, :width]
        cv = cross_validate_gate(gaps, valid, seen_features, *full_grids.pop(signals_used), seed=args.seed)
        cv_means = {k: float(v.mean()) for k, v in cv.items()}
        cv_grid[gate_name] = cv_means["grid"]
        base = torch.as_tensor(weights[label(signals_used)], device=device)
        for name, personal in ((global_name, False), (gate_name, True)):
            temperature, l2 = max(GATE_GRID, key=lambda s: cv_means[(personal, *s)])
            gates[name] = (signals_used, width, train_gate(
                gaps[..., :-1], valid, seen_features, base, l2=l2, personal=personal, temperature=temperature, seed=args.seed))
            gate_settings[name] = {"temperature": temperature, "l2": l2, "cv_ndcg@20": cv_means[(personal, temperature, l2)]}
        log(f"{label(signals_used)}, held-out validation NDCG@20: grid {cv_means['grid']:.4f}, "
            + ", ".join(f"{n} {gate_settings[n]['cv_ndcg@20']:.4f}" for n in (global_name, gate_name)))
        del gaps
        free_gpu(device)
    del valid, pool.gaps
    free_gpu(device)

    if args.skip_test:
        return {"validation_ndcg@20": val_scores, "weights": weights, "gate": {"settings": gate_settings, "cv_grid_ndcg@20": cv_grid},
                "pool_error_ndcg@20": error}

    test_users = sorted(u for u in test_rel if u in user_rows and u in test_hist)
    collected: dict[str, dict[str, list]] = {}
    with torch.no_grad():
        for batch in _batches(test_users, args.eval_batch):
            hist = [test_hist[u] for u in batch]
            signals, seen = bench.signals([user_rows[u] for u in batch], hist)
            mask = _relevant_mask(batch, test_rel, len(item_ids), device)
            x = ((user_features(signals, seen, hist, bench.ctx, popular) - centre) / spread).clamp(-4, 4)
            ranked = [(label(s), s, torch.as_tensor(weights[label(s)], device=device)) for s in systems]
            ranked += [(name, used, gate(x[:, :width])) for name, (used, width, gate) in gates.items()]
            for name, system, w in ranked:
                for metric, values in per_user_metrics(fuse(signals, system, w, seen), mask).items():
                    collected.setdefault(name, {}).setdefault(metric, []).append(values.cpu().numpy())
    per_user = {name: {m: np.concatenate(v) for m, v in metrics.items()} for name, metrics in collected.items()}
    ndcg = {name: metrics["ndcg@20"] for name, metrics in per_user.items()}
    lengths = np.array([len(test_hist[u]) for u in test_users])
    log(f"test done: {len(test_users):,} users")

    def gate_report(signals_used: tuple[str, ...], width: int, global_name: str, gate_name: str) -> dict:
        names = (global_name, gate_name)
        return {
            "signals": signals_used, "features": (*FEATURES, "top_N")[:width],
            "settings": {n: gate_settings[n] for n in names}, "cv_grid_ndcg@20": cv_grid[gate_name],
            "models": {n: {"base": weights[label(signals_used)].tolist(), "shift": gates[n][2].shift.tolist(),
                           "coef": gates[n][2].coef.tolist(), "centre": centre[:width].tolist(),
                           "spread": spread[:width].tolist()} for n in names},
        }

    compared = ["S", "S+E+Gc+Ko+P", "S+G+K+P", label(FULL), GLOBAL, GATE]
    if args.nearby:
        compared += [NEARBY, label(FULL_NEARBY), GATE_NEARBY]
    report = {
        "dataset": args.dataset.name, "seed": args.seed, "encoder": encoder,
        "protocol": {
            **split.about,
            "ties": "fixed random order per user", "popularity": "own signal, log(1 + train count) / max",
            "val_users": len(val_users), "test_users": len(test_users), "pool_error_ndcg@20": error,
            "selected_by": "validation NDCG@20", "grid": RATIO_GRID,
        },
        "knowledge_graph": {"start": start_kg, "learned": kg.describe(), "loss_per_epoch": losses},
        "weights": {name: [float(x) for x in w] for name, w in weights.items()},
        "validation_ndcg@20": val_scores,
        "gate": gate_report(*fusions[0]),
        **({"gate_nearby": gate_report(*fusions[1])} if args.nearby else {}),
        "results": {name: {m: float(v.mean()) for m, v in metrics.items()} for name, metrics in per_user.items()},
        "paired_ndcg@20": paired_steps(ndcg, (*STEPS, *NEARBY_STEPS) if args.nearby else STEPS),
        "by_history": by_history(ndcg, lengths, compared),
        "seconds": time.perf_counter() - clock,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.per_user_out:
        args.per_user_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.per_user_out, users=np.array(test_users), history=lengths,
                            **{f"ndcg20_{n}": v.astype(np.float32) for n, v in ndcg.items()})
    print_summary(report)
    return report


def print_summary(report: dict) -> None:
    print(f"\n{report['dataset']} seed {report['seed']}")
    for name, metrics in report["results"].items():
        print(f"  {name:16s} NDCG@20 {metrics['ndcg@20']:.4f}  Recall@20 {metrics['recall@20']:.4f}  {report['weights'].get(name, '')}")
    for step in report["paired_ndcg@20"]:
        print(f"  {step['new']:16s} vs {step['reference']:12s} {100 * step['change']:+6.1f}%  p {step['p']:.1e}")
    for row in report["by_history"]:
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="last-out", help="hold out each user's last items, or cut by date")
    parser.add_argument("--graph-cache", type=Path, default=None, help="raw LightGCN embeddings; trained if missing")
    parser.add_argument("--vector-cache", type=Path, default=None, help="item text vectors (.npz), shared by seeds")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--item-vectors", type=Path, default=None, help="ready-made item vectors (.npz), e.g. from audio")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--per-user-out", type=Path, default=None)
    parser.add_argument("--factorial", action="store_true", help="also run all combinations of S, E, G, K, P")
    parser.add_argument("--nearby", action="store_true", help="add the nearby-purchases signal N and a gate that uses it")
    parser.add_argument("--skip-test", action="store_true", help="stop after validation (for development)")
    parser.add_argument("--val-users", type=int, default=10000, help="0 = all")
    parser.add_argument("--kg-epochs", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
