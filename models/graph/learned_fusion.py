"""Learned parts of the hybrid ranker: the typed knowledge graph's weights and the fusion gate.

``LearnedKG`` is the typed user-path score of ``backend.kg_graph`` with its hand-set
constants turned into parameters: one weight per relation, how strongly a rare entity
counts (IDF power), how strongly a long entity list is penalised (length power) and how
fast repeats in the history saturate (history power). At its initial values it is exactly
``evaluate_hybrid_ablation.typed_kg_scores``.

``FusionGate`` replaces one global weight per signal by a weight per user:

    w_s(u) = w_s * exp(shift_s + b_s . x_u)

``w_s`` is the validation-tuned global weight and ``x_u`` describes the user (history
length, how focused it is, how sure each signal is). With zero coefficients it is the
global hybrid, so training can only move away from that if validation rewards it.

Both are trained on a smooth stand-in for NDCG or a softmax over the catalogue, and
neither sees a test interaction.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from backend.kg_graph import RELATIONS
from models.graph.evaluate_hybrid_ablation import entity_key

# Main category is structure in the deployed graph (weight 0). A learned graph may use it,
# so it starts from a small weight instead of one that can never receive a gradient.
STRUCTURE_START = 0.05
KG_SHAPES = ("idf_power", "length_power", "history_power")


class LearnedKG(nn.Module):
    """Typed knowledge-graph score with trainable relation weights and shape powers."""

    def __init__(self, entities: list[set[str]], device: torch.device, structure: bool = True):
        super().__init__()
        hand = {name: spec[1] for name, spec in RELATIONS.items()}
        num_items = len(entities)
        edges: list[dict[str, str]] = []
        counts: dict[str, int] = {}
        for found in entities:
            linked: dict[str, str] = {}
            for entity in sorted(found):
                key, relation = entity_key(entity)
                if relation is None or (hand[relation] == 0 and not structure):
                    continue
                # A person who directs and acts in one film is one edge, the stronger role.
                if key not in linked or hand[relation] > hand[linked[key]]:
                    linked[key] = relation
            edges.append(linked)
            for key in linked:
                counts[key] = counts.get(key, 0) + 1

        vocab = {key: i for i, key in enumerate(sorted(k for k, c in counts.items() if c >= 2))}
        self.num_items, self.num_entities = num_items, max(1, len(vocab))
        by_relation: dict[str, tuple[list[int], list[int]]] = {}
        for item, linked in enumerate(edges):
            for key, relation in linked.items():
                if key in vocab:
                    rows, cols = by_relation.setdefault(relation, ([], []))
                    rows.append(item)
                    cols.append(vocab[key])
        self.relations = tuple(name for name in RELATIONS if name in by_relation)

        self.item_by_entity, self.entity_by_item = [], []
        for name in self.relations:
            index = torch.as_tensor(by_relation[name], dtype=torch.long, device=device)
            ones = torch.ones(index.shape[1], dtype=torch.float32, device=device)
            self.item_by_entity.append(
                torch.sparse_coo_tensor(index, ones, (num_items, self.num_entities)).coalesce())
            self.entity_by_item.append(
                torch.sparse_coo_tensor(index.flip(0), ones, (self.num_entities, num_items)).coalesce())
        idf = np.zeros(self.num_entities, dtype=np.float32)
        for key, col in vocab.items():
            idf[col] = np.log1p(num_items / counts[key])
        self.idf = torch.as_tensor(idf, device=device)

        start = [hand[name] or STRUCTURE_START for name in self.relations]
        self.log_relation = nn.Parameter(torch.log(torch.tensor(start, dtype=torch.float32, device=device)))
        self.shape = nn.Parameter(torch.ones(len(KG_SHAPES), dtype=torch.float32, device=device))

    def item_norms(self) -> torch.Tensor:
        """Length of each item's weighted entity row."""
        weight, rarity = self.log_relation.exp(), self.idf.clamp(min=1e-6) ** (2 * self.shape[0])
        squared = sum(
            weight[r] ** 2 * torch.sparse.mm(block, rarity.unsqueeze(1)).squeeze(1)
            for r, block in enumerate(self.item_by_entity)
        )
        return (squared + 1e-12).sqrt()

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """B x N scores from a B x N history mask."""
        idf_power, length_power, history_power = self.shape
        weight = self.log_relation.exp()
        rarity = self.idf.clamp(min=1e-6) ** idf_power
        touched = [torch.sparse.mm(block, history.T.float()).T for block in self.entity_by_item]  # B x E each
        count = sum(touched)
        profile = sum(weight[r] * t for r, t in enumerate(touched))
        profile = profile * count.clamp(min=1.0) ** (history_power - 1.0) * rarity
        length = (profile.square().sum(dim=1, keepdim=True) + 1e-12).sqrt()
        pull = (profile * rarity).T  # E x B
        dots = sum(weight[r] * torch.sparse.mm(block, pull) for r, block in enumerate(self.item_by_entity)).T
        norms = self.item_norms()
        linked = norms > 1e-5
        typical = norms[linked].mean() if linked.any() else norms.new_tensor(1.0)
        # length_power 1 is the cosine; 0 leaves items with many entities unpenalised.
        penalty = typical * (norms.clamp(min=1e-5) / typical) ** length_power
        return dots / (length * penalty)

    def describe(self) -> dict[str, float]:
        out = {name: float(w) for name, w in zip(self.relations, self.log_relation.exp().tolist())}
        out.update({name: float(v) for name, v in zip(KG_SHAPES, self.shape.tolist())})
        return out


def soft_ndcg_loss(gap: torch.Tensor, valid: torch.Tensor, temperature: float) -> torch.Tensor:
    """1 - smoothed NDCG for one relevant item per user.

    ``gap`` is each candidate's score minus the relevant item's. The hard rank counts the
    positive gaps; a sigmoid makes that count differentiable.
    """
    above = torch.sigmoid(gap / temperature) * valid
    return (1.0 - 1.0 / torch.log2(2.0 + above.sum(dim=1))).mean()


def train_kg(
    kg: LearnedKG,
    histories: list[np.ndarray],
    targets: np.ndarray,
    popularity: torch.Tensor,
    epochs: int = 4,
    batch_size: int = 256,
    lr: float = 0.03,
    seed: int = 42,
) -> list[float]:
    """Fit the graph's weights to predict each user's last training item from the earlier ones.

    The loss is a softmax over the whole catalogue. A popularity term is trained next to the
    graph and thrown away, so the graph learns what popularity does not already explain
    rather than standing in for it.
    """
    device = popularity.device
    log_scale = nn.Parameter(torch.tensor(2.0, device=device))
    popular = nn.Parameter(torch.tensor(1.0, device=device))
    optimiser = torch.optim.Adam([*kg.parameters(), log_scale, popular], lr=lr)
    rng = np.random.default_rng(seed)
    goal = torch.as_tensor(targets, dtype=torch.long, device=device)
    losses = []
    for _ in range(epochs):
        order, total = rng.permutation(len(histories)), 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start: start + batch_size]
            seen = history_mask([histories[r] for r in rows], kg.num_items, device)
            logits = log_scale.exp() * kg(seen) + popular * popularity
            logits = logits.masked_fill(seen, float("-inf"))
            loss = nn.functional.cross_entropy(logits, goal[torch.as_tensor(rows, device=device)])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(rows)
        losses.append(total / len(order))
    return losses


def history_mask(histories: list[np.ndarray], num_items: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(len(histories), num_items, dtype=torch.bool, device=device)
    rows = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
    mask[torch.as_tensor(rows, device=device), torch.as_tensor(np.concatenate(histories), device=device)] = True
    return mask


class FusionGate(nn.Module):
    """Per-user signal weights around a tuned global weight vector."""

    def __init__(self, base: torch.Tensor, num_features: int):
        super().__init__()
        self.register_buffer("log_base", torch.log(base))
        self.shift = nn.Parameter(torch.zeros_like(base))
        self.coef = nn.Parameter(torch.zeros(len(base), num_features, device=base.device))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """B x S weights, normalised so the first signal's global weight keeps its scale."""
        return torch.exp((self.log_base + self.shift + features @ self.coef.T).clamp(-8.0, 5.0))


def train_gate(
    gaps: torch.Tensor,
    valid: torch.Tensor,
    features: torch.Tensor,
    base: torch.Tensor,
    l2: float,
    personal: bool = True,
    steps: int = 200,
    lr: float = 0.03,
    temperature: float = 0.02,
    batch_size: int = 2048,
    seed: int = 42,
) -> FusionGate:
    """Fit the gate on validation users.

    ``gaps`` is users x candidates x signals: every candidate's signal value minus the
    held-out item's. ``personal=False`` keeps the coefficients at zero, which trains one
    global weight vector the same way (the control for the per-user part).
    """
    gate = FusionGate(base, features.shape[1])
    trained = [gate.shift, gate.coef] if personal else [gate.shift]
    optimiser = torch.optim.Adam(trained, lr=lr)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    device = base.device
    for _ in range(steps):
        rows = torch.randint(0, len(gaps), (min(batch_size, len(gaps)),), generator=rng)
        x = features[rows.to(features.device)].to(device)
        batch = gaps[rows.to(gaps.device)].to(device).float()
        mask = valid[rows.to(valid.device)].to(device)
        weights = gate(x)
        # The temperature is relative to the weights' size: scaling them all changes nothing.
        weights = weights / weights.sum(dim=1, keepdim=True)
        gap = torch.einsum("bcs,bs->bc", batch, weights)
        loss = soft_ndcg_loss(gap, mask, temperature) + l2 * (gate.coef.square().sum() + gate.shift.square().sum())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return gate
