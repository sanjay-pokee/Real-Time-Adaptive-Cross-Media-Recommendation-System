"""Published recommenders trained on the journal benchmark's split, to compare the hybrid with.

``bpr_mf``      matrix factorisation with the BPR loss (Rendle et al., UAI 2009)
``sasrec``      self-attentive sequential model with its original loss, binary cross-entropy
                with one sampled negative per position (Kang & McAuley, ICDM 2018)
``sasrec_ce``   the same network trained with a softmax over the whole catalogue, which later
                work found much stronger (Klenitskiy & Vasilev, RecSys 2023)
``lightkg``     knowledge-graph recommender with one learned scalar per relation and direction
                (Li et al., KDD 2025); follows the authors' code (github.com/1371149/LightKG).
                It sees the same item-entity links as the hybrid's own learned graph.

Every model ends in a user vector and an item vector whose inner product is the score, so
``Baseline.vectors`` is all an evaluation needs. Training sees training interactions only;
the number of epochs is chosen by a validation function the caller passes in.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.graph.learned_fusion import LearnedKG
from models.graph.lightgcn import bpr_loss, build_positive_keys
from models.graph.neumf import sample_negatives

MODELS = ("bpr_mf", "sasrec", "sasrec_ce", "lightkg")
UserVectors = Callable[[list[int], list[np.ndarray]], torch.Tensor]


@dataclass(frozen=True)
class BaselineConfig:
    dim: int = 64
    learning_rate: float = 1e-3
    batch_size: int = 4096  # positive pairs, or users for the sequential model
    weight_decay: float = 0.0
    dropout: float = 0.0
    layers: int = 2  # graph layers, or self-attention blocks
    negatives: int = 1  # per positive (pairwise models)
    contrast: float = 0.0  # LightKG: weight of the contrastive layer
    max_len: int = 50  # SASRec: most recent items kept
    # Early stopping: validate every ``eval_every`` epochs, stop after ``patience`` checks
    # without a better score and go back to the best epoch.
    max_epochs: int = 200
    eval_every: int = 2
    patience: int = 5
    seed: int = 42


class Baseline(nn.Module):
    def epoch(self, rng: np.random.Generator):
        """Yield the loss of each training batch, in a fresh random order."""
        raise NotImplementedError

    def vectors(self) -> tuple[UserVectors, torch.Tensor]:
        """A function from (user rows, histories) to B x d vectors, and the N x d item matrix."""
        raise NotImplementedError


class PairwiseBaseline(Baseline):
    """Models trained on (user, bought item, item not bought) triples."""

    def __init__(self, histories: list[np.ndarray], num_items: int, config: BaselineConfig):
        super().__init__()
        self.config, self.num_users, self.num_items = config, len(histories), num_items
        users = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
        self.pairs = np.stack([users, np.concatenate(histories)], axis=1).astype(np.int64)
        self.keys = build_positive_keys(self.pairs, num_items)

    def epoch(self, rng: np.random.Generator):
        order, size = rng.permutation(len(self.pairs)), self.config.batch_size
        device = next(self.parameters()).device
        for start in range(0, len(order), size):
            users, items = self.pairs[order[start: start + size]].T
            count = self.config.negatives
            repeated, negatives = sample_negatives(users, self.keys, self.num_items, count, rng)
            yield self.loss(*(torch.as_tensor(x, device=device) for x in (repeated, np.repeat(items, count), negatives)))

    def loss(self, users: torch.Tensor, items: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class BPRMF(PairwiseBaseline):
    adam = {}

    def __init__(self, histories, num_items, config, device):
        super().__init__(histories, num_items, config)
        self.user = nn.Embedding(self.num_users, config.dim, device=device)
        self.item = nn.Embedding(num_items, config.dim, device=device)
        for table in (self.user, self.item):  # as this repository's LightGCN
            nn.init.normal_(table.weight, std=0.1)

    def loss(self, users, items, negatives):
        triple = self.user(users), self.item(items), self.item(negatives)
        return bpr_loss(*triple, triple, self.config.weight_decay)

    def vectors(self):
        users = self.user.weight
        return lambda rows, _: users[torch.as_tensor(rows, device=users.device)], self.item.weight


class _Propagate(torch.autograd.Function):
    """``matrix @ x`` whose backward pass uses the transpose we already hold.

    PyTorch would otherwise build it again at every step, which took most of the training time.
    """

    @staticmethod
    def forward(ctx, matrix, transpose, x):
        ctx.transpose = transpose
        return matrix @ x

    @staticmethod
    def backward(ctx, grad):
        return None, None, ctx.transpose @ grad


class LightKG(PairwiseBaseline):
    """Linear propagation over users, items and entities, one learned scalar per relation and direction.

    The contrastive layer pushes apart the starting embeddings of nodes of one type, less so
    when they share neighbours or have few of them. The authors sum it over all pairs of a
    batch; here it is the mean, so ``contrast`` is their weight times the number of pairs.
    """

    TEMPERATURE = 0.6  # as in the authors' code
    CONTRAST_NODES = 2048

    def __init__(self, histories, num_items, config, device, entities: list[set[str]]):
        super().__init__(histories, num_items, config)
        graph = LearnedKG(entities, device)  # the same nodes and links as the hybrid's graph
        self.relations, self.num_entities = graph.relations, graph.num_entities
        self.adam = {"weight_decay": config.weight_decay}
        self.user = nn.Embedding(self.num_users, config.dim, device=device)
        self.item = nn.Embedding(num_items, config.dim, device=device)
        self.entity = nn.Embedding(self.num_entities, config.dim, device=device)
        for table in (self.user, self.item, self.entity):
            nn.init.xavier_uniform_(table.weight)
        # Items to users, users to items, then entities to items and items to entities per relation.
        # Starting at 1 makes the untrained network LightGCN on the joint graph.
        self.scale = nn.Parameter(torch.ones(2 + 2 * len(self.relations), device=device))
        self.drop = nn.Dropout(config.dropout)

        bought = torch.as_tensor(self.pairs.T.copy(), device=device)
        ones = torch.ones(bought.shape[1], device=device)
        links = torch.cat([bought[:, :0], *(block.indices() for block in graph.item_by_entity)], dim=1)
        # A person linked to a film by two roles is still one neighbour.
        neighbours = torch.unique(links, dim=1)
        self.user_degree = torch.bincount(bought[0], minlength=self.num_users).clamp(min=1).float()
        self.item_degree = (torch.bincount(bought[1], minlength=num_items)
                            + torch.bincount(neighbours[0], minlength=num_items)).clamp(min=1).float()
        entity_degree = torch.bincount(neighbours[1], minlength=self.num_entities).clamp(min=1).float()

        def both_ways(index, row_degree, col_degree):
            values = (row_degree[index[0]] * col_degree[index[1]]).rsqrt()
            size = (len(row_degree), len(col_degree))
            return (torch.sparse_coo_tensor(index, values, size).coalesce().to_sparse_csr(),
                    torch.sparse_coo_tensor(index.flip(0), values, size[::-1]).coalesce().to_sparse_csr())

        self.user_item, self.item_user = both_ways(bought, self.user_degree, self.item_degree)
        self.item_entity = [both_ways(block.indices(), self.item_degree, entity_degree) for block in graph.item_by_entity]
        # Unweighted neighbour lists for the contrastive layer.
        self.items_of = torch.sparse_coo_tensor(bought, ones, (self.num_users, num_items)).coalesce().to_sparse_csr()
        self.users_of = torch.sparse_coo_tensor(bought.flip(0), ones, (num_items, self.num_users)).coalesce().to_sparse_csr()

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        user, item, entity = (self.drop(t.weight) for t in (self.user, self.item, self.entity))
        users, items = [user], [item]
        for _ in range(self.config.layers):
            new_item = self.scale[1] * _Propagate.apply(self.item_user, self.user_item, user)
            new_entity = torch.zeros_like(entity)
            for r, (to_item, to_entity) in enumerate(self.item_entity):
                new_item = new_item + self.scale[2 + 2 * r] * _Propagate.apply(to_item, to_entity, entity)
                new_entity = new_entity + self.scale[3 + 2 * r] * _Propagate.apply(to_entity, to_item, item)
            user = self.scale[0] * _Propagate.apply(self.user_item, self.item_user, item)
            item, entity = new_item, new_entity
            users.append(user)
            items.append(item)
        return torch.stack(users).mean(dim=0), torch.stack(items).mean(dim=0)

    def loss(self, users, items, negatives):
        user, item = self.propagate()
        chosen = user[users]
        loss = -F.logsigmoid((chosen * (item[items] - item[negatives])).sum(dim=1)).mean()
        if self.config.contrast:
            pick = torch.randperm(len(users), device=users.device)[: self.CONTRAST_NODES]
            loss = loss + self.config.contrast * (
                self._similarity(self.user, self.user_degree, self.items_of, users[pick], users[pick])
                + self._similarity(self.item, self.item_degree, self.users_of, items[pick], negatives[pick]))
        return loss

    def _similarity(self, table, degree, neighbours, left, right) -> torch.Tensor:
        shared = torch.sparse.mm(_rows(neighbours, left), _rows(neighbours, right).transpose(0, 1).coalesce()).to_dense()
        inverse = (degree[left].unsqueeze(1) * degree[right].unsqueeze(0)).rsqrt()
        cosine = F.normalize(table(left), dim=1) @ F.normalize(table(right), dim=1).T
        return ((1.0 - inverse) * torch.exp((1.0 - shared * inverse) * cosine / self.TEMPERATURE)).mean()

    def vectors(self):
        user, item = self.propagate()
        return lambda rows, _: user[torch.as_tensor(rows, device=user.device)], item


def _rows(matrix: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The given rows of a CSR matrix of ones, as a COO matrix (rows may repeat)."""
    start, count = matrix.crow_indices()[rows], matrix.crow_indices()[rows + 1] - matrix.crow_indices()[rows]
    new_row = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), count)
    offset = torch.arange(len(new_row), device=rows.device) - torch.repeat_interleave(count.cumsum(0) - count, count)
    cols = matrix.col_indices()[start[new_row] + offset]
    ones = torch.ones(len(cols), device=rows.device)
    return torch.sparse_coo_tensor(torch.stack([new_row, cols]), ones, (len(rows), matrix.shape[1])).coalesce()


class Block(nn.Module):
    """One SASRec layer: causal self-attention, then a two-layer feed-forward network."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm_query, self.norm_forward = nn.LayerNorm(dim, eps=1e-8), nn.LayerNorm(dim, eps=1e-8)
        self.query, self.key, self.value, self.out = (nn.Linear(dim, dim) for _ in range(4))
        self.forward_net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
                                         nn.Dropout(dropout))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        query = self.norm_query(x)
        attended = F.scaled_dot_product_attention(
            self.query(query).unsqueeze(1), self.key(x).unsqueeze(1), self.value(x).unsqueeze(1),
            attn_mask=allowed.unsqueeze(1), dropout_p=self.dropout if self.training else 0.0,
        ).squeeze(1)
        x = self.norm_forward(query + self.out(attended))
        return x + self.forward_net(x)


class SASRec(Baseline):
    adam = {"betas": (0.9, 0.98)}  # as in the original

    def __init__(self, histories, num_items, config, device, softmax: bool):
        super().__init__()
        self.config, self.num_items, self.softmax = config, num_items, softmax
        self.sequences = [h for h in histories if len(h) >= 2]
        self.item = nn.Embedding(num_items + 1, config.dim, padding_idx=num_items, device=device)
        self.position = nn.Embedding(config.max_len, config.dim, device=device)
        self.blocks = nn.ModuleList(Block(config.dim, config.dropout) for _ in range(config.layers)).to(device)
        self.norm = nn.LayerNorm(config.dim, eps=1e-8, device=device)
        self.drop = nn.Dropout(config.dropout)
        for weight in self.parameters():
            if weight.dim() >= 2:
                nn.init.xavier_normal_(weight)
        with torch.no_grad():
            self.item.weight[num_items] = 0.0

    def pad(self, sequences: list[np.ndarray]) -> torch.Tensor:
        """B x T item indices, the latest item in the last column, padded on the left."""
        kept = [s[-self.config.max_len:] for s in sequences]
        width = max(len(s) for s in kept)
        padded = np.full((len(kept), width), self.num_items, dtype=np.int64)
        for row, sequence in enumerate(kept):
            padded[row, width - len(sequence):] = sequence
        return torch.as_tensor(padded, device=self.item.weight.device)

    def encode(self, padded: torch.Tensor) -> torch.Tensor:
        """B x T x d states; each position sees itself and earlier items only."""
        real, width = padded != self.num_items, padded.shape[1]
        x = self.item(padded) * self.config.dim ** 0.5 + self.position.weight[-width:]
        x = self.drop(x) * real.unsqueeze(2)
        causal = torch.ones(width, width, dtype=torch.bool, device=padded.device).tril()
        # A padded position may attend to itself, otherwise its softmax would be over nothing.
        allowed = causal & (real.unsqueeze(1) | torch.eye(width, dtype=torch.bool, device=padded.device))
        for block in self.blocks:
            x = block(x, allowed) * real.unsqueeze(2)
        return self.norm(x)

    def epoch(self, rng: np.random.Generator):
        order, size = rng.permutation(len(self.sequences)), self.config.batch_size
        for start in range(0, len(order), size):
            batch = [self.sequences[r][-self.config.max_len - 1:] for r in order[start: start + size]]
            yield self.loss(self.pad([s[:-1] for s in batch]), self.pad([s[1:] for s in batch]))

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        real = targets != self.num_items
        states, goal = self.encode(inputs)[real], targets[real]
        if self.softmax:
            return F.cross_entropy(states @ self.item.weight[: self.num_items].T, goal)
        negative = torch.randint(self.num_items, targets.shape, device=targets.device)
        # The few negatives the user has in fact bought are left out of the loss.
        bought = torch.cat([inputs[:, :1], targets], dim=1)
        clean = ~(negative.unsqueeze(2) == bought.unsqueeze(1)).any(dim=2)[real]
        up = (states * self.item(goal)).sum(dim=1)
        down = (states * self.item(negative[real])).sum(dim=1)
        return -F.logsigmoid(up).mean() - (F.logsigmoid(-down) * clean).sum() / clean.sum().clamp(min=1)

    def vectors(self):
        return lambda _, histories: self.encode(self.pad(histories))[:, -1], self.item.weight[: self.num_items]


def build(name: str, histories: list[np.ndarray], num_items: int, config: BaselineConfig, device: torch.device,
          entities: list[set[str]] | None = None) -> Baseline:
    """An untrained model; ``histories`` holds every user's training items in time order."""
    torch.manual_seed(config.seed)
    if name == "bpr_mf":
        return BPRMF(histories, num_items, config, device)
    if name in ("sasrec", "sasrec_ce"):
        return SASRec(histories, num_items, config, device, softmax=name == "sasrec_ce")
    if name == "lightkg":
        if entities is None:
            raise ValueError("lightkg needs the items' entities.")
        return LightKG(histories, num_items, config, device, entities)
    raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")


def fit(model: Baseline, validate: Callable[[Baseline], float]) -> dict:
    """Train with early stopping and leave the model at its best epoch."""
    config = model.config
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate, **model.adam)
    rng = np.random.default_rng(config.seed)
    best, best_epoch, best_state, curve, clock = -1.0, 0, None, [], time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total = steps = 0
        for loss in model.epoch(rng):
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total, steps = total + loss.detach(), steps + 1
        if epoch % config.eval_every and epoch != config.max_epochs:
            continue
        mean_loss = float(total) / steps
        if not np.isfinite(mean_loss):
            break  # diverged: keep the best epoch so far
        model.eval()
        score = validate(model)
        curve.append({"epoch": epoch, "loss": mean_loss, "ndcg@20": score})
        if score > best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        elif len(curve) - 1 - next(i for i, c in enumerate(curve) if c["epoch"] == best_epoch) >= config.patience:
            break
    if best_state is None:
        raise RuntimeError(f"training diverged before the first validation: {asdict(config)}")
    model.load_state_dict(best_state)
    model.eval()
    return {"validation_ndcg@20": best, "best_epoch": best_epoch, "epochs": epoch, "curve": curve,
            "seconds": time.perf_counter() - clock}


# Settings tried per model on validation, set after a first look at the smallest domain:
# SASRec gained from more dropout, LightKG from a lower learning rate than 5e-3, and BPR-MF
# from a larger size, with its best regularisation near 1e-2. The rest is the published
# default. LightKG's contrast is the authors' 1e-7 times 2048 x 2048 pairs.
_BPR = BaselineConfig(batch_size=4096, learning_rate=5e-3, eval_every=5, max_epochs=300)
_SAS = BaselineConfig(batch_size=128, max_epochs=100)
_LKG = BaselineConfig(batch_size=4096, eval_every=5, max_epochs=300, weight_decay=1e-5, contrast=0.4)
_SAS_GRID = tuple(replace(_SAS, dim=d, dropout=p) for d in (64, 128) for p in (0.2, 0.5, 0.7))
GRIDS: dict[str, tuple[BaselineConfig, ...]] = {
    "bpr_mf": tuple(replace(_BPR, dim=d, weight_decay=w) for d in (64, 128, 256) for w in (3e-3, 1e-2, 3e-2)),
    "sasrec": _SAS_GRID,
    "sasrec_ce": _SAS_GRID,
    "lightkg": (
        *(replace(_LKG, dim=d, weight_decay=w) for d in (64, 128) for w in (1e-5, 1e-4)),
        replace(_LKG, layers=3),
        replace(_LKG, contrast=0.0),
    ),
}
