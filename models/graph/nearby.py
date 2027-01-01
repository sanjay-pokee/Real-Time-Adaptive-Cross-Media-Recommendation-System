"""Nearby purchases: what other users bought within a few purchases of the same items.

Two items count as nearby when one training history holds them at most ``WINDOW`` purchases
apart, a pair ``d`` apart adding ``1 / d``. An item is scored by its counts with the user's
own purchases, the ``k``-th latest weighing ``1 / k``. Only training interactions are counted
and no title, brand or category is needed, so items without metadata are scored as well.

The settings are one set for all domains, chosen on validation users other than the ones the
fusion weights are tuned on at seed 42. Counting both directions alike did better than only
"bought after", and dividing by the scored item's popularity did worse.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

WINDOW = 10  # purchases apart, at most
MAX_HISTORY = 50  # latest purchases that are looked up
POWER = 0.5  # counts are heavy-tailed; this keeps one frequent pair from drowning every other signal


def nearby_counts(histories: list[np.ndarray], num_items: int, window: int = WINDOW, closeness: bool = True) -> sp.csr_matrix:
    """N x N symmetric counts from item histories in time order; without ``closeness`` every pair adds 1."""
    flat = np.concatenate(histories)
    owner = np.repeat(np.arange(len(histories)), [len(h) for h in histories])
    total = sp.csr_matrix((num_items, num_items), dtype=np.float32)
    for apart in range(1, min(window, len(flat) - 1) + 1):
        same = owner[apart:] == owner[:-apart]
        ones = np.full(int(same.sum()), 1.0 / apart if closeness else 1.0, dtype=np.float32)
        total = total + sp.csr_matrix((ones, (flat[:-apart][same], flat[apart:][same])), shape=total.shape)
    return (total + total.T).tocsr()


class Nearby:
    """Scores the catalogue for item histories; ``histories`` are the training ones."""

    def __init__(self, histories: list[np.ndarray], num_items: int, window: int = WINDOW):
        counts = nearby_counts(histories, num_items, window)
        rows = np.asarray(counts.sum(axis=1)).ravel()
        # An item bought next to thousands of others says less about each of them.
        scale = np.divide(1.0, np.sqrt(rows), out=np.zeros_like(rows), where=rows > 0)
        self.links = (sp.diags(scale) @ counts).tocsr().astype(np.float32)
        self.num_items = num_items
        # One constant for everyone, so a typical user's best item scores about 1 like the
        # other signals and a user with weak evidence still scores lower.
        sample = histories[:: max(1, len(histories) // 2000)]
        best = self.raw(sample).max(axis=1).toarray().ravel()
        self.typical = float(np.median(best[best > 0])) if (best > 0).any() else 1.0

    def raw(self, histories: list[np.ndarray]) -> sp.csr_matrix:
        latest = [h[::-1][:MAX_HISTORY] for h in histories]
        sizes = [len(h) for h in latest]
        weight = np.concatenate([1.0 / np.arange(1, n + 1, dtype=np.float32) for n in sizes])
        rows = np.repeat(np.arange(len(latest)), sizes)
        profile = sp.csr_matrix((weight, (rows, np.concatenate(latest))), shape=(len(latest), self.num_items))
        return (profile @ self.links).tocsr()

    def __call__(self, histories: list[np.ndarray], device: torch.device) -> torch.Tensor:
        """B x N scores; 0 for an item never bought near the user's own."""
        found = self.raw(histories).tocoo()
        scores = torch.zeros(len(histories), self.num_items, device=device)
        index = torch.as_tensor(np.stack([found.row, found.col]).astype(np.int64), device=device)
        scores[index[0], index[1]] = torch.as_tensor((found.data / self.typical) ** POWER, dtype=torch.float32, device=device)
        return scores
