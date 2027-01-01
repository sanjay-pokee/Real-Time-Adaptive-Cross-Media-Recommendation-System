"""What other people bought close to the items a user likes.

Two catalogue items are linked when several shoppers bought them within ten purchases of each
other (scripts/build_purchase_links.py, from real Amazon histories). This is the live side of
the benchmark's nearby-purchases signal, and it works for a user the trained models have never
seen: one like is enough. Songs and most newer titles have no links and simply score nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.sparse as sp

POWER = 0.5     # link strengths are heavy-tailed, as in models/graph/nearby.py
FULL_AT = 1.5   # times what a typical shopper's best item reaches, for a score of 1


@dataclass
class PurchaseLinks:
    item_ids: np.ndarray    # global_id per row
    links: sp.csr_matrix    # strength of item -> item, already scaled per row
    typical: float          # what the best item of a typical shopper reaches
    row_of: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.links.shape != (len(self.item_ids), len(self.item_ids)):
            raise ValueError(f"Purchase links {self.links.shape} do not match {len(self.item_ids)} items.")
        if not self.row_of:
            self.row_of = {str(gid): row for row, gid in enumerate(self.item_ids)}

    @classmethod
    def load(cls, path: Path) -> "PurchaseLinks | None":
        """The saved links, or None when they have not been built."""
        if not Path(path).is_file():
            return None
        with np.load(path, allow_pickle=False) as saved:
            count = len(saved["item_ids"])
            links = sp.csr_matrix((saved["data"], saved["indices"], saved["indptr"]), shape=(count, count))
            return cls(saved["item_ids"], links, float(saved["typical"]))

    def scores(self, liked: Iterable[str], leave_out: Iterable[str] = ()) -> dict[str, float]:
        """Items bought close to ``liked``, each in (0, 1]. ``leave_out`` are ids to skip, such as the likes."""
        rows = sorted({self.row_of[gid] for gid in liked if gid in self.row_of})
        if not rows:
            return {}
        # By the root of their number: many likes say more than one, but not that many times more.
        total = np.asarray(self.links[rows].sum(axis=0)).ravel() / np.sqrt(len(rows))
        found = np.flatnonzero(total > 0)
        strength = np.minimum(1.0, (total[found] / self.typical) ** POWER / FULL_AT)
        skip = set(leave_out)
        return {gid: float(s) for gid, s in zip(self.item_ids[found].tolist(), strength) if gid not in skip}

    def behind(self, liked: Iterable[str], global_id: str) -> str | None:
        """The liked item most strongly linked to this one."""
        column = self.row_of.get(global_id)
        rows = sorted({self.row_of[gid] for gid in liked if gid in self.row_of})
        if column is None or not rows:
            return None
        strength = self.links[rows, column].toarray().ravel()
        best = int(strength.argmax())
        return str(self.item_ids[rows[best]]) if strength[best] > 0 else None
