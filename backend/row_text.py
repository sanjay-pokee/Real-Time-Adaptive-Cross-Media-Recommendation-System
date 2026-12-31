"""Finding which rows of a catalogue column hold a phrase, in one pass over all of them.

Every search asks this several times. Asking pandas goes row by row, 0.11 s a time over
228,745 rows. Joined into one string, the same rows are searched at the speed of a memory
scan, and a hit's place in the string tells its row.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

_BETWEEN = "\0"  # no query holds it, so a hit never spans two rows


class Holding(NamedTuple):
    """Per row, how it holds a phrase."""

    anywhere: np.ndarray
    at_start: np.ndarray
    alone: np.ndarray       # as the whole row, or as a whole line of it


class RowText:
    def __init__(self, rows: pd.Series):
        self.rows = rows.to_numpy(dtype=object)
        lengths = np.fromiter(map(len, self.rows), dtype=np.int64, count=len(self.rows))
        self.text = _BETWEEN + _BETWEEN.join(self.rows) + _BETWEEN
        self.starts = 1 + np.concatenate(([0], np.cumsum(lengths + 1)))[: len(self.rows)]

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, phrase: str) -> bool:
        return phrase in self.text

    def holding(self, phrase: str) -> Holding:
        text, find, size = self.text, self.text.find, len(phrase)
        places, first, lines = [], [], []
        place = find(phrase) if phrase else -1
        while place >= 0:
            before = text[place - 1]
            places.append(place)
            first.append(before == _BETWEEN)
            lines.append(before in "\0\n" and text[place + size] in "\0\n")
            place = find(phrase, place + 1)
        rows = np.searchsorted(self.starts, np.array(places, dtype=np.int64), side="right") - 1

        def mask(which: np.ndarray) -> np.ndarray:
            found = np.zeros(len(self), dtype=bool)
            found[which] = True
            return found

        return Holding(mask(rows), mask(rows[np.array(first, dtype=bool)]), mask(rows[np.array(lines, dtype=bool)]))

    def holding_all(self, phrases: list[str], among: np.ndarray) -> np.ndarray:
        """Which of the rows ``among`` hold every phrase, wherever in the row."""
        longest, *others = sorted(phrases, key=len, reverse=True)  # the longest is likely the rarest
        found = self.holding(longest).anywhere & among
        for phrase in others:
            left = np.flatnonzero(found)
            found[left] = [phrase in row for row in self.rows[left]]
        return found
