"""The one-pass row search must answer exactly as a row-by-row search would."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.row_text import RowText

ROWS = pd.Series([" the heist ", " heist ", "", " money heist the heist ", "\n ar rahman \n rahman khan \n", " a a a ", " heists "])


def test_where_a_phrase_stands_in_each_row():
    found = RowText(ROWS).holding(" heist ")
    assert found.anywhere.tolist() == [True, True, False, True, False, False, False]
    assert found.at_start.tolist() == [False, True, False, False, False, False, False]
    assert found.alone.tolist() == [False, True, False, False, False, False, False]


def test_a_name_on_a_line_of_its_own():
    names = RowText(ROWS)
    assert names.holding(" ar rahman ").alone.tolist() == [False] * 4 + [True] + [False] * 2
    khan = names.holding(" rahman ")
    assert khan.anywhere[4] and not khan.alone.any()


def test_the_same_answers_as_row_by_row():
    text = RowText(ROWS)
    for phrase in (" heist ", " the ", " a ", " a a ", " rahman ", " nothing "):
        found = text.holding(phrase)
        assert found.anywhere.tolist() == [phrase in row for row in ROWS]
        assert found.at_start.tolist() == [row.startswith(phrase) for row in ROWS]
        assert (phrase in text) == found.anywhere.any()


def test_every_word_wherever_it_stands():
    everywhere = np.ones(len(ROWS), dtype=bool)
    text = RowText(ROWS)
    assert text.holding_all([" money ", " the "], among=everywhere).tolist() == [False] * 3 + [True] + [False] * 3
    assert not text.holding_all([" money "], among=~everywhere).any()


def test_nothing_to_search():
    assert RowText(pd.Series([], dtype=object)).holding(" x ").anywhere.tolist() == []
    assert not RowText(ROWS).holding("").anywhere.any()
