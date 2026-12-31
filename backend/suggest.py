"""Autocomplete over titles and people.

Runs on every keystroke, so the lower-cased, accent-free text is worked out once
and each request is a substring test over it plus the viewer's eligibility mask.
"""

from __future__ import annotations

import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from backend.audience import AudienceContext

MAX_TITLES = 5
MAX_HIDDEN = 2


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


class SuggestTables:
    def __init__(self, catalog: pd.DataFrame):
        self.titles = catalog["title"].fillna("").astype(str).str.strip().map(normalize).reset_index(drop=True)
        # "기생충" finds Parasite, and "la casa de papel" Money Heist.
        originals = catalog["original_title"] if "original_title" in catalog else pd.Series("", index=catalog.index)
        self.originals = originals.fillna("").astype(str).str.strip().map(normalize).reset_index(drop=True)
        names = catalog["creators"].fillna("").astype(str).reset_index(drop=True).str.split(",").explode().str.strip()
        names = names[names.ne("")]
        # One entry per distinct person, and which catalogue rows each is on.
        self.person_of_credit, people = pd.factorize(names)
        self.row_of_credit = names.index.to_numpy()
        self.people = pd.Series(people, dtype=object)
        self.people_normalized = self.people.astype(str).map(normalize)


def _tables(recommender: Any) -> SuggestTables:
    cached = getattr(recommender, "_suggest_tables", None)
    if cached is None or len(cached.titles) != len(recommender.catalog):
        cached = SuggestTables(recommender.catalog)
        recommender._suggest_tables = cached
    return cached


def warm_up(recommender: Any) -> None:
    _tables(recommender)


def _closeness(text: str, query: str) -> int:
    """0 the whole name, 1 its start, 2 the start of a word in it, 3 anywhere."""
    if text == query:
        return 0
    if text.startswith(query):
        return 1
    return 2 if f" {query}" in text else 3


def suggest(recommender: Any, query: str, audience: AudienceContext, limit: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Titles this viewer may open (closest name first, then best known), then people.

    ``hidden`` names the titles a viewer who has set no age is not being shown.
    Without it, typing "breaking bad" offered only a documentary about Breaking
    Bad, which looks like a catalogue without the show in it.
    """
    wanted = normalize(query.strip())
    if len(wanted) < 2:
        return {"suggestions": [], "hidden": []}

    catalog = recommender.catalog
    tables = _tables(recommender)
    visible = recommender.eligible_mask(audience)
    prominence = recommender._prominence_array()

    near = {
        row: min(_closeness(name, wanted) for name in (tables.titles.iat[row], tables.originals.iat[row]) if wanted in name)
        for names in (tables.titles, tables.originals)
        for row in np.flatnonzero(names.str.contains(wanted, regex=False).to_numpy()).tolist()
    }
    ranked = sorted(near, key=lambda row: (near[row], -prominence[row]))

    def title(row: int) -> dict[str, Any]:
        record = catalog.iloc[row]
        kind = str(record.get("content_type", "") or "").capitalize()
        genre = str(record.get("categories", "") or "").split(",")[0].strip()
        # Why this one is here, when what was typed is not in the title it is listed under.
        if wanted not in tables.titles.iat[row]:
            genre = str(record["original_title"]).strip()
        image = record.get("image_url", "")
        return {
            "label": str(record["title"]).strip(),
            "hint": f"{kind} - {genre}" if genre else kind,
            "kind": "title",
            "query": str(record["title"]).strip(),
            "image_url": image if isinstance(image, str) and image else None,
        }

    suggestions: list[dict[str, Any]] = []
    labels: set[str] = set()
    for row in ranked:
        if len(suggestions) >= min(MAX_TITLES, limit):
            break
        if visible[row]:
            entry = title(row)
            if entry["label"] and entry["label"] not in labels:
                labels.add(entry["label"])
                suggestions.append(entry)

    hidden: list[dict[str, Any]] = []
    # Only when no age was given. Someone who said they are 10 is not told what they are missing.
    if audience.age is None and not audience.safe_mode:
        minimum_age, _, content_types = recommender._eligibility_columns
        for row in ranked:
            if len(hidden) >= MAX_HIDDEN or near[row] > 1:
                break
            in_domain = audience.domain is None or content_types[row] in audience.allowed_content_types
            if visible[row] or not in_domain:
                continue
            entry = title(row)
            if entry["label"] not in {known["label"] for known in hidden}:
                hidden.append({**entry, "kind": "hidden", "image_url": None, "min_age": int(minimum_age[row])})

    people = np.flatnonzero(tables.people_normalized.str.contains(wanted, regex=False).to_numpy())
    if people.size and len(suggestions) < limit:
        credits = np.isin(tables.person_of_credit, people) & visible[tables.row_of_credit]
        counts = np.bincount(tables.person_of_credit[credits], minlength=len(tables.people))
        names = tables.people_normalized
        order = sorted(
            (person for person in people.tolist() if counts[person]),
            key=lambda person: (min(_closeness(names.iat[person], wanted), 2), -counts[person], names.iat[person]),
        )
        for person in order:
            if len(suggestions) >= limit:
                break
            name = str(tables.people.iat[person])
            if name in labels:
                continue
            labels.add(name)
            count = int(counts[person])
            suggestions.append({
                "label": name,
                "hint": f"Actor / Director - {count} title{'s' if count != 1 else ''}",
                "kind": "person",
                "query": name,
            })
    return {"suggestions": suggestions, "hidden": hidden}
