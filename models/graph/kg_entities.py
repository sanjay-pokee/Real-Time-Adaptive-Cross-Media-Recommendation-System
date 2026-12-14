"""Knowledge-graph entities parsed from Amazon Reviews 2023 item metadata.

The overlap and typed graphs of the ICMLDE benchmark take three fields as they are:
each category label, the whole ``store`` string and the main category. For films the
store string is the credit line ("Tom Hanks (Actor), Robert Zemeckis (Director) ...
Format: DVD"), so two films only meet there when their whole credit line is the same
(usually two editions of one film). Parsing it gives the graph the people:

* ``<relation>@person:<name>`` for each credited actor, director or writer
  (``ROLE_RELATIONS``; relation names as in ``backend.kg_graph``);
* ``IN_GENRE@cat:<label>`` for each category label, "A & B" also split into A and B;
* ``MADE_BY@store:<brand>`` when the store field names a brand rather than people.

Placeholder credits ("Various", "N/A") are dropped, as is any label on more than
``max_share`` of the items (a domain name such as "Movies & TV" ranks nothing).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

# Credited roles in the Amazon ``store`` field that become person entities, and the
# relation of the deployed typed graph (backend.kg_graph) each one maps to.
# Editors, narrators, illustrators and the like are left out.
ROLE_RELATIONS = {
    "author": "WRITTEN_BY",
    "writer": "WRITTEN_BY",
    "screenwriter": "WRITTEN_BY",
    "director": "DIRECTED_BY",
    "actor": "STARS",
}
# Credit values that name nobody: linking every "Various" film would be noise.
PLACEHOLDER_NAMES = frozenset({
    "various", "various artists", "various directors", "n/a", "na", "none", "unknown",
    "not available", "not applicable", "multiple", "others", "uncredited", "anonymous",
})
_STORE_TAIL = re.compile(r"(?:^|\s+)(?:Format|Rated)\s*:.*$", re.S)
_MORE = re.compile(r"&\s*\d+\s*more", re.I)
_CREDIT = re.compile(r"([^()]+?)\s*\(([A-Za-z ]+)\)")
_ROLE_MARK = re.compile(r"\(\s*[A-Za-z ]+\)")
_SPACES = re.compile(r"\s+")


def _person_name(raw: str) -> str:
    name = _SPACES.sub(" ", raw.strip(" ,;&")).strip()
    if name.count(",") == 1:  # "Bill, Kristina" -> "Kristina Bill"
        last, first = (part.strip() for part in name.split(","))
        name = f"{first} {last}".strip()
    return name.lower()


def store_credits(store: str) -> list[tuple[str, str]]:
    """``(name, relation)`` pairs from an Amazon ``store`` string.

    Movies: ``"Clint Eastwood (Actor), Buddy Van Horn (Director) ... Format: DVD"``;
    books: ``"Peter Ackroyd (Author)   Format: Kindle Edition"``. Roles outside
    ``ROLE_RELATIONS``, names without a role and placeholders ("Various") are skipped.
    """
    text = _MORE.sub(" ", _STORE_TAIL.sub("", str(store or "")))
    credits = []
    for match in _CREDIT.finditer(text):
        relation = ROLE_RELATIONS.get(match.group(2).strip().lower())
        name = _person_name(match.group(1))
        if relation and len(name) >= 3 and name not in PLACEHOLDER_NAMES and (name, relation) not in credits:
            credits.append((name, relation))
    return credits


def store_brand(store: str) -> str:
    """The store field as a brand ("Nature Made"), or '' when it is a credit line."""
    text = _SPACES.sub(" ", _MORE.sub(" ", _STORE_TAIL.sub("", str(store or "")))).strip().lower()
    if not text or _ROLE_MARK.search(text) or text in PLACEHOLDER_NAMES:
        return ""
    return text


def genre_labels(categories: str) -> set[str]:
    """Category labels, with "A & B" also split into A and B.

    "Science Fiction & Fantasy" (books) then shares "science fiction" with the
    film genre "Science Fiction".
    """
    labels: set[str] = set()
    for piece in str(categories or "").split(", "):
        piece = _SPACES.sub(" ", piece).strip().lower()
        if piece.startswith("and "):
            piece = piece[4:]
        if len(piece) < 3:
            continue
        labels.add(piece)
        if " & " in piece:
            labels.update(part.strip() for part in piece.split(" & ") if len(part.strip()) >= 3)
    return labels


def frequent_labels(labels: Iterable[set[str]], max_share: float) -> set[str]:
    """Labels on more than ``max_share`` of the items: they mark the domain, not a taste."""
    labels = list(labels)
    counts: dict[str, int] = {}
    for found in labels:
        for label in found:
            counts[label] = counts.get(label, 0) + 1
    return {label for label, c in counts.items() if c > max_share * len(labels)}


def linked_item_entities(meta: pd.DataFrame, max_share: float = 0.5) -> list[set[str]]:
    """Typed entities per item of one domain: genres, credited people and the brand.

    For ``--kg-entities linked`` of the hybrid benchmark; ``cross_item_entities`` of the
    cross-domain benchmark is the same parse without brands, per domain.
    """
    labels = [genre_labels(c) for c in meta["categories"]]
    stop = frequent_labels(labels, max_share)
    entities = []
    for found, store in zip(labels, meta["store"]):
        items = {f"IN_GENRE@cat:{label}" for label in found - stop}
        credits = store_credits(store)
        items.update(f"{relation}@person:{name}" for name, relation in credits)
        brand = "" if credits else store_brand(store)
        if brand:
            items.add(f"MADE_BY@store:{brand}")
        entities.append(items)
    return entities
