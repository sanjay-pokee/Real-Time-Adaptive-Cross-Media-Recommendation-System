"""Knowledge-graph entities parsed from Amazon Reviews 2023 item metadata.

The overlap and typed graphs of the ICMLDE benchmark take three fields as they are:
each category label, the whole ``store`` string and the main category. For films the
store string is the credit line ("Tom Hanks (Actor), Robert Zemeckis (Director) ...
Format: DVD"), so two films only meet there when their whole credit line is the same
(usually two editions of one film). ``with_people`` keeps those entities and adds one
``<relation>@person:<name>`` node per credited actor, director or writer
(``ROLE_RELATIONS``; relation names as in ``backend.kg_graph``), so two films also meet
through a shared actor or director. Placeholder credits ("Various", "N/A") name nobody
and are dropped. An item whose store field credits no one (a brand, as on every Health
& Household item) keeps exactly its entities.

On a music album the store string is the artist, with a role ("John Barry (Composer)") or
without one ("Miles Davis   Format: Vinyl"). Items under "CDs & Vinyl" therefore also get a
``PERFORMED_BY@person:<name>`` node per artist, the relation songs have in the deployed graph.

The cross-domain benchmark uses the same credit parser, and ``genre_labels`` to link
genres across domains.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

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

ALBUM = "cat:cds & vinyl"  # the category entity every music album has
ALBUM_ROLES = frozenset({"artist", "performer", "composer", "conductor", "orchestra", "contributor"})
_ALBUM_CREDIT = re.compile(r"([^()]+?)\s*\(([A-Za-z ,]+)\)")  # one credit may hold several roles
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


def album_artists(store: str) -> list[str]:
    """Artist names from a music album's ``store`` string.

    Names without any role ("Al Di Meola   Paco de Lucia   Format: Audio CD") are artists too;
    once the string gives roles, only the musical ones in ``ALBUM_ROLES`` count.
    """
    text = _MORE.sub(" ", _STORE_TAIL.sub("", str(store or "")))
    credited = _ALBUM_CREDIT.findall(text)
    names = [name for name, roles in credited
             if ALBUM_ROLES & {role.strip().lower() for role in roles.split(",")}] if credited else re.split(r"\s{2,}", text)
    found = dict.fromkeys(_person_name(name) for name in names)
    return [name for name in found if len(name) >= 2 and name not in PLACEHOLDER_NAMES]  # two letters are enough for U2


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


def with_people(entities: list[set[str]], stores: Iterable[str]) -> list[set[str]]:
    """Each item's entities plus one ``<relation>@person:<name>`` node per credited person.

    Nothing else changes, so on a domain whose store fields credit no one the graph is
    the one ``entities`` already gives, and any difference elsewhere comes from people.
    """
    return [
        found
        | {f"{relation}@person:{name}" for name, relation in store_credits(store)}
        | ({f"PERFORMED_BY@person:{name}" for name in album_artists(store)} if ALBUM in found else set())
        for found, store in zip(entities, stores)
    ]
