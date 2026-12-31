"""Record what the hosted demo shows on title, person and studio pages.

    python -m scripts.record_demo_details

The static demo has no API server, so what the live one looks up when a page is
opened is looked up here once, for every item in ``demo-snapshot.json`` and in
the files of the language pages: where to watch, facts, studios and cast, then the people themselves. Run it after
``scripts.record_demo_snapshot``. It asks TMDB, Open Library and Wikipedia tens of
thousands of times, which takes most of an hour, and needs no database. Answers are
kept as they come in, so a run that was stopped continues where it was that day.

The answers go to ``frontend/public/demo/<kind>-<number>.json``, split by a hash
of the reference so that opening a page downloads one small file. Someone who is
in one title, far down its cast, has no page there: their ``ref`` is left out.
Where to watch changes daily, so each file carries the day it was recorded.
The page of all studios gets its list from here too: ``frontend/src/data/studios.json``.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

from backend.people import PeopleLookup, first_paragraphs, plain_name
from backend.settings import get_settings
from backend.watch import WatchLookup, tmdb_reference
from backend.web_lookup import TMDB_IMAGES, LookupUnavailable, new_session
from scripts.record_demo_snapshot import LANGUAGE_FILES as OUTPUT
from scripts.record_demo_snapshot import SNAPSHOT

KEPT = SNAPSHOT.parents[2] / "datasets" / "demo-details-answers.json"
STUDIO_LIST = SNAPSHOT.parents[1] / "src" / "data" / "studios.json"
# Must match SHARDS in frontend/src/api/demo.js.
SHARDS = {"title": 128, "person": 128, "studio": 8}
WORKERS = 20
SAVE_EVERY = 2000
WORKS = 40                 # books, authors and musicians asked about at a time
AUTHORS = 20
MUSICIANS = 4
REQUESTS_PER_SAVE = 100    # of those
PAUSE = 1.0                # seconds between those, which Wikipedia limits
BILLED = 5                 # the first names on a cast list always get a page
TITLES_FOR_A_PAGE = 2      # so does everyone in this many titles
TITLES_FOR_A_STUDIO = 3
TITLES_TO_BE_LISTED = 8    # on the page of all studios
WELL_KNOWN = 1500          # films, and as many shows, that count towards a studio's place there
BIO_CHARS = 700


def list_studios(studios: dict[str, Any], items: dict[str, Any]) -> list[dict[str, str]]:
    """What the page of all studios shows, here and in the full app: those with a logo, the most well-known titles first."""
    shared = Counter(gid for studio in studios.values() for gid in studio["ids"])
    known: set[str] = set()
    for kind in ("movie", "show"):  # their popularities are on different scales
        ranked = sorted((gid for gid, item in items.items() if item["content_type"] == kind),
                        key=lambda gid: -(items[gid].get("popularity") or 0))
        known.update(ranked[:WELL_KNOWN])
    # A film has a few studios, but an anime ran on a dozen local stations.
    fame = {ref: sum(1 / max(1, shared[gid]) for gid in studio["ids"] if gid in known) for ref, studio in studios.items()}
    return [
        {"ref": ref, "name": studio["name"], "logo": "/" + studio["logo_url"].rsplit("/", 1)[-1], "country": studio.get("country") or ""}
        for ref, studio in sorted(studios.items(), key=lambda entry: (-fame[entry[0]], entry[0]))
        if studio.get("logo_url") and len(studio["ids"]) >= TITLES_TO_BE_LISTED
    ]


def shard_of(ref: str, count: int) -> int:
    """The same number demo.js works out: a rolling hash over UTF-16 units."""
    units = ref.encode("utf-16-le")
    value = 0
    for low, high in zip(units[::2], units[1::2], strict=True):
        value = (value * 31 + low + (high << 8)) & 0xFFFFFFFF
    return value % count


def patiently(ask: Callable[..., Any], *args: Any) -> Any:
    """The answer, tried three times; None when the service stays away."""
    for wait in (0, 5, 30):
        time.sleep(wait)
        try:
            return ask(*args)
        except LookupUnavailable:
            continue
    return None


def slim(value: Any) -> Any:
    """Without empty fields, and with TMDB's image address cut to what differs."""
    if isinstance(value, dict):
        return {key: slim(entry) for key, entry in value.items() if entry not in (None, "", [], {})}
    if isinstance(value, list):
        return [slim(entry) for entry in value]
    return value.removeprefix(f"{TMDB_IMAGES}/") if isinstance(value, str) else value


def by_name(items: dict[str, Any]) -> dict[tuple[str, str], list[str]]:
    """Ids of books and of songs under each credited name, best known first."""
    named = defaultdict(list)
    for gid, item in sorted(items.items(), key=lambda pair: -(pair[1].get("popularity") or 0)):
        kind = {"music": "artist", "book": "author", "finance": "author"}.get(item["content_type"])
        for name in str(item.get("creators") or "").split(",") if kind else ():
            if name.strip():
                named[kind, plain_name(name)].append(gid)
    return named


class Recorder:
    """Asks for what is not known yet, and keeps every answer of the day on disk."""

    def __init__(self, pool: ThreadPoolExecutor):
        self.pool = pool
        self.started = time.perf_counter()
        self.day = date.today().isoformat()
        self.kept: dict[str, dict[str, Any]] = defaultdict(dict)
        if KEPT.exists():
            saved = json.loads(KEPT.read_text(encoding="utf-8"))
            if saved["day"] == self.day:
                self.kept.update(saved["answers"])

    def say(self, text: str) -> None:
        print(f"{time.perf_counter() - self.started:5.0f}s  {text}", flush=True)

    def save(self) -> None:
        part = KEPT.with_suffix(".part")
        part.write_text(json.dumps({"day": self.day, "answers": self.kept}, ensure_ascii=False), encoding="utf-8")
        part.replace(KEPT)

    def each(self, kind: str, refs: list[str], ask: Callable[[str], Any]) -> dict[str, Any]:
        """One request at a time for each, many at once."""
        kept = self.kept[kind]
        missing = [ref for ref in refs if ref not in kept]
        for start in range(0, len(missing), SAVE_EVERY):
            some = missing[start:start + SAVE_EVERY]
            answers = self.pool.map(lambda ref: patiently(ask, ref), some)
            kept.update({ref: answer for ref, answer in zip(some, answers, strict=True) if answer})
            self.save()
            self.say(f"  {kind}: {min(start + SAVE_EVERY, len(missing))} of {len(missing)}")
        return {ref: kept[ref] for ref in refs if ref in kept}

    def together(self, kind: str, refs: list[str], size: int, ask: Callable[[list[str]], dict[str, Any]]) -> dict[str, Any]:
        """Several in one request, one request after the other."""
        kept = self.kept[kind]
        missing = [ref for ref in refs if ref not in kept]
        for number, start in enumerate(range(0, len(missing), size), 1):
            kept.update(patiently(ask, missing[start:start + size]) or {})
            if number % REQUESTS_PER_SAVE == 0:
                self.save()
                self.say(f"  {kind}: {start + size} of {len(missing)}")
            time.sleep(PAUSE)
        self.save()
        found = {ref: kept[ref] for ref in refs if ref in kept}
        self.say(f"{kind}: {len(found)} of {len(refs)}")
        return found


def main() -> None:
    items = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["items"]
    for path in OUTPUT.glob("language-*.json"):
        items |= json.loads(path.read_text(encoding="utf-8"))["items"]
    settings = get_settings()
    watch = WatchLookup(settings.tmdb_api_key, settings.watch_country, new_session(patient=True))
    people = PeopleLookup(settings.tmdb_api_key, new_session(patient=True))

    with ThreadPoolExecutor(WORKERS) as pool:
        recorder = Recorder(pool)
        say = recorder.say
        titles = recorder.each("titles", [gid for gid in items if tmdb_reference(gid)], watch.options)
        say(f"{len(titles)} films and shows")

        # ---- actors, directors and creators
        seen: Counter[str] = Counter()
        wanted: set[str] = set()
        for answer in titles.values():
            seen.update({person["ref"] for person in [*answer["cast"], *answer["made_by"]]})
            wanted.update(person["ref"] for person in [*answer["cast"][:BILLED], *answer["made_by"]])
        wanted |= {ref for ref, count in seen.items() if count >= TITLES_FOR_A_PAGE}
        wanted.discard("")
        persons = {
            ref: {**person, "ids": [gid for gid in person["credits"] if gid in items]}
            for ref, person in recorder.each("people", sorted(wanted), people.person).items()
        }
        persons = {ref: person for ref, person in persons.items() if person["ids"]}
        say(f"{len(persons)} actors, directors and creators")

        # ---- authors and musicians
        credited = by_name(items)
        works = {gid.rsplit(":", 1)[1]: gid for gid in items if ":openlibrary_api:" in gid}
        writers = recorder.together("writers of books", list(works), WORKS, people.authors_of)
        keys = sorted({key for authors in writers.values() for key in authors})
        for person in recorder.together("authors", keys, AUTHORS, lambda some: people.authors(some, whole=True)).values():
            persons[person["ref"]] = {**person, "ids": credited["author", plain_name(person["name"])]}
        for work, gid in works.items():
            refs = [f"author:{key}" for key in writers.get(work, []) if f"author:{key}" in persons]
            if refs:
                titles[gid] = {"people": refs}
                for ref in refs:  # credited under another spelling
                    if gid not in persons[ref]["ids"]:
                        persons[ref]["ids"].append(gid)

        names = sorted({name.strip() for item in items.values() if item["content_type"] == "music"
                        for name in str(item.get("creators") or "").split(",") if name.strip()})
        for person in recorder.together("musicians", names, MUSICIANS, lambda some: people.artists(some, whole=True)).values():
            persons[person["ref"]] = {**person, "ids": credited["artist", plain_name(person["name"])]}

    # ---- studios, from the titles that name them
    studios: dict[str, Any] = {}
    for gid in sorted(titles, key=lambda gid: -(items[gid].get("popularity") or 0)):
        for studio in titles[gid].get("studios", []):
            kind = "Channel" if studio["ref"].startswith("network:") else "Studio"
            studios.setdefault(studio["ref"], {**studio, "kind": kind, "ids": []})["ids"].append(gid)
    studios = {ref: studio for ref, studio in studios.items() if len(studio["ids"]) >= TITLES_FOR_A_STUDIO}

    for answer in titles.values():
        for field, known in (("cast", persons), ("made_by", persons), ("studios", studios)):
            for entry in answer.get(field, []):
                entry["ref"] = entry["ref"] if entry["ref"] in known else ""
        answer.pop("global_id", None)
    for person in persons.values():
        person.pop("credits", None)
        person["bio"] = first_paragraphs(person["bio"], BIO_CHARS)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    size = 0
    for kind, entries in (("title", titles), ("person", persons), ("studio", studios)):
        shards: list[dict[str, Any]] = [{} for _ in range(SHARDS[kind])]
        for ref in sorted(entries):
            shards[shard_of(ref, SHARDS[kind])][ref] = slim(entries[ref])
        for number, shard in enumerate(shards):
            path = OUTPUT / f"{kind}-{number}.json"
            content = {"recorded": recorder.day, "entries": shard}
            path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            size += path.stat().st_size
    listed = list_studios(studios, items)
    STUDIO_LIST.parent.mkdir(exist_ok=True)
    STUDIO_LIST.write_text(json.dumps(listed, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    say(f"wrote {len(titles)} titles, {len(persons)} people, {len(studios)} studios ({len(listed)} listed), {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
