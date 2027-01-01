"""Record the hosted demo's snapshot from the current ranking engine.

    python -m scripts.record_demo_snapshot [--similar-only]

The static demo (``npm run build:demo``, published on GitHub Pages) has no API
server: it answers from ``frontend/public/demo-snapshot.json``. This replays
every scope the previous snapshot recorded (each demo profile, query chip, domain
and age) plus the SHOWCASE searches through the real ranking code, and records
"more like this" for the top results so "Find similar" works on what is shown:
once for All ("<id>|<age>") and once per type of the item's domain
("<id>|<age>|<type>", close matches only, as the API answers the drawer). The front page
is recorded too, per type and age, with "more like this" for All on what its home page shows;
it goes into ``demo-front.json``, which the page reads first.

Qdrant is the one part swapped out: the embedded store allows a single process,
so vectors are searched exactly over the in-memory item matrix, behind the same
eligibility mask the Qdrant filter compiles to. Personalisation reads MySQL as
the API does, so the MySQL80 service must be running.

Run ``scripts.record_demo_details`` afterwards: it records what the title, person
and studio pages show for these items.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend import browse, languages
from backend.app import domains
from backend.audience import AudienceContext
from backend.domains import get_registry
from backend.knowledge_graph import CatalogKnowledgeGraph, load_franchises
from backend.purchase_links import PurchaseLinks
from backend.qdrant_recommender import QdrantRecommender

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = PROJECT_ROOT / "frontend" / "public" / "demo-snapshot.json"
# What the first screen needs, a sixth of the download; the page fetches the rest after it.
FRONT = SNAPSHOT.with_name("demo-front.json")

# Free-text searches worth trying on the hosted demo, recorded for every profile
# (as unpersonalised results) at no age and at 18.
SHOWCASE = [
    "man relives the same day over and over",
    "old man flies his house with balloons",
    "a rat who wants to be a chef in paris",
    "gangster in england with brothers who wears caps",
    "banker wrongly imprisoned escapes from prison",
    "a chemistry teacher with cancer starts making meth",
    "people in debt play deadly children's games for money",
    "a girl trapped in a spirit world bathhouse",
    "small time boxer gets a shot at the heavyweight title",
    "boy befriends an alien stranded on earth",
    "a lonely man falls in love with his computer operating system",
    "a ship hits an iceberg and sinks",
    "a man with memory loss uses tattoos to find his wife's killer",
    "a clownfish dad crosses the ocean to find his son",
    "dream manipulation",
    "stuck in a time loop",
    "90s movies",
    "sci-fi movies from the 80s",
    "songs from 2010",
    "horror movies after 2020",
    "books before 1950",
    "rom com",
    "zom com",
    "movies like inception",
    "movies like interstellar",
    "shows like breaking bad",
    "songs like shape of you",
    "books like the hunger games",
    "movies like dream manipulation",
    "the godfather",
    "christopher nolan",
    "nolan",
    "tom hanks",
    "stephen king",
    "inceptoin",
    "harry poter",
    "time travel",
    "zombies",
    "heist",
    "toy story",
    "marvel cinematic universe",
    "how to invest my money",
    "tamil action movies",
    "hindi songs by arijit singh",
    "new hindi songs",
    "anirudh songs",
    "ar rahman songs",
    "korean drama",
    "anime",
    "bollywood love stories",
    "movies like parasite",
    "songs from india",
    "k-pop",
    "god of mischief arrested by the time police",
    "loki saves the multiverse",
    "billionaire builds an iron suit in a cave",
    "boy bitten by a spider becomes a hero",
    "students fight to the death on an island",
    "movies about robots",
]
# What the page of a language offers to try (LANGUAGE_EXAMPLES in frontend/src/pages/Home.jsx).
LANGUAGE_EXAMPLES = {"movie": ("{} action movies", "romantic {} movies"), "show": ("{} crime shows",), "music": ("new {} songs",),
                     "book": ("{} books",)}
LANGUAGE_FILES = SNAPSHOT.parent / "demo"
SHOWCASE_AGES = (None, 18)
# The app asks for age once and keeps the floor of the answer, so these are the ages it sends.
ASKED_AGES = (18, 16, 13, 7, 5)
BROWSE_AGES = (18, 13, 7, 5)
RECOMMEND_TOP_K = 20
SIMILAR_TOP_K = 10
SIMILAR_FOR_TOP = 3           # record "more like this" for this many results of every search
DESCRIPTION_CHARS = 700        # cards show a few lines; keeps the snapshot small to download

RESULT_FIELDS = (
    "global_id", "score", "match_kind", "semantic_score", "match_score", "popularity_score",
    "preference_bonus", "graph_score", "ema_score", "kg_score", "profile_score", "signal_weights",
    "similar_to", "kg_explanation", "kg_path", "purchase_score", "purchase_with",
)
ITEM_FIELDS = (
    "global_id", "content_type", "source", "source_id", "title", "description", "creators", "categories",
    "release_date", "popularity", "backdrop_url", "rating", "image_url", "domain", "maturity",
    "audience_min_age", "risk_tier", "language", "original_title",
)
OPTIONAL_FIELDS = ("language", "original_title")   # left out where empty


class SnapshotRecommender(QdrantRecommender):
    """The live engine without the Qdrant client: exact search behind the same eligibility mask."""

    def __post_init__(self) -> None:
        self._assert_artifacts_exist()
        self.catalog = pd.read_csv(self.catalog_path, low_memory=False)
        self.embedding_index = pd.read_csv(self.embedding_index_path, low_memory=False)
        self.client = None
        self.model = self._load_model()
        self.graph_store = self._load_graph_store()
        self.ema_store = self._load_ema_store()
        self.purchase_links = PurchaseLinks.load(Path(self.settings.purchase_links_path))
        self.knowledge_graph = CatalogKnowledgeGraph(self.catalog, load_franchises(self.settings.franchise_links_path))
        self._validate_artifacts()


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return None if not np.isfinite(value) else round(value, 4)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _clean(float(value))
    return value


def _slim(result: dict[str, Any]) -> dict[str, Any]:
    return {field: _clean(result[field]) for field in RESULT_FIELDS if result.get(field) is not None}


def _age(text: str) -> int | None:
    return int(text) if text not in ("", None) else None


def _asked(age: str) -> str:
    """An age of an older snapshot as the app would send it today."""
    return age and str(next(floor for floor in ASKED_AGES if floor <= max(int(age), ASKED_AGES[-1])))


def record_page(rec: QdrantRecommender, content_type: str, age: int, language: str | None = None) -> dict[str, Any]:
    """One front page, ids only."""
    audience = AudienceContext(age=age)
    hero = browse.hero_items(rec, audience, content_type or None, language=language)
    rows = browse.browse_rows(rec, audience, content_type or None, language=language)
    return {
        "hero": [str(item["global_id"]) for item in hero],
        "rows": [{**row, "items": [str(item["global_id"]) for item in row["items"]]} for row in rows],
    }


def ids_of(pages: dict[str, Any]) -> set[str]:
    return {gid for page in pages.values() for gid in [*page["hero"], *(gid for row in page["rows"] for gid in row["items"])]}


def record_browse(rec: QdrantRecommender) -> dict[str, Any]:
    """Every front page ("<type>|<age>"), with {language: titles} for the row of languages."""
    return {
        f"{content_type}|{age}": record_page(rec, content_type, age) | {
            "languages": {entry["code"]: entry["titles"] for entry in browse.languages(rec, AudienceContext(age=age), content_type or None)}}
        for content_type in ("", *browse.TYPE_ROWS) for age in BROWSE_AGES
    }


def demo_items(rec: QdrantRecommender, wanted: set[str]) -> dict[str, Any]:
    positions = rec._catalog_position()
    items = {}
    for global_id in sorted(wanted & positions.keys()):
        row = rec.catalog.iloc[positions[global_id]]
        item = {field: _clean(row.get(field)) for field in ITEM_FIELDS}
        item = {k: v for k, v in item.items() if k not in OPTIONAL_FIELDS or isinstance(v, str) and v}
        if isinstance(item.get("description"), str) and len(item["description"]) > DESCRIPTION_CHARS:
            item["description"] = item["description"][: DESCRIPTION_CHARS - 1].rstrip() + "…"
        items[global_id] = item
    return items


def record_languages(rec: QdrantRecommender) -> int:
    """A file for every language: its pages, the answers to its examples and their items. Loaded when it is asked for."""
    listed = browse.languages(rec, AudienceContext(age=BROWSE_AGES[0]))
    written = set()
    for entry in listed:
        code, name = entry["code"], entry["name"].lower()
        pages = {f"{content_type}|{age}": record_page(rec, content_type, age, code)
                 for content_type in ("", *entry["types"]) for age in BROWSE_AGES}
        searches = {}
        for query in (example.format(name) for kind in entry["types"] for example in LANGUAGE_EXAMPLES[kind]):
            results = rec.recommend(query, top_k=RECOMMEND_TOP_K, audience=AudienceContext(age=BROWSE_AGES[0]))
            searches[query] = [_slim(result) for result in results]
        shown = ids_of(pages) | {result["global_id"] for results in searches.values() for result in results}
        LANGUAGE_FILES.mkdir(exist_ok=True)
        path = LANGUAGE_FILES / f"language-{code}.json"
        path.write_text(json.dumps({"pages": pages, "searches": searches, "items": demo_items(rec, shown)},
                                   ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        written.add(path)
    for path in LANGUAGE_FILES.glob("language-*.json"):
        if path not in written:
            path.unlink()
    print(f"languages: {len(written)} files, {sum(path.stat().st_size for path in written) / 1e6:.1f} MB")
    return len(written)


def main() -> None:
    old = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    started = time.perf_counter()
    rec = SnapshotRecommender()
    rec.warm_up()
    print(f"engine ready in {time.perf_counter() - started:.0f}s")

    # --similar-only keeps the recorded searches and re-records "more like this" alone.
    similar_only = "--similar-only" in sys.argv[1:]
    recommend_keys = [] if similar_only else list(dict.fromkeys(
        "|".join([*key.split("|")[:3], _asked(key.split("|")[3])]) for key in old["recommend"]
    ))
    for query in [] if similar_only else SHOWCASE:
        for age in SHOWCASE_AGES:
            key = f"*|{query}||{'' if age is None else age}"
            if key not in recommend_keys:
                recommend_keys.append(key)

    recommend: dict[str, Any] = dict(old["recommend"]) if similar_only else {}
    # Seeds only; the per-type lists are re-recorded for each below.
    similar_wanted: dict[str, None] = dict.fromkeys(
        f"{key.split('|')[0]}|{_asked(key.split('|')[1])}" for key in old["similar"] if key.count("|") == 1
    )
    shown: set[str] = {str(r["global_id"]) for entry in recommend.values() for r in entry["results"]}
    for number, key in enumerate(recommend_keys, 1):
        user, query, domain, age = key.split("|")
        audience = AudienceContext(age=_age(age), domain=domain or None)
        corrected = rec.correct_query(query)
        results = rec.recommend(
            corrected or query,
            top_k=RECOMMEND_TOP_K,
            user_id=None if user == "*" else user,
            audience=audience,
        )
        entry: dict[str, Any] = {"advisory": audience.advisory(results), "results": [_slim(r) for r in results]}
        if corrected:
            entry["corrected_query"] = corrected
        notice = rec.hidden_title_notice(corrected or query, None, audience, results)
        if notice:
            entry["notice"] = notice
        recommend[key] = entry
        shown.update(str(r["global_id"]) for r in results)
        for r in results[:SIMILAR_FOR_TOP]:
            similar_wanted.setdefault(f"{r['global_id']}|{age}", None)
        if number % 25 == 0:
            print(f"  searches {number}/{len(recommend_keys)}")

    pages = record_browse(rec)
    record_languages(rec)
    shown |= ids_of(pages)
    # What the home page shows gets the list for All only: the page has hundreds of titles.
    from_browse = {
        f"{gid}|{asked}"
        for age, asked in ((18, "18"), (13, ""))
        for gid in [*pages[f"|{age}"]["hero"], *(gid for row in pages[f"|{age}"]["rows"] for gid in row["items"])]
    } - set(similar_wanted)
    print(f"front page: {len(pages)} pages")

    similar: dict[str, Any] = {}
    registry = get_registry()
    keys = [*similar_wanted, *sorted(from_browse)]
    for number, key in enumerate(keys, 1):
        global_id, age = key.rsplit("|", 1)
        position = rec._catalog_position().get(global_id)
        if position is None:
            continue
        audience = AudienceContext(age=_age(age))
        results = rec.recommend_from_item(global_id, top_k=SIMILAR_TOP_K, audience=audience)
        similar[key] = {"advisory": None, "results": [_slim(r) for r in results]}
        shown.update(str(r["global_id"]) for r in results)
        shown.add(global_id)
        if key in from_browse:
            continue
        # The drawer's type chips: every type of the seed's domain, when it has more than one.
        types = registry.domain_of(str(rec.catalog.iloc[position]["content_type"])).content_types
        for content_type in types if len(types) > 1 else ():
            typed = rec.recommend_from_item(
                global_id, top_k=SIMILAR_TOP_K, content_type=content_type, audience=audience, close_only=True
            )
            similar[f"{key}|{content_type}"] = {"advisory": None, "results": [_slim(r) for r in typed]}
            shown.update(str(r["global_id"]) for r in typed)
        if number % 50 == 0:
            print(f"  more-like-this {number}/{len(keys)}")

    items = demo_items(rec, shown)
    snapshot = {"recommend": recommend, "similar": similar, "items": items}
    on_front = ids_of(pages)
    front = {
        "health": {"status": "ok"},
        "domains": domains().model_dump(),
        "browse": pages,
        "language_names": {code: languages.language_name(code) for page in pages.values() for code in page["languages"]},
        "language_words": languages.search_words(),
        "items": {gid: item for gid, item in items.items() if gid in on_front},
    }
    for path, content in ((SNAPSHOT, snapshot), (FRONT, front)):
        path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {path.relative_to(PROJECT_ROOT)}, {path.stat().st_size / 1e6:.1f} MB")
    print(
        f"{len(recommend)} searches, {len(similar)} more-like-this, {len(items)} items "
        f"in {time.perf_counter() - started:.0f}s"
    )


if __name__ == "__main__":
    main()
