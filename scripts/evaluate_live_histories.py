"""Replay real purchase histories through the live search engine.

The catalogue has no labelled searches, so this makes some from the Amazon histories of the
benchmark. A user's training purchases that exist in the live catalogue become their likes;
they search for one genre of the item they bought next ("Thriller movies"), and the page is
judged by where that item appears. Everything runs through the engine's own ``recommend``,
with exact vector search in place of the Qdrant client (as in ``record_demo_snapshot``) and
the three MySQL reads about the user answered from the history. Neither Qdrant nor MySQL is
needed, and the backend can stay up.

``--describe`` is the opposite check: the same users look for one well-known item that has
nothing to do with their likes, by a piece of its synopsis. Their taste must not push it away.

``--others-purchases`` is the control for the purchase links: they alone see another user's likes.
Where they do as well then, they know which items Amazon shoppers buy, not what this one likes.

Amazon items are matched by product id; films, shows and books by title and a shared credited
person, since remakes and namesakes share titles but not people. The benchmark's validation
items are the ones searched for; its test items are never used.

    python -m scripts.evaluate_live_histories --out before.json      # ... change something ...
    python -m scripts.evaluate_live_histories --compare before.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import backend.qdrant_recommender as engine
from backend.kg_graph import RELATION_NAMES
from models.graph.evaluate_hybrid_ablation import split_train_val_test
from models.graph.kg_entities import store_credits
from scripts.record_demo_snapshot import SnapshotRecommender

AMAZON = Path(__file__).resolve().parents[1] / "datasets" / "amazon"
MIN_LIKES = 2
MIN_GENRE = 100  # items a searched genre needs, so that finding the right one takes ranking


@dataclass(frozen=True)
class Source:
    content_types: tuple[str, ...]
    histories: Path
    metadata: Path | None = None  # to match by title; without it, by Amazon id


SOURCES = {
    "film": Source(("movie", "show"), AMAZON / "kaggle_dec14/prepared_movies_and_tv_50000.parquet",
                   AMAZON / "kaggle_dec14/Movies_and_TV_benchmark.csv"),
    "book": Source(("book",), AMAZON / "kaggle_cross/cross_movies_and_tv_to_books_0_5.parquet",
                   AMAZON / "kaggle_cross/Books_cross.csv"),
    "health": Source(("health",), AMAZON / "kaggle_dec14/prepared_health_and_household_50000.parquet"),
    "industrial": Source(("industrial",), AMAZON / "kaggle_dec14/prepared_industrial_and_scientific_0.parquet"),
}
KIND = {"movie": "movies", "show": "shows", "book": "books"}
# What an edition adds to a film's title: "[Blu-ray]", "(Widescreen Edition)", ": Season 8".
_EDITION = re.compile(
    r"[\[(][^\])]*[\])]|\b(?:dvd|blu-?ray|vhs|4k|uhd|widescreen|full ?screen|special edition|collector'?s edition|"
    r"two-disc|digital copy|ultraviolet|combo pack|the complete .* season|season \w+|volume \d+)\b.*", re.I)
# "Breaking Bad: The Complete Second Season", "Friends - Season 4 [DVD]": a show, and its name.
_SEASON = re.compile(
    r"[\s:,(\[-]*\b(?:the\s+)?(?:complete\s+)?(?:(?:\w+\s+){0,2}seasons?\b|season\s+\w+|(?:complete|entire)\s+series\b|series\s+\d+).*", re.I)
_WORD = re.compile(r"[a-z0-9]+")


def _norm(text: object) -> str:
    return " ".join(_WORD.findall(str(text or "").lower()))


def _main_title(title: str) -> str:
    return _norm(re.split(r"[:(]", title)[0])


def match_by_title(metadata: pd.DataFrame, live: pd.DataFrame) -> dict[str, str]:
    """Amazon id -> live id, where the title agrees and so does at least one credited person.

    The whole title decides where it can: "Avatar" is the first film, not the best known of
    those that start with its name and share its director. Shows have no credited people in the
    catalogue, so they match by name alone, and only what Amazon sells by the season.
    """
    by_title: dict[str, list[tuple[str, set[str], float, bool]]] = {}
    popularity = pd.to_numeric(live["popularity"], errors="coerce").fillna(0.0)
    for gid, title, creators, known in zip(live["global_id"], live["title"].astype(str), live["creators"], popularity):
        people = {_norm(p) for p in str(creators).split(",")} - {"", "nan"}
        for key in {_norm(title), _main_title(title)} - {""}:
            by_title.setdefault(key, []).append((gid, people, float(known), key == _norm(title)))
    shows: dict[str, tuple[float, str]] = {}
    if "content_type" in live:
        for gid, title, kind, known in zip(live["global_id"], live["title"].astype(str), live["content_type"], popularity):
            if kind == "show" and _norm(title):
                shows[_norm(title)] = max(shows.get(_norm(title), (-1.0, "")), (float(known), gid))
    out = {}
    for asin, title, store in zip(metadata["parent_asin"], metadata["title"].astype(str), metadata["store"]):
        season = _SEASON.search(title)
        if season and season.start() and _norm(title[: season.start()]) in shows:
            out[asin] = shows[_norm(title[: season.start()])][1]
            continue
        people = {_norm(name) for name, _ in store_credits(store)}
        # As it is, then without its edition, then without its subtitle.
        whole = (_norm(title), _norm(_EDITION.sub(" ", title)))
        for key in dict.fromkeys((*whole, _main_title(title))):
            # Two titles that only begin alike ("Star Trek: ...") are two works.
            same = [hit for hit in by_title.get(key, []) if hit[1] & people and (hit[3] or key in whole)]
            if same:
                out[asin] = max(same, key=lambda hit: (hit[3], hit[2]))[0]
                break
    return out


def load_cases(source: Source, catalog: pd.DataFrame) -> list[tuple[list[str], str]]:
    """(liked items, oldest first; the item bought next) per user, as live ids."""
    frame = pd.read_parquet(source.histories)
    if "domain" in frame:  # the cross-domain file holds films as well; its target is books
        frame = frame[frame["domain"] == "target"]
    train, val, _ = split_train_val_test(frame)  # the test items end here
    live = catalog[catalog["content_type"].isin(source.content_types)]
    if source.metadata is None:
        ids = dict(zip(live["source_id"].astype(str), live["global_id"]))
    else:
        ids = match_by_title(pd.read_csv(source.metadata, usecols=["parent_asin", "title", "store"]).fillna(""), live)

    def items(rows: pd.DataFrame) -> dict[str, list[str]]:
        rows = rows.assign(item=rows["entity_id"].astype(str).map(ids)).dropna(subset=["item"])
        rows = rows.drop_duplicates(["user_id", "item"])  # two editions of one film are one live item
        return {user: part.tolist() for user, part in rows.groupby("user_id", sort=True)["item"]}

    likes, following = items(train), items(val)
    return [(likes[u], t[0]) for u, t in following.items() if len(likes.get(u, ())) >= MIN_LIKES and t[0] not in likes[u]]


class HistoryStore:
    """Answers the engine's questions about a user from ``likes`` instead of MySQL."""

    likes: list[str] = []
    rows: dict[str, dict[str, Any]] = {}
    ema_store: Any = None

    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def get_user_preference_profile(self, user_id: str) -> dict[str, Any]:
        rows = [self.rows[gid] for gid in self.likes]
        categories = Counter(c for row in rows for c in engine._split_categories(row["categories"]))
        return {"positive_ids": set(self.likes), "negative_ids": set(),
                "category_weights": {c: float(n) for c, n in categories.items()},
                "content_type_weights": {c: float(n) for c, n in Counter(row["content_type"] for row in rows).items()}}

    def get_user_ema_vector(self, user_id: str) -> list[float]:
        vector: list[float] | None = None
        for gid in self.likes:
            vector = self.ema_store.update_profile_vector(vector, gid, "like", None, alpha=self.settings.ema_alpha)
        return vector or []

    def get_user_profile_preferences(self, user_id: str) -> dict[str, Any]:
        return {}


def genres_of(graph, gid: str) -> list[str]:
    row = graph.relations[graph.item_index[gid]]
    genre = RELATION_NAMES.index("IN_GENRE") + 1
    return [str(graph.entity_names[e]) for e, code in zip(row.indices, row.data) if code == genre and graph.degree[e] >= MIN_GENRE]


def genre_search(graph, goal: str, rng: np.random.Generator) -> tuple[str, str] | None:
    """(query, genre) naming one genre of the item."""
    genres = genres_of(graph, goal)
    if not genres:
        return None
    genre = genres[rng.integers(len(genres))]
    return f"{genre} {KIND.get(HistoryStore.rows[goal]['content_type'], '')}".strip(), genre


def synopsis_piece(text: str) -> str:
    """Words 4 to 15 of a synopsis: enough to know the item, without its opening."""
    words = str(text or "").split()
    return " ".join(words[3:15]) if len(words) >= 20 else ""


def described_cases(recommender, cases: list[tuple[list[str], str]], content_types: tuple[str, ...], rng) -> list[tuple[list[str], str]]:
    """The same users, each looking for a random item among the 1,000 best known of the group."""
    known = recommender._prominence_by_id()
    rows = [gid for gid, row in HistoryStore.rows.items() if row["content_type"] in content_types and synopsis_piece(row["description"])]
    rows = sorted(rows, key=lambda gid: -known.get(gid, 0.0))[:1000]
    return [(likes, rows[rng.integers(len(rows))]) for likes, _ in cases]


def replay(recommender, cases: list[tuple[list[str], str]], searches: int, seed: int, top_k: int = 10,
           describe: bool = False, others_purchases: bool = False) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    swapped = np.random.default_rng(seed + 1).permutation(len(cases)) if others_purchases else None
    bought_close = recommender._bought_close
    graph = recommender._knowledge_graph().graph
    out: dict[str, list] = {"query": [], "ndcg": [], "hit": [], "on_topic": [], "ms": []}
    for number in rng.permutation(len(cases)):
        likes, goal = cases[number]
        search = (synopsis_piece(HistoryStore.rows[goal]["description"]), None) if describe else genre_search(graph, goal, rng)
        if search is None or goal in likes:
            continue
        query, genre = search
        HistoryStore.likes = likes
        if swapped is not None:
            others = set(cases[swapped[number]][0]) - {goal}
            recommender._bought_close = lambda mine, disliked, others=others: bought_close(others, mine | disliked)
        begun = time.perf_counter()
        page = [str(item["global_id"]) for item in recommender.recommend(query, top_k=top_k, user_id="history")]
        out["ms"].append(1000 * (time.perf_counter() - begun))
        out["query"].append(query)
        out["ndcg"].append(float(1.0 / np.log2(page.index(goal) + 2)) if goal in page else 0.0)
        out["hit"].append(float(goal in page))
        out["on_topic"].append(float(np.mean([describe or genre in genres_of(graph, gid) for gid in page])) if page else 0.0)
        if len(out["query"]) == searches:
            break
    recommender._bought_close = bought_close
    return out


def main(argv: list[str] | None = None) -> dict:
    from scipy.stats import wilcoxon

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--groups", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--searches", type=int, default=300, help="per group")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--half", type=int, choices=(0, 1), default=None,
                        help="every other user only: try settings on 0 and check them on 1")
    parser.add_argument("--describe", action="store_true", help="look for one item by its synopsis instead of a genre")
    parser.add_argument("--others-purchases", action="store_true", help="control: purchase links from another user's likes")
    parser.add_argument("--out", type=Path, default=None, help="keep every search's result here")
    parser.add_argument("--compare", type=Path, default=None, help="an earlier --out with the same searches")
    args = parser.parse_args(argv)

    recommender = SnapshotRecommender()
    HistoryStore.ema_store = recommender.ema_store
    HistoryStore.rows = recommender.catalog.set_index("global_id")[["content_type", "categories", "description"]].to_dict("index")
    earlier = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else {}
    real_store, engine.MySQLStore = engine.MySQLStore, HistoryStore
    results = {}
    try:
        for name in args.groups:
            cases = load_cases(SOURCES[name], recommender.catalog)
            cases = cases if args.half is None else cases[args.half::2]
            if args.describe:
                cases = described_cases(recommender, cases, SOURCES[name].content_types, np.random.default_rng(args.seed))
            results[name] = found = replay(recommender, cases, args.searches, args.seed, describe=args.describe, others_purchases=args.others_purchases)
            line = (f"{name:11s} {len(found['query'])} searches  NDCG@10 {np.mean(found['ndcg']):.4f}  hit@10 {np.mean(found['hit']):.3f}  "
                    f"on topic {np.mean(found['on_topic']):.3f}  {np.median(found['ms']):.0f} ms")
            if name in earlier:
                old = earlier[name]
                if old["query"] != found["query"]:
                    raise ValueError(f"{args.compare} holds other searches; use the same --searches and --seed")
                a, b = np.array(found["ndcg"]), np.array(old["ndcg"])
                line += (f"   | before: {b.mean():.4f}, {np.mean(old['hit']):.3f}, {np.mean(old['on_topic']):.3f}, {np.median(old['ms']):.0f} ms"
                         f"   change {f'{100 * (a.mean() / b.mean() - 1):+.0f}%' if b.any() else 'n/a'}"
                         f"  p {wilcoxon(a, b).pvalue if np.any(a != b) else 1.0:.0e}")
            print(line, flush=True)
    finally:
        engine.MySQLStore = real_store
    if args.out:
        args.out.write_text(json.dumps(results), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
