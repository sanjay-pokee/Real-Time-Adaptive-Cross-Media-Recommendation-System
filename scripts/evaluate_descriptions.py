"""Does a loosely described title come up? "green god saving the multiverse" means Loki.

``config/loose_descriptions.tsv`` holds descriptions of well-known films, shows and books the way
people half remember them: looks, a scene, the gist, rarely the words of the synopsis. They were
written from memory before looking at any catalogue text. Half of them are for trying settings
("try"), the other half is for checking the result once ("check").

An answer is right when its title is the one described. The same story in another form (the book
of the film) is right too, unless the title is one word, where the other item is often unrelated.

Usage:
    python -m scripts.evaluate_descriptions                       # in process
    python -m scripts.evaluate_descriptions --url http://127.0.0.1:8000
    python -m scripts.evaluate_descriptions --half check --out after.json --compare before.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESCRIPTIONS = PROJECT_ROOT / "config" / "loose_descriptions.tsv"
STORY_TYPES = ("movie", "show", "book")
# One word, and still the same story as a film and as a book.
ONE_WORD_STORIES = {"coraline", "dracula", "dune", "frankenstein", "it", "jaws", "jumanji", "matilda", "misery", "twilight"}
AGE = 30
TOP_K = 10


def plain(title: str) -> str:
    return " ".join(re.findall(r"\w+", str(title).casefold()))


def load_descriptions(path: Path = DESCRIPTIONS, half: str | None = None) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return table if half is None else table[table["half"] == half].reset_index(drop=True)


class Answers:
    """Which catalogue items are right for a described title."""

    def __init__(self, catalog: pd.DataFrame) -> None:
        stories = catalog[catalog["content_type"].isin(STORY_TYPES)]
        # "Sapiens: A Brief History" and "Dune (Dune Chronicles, #1)" are the book itself.
        main = stories["title"].astype(str).str.split(r"\s*[:(]", n=1, regex=True).str[0]
        self.by_title: dict[str, set[tuple[str, str]]] = {}
        for gid, kind, full, short in zip(stories["global_id"].astype(str), stories["content_type"], stories["title"], main):
            for name in {plain(full)} | ({plain(short)} if kind == "book" else set()):
                self.by_title.setdefault(name, set()).add((gid, kind))

    def of(self, kind: str, titles: str) -> set[str]:
        """Ids of the title in its own type, and of the same story in another."""
        names = {plain(title) for title in titles.split(";")}
        other = any(" " in name or name in ONE_WORD_STORIES for name in names)
        return {gid for name in names for gid, its in self.by_title.get(name, ()) if its == kind or other}


def place(results: list[dict], answers: set[str]) -> int:
    """1 for the first result, 0 when the answer is not among them."""
    return next((n for n, item in enumerate(results, 1) if str(item["global_id"]) in answers), 0)


def run(search: Callable[[str], list[dict]], catalog: pd.DataFrame, table: pd.DataFrame) -> list[dict]:
    found, right = [], Answers(catalog)
    for row in table.itertuples():
        answers = right.of(row.type, row.titles)
        if not answers:
            print(f"   not in the catalogue: {row.titles}")
            continue
        begun = time.perf_counter()
        results = search(row.description)
        found.append({"description": row.description, "title": row.titles.split(";")[0], "type": row.type,
                      "place": place(results, answers), "first": results[0]["title"] if results else "",
                      "ms": 1000 * (time.perf_counter() - begun)})
    return found


def summary(found: list[dict]) -> dict[str, float]:
    places = np.array([case["place"] for case in found])
    return {"searches": len(places), "first": float(np.mean(places == 1)), "top3": float(np.mean((places > 0) & (places <= 3))),
            "top10": float(np.mean(places > 0)), "mrr": float(np.mean(np.divide(1.0, places, out=np.zeros(len(places)), where=places > 0))),
            "ms": float(np.median([case["ms"] for case in found]))}


def show(found: list[dict], before: list[dict] | None) -> None:
    for kind in ("all", *STORY_TYPES):
        mine = [case for case in found if kind in ("all", case["type"])]
        if not mine:
            continue
        s = summary(mine)
        line = f"{kind:6} {s['searches']:4} searches  first {s['first']:.1%}  top 3 {s['top3']:.1%}  top 10 {s['top10']:.1%}  MRR {s['mrr']:.3f}  {s['ms']:.0f} ms"
        if before:
            b = summary([case for case in before if kind in ("all", case["type"])])
            line += f"   | before {b['first']:.1%} {b['top3']:.1%} {b['top10']:.1%} {b['mrr']:.3f} {b['ms']:.0f} ms"
        print(line)
    if before:
        was = {case["description"]: case["place"] for case in before}
        pairs = [(was[case["description"]], case["place"]) for case in found if case["description"] in was]
        better = sum((b or 99) < (a or 99) for a, b in pairs)
        worse = sum((b or 99) > (a or 99) for a, b in pairs)
        from scipy.stats import binomtest

        print(f"better {better}, worse {worse}, same {len(pairs) - better - worse}, p {binomtest(better, max(1, better + worse)).pvalue:.1e}")


def over_http(url: str) -> Callable[[str], list[dict]]:
    def search(query: str) -> list[dict]:
        body = json.dumps({"query": query, "top_k": TOP_K, "age": AGE}).encode()
        request = urllib.request.Request(f"{url}/recommend", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            return json.load(reply)["results"]
    return search


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--half", choices=("try", "check"), default="try")
    parser.add_argument("--url", default=None, help="a running backend, instead of loading the engine here; on Windows 'localhost' adds 2 s a request")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None, help="an earlier --out")
    parser.add_argument("--list", action="store_true", help="every description with the place of its title")
    args = parser.parse_args(argv)

    table = load_descriptions(half=args.half)
    if args.url:
        from backend.qdrant_recommender import CATALOG_PATH

        catalog = pd.read_csv(CATALOG_PATH, usecols=["global_id", "content_type", "title"], dtype=str, keep_default_na=False)
        search = over_http(args.url)
    else:
        from backend.audience import AudienceContext
        from scripts.record_demo_snapshot import SnapshotRecommender

        engine = SnapshotRecommender()  # the same ranking without opening the Qdrant store
        catalog, audience = engine.catalog, AudienceContext(age=AGE)
        search = lambda query: engine.recommend(query, top_k=TOP_K, audience=audience)  # noqa: E731
    search("warm up")
    found = run(search, catalog, table)
    if args.list:
        for case in sorted(found, key=lambda case: case["place"] or 99):
            print(f"{case['place'] or '-':>3}  {case['title'][:32]:32} {case['description'][:64]:64} <- {case['first'][:30]}")
    show(found, json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None)
    if args.out:
        args.out.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
