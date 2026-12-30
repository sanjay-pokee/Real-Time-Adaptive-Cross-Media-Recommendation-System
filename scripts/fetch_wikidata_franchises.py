"""Fetch which franchise each film, show and book belongs to, from Wikidata.

TMDb groups films into collections ("The Avengers Collection") but has nothing for
television, so nothing in the catalogue said that Game of Thrones, House of the Dragon and
A Knight of the Seven Kingdoms are one story, and a search for the last put the first 14th.
Wikidata records franchises against the TMDb and Open Library ids the catalogue already uses,
across media: the Game of Thrones entry covers the three shows, a documentary and the books.

Three of its properties name a story world: "media franchise", "fictional universe" and "part
of the series". The last is used for books only. On films it also holds lists that are not
stories ("BBC's 100 Greatest Films of the 21st Century", "list of Pixar films"), and TMDb's
collections already cover film series.

Wikidata's data is public domain (CC0) and needs no key. Nine queries, about half a minute.

Usage:
    python -m scripts.fetch_wikidata_franchises
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from backend.settings import get_settings

ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "cross-media-recommender/0.1 (academic project)", "Accept": "application/sparql-results+json"}

TMDB_SHOW, TMDB_MOVIE, OPEN_LIBRARY = "P4983", "P4947", "P648"
FRANCHISE, UNIVERSE, SERIES = "P8345", "P1434", "P179"
QUERIES = [
    ("movie", TMDB_MOVIE, FRANCHISE), ("movie", TMDB_MOVIE, UNIVERSE),
    ("show", TMDB_SHOW, FRANCHISE), ("show", TMDB_SHOW, UNIVERSE),
    ("book", OPEN_LIBRARY, FRANCHISE), ("book", OPEN_LIBRARY, UNIVERSE), ("book", OPEN_LIBRARY, SERIES),
]
OUTPUT_COLUMNS = ["content_type", "source_id", "franchise"]


def fetch(content_type: str, id_property: str, link_property: str) -> list[tuple[str, str, str, str]]:
    query = f"""SELECT ?id ?name WHERE {{
        ?work wdt:{id_property} ?id ; wdt:{link_property} ?franchise .
        ?franchise rdfs:label ?name . FILTER(LANG(?name) = "en") }}"""
    for attempt in range(4):
        response = requests.post(ENDPOINT, data={"query": query}, headers=HEADERS, timeout=90)
        if response.status_code == 200:
            rows = response.json()["results"]["bindings"]
            return [(content_type, row["id"]["value"], row["name"]["value"].strip(), link_property) for row in rows]
        time.sleep(5 * (attempt + 1))  # 429 and 5xx: the public endpoint is busy
    raise SystemExit(f"Wikidata answered {response.status_code} for {content_type}/{link_property}; nothing was written.")


def clean(links: pd.DataFrame) -> pd.DataFrame:
    """One name per story: a work's media franchise, else its universe and series.

    ("Breaking Bad" rather than also "Gilliverse"; "Game of Thrones" rather than also "World
    of Ice and Fire".) Lists that are not story worlds are dropped, and so are repeats.
    """
    is_list = links["franchise"].str.lower().str.startswith("list of ")
    links = links[~is_list & links["franchise"].ne("")]
    work = links["content_type"] + ":" + links["source_id"]
    has_franchise = work.isin(set(work[links["property"] == FRANCHISE]))
    links = links[(links["property"] == FRANCHISE) | ~has_franchise]
    return links[OUTPUT_COLUMNS].drop_duplicates().sort_values(OUTPUT_COLUMNS)


def refresh(out: Path | None = None) -> None:
    out = out or Path(get_settings().franchise_links_path)
    # Three at a time: Wikidata allows five per address.
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [row for part in pool.map(lambda query: fetch(*query), QUERIES) for row in part]
    links = clean(pd.DataFrame(rows, columns=[*OUTPUT_COLUMNS, "property"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = out.with_suffix(".tmp")
    links.to_csv(draft, index=False)
    os.replace(draft, out)
    print(f"{len(links):,} links to {links['franchise'].nunique():,} franchises -> {out}")
    print(links["content_type"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=None)
    refresh(parser.parse_args().out)
    print("Restart the backend to use them.")


if __name__ == "__main__":
    main()
