"""Add the films and shows released since the catalogue was built, without rebuilding it.

Asks TMDb for everything released in the last ``--days`` with enough votes, skips what the
catalogue has, and puts each new title through the same steps as a full build: the same
cleaning, age rules and text model. What it fetches also goes into the files under
``datasets/tmdb``, so a later full build gives the same rows. Recent titles already in the
catalogue get today's rating and popularity.

    python -m scripts.sync_new_titles            # shows what is new
    python -m scripts.sync_new_titles --apply    # adds it; restart the backend to see it

It can run while the backend does. Only the local Qdrant store is locked then; the search
does not need it, and the next run made with the backend stopped brings it up to date.
MySQL has to be running: a like refers to its title there.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from backend.plot_index import synopsis_rows
from backend.settings import get_settings
from embeddings.build_embeddings import EMBEDDING_VERSION, INDEX_COLUMNS, INDEX_PATH, NPY_PATH
from preprocessing import build_content_catalog as builder
from preprocessing.audience_tagging import annotate_audience
from preprocessing.content_schema import CATALOG_COLUMNS, CONTENT_COLUMNS
from preprocessing.loaders import load_dataset_config, resolve_project_path
from scripts import fetch_tmdb_movies, fetch_tmdb_shows, fetch_wikidata_franchises
from scripts.fetch_tmdb_age_ratings import ratings_of
from scripts.fetch_tmdb_backdrops import backdrop_of
from scripts.fetch_tmdb_certifications import _pick_certification
from scripts.fetch_tmdb_credits import credits_of
from scripts.fetch_tmdb_franchises import franchise_of

API = "https://api.themoviedb.org/3"
CATALOG_PATH = builder.DEFAULT_OUTPUT_PATH
KINDS = {
    # content type: (fetcher, dataset in config/datasets.yaml, date filter, TMDb path, extras)
    "movie": (fetch_tmdb_movies, "movies", "primary_release_date", "movie", "credits,keywords,release_dates"),
    "show": (fetch_tmdb_shows, "shows", "first_air_date", "tv", "keywords,content_ratings"),
}
LIVE_COLUMNS = {"popularity": "popularity", "vote_average": "rating"}  # TMDb's name: the catalogue's


def recent_titles(session: requests.Session, key: str, kind: str, since: date, min_votes: int) -> pd.DataFrame:
    """Every title of one kind released since then with enough votes, as text columns."""
    fetcher, _, date_field, _, _ = KINDS[kind]
    window = {f"{date_field}.gte": since.isoformat(), f"{date_field}.lte": date.today().isoformat()}
    rows = fetcher.fetch_slice(session, key, kind, window, min_votes, fetcher.genre_map(session, key), rate=0.05)
    frame = pd.DataFrame(rows, columns=fetcher.OUTPUT_COLUMNS).drop_duplicates(subset=["id"])
    return as_text(frame[frame["title"].str.strip().ne("")])


def as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as it reads back from its own CSV with every column as text."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype=str, keep_default_na=False)


def details_of(session: requests.Session, key: str, kind: str, tmdb_id: str) -> dict | None:
    """Credits, keywords, ratings and photo of one title; None when TMDb would not answer."""
    _, _, _, path, extras = KINDS[kind]
    try:
        answer = session.get(f"{API}/{path}/{tmdb_id}", timeout=25,
                             params={"api_key": key, "append_to_response": extras})
        answer.raise_for_status()
        return answer.json()
    except (requests.RequestException, ValueError):
        return None  # never printed: the message would hold the key


def detail_rows(kind: str, title: pd.Series, payload: dict) -> dict[Path, dict]:
    """One row for each file a full build reads this title's details from."""
    tmdb_id, name = title["id"], title["title"]
    collection, keywords = franchise_of(kind, payload)
    ratings = payload.get("release_dates" if kind == "movie" else "content_ratings") or {}
    backdrops = builder.BACKDROP_PATH if kind == "movie" else builder.SHOW_BACKDROP_PATH
    rows = {
        builder.FRANCHISE_PATH: {"media_id": tmdb_id, "media": kind, "collection": collection, "keywords": keywords},
        builder.AGE_RATINGS_PATH: {"content_type": kind, "tmdb_id": tmdb_id, "title": name, "ratings": ratings_of(kind, ratings)},
        backdrops: {"movie_id": tmdb_id, "title": name, "backdrop_url": backdrop_of(payload)},
    }
    if kind == "movie":
        cast, crew = credits_of(payload.get("credits") or {})
        credits_path = resolve_project_path(load_dataset_config()["movies"]["credits_path"])
        rows[credits_path] = {"movie_id": tmdb_id, "title": name, "cast": cast, "crew": crew}
        rows[builder.CERTIFICATION_PATH] = {
            "movie_id": tmdb_id, "title": name, "certification": _pick_certification(ratings.get("results") or []),
        }
    return rows


def replace_csv(frame: pd.DataFrame, path: Path, newline: str = "\n") -> None:
    """Write beside the file and swap, so a stop half-way leaves the old one whole."""
    draft = path.with_suffix(".tmp")
    frame.to_csv(draft, index=False, lineterminator=newline)
    os.replace(draft, path)


def append_rows(path: Path, rows: list[dict]) -> None:
    """Add rows to a dataset file, replacing earlier ones for the same title."""
    fresh = as_text(pd.DataFrame(rows))
    if path.exists():
        kept = pd.read_csv(path, dtype=str, keep_default_na=False)
        key = [column for column in ("id", "movie_id", "media_id", "tmdb_id", "media", "content_type") if column in kept]
        fresh = pd.concat([kept, fresh[kept.columns]], ignore_index=True).drop_duplicates(subset=key, keep="last")
    replace_csv(fresh, path)


def catalog_rows(kind: str, titles: pd.DataFrame) -> pd.DataFrame:
    """These titles as catalogue rows, by the steps of ``build_content_catalog``."""
    raw = pd.read_csv(io.StringIO(titles.to_csv(index=False)))
    rows = builder.normalize_movies(raw, load_dataset_config()[KINDS[kind][1]])
    rows = builder.apply_age_ratings(builder.apply_certification_ratings(rows[CONTENT_COLUMNS]))
    return builder.apply_backdrops(annotate_audience(rows))[CATALOG_COLUMNS].reset_index(drop=True)


def with_live_numbers(catalog: pd.DataFrame, recent: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    """The catalogue with today's popularity and rating on the recent titles it has."""
    out = catalog.copy()
    changed = pd.Series(False, index=out.index)
    for kind, titles in recent.items():
        of_kind = out["content_type"].eq(kind)
        for theirs, ours in LIVE_COLUMNS.items():
            now = out.loc[of_kind, "source_id"].map(dict(zip(titles["id"], titles[theirs])))
            now = now[now.notna() & now.ne("")]
            changed.loc[now.index] |= out.loc[now.index, ours].ne(now)
            out.loc[now.index, ours] = now
    return out, int(changed.sum())


def add_vectors(catalog: pd.DataFrame, new: pd.DataFrame) -> None:
    """Embed the new rows and put them after the catalogue's, in the item and the synopsis vectors.

    Whatever stands past the catalogue's own rows was left by a run that stopped half-way,
    and is dropped.
    """
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    model = SentenceTransformer(settings.embedding_model)

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    index = pd.read_csv(INDEX_PATH, dtype=str, keep_default_na=False).head(len(catalog))
    vectors = np.load(NPY_PATH)[:len(catalog)]
    if len(vectors) != len(catalog) or index["global_id"].tolist() != catalog["global_id"].tolist():
        raise SystemExit("The vectors do not match the catalogue. Run: python -m embeddings.build_embeddings")
    added = new[["global_id", "content_type", "source", "source_id", "text_hash"]].assign(
        embedding_model=settings.embedding_model,
        embedding_version=EMBEDDING_VERSION,
        embedding_row=range(len(index), len(index) + len(new)),
        created_at=pd.Timestamp.now(tz="UTC").isoformat(),
    )[INDEX_COLUMNS]
    item_vectors = np.vstack([vectors, encode(new["embedding_text"].tolist())])

    synopses = synopsis_rows(new)
    plot_path, plot_index_path = Path(settings.plot_embeddings_path), Path(settings.plot_embedding_index_path)
    if len(synopses) and plot_path.exists():
        plot_ids = pd.read_csv(plot_index_path, dtype=str)
        known = plot_ids["global_id"].isin(set(catalog["global_id"])).to_numpy()
        plots = np.vstack([np.load(plot_path)[:len(known)][known], encode(synopses["description"].tolist())])
        plot_ids = pd.concat([plot_ids[known], synopses[["global_id"]]], ignore_index=True)
        replace_matrix(plots, plot_path)
        replace_csv(plot_ids, plot_index_path)
    replace_matrix(item_vectors, NPY_PATH)
    replace_csv(pd.concat([index, as_text(added)], ignore_index=True), INDEX_PATH)


def replace_matrix(matrix: np.ndarray, path: Path) -> None:
    draft = path.with_suffix(".tmp")
    with draft.open("wb") as file:
        np.save(file, matrix)
    os.replace(draft, path)


def catch_up_store() -> str:
    """Give the Qdrant collection the rows it lacks. New rows go last, so its size says which."""
    from qdrant_client import QdrantClient

    from embeddings.build_qdrant_collection import point_of

    settings = get_settings()
    try:
        client = (QdrantClient(path=settings.qdrant_path) if settings.qdrant_path
                  else QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key))
    except RuntimeError:
        return "locked by the running backend; the next run with it stopped updates it"
    try:
        stored = client.count(settings.qdrant_collection, exact=True).count
        missing = pd.read_csv(CATALOG_PATH, low_memory=False, dtype={"source_id": str},
                              skiprows=range(1, stored + 1))
        vectors = np.load(NPY_PATH, mmap_mode="r")
        for start in range(0, len(missing), 256):
            part = missing.iloc[start:start + 256]
            client.upsert(settings.qdrant_collection, points=[
                point_of(row, np.asarray(vectors[stored + position])) for position, row in part.iterrows()
            ])
        return f"{len(missing):,} points added"
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=400, help="how far back to look (default 400)")
    parser.add_argument("--min-votes", type=int, default=25, help="the fewest votes in the catalogue today (default 25)")
    parser.add_argument("--limit", type=int, default=0, help="add at most this many of each kind, most voted first")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # a title the console's alphabet lacks must not end a nightly run
    load_dotenv()
    key = os.getenv("TMDB_API_KEY", "").strip()
    if not key:
        raise SystemExit("TMDB_API_KEY is not set in .env")

    started = time.perf_counter()
    session = fetch_tmdb_movies._session()
    since = date.today() - timedelta(days=args.days)
    catalog = pd.read_csv(CATALOG_PATH, dtype=str, keep_default_na=False)
    try:
        recent = {kind: recent_titles(session, key, kind, since, args.min_votes) for kind in KINDS}
    except requests.RequestException:
        # Without its cause: that names the address asked, and the key is in it.
        raise SystemExit("TMDb did not answer. Nothing was changed.") from None

    new = {}
    for kind, titles in recent.items():
        have = set(catalog.loc[catalog["content_type"].eq(kind), "source_id"])
        fresh = titles[~titles["id"].isin(have)]
        fresh = fresh.loc[fresh["vote_count"].astype(int).sort_values(ascending=False).index]
        new[kind] = fresh.head(args.limit) if args.limit else fresh
        print(f"{kind}s since {since}: {len(titles):,} on TMDb, {len(new[kind]):,} new")
        for title in new[kind].head(8).itertuples():
            print(f"    {title.release_date}  {title.title}  ({title.vote_count} votes)")
    if not args.apply:
        print("\nNothing written. Add --apply to add them.")
        return

    details: dict[Path, list[dict]] = {}
    added = []
    for kind, titles in new.items():
        if titles.empty:
            continue
        with ThreadPoolExecutor(max_workers=8) as pool:
            payloads = list(pool.map(lambda tmdb_id: details_of(session, key, kind, tmdb_id), titles["id"]))
        answered = [payload is not None for payload in payloads]
        titles = titles[answered]
        for (_, title), payload in zip(titles.iterrows(), (p for p in payloads if p is not None)):
            for path, row in detail_rows(kind, title, payload).items():
                details.setdefault(path, []).append(row)
        new[kind] = titles
        if not all(answered):
            print(f"{answered.count(False)} {kind}s did not answer; the next run tries them again")
    for path, rows in details.items():
        append_rows(path, rows)

    catalog, refreshed = with_live_numbers(catalog, recent)
    for kind, titles in new.items():
        if len(titles):
            added.append(catalog_rows(kind, titles))
    if added:
        fresh = pd.concat(added, ignore_index=True)
        # First of the lasting changes, and it only adds. With MySQL down the run ends here,
        # the catalogue still lacks these titles, and the next run finds them again.
        from backend.mysql_store import MySQLStore

        print(f"MySQL: {MySQLStore().add_content(fresh):,} titles")
        fresh = as_text(fresh)
        add_vectors(catalog, fresh)
        catalog = pd.concat([catalog, fresh], ignore_index=True)
    replace_csv(catalog, CATALOG_PATH, newline="\r\n")
    for kind, titles in recent.items():
        append_rows(resolve_project_path(load_dataset_config()[KINDS[kind][1]]["path"]),
                    titles[titles["id"].isin(set(catalog.loc[catalog["content_type"].eq(kind), "source_id"]))].to_dict("records"))
    print(f"Catalogue: {sum(map(len, added)):,} added, {refreshed:,} with new numbers, {len(catalog):,} in all")
    print(f"Qdrant: {catch_up_store()}")

    if added:
        # Which stories the new titles belong to. The old links stay if Wikidata is busy.
        try:
            fetch_wikidata_franchises.refresh()
        except (SystemExit, requests.RequestException, KeyError, ValueError):
            print("Wikidata did not answer; franchise links stay as they were")
    print(f"Done in {time.perf_counter() - started:.0f} s. Restart the backend to use the new titles.")


if __name__ == "__main__":
    main()
