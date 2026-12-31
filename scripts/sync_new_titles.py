"""Add new films, shows, books and songs to the catalogue, without rebuilding it.

Asks TMDb for everything released in the last ``--days`` with enough votes, skips what the
catalogue has, and puts each new title through the same steps as a full build: the same
cleaning, age rules and text model. What it fetches also goes into the files under
``datasets/tmdb``, so a later full build gives the same rows. Titles already in the
catalogue get today's rating and popularity. Books and songs come from the files that
``scripts.fetch_world_books`` and ``scripts.fetch_world_songs`` write.

    python -m scripts.sync_new_titles                     # shows what is new
    python -m scripts.sync_new_titles --apply             # adds it; restart the backend to see it
    python -m scripts.sync_new_titles --every-language    # films and shows of all years and languages
    python -m scripts.sync_new_titles --only book music   # these kinds alone

It can run while the backend does. Only the local Qdrant store is locked then; the search
does not need it, and the next run made with the backend stopped brings it up to date.
MySQL has to be running: a like refers to its title there.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from backend.languages import INDIAN, language_name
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
DATASETS = {**{kind: entry[1] for kind, entry in KINDS.items()}, "book": "books", "finance": "finance_books", "music": "music_apple"}
NORMALIZERS = {"movie": builder.normalize_movies, "show": builder.normalize_movies, "book": builder.normalize_books,
               "finance": builder.normalize_books, "music": builder.normalize_music}
ID_COLUMNS = {"movie": "id", "show": "id", "book": "book_id", "music": "track_id"}
# How many people know it, for the order new titles are added in.
KNOWN_BY = {"movie": "vote_count", "show": "vote_count", "book": "ratings_count", "music": "track_popularity"}
# What changes from day to day, by the source's name for it and the catalogue's.
LIVE_COLUMNS = {
    "movie": {"popularity": "popularity", "vote_average": "rating"},
    "show": {"popularity": "popularity", "vote_average": "rating"},
    "book": {},
    "music": {"track_popularity": "popularity"},
}

# How well known a title of any year has to be, by TMDb's votes. Its voters are mostly in the
# West: 50 votes is an obscure French film and one of the best-known Kannada ones.
VOTES_NEEDED = {"movie": 50, "show": 10}
VOTES_NEEDED_INDIAN = {"movie": 5, "show": 1}
# Every other language gets at least its most voted titles, up to this many with these votes.
MOST_VOTED = {"movie": 300, "show": 100}
MOST_VOTED_NEEDED = {"movie": 3, "show": 1}
FIRST_YEAR = 1900
TITLES_PER_PAGE = 20  # of TMDb's lists
# TMDb allows about 40 requests a second.
AT_ONCE = 14


def recent_titles(session: requests.Session, key: str, kind: str, since: date, min_votes: int) -> pd.DataFrame:
    """Every title of one kind released since then with enough votes, as text columns."""
    fetcher, _, date_field, _, _ = KINDS[kind]
    window = {f"{date_field}.gte": since.isoformat(), f"{date_field}.lte": date.today().isoformat()}
    rows = fetcher.fetch_slice(session, key, kind, window, min_votes, fetcher.genre_map(session, key), rate=0.05)
    return one_row_each(rows, fetcher.OUTPUT_COLUMNS)


def titles_in_every_language(session: requests.Session, key: str, kind: str) -> pd.DataFrame:
    """The well-known titles of all years and languages: about 4,500 requests, two or three minutes."""
    fetcher = KINDS[kind][0]
    genres = fetcher.genre_map(session, key)
    answer = session.get(f"{API}/configuration/languages", params={"api_key": key}, timeout=25)
    answer.raise_for_status()
    year_field = {"movie": "primary_release_year", "show": "first_air_date_year"}[kind]
    slices = [(str(year), {year_field: year}, VOTES_NEEDED[kind], fetcher.MAX_PAGE)
              for year in range(FIRST_YEAR, date.today().year + 1)]
    for language in sorted({entry["iso_639_1"] for entry in answer.json()} - {"en", "xx"}):
        indian = language in INDIAN
        slices.append((language, {"with_original_language": language, "sort_by": "vote_count.desc"},
                       VOTES_NEEDED_INDIAN[kind] if indian else MOST_VOTED_NEEDED[kind],
                       fetcher.MAX_PAGE if indian else math.ceil(MOST_VOTED[kind] / TITLES_PER_PAGE)))
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = list(pool.map(
            lambda part: fetcher.fetch_slice(session, key, part[0], part[1], part[2], genres, rate=0.0, pages=part[3]), slices
        ))
    return one_row_each([row for rows in found for row in rows], fetcher.OUTPUT_COLUMNS)


def titles_on_file(kind: str) -> pd.DataFrame:
    """The books or songs their own script found last, or nothing when it has not been run."""
    path = resolve_project_path(load_dataset_config()[DATASETS[kind]]["path"])
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=[ID_COLUMNS[kind]])


def one_row_each(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns).drop_duplicates(subset=["id"])
    return as_text(frame[frame["title"].str.strip().ne("")])


def as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as it reads back from its own CSV with every column as text."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype=str, keep_default_na=False)


def as_typed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as a full build has it: numbers as numbers, but a number that is a name stays text."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype={"source_id": str, "release_date": str})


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


def detail_rows(kind: str, title: pd.Series | dict, payload: dict) -> dict[Path, dict]:
    """One row for each file a full build reads this title's details from."""
    tmdb_id, name = title["id"], title["title"]
    collection, keywords = franchise_of(kind, payload)
    ratings = payload.get("release_dates" if kind == "movie" else "content_ratings") or {}
    backdrops = builder.BACKDROP_PATH if kind == "movie" else builder.SHOW_BACKDROP_PATH
    rows = {
        builder.FRANCHISE_PATH: {"media_id": tmdb_id, "media": kind, "collection": collection, "keywords": keywords},
        backdrops: {"movie_id": tmdb_id, "title": name, "backdrop_url": backdrop_of(payload)},
    }
    if kind == "movie":
        cast, crew = credits_of(payload.get("credits") or {})
        credits_path = resolve_project_path(load_dataset_config()["movies"]["credits_path"])
        rows[credits_path] = {"movie_id": tmdb_id, "title": name, "cast": cast, "crew": crew}
        rows[builder.CERTIFICATION_PATH] = {
            "movie_id": tmdb_id, "title": name, "certification": _pick_certification(ratings.get("results") or []),
        }
    # Last: a title with a row here has all the others (see fetch_details).
    rows[builder.AGE_RATINGS_PATH] = {"content_type": kind, "tmdb_id": tmdb_id, "title": name, "ratings": ratings_of(kind, ratings)}
    return rows


def fetch_details(session: requests.Session, key: str, kind: str, titles: pd.DataFrame, at_a_time: int = 1000) -> pd.DataFrame:
    """Put these titles' details on file, and return the titles that have them.

    A part at a time, so that a run which stops loses little: the next one goes on from there.
    """
    on_file: set[str] = set()
    if builder.AGE_RATINGS_PATH.exists():
        rated = pd.read_csv(builder.AGE_RATINGS_PATH, dtype=str, keep_default_na=False)
        on_file = set(rated.loc[rated["content_type"].eq(kind), "tmdb_id"])

    def details(title: dict) -> dict[Path, dict] | None:
        payload = details_of(session, key, kind, title["id"])
        return None if payload is None else detail_rows(kind, title, payload)

    waiting = titles[~titles["id"].isin(on_file)].to_dict("records")
    for start in range(0, len(waiting), at_a_time):
        part = waiting[start:start + at_a_time]
        with ThreadPoolExecutor(AT_ONCE) as pool:
            answers = list(pool.map(details, part))
        files: dict[Path, list[dict]] = {}
        for rows in filter(None, answers):
            for path, row in rows.items():
                files.setdefault(path, []).append(row)
        for path, rows in files.items():
            append_rows(path, rows)
        on_file |= {title["id"] for title, rows in zip(part, answers) if rows}
        if len(waiting) > at_a_time:
            print(f"    details of {start + len(part):,} of {len(waiting):,} {kind}s", flush=True)
    answered = titles["id"].isin(on_file)
    if not answered.all():
        print(f"{int((~answered).sum())} {kind}s did not answer; the next run tries them again")
    return titles[answered]


def fill_languages(session: requests.Session, key: str, kind: str) -> int:
    """Ask TMDb for the language of the titles on file without one. Returns how many it knew."""
    path = resolve_project_path(load_dataset_config()[DATASETS[kind]]["path"])
    titles = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "original_language" not in titles:
        titles["original_language"] = titles["original_title"] = ""

    def ask(tmdb_id: str) -> tuple[str, str]:
        found = details_of(session, key, kind, tmdb_id) or {}
        return str(found.get("original_language") or ""), str(found.get("original_title") or found.get("original_name") or "")

    unknown = titles.index[titles["original_language"].eq("")]
    if len(unknown):
        with ThreadPoolExecutor(AT_ONCE) as pool:
            titles.loc[unknown, ["original_language", "original_title"]] = list(pool.map(ask, titles.loc[unknown, "id"]))
        replace_csv(titles, path)
    return int(titles.loc[unknown, "original_language"].ne("").sum())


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
        # A column the file did not have yet is empty in its older rows.
        fresh = pd.concat([kept, fresh], ignore_index=True).fillna("").drop_duplicates(subset=key, keep="last")
    replace_csv(fresh, path)


def catalog_rows(kind: str, titles: pd.DataFrame) -> pd.DataFrame:
    """These titles as catalogue rows, by the steps of ``build_content_catalog``."""
    raw = pd.read_csv(io.StringIO(titles.to_csv(index=False)))
    rows = NORMALIZERS[kind](raw, load_dataset_config()[DATASETS[kind]])
    rows = builder.apply_age_ratings(builder.apply_certification_ratings(rows[CONTENT_COLUMNS]))
    rows = builder.apply_languages(builder.apply_backdrops(annotate_audience(rows)))
    return rows[CATALOG_COLUMNS].reset_index(drop=True)


def with_live_numbers(catalog: pd.DataFrame, found: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    """The catalogue with today's popularity and rating on the titles it has."""
    out = catalog.copy()
    changed = pd.Series(False, index=out.index)
    for kind, titles in found.items():
        of_kind = out["content_type"].eq(kind)
        for theirs, ours in LIVE_COLUMNS[kind].items():
            if theirs not in titles:
                continue
            now = out.loc[of_kind, "source_id"].map(dict(zip(titles[ID_COLUMNS[kind]], titles[theirs])))
            now = now[now.notna() & now.ne("")]
            changed.loc[now.index] |= out.loc[now.index, ours].ne(now)
            out.loc[now.index, ours] = now
    return out, int(changed.sum())


def with_new_names(catalog: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """The catalogue with the books whose file names them differently now, and where those are."""
    out = catalog.copy()
    changed: list[int] = []
    for kind in ("book", "finance"):
        source = load_dataset_config()[DATASETS[kind]]["source"]
        held = out.index[out["content_type"].eq(kind) & out["source"].eq(source)]
        books = titles_on_file(kind) if len(held) else pd.DataFrame()
        if books.empty:
            continue
        rows = catalog_rows(kind, books[books["book_id"].isin(set(out.loc[held, "source_id"]))])
        rows = as_text(rows).set_index("global_id", drop=False)
        ids = out.loc[held, "global_id"]
        ids = ids[ids.isin(rows.index)]
        differ = ids[rows.loc[ids, "text_hash"].to_numpy() != out.loc[ids.index, "text_hash"].to_numpy()]
        out.loc[differ.index, CATALOG_COLUMNS] = rows.loc[differ, CATALOG_COLUMNS].to_numpy()
        changed += differ.index.tolist()
    return out, changed


def with_explicit_songs(catalog: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """The catalogue with the songs now known to be explicit marked for adults, and where those are."""
    rows = catalog.index[catalog["content_type"].eq("music") & catalog["source_id"].isin(builder.explicit_songs())
                         & ~catalog["maturity"].isin(["adult", "restricted"])]
    out = catalog.copy()
    marked = annotate_audience(out.loc[rows, CONTENT_COLUMNS].assign(maturity="adult"))
    columns = [column for column in marked if column not in CONTENT_COLUMNS or column == "maturity"]
    out.loc[rows, columns] = as_text(marked)[columns].to_numpy()
    return out, rows.tolist()


def add_vectors(catalog: pd.DataFrame, new: pd.DataFrame, changed: Sequence[int] = ()) -> None:
    """Embed the new rows and put them after the catalogue's, in the item and the synopsis vectors.

    ``changed`` are the catalogue's own rows whose text is another one now. Whatever stands past
    the catalogue's rows was left by a run that stopped half-way, and is dropped.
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
    if changed:
        vectors = np.array(vectors)
        vectors[list(changed)] = encode(catalog.loc[changed, "embedding_text"].tolist())
        index.loc[list(changed), "text_hash"] = catalog.loc[list(changed), "text_hash"]
    item_vectors = np.vstack([vectors, encode(new["embedding_text"].tolist())]) if len(new) else vectors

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


def catch_up_store(changed: Iterable[int] = ()) -> str:
    """Give the Qdrant collection the rows it lacks, and the changed ones. New rows go last, so its size says which."""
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
        catalog = pd.read_csv(CATALOG_PATH, low_memory=False, dtype={"source_id": str})
        wanted = [*(row for row in changed if row < stored), *range(stored, len(catalog))]
        vectors = np.load(NPY_PATH, mmap_mode="r")
        for start in range(0, len(wanted), 256):
            part = catalog.iloc[wanted[start:start + 256]]
            client.upsert(settings.qdrant_collection, points=[
                point_of(row, np.asarray(vectors[position])) for position, row in part.iterrows()
            ])
        return f"{max(0, len(catalog) - stored):,} points added"
    finally:
        client.close()


def show_what_is_new(kind: str, found: pd.DataFrame, new: pd.DataFrame) -> None:
    print(f"{kind}: {len(found):,} found, {len(new):,} new")
    name, note = {"music": ("track_name", "track_artist"), "book": ("title", "authors")}.get(kind, ("title", "release_date"))
    for title in new.head(8).to_dict("records"):
        print(f"    {title[name]}  ({title[note]})")
    # The language column of a book lists its editions.
    languages = new.get("language" if kind == "music" else "original_language", pd.Series(dtype=str))
    if languages.nunique() > 1:
        counts = languages.map(lambda code: language_name(code) or "unknown").value_counts()
        print("    " + ", ".join(f"{language} {count:,}" for language, count in counts.head(40).items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=400, help="how far back to look (default 400)")
    parser.add_argument("--min-votes", type=int, default=25, help="the fewest votes in the catalogue today (default 25)")
    parser.add_argument("--every-language", action="store_true", help="all years and languages instead of the last --days")
    parser.add_argument("--only", nargs="+", choices=list(ID_COLUMNS), default=list(ID_COLUMNS), metavar="KIND",
                        help=f"these kinds alone: {', '.join(ID_COLUMNS)}")
    parser.add_argument("--limit", type=int, default=0, help="add at most this many of each kind, best known first")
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
    screen = [kind for kind in KINDS if kind in args.only]
    try:
        found = {kind: titles_in_every_language(session, key, kind) if args.every_language
                 else recent_titles(session, key, kind, since, args.min_votes) for kind in screen}
    except requests.RequestException:
        # Without its cause: that names the address asked, and the key is in it.
        raise SystemExit("TMDb did not answer. Nothing was changed.") from None
    found.update({kind: titles_on_file(kind) for kind in args.only if kind not in KINDS})

    new = {}
    for kind, titles in found.items():
        have = set(catalog.loc[catalog["content_type"].eq(kind), "source_id"])
        fresh = titles[~titles[ID_COLUMNS[kind]].isin(have)]
        if len(fresh):
            known = pd.to_numeric(fresh[KNOWN_BY[kind]], errors="coerce")
            fresh = fresh.loc[known.sort_values(ascending=False, kind="stable").index]
        new[kind] = fresh.head(args.limit) if args.limit else fresh
        show_what_is_new(kind, titles, new[kind])
    if not args.apply:
        print("\nNothing written. Add --apply to add them.")
        return

    for kind in screen:
        new[kind] = fetch_details(session, key, kind, new[kind])
        wanted = set(catalog.loc[catalog["content_type"].eq(kind), "source_id"]) | set(new[kind]["id"])
        on_file = resolve_project_path(load_dataset_config()[DATASETS[kind]]["path"])
        append_rows(on_file, found[kind][found[kind]["id"].isin(wanted)].to_dict("records"))
        if args.every_language:
            print(f"Languages: {fill_languages(session, key, kind):,} more {kind}s asked for by number")

    catalog, refreshed = with_live_numbers(catalog, found)
    catalog = as_text(builder.apply_languages(catalog)[CATALOG_COLUMNS])
    catalog, renamed = with_new_names(catalog) if "book" in args.only else (catalog, [])
    catalog, explicit = with_explicit_songs(catalog) if "music" in args.only else (catalog, [])
    changed = renamed + explicit
    added = [catalog_rows(kind, titles) for kind, titles in new.items() if len(titles)]
    if added or changed:
        fresh = pd.concat(added, ignore_index=True) if added else catalog.head(0)
        # First of the lasting changes, and it only adds. With MySQL down the run ends here,
        # the catalogue still lacks these titles, and the next run finds them again.
        from backend.mysql_store import MySQLStore

        store = MySQLStore()
        for rows in (as_typed(catalog.loc[changed]), fresh):
            print(f"MySQL: {store.add_content(rows) if len(rows) else 0:,} titles", flush=True)
        fresh = as_text(fresh)
        add_vectors(catalog, fresh, changed)
        catalog = pd.concat([catalog, fresh], ignore_index=True)
    replace_csv(catalog, CATALOG_PATH, newline="\r\n")
    print(f"Catalogue: {sum(map(len, added)):,} added, {len(renamed):,} renamed, {len(explicit):,} marked explicit, {refreshed:,} with new numbers, "
          f"{len(catalog):,} in all", flush=True)
    print(f"Qdrant: {catch_up_store(changed)}", flush=True)

    if any(len(new.get(kind, ())) for kind in KINDS):
        # Which stories the new titles belong to. The old links stay if Wikidata is busy.
        try:
            fetch_wikidata_franchises.refresh()
        except (SystemExit, requests.RequestException, KeyError, ValueError):
            print("Wikidata did not answer; franchise links stay as they were")
    print(f"Done in {time.perf_counter() - started:.0f} s. Restart the backend to use the new titles.")


if __name__ == "__main__":
    main()
