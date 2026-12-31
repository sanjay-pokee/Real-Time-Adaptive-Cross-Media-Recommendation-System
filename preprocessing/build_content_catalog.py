"""Build the unified content_catalog.csv from all registered datasets.

Usage:
    python -m preprocessing.build_content_catalog
"""

from pathlib import Path

import pandas as pd

try:
    from .age_ratings import maturity_from_ratings
    from .audience_tagging import annotate_audience, maturity_for_row
    from .cleaners import (
        clean_release_date, clean_text, join_non_empty, make_text_hash, parse_name_list,
    )
    from .content_schema import CATALOG_COLUMNS, CONTENT_COLUMNS, make_global_id
    from .loaders import DEFAULT_CONFIG_PATH, load_dataset_config, resolve_project_path
except ImportError:
    from age_ratings import maturity_from_ratings
    from audience_tagging import annotate_audience, maturity_for_row
    from cleaners import (
        clean_release_date, clean_text, join_non_empty, make_text_hash, parse_name_list,
    )
    from content_schema import CATALOG_COLUMNS, CONTENT_COLUMNS, make_global_id
    from loaders import DEFAULT_CONFIG_PATH, load_dataset_config, resolve_project_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "content_catalog.csv"
# Written by scripts.backfill_cover_art for the datasets that ship no artwork.
COVER_ART_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "cover_art_cache.csv"
# Written by scripts.fetch_tmdb_certifications: the real US rating per movie.
CERTIFICATION_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_certifications.csv"
# Written by scripts.fetch_tmdb_age_ratings: every board's rating, for all shows
# and for the films without a usable US one.
AGE_RATINGS_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_age_ratings.csv"
# Written by scripts.fetch_tmdb_backdrops: the wide 16:9 still per movie, and per show with --shows.
BACKDROP_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_backdrops.csv"
SHOW_BACKDROP_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_show_backdrops.csv"
# Written by scripts.fetch_tmdb_franchises: the collection ("The Avengers
# Collection") and keywords ("superhero", "based on comic") per title.
#
# These are appended to `categories`, which is what backend/qdrant_recommender
# indexes in its keyword haystack - title plus categories, nothing else. Put
# anywhere but there and a franchise name is invisible to lexical search, which
# is the whole point: "avengers" matched only titles containing the word, so
# Iron Man and Black Panther sat in the catalogue unreachable.
FRANCHISE_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_franchises.csv"
# Genres first, then the collection, then keywords. The frontend renders the
# leading few as chips, so the order decides what a card shows.
FRANCHISE_KEYWORD_CAP = 8

# Board ratings mapped onto the maturity levels in config/domains.yaml.
#
# "NR" and "UNRATED" are deliberately absent. They assert that no board rated
# the title, which is not a statement that it is harmless - mapping them to
# anything permissive would reintroduce exactly the hole this table closes. They
# fall through to the keyword heuristic, which for movies may now only restrict.
CERTIFICATION_MATURITY = {
    "G": "all_ages",
    "TV-Y": "all_ages",
    "TV-G": "all_ages",
    "PG": "child",
    "TV-Y7": "child",
    "TV-PG": "child",
    "PG-13": "teen",
    "TV-14": "teen",
    "R": "adult",
    "TV-MA": "adult",
    "NC-17": "restricted",
    "X": "restricted",
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_content_catalog(config_path: Path = DEFAULT_CONFIG_PATH) -> pd.DataFrame:
    """Load, normalize, and concatenate all registered datasets into one catalog."""
    dataset_config = load_dataset_config(config_path)

    if not dataset_config:
        raise ValueError("No datasets are registered in the dataset config.")

    catalog_parts = [
        normalize_dataset(dataset_name, config)
        for dataset_name, config in dataset_config.items()
    ]

    catalog = pd.concat(catalog_parts, ignore_index=True)

    # Final dedup and quality filters on the combined catalog.
    catalog = catalog.drop_duplicates(subset=["global_id"])
    catalog = catalog[catalog["title"].str.strip() != ""]
    catalog = catalog[catalog["embedding_text"].str.strip() != ""]

    # Fill cover art for the datasets that ship none of their own, from the
    # cache scripts.backfill_cover_art builds. Applied here rather than in a
    # normalizer because the cache is keyed by global_id, which only exists
    # once a row has been normalized.
    catalog = apply_cover_art_cache(catalog)

    # Attach real board ratings before the heuristic runs. annotate_audience
    # preserves a maturity value that is already set and only fills the gaps, so
    # a rated title keeps its rating and an unrated one falls back to keywords.
    catalog = apply_certification_ratings(catalog[CONTENT_COLUMNS])
    catalog = apply_age_ratings(catalog)

    # Derive the audience metadata the constraint layer filters on. Runs once
    # on the combined catalog so every dataset is tagged by the same rules.
    catalog = annotate_audience(catalog)

    # Wide artwork for the detail view and the languages, after the audience pass
    # so the column order matches CATALOG_COLUMNS.
    catalog = apply_languages(apply_backdrops(catalog))
    return catalog[CATALOG_COLUMNS].reset_index(drop=True)


def _optional_column(dataset: dict, name: str) -> dict[str, str]:
    """{id: value} of a column only some datasets have, {} for the others.

    ``name`` is its key in config/datasets.yaml ("language_column"). The values are in the
    dataset's own file, or in the one named as ``details_path`` where that ships without them.
    """
    path = resolve_project_path(dataset.get("details_path") or dataset["path"])
    if not dataset.get(name) or not path.exists():
        return {}
    wanted = {dataset["id_column"], dataset[name]}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=lambda column: column in wanted)
    if len(frame.columns) < len(wanted):
        return {}  # written before the column existed
    return dict(zip(frame[dataset["id_column"]].str.strip(), frame[dataset[name]].str.strip()))


def apply_languages(catalog: pd.DataFrame) -> pd.DataFrame:
    """Add ``language`` and ``original_title``: what a title was made in, and what it is called there.

    TMDb and Apple's charts say so themselves. For books and the two older song lists it is
    worked out by the script that writes their ``details_path``. Products have neither.
    """
    catalog = catalog.copy()
    catalog["language"] = catalog["original_title"] = ""
    ids = catalog["source_id"].astype(str).str.strip()
    for dataset in load_dataset_config().values():
        languages = _optional_column(dataset, "language_column")
        rows = catalog["source"].eq(dataset["source"])
        if not languages or not rows.any():
            continue
        # "xx" is TMDb's "no language": a film without words.
        catalog.loc[rows, "language"] = ids[rows].map(languages).fillna("").replace("xx", "")
        originals = ids[rows].map(_optional_column(dataset, "original_title_column")).fillna("")
        catalog.loc[rows, "original_title"] = originals.where(originals.ne(catalog.loc[rows, "title"]), "")
        print(f"  Languages: {int(catalog.loc[rows, 'language'].ne('').sum()):,} of {int(rows.sum()):,} "
              f"from {dataset['source']} have one")
    return catalog


def apply_backdrops(catalog: pd.DataFrame) -> pd.DataFrame:
    """Add ``backdrop_url`` from the fetched TMDb stills.

    Matched on ``source_id`` within the movie and show content types, the same
    way the certifications are: each cache is keyed by TMDb id, and a film and a
    show can share a number. Every other content type gets an empty string - Amazon, Google Books and Spotify ship no landscape
    artwork, and inventing one by stretching the cover would look worse than the
    gradient the UI already falls back to.

    A missing cache is not an error; the detail view simply keeps using the
    portrait cover. The count is printed so an absent file shows up in the build
    log rather than as a silently plain UI.
    """
    catalog = catalog.copy()
    catalog["backdrop_url"] = ""

    kinds = catalog["content_type"].astype(str).str.strip().str.lower()
    ids = catalog["source_id"].astype(str).str.strip()
    for kind, path, flag in (("movie", BACKDROP_PATH, ""), ("show", SHOW_BACKDROP_PATH, " --shows")):
        if not path.exists():
            print(f"  [WARNING] No backdrop file at {path.name}; {kind} detail views fall back to the "
                  f"portrait cover. Run: python -m scripts.fetch_tmdb_backdrops{flag}")
            continue
        # dtype=str for the id, for the same reason as the certification join: an
        # int64 column stringifies to "100" but one missing value makes it float64
        # and the same id becomes "100.0", matching no source_id and failing silently.
        frame = pd.read_csv(path, dtype={"movie_id": str}).dropna(subset=["backdrop_url"])
        lookup = dict(zip(frame["movie_id"].str.strip(), frame["backdrop_url"].astype(str).str.strip()))
        of_kind = kinds.eq(kind)
        catalog.loc[of_kind, "backdrop_url"] = ids[of_kind].map(lookup).fillna("")
        print(f"  Backdrops: {int(catalog.loc[of_kind, 'backdrop_url'].ne('').sum()):,} of "
              f"{int(of_kind.sum()):,} {kind}s have one")
    return catalog


def apply_certification_ratings(catalog: pd.DataFrame) -> pd.DataFrame:
    """Set ``maturity`` from the fetched US content rating, where there is one.

    Only movies carry a certification file today, and the cache is keyed by TMDb
    id, so rows are matched on ``source_id`` within the movie content type. A
    title TMDb has no US rating for - or one rated NR/Unrated, which says a board
    did not rate it rather than that it is harmless - is left empty for
    :func:`annotate_audience` to fall back on.

    Missing cache is not an error: the build still works, movies just revert to
    the heuristic. The count is printed so a silently absent file is visible in
    the build log rather than discovered by a reviewer.
    """
    catalog = catalog.copy()
    if "maturity" not in catalog.columns:
        catalog["maturity"] = ""

    if not CERTIFICATION_PATH.exists():
        print(f"  [WARNING] No certification file at {CERTIFICATION_PATH.name}; "
              "movie maturity falls back to category keywords. "
              "Run: python -m scripts.fetch_tmdb_certifications")
        return catalog

    # dtype=str on the id: inferred as int64 it stringifies back to "100", but a
    # single missing value makes the column float64 and the same id becomes
    # "100.0", which matches no catalogue source_id. That failure is silent - every
    # movie simply reverts to the heuristic - so the id is read as text outright.
    frame = pd.read_csv(CERTIFICATION_PATH, dtype={"movie_id": str})
    lookup = {
        str(row.movie_id).strip(): CERTIFICATION_MATURITY.get(
            str(row.certification).strip().upper(), ""
        )
        for row in frame.itertuples(index=False)
        if not pd.isna(row.certification)
    }
    if not lookup:
        return catalog

    is_movie = catalog["content_type"].astype(str).str.strip().str.lower().eq("movie")
    existing = catalog["maturity"].fillna("").astype(str)
    resolved = [
        lookup.get(str(source_id).strip(), "") if movie else ""
        for movie, source_id in zip(is_movie, catalog["source_id"])
    ]
    catalog["maturity"] = [
        was if was.strip() else now
        for was, now in zip(existing, resolved)
    ]

    rated = sum(1 for value in resolved if value)
    unrated = int(is_movie.sum()) - rated
    print(f"  Certifications: {rated:,} movies rated by a board, "
          f"{unrated:,} fall back to keywords")
    return catalog


def explicit_songs() -> set[str]:
    """The ids of the songs that their store marks as explicit."""
    return {song for dataset in load_dataset_config().values()
            for song, mark in _optional_column(dataset, "explicit_column").items() if mark}


def apply_age_ratings(catalog: pd.DataFrame) -> pd.DataFrame:
    """Set ``maturity`` of films and shows the US rating left open, from the other boards'.

    Without this every show sat at the `teen` default, Game of Thrones and Spartacus
    included, and so did each film released unrated in the US. A title whose own tags are
    pornographic keeps the level those give it. A song its store marks as explicit is adult.
    """
    catalog = catalog.copy()
    if "maturity" not in catalog.columns:
        catalog["maturity"] = ""
    songs = catalog["content_type"].eq("music") & catalog["maturity"].fillna("").eq("")
    catalog.loc[songs & catalog["source_id"].astype(str).str.strip().isin(explicit_songs()), "maturity"] = "adult"
    if not AGE_RATINGS_PATH.exists():
        print(f"  [WARNING] No {AGE_RATINGS_PATH.name}; shows and US-unrated films fall back "
              "to category keywords. Run: python -m scripts.fetch_tmdb_age_ratings")
        return catalog

    # Ids as text, for the same reason as the certification join.
    frame = pd.read_csv(AGE_RATINGS_PATH, dtype=str).fillna("")
    lookup = {
        (kind, tmdb_id): maturity_from_ratings(kind, ratings)
        for kind, tmdb_id, ratings in zip(frame["content_type"], frame["tmdb_id"], frame["ratings"])
    }
    kinds = catalog["content_type"].astype(str).str.strip().str.lower()
    existing = catalog["maturity"].fillna("").astype(str)
    levels = []
    for was, kind, source_id, tags, title in zip(
        existing, kinds, catalog["source_id"], catalog["categories"], catalog["title"]
    ):
        level = was if was.strip() else lookup.get((kind, str(source_id).strip()), "")
        if level and not was.strip() and maturity_for_row(kind, f"{tags} {title}") == "restricted":
            level = ""
        levels.append(level)
    catalog["maturity"] = levels
    for kind in ("movie", "show"):
        of_kind = kinds.eq(kind)
        still_open = int((of_kind & catalog["maturity"].eq("")).sum())
        print(f"  Age ratings: {still_open:,} of {int(of_kind.sum()):,} {kind}s have no usable rating")
    return catalog


def apply_cover_art_cache(catalog: pd.DataFrame) -> pd.DataFrame:
    """Fill empty image_url values from the backfill cache, if there is one.

    Only fills blanks: a URL that came from the source dataset is authoritative
    and is never overwritten by a looked-up one. Missing cache is not an error -
    the frontend falls back to a generated gradient.
    """
    if not COVER_ART_CACHE_PATH.exists():
        return catalog

    # As text: an empty answer read as a number would become the word "nan".
    cache = pd.read_csv(COVER_ART_CACHE_PATH, dtype=str, keep_default_na=False)
    lookup = {
        str(row.global_id): str(row.image_url or "")
        for row in cache.itertuples(index=False)
    }
    if not lookup:
        return catalog

    current = catalog["image_url"].fillna("").astype(str)
    filled = [
        existing if existing.strip() else lookup.get(str(global_id), "")
        for global_id, existing in zip(catalog["global_id"], current)
    ]
    catalog = catalog.copy()
    catalog["image_url"] = filled

    added = sum(
        1 for before, after in zip(current, filled)
        if not before.strip() and after.strip()
    )
    print(f"  Cover art: filled {added:,} rows from {COVER_ART_CACHE_PATH.name}")
    return catalog


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def normalize_dataset(dataset_name: str, dataset_config: dict) -> pd.DataFrame:
    dataset_path = resolve_project_path(dataset_config["path"])
    raw_df = pd.read_csv(dataset_path)

    # A dataset may name its normalizer explicitly, which lets several verticals
    # share one. Every Amazon category ships the same metadata schema, so health
    # and industrial both use "amazon_meta" and adding a further vertical stays a
    # config change. Falls back to the dataset name for the original three.
    normalizer = dataset_config.get("normalizer", dataset_name)

    if normalizer == "movies":
        return normalize_movies(raw_df, dataset_config)

    if normalizer == "books":
        return normalize_books(raw_df, dataset_config)

    if normalizer == "music":
        return normalize_music(raw_df, dataset_config)

    if normalizer == "amazon_meta":
        return normalize_amazon_meta(raw_df, dataset_config)

    raise ValueError(f"No normalizer found for dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Per-media normalizers
# ---------------------------------------------------------------------------

def _load_franchises(media: str, id_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(collection, keywords) aligned to id_series, blank where unavailable.

    Keyed by (media, id) because a film and a show can share a TMDb id - they
    live in separate id spaces - and joining on the id alone would cross them.
    """
    blank = pd.Series([""] * len(id_series), dtype=str).reset_index(drop=True)
    if not FRANCHISE_PATH.exists():
        return blank, blank

    frame = pd.read_csv(FRANCHISE_PATH, dtype=str, keep_default_na=False)
    frame = frame[frame["media"] == media]
    if frame.empty:
        return blank, blank

    collections = dict(zip(frame["media_id"], frame["collection"]))
    keywords = dict(zip(frame["media_id"], frame["keywords"]))
    ids = id_series.fillna("").astype(str).reset_index(drop=True)
    return (
        ids.map(collections).fillna(""),
        ids.map(keywords).fillna(""),
    )


def normalize_movies(raw_df: pd.DataFrame, dataset_config: dict) -> pd.DataFrame:
    df = pd.DataFrame()

    source = dataset_config["source"]
    content_type = dataset_config["content_type"]

    source_id = raw_df[dataset_config["id_column"]].fillna("").astype(str)
    df["source_id"] = source_id
    df["source"] = source
    df["content_type"] = content_type
    df["global_id"] = source_id.apply(
        lambda sid: make_global_id(content_type, source, sid)
    )

    df["title"] = raw_df[dataset_config["title_column"]].apply(clean_text)
    df["description"] = raw_df[dataset_config["description_column"]].apply(clean_text)

    genres = raw_df["genres"].apply(lambda v: ", ".join(parse_name_list(v)))
    # Optional: the Kaggle export carried a keywords column, the live TMDb
    # fetch does not (/discover omits them, and a per-title lookup would be
    # another 22k calls for a field that only enriches metadata_text and never
    # reaches embedding_text). Absent it, the rest of the row is unaffected.
    keywords = raw_df.get(
        "keywords", pd.Series("", index=raw_df.index)
    ).apply(lambda v: ", ".join(parse_name_list(v)))

    # Franchise and keyword metadata, appended to `categories` because that is
    # what the lexical keyword haystack indexes. Before this, "avengers" could
    # only reach titles with the word in them; Iron Man and Black Panther were
    # in the catalogue and unreachable.
    collection_series, keyword_series = _load_franchises(
        content_type, raw_df[dataset_config["id_column"]]
    )
    franchise_tags = [
        join_non_empty(
            [collection] + [
                term for term in str(tags).split(", ")[:FRANCHISE_KEYWORD_CAP] if term
            ],
            separator=", ",
        )
        for collection, tags in zip(collection_series, keyword_series)
    ]
    df["categories"] = [
        join_non_empty([genre_text, tags], separator=", ")
        for genre_text, tags in zip(genres, franchise_tags)
    ]
    df["release_date"] = raw_df[dataset_config["release_date_column"]].apply(clean_release_date)
    df["popularity"] = raw_df[dataset_config["popularity_column"]]
    df["rating"] = raw_df[dataset_config["rating_column"]]

    # --- Load and merge credits (cast + director) ---
    top_n = int(dataset_config.get("credits_top_cast", 5))
    cast_series, director_series = _load_credits(
        dataset_config, raw_df[dataset_config["id_column"]], top_n
    )
    df["creators"] = [
        join_non_empty(vals, separator=", ")
        for vals in zip(director_series, cast_series)
    ]

    # metadata_text — richest text (includes keywords, cast, director)
    df["metadata_text"] = [
        join_non_empty(vals)
        for vals in zip(df["title"], genres, keywords, df["description"], df["creators"])
    ]

    # embedding_text — semantic text for the model (title + categories +
    # description + director + top cast). Uses `categories` rather than the raw
    # genres so the franchise and keyword tags reach the vector too: lexical
    # match alone would find "The Avengers Collection" only on an exact word,
    # while the embedding lets "marvel superhero team" land near it.
    df["embedding_text"] = [
        join_non_empty(vals)
        for vals in zip(df["title"], df["categories"], df["description"], df["creators"])
    ]

    # The Kaggle 5000-movie export has only a homepage column, but the live
    # TMDb fetch (scripts.fetch_tmdb_movies) supplies poster_url. Read it when
    # present so either source works; blank falls back to the generated
    # gradient, and scripts.backfill_cover_art can still fill blanks after.
    df["image_url"] = raw_df.get(
        "poster_url", pd.Series("", index=raw_df.index)
    ).fillna("").astype(str)
    df["text_hash"] = df["embedding_text"].apply(make_text_hash)

    df = _filter_rows(df, content_type, source)
    return df[CONTENT_COLUMNS]


def normalize_books(raw_df: pd.DataFrame, dataset_config: dict) -> pd.DataFrame:
    df = pd.DataFrame()

    source = dataset_config["source"]
    content_type = dataset_config["content_type"]

    source_id = raw_df[dataset_config["id_column"]].fillna("").astype(str)
    df["source_id"] = source_id
    df["source"] = source
    df["content_type"] = content_type
    df["global_id"] = source_id.apply(
        lambda sid: make_global_id(content_type, source, sid)
    )

    df["title"] = raw_df[dataset_config["title_column"]].apply(clean_text)
    df["description"] = raw_df[dataset_config["description_column"]].apply(clean_text)

    categories = raw_df["categories"].apply(clean_text)
    search_category = raw_df["search_category"].apply(clean_text)
    subtitle = raw_df["subtitle"].apply(clean_text)

    df["categories"] = [
        join_non_empty(vals, separator=", ")
        for vals in zip(categories, search_category)
    ]
    df["creators"] = raw_df["authors"].apply(clean_text)
    # Google Books ships a real cover URL; 14,478 of 15,147 rows have one.
    df["image_url"] = raw_df.get(
        "thumbnail", pd.Series("", index=raw_df.index)
    ).fillna("").astype(str)
    df["release_date"] = raw_df[dataset_config["release_date_column"]].apply(clean_release_date)
    df["popularity"] = raw_df[dataset_config["popularity_column"]]
    df["rating"] = raw_df[dataset_config["rating_column"]]

    # metadata_text — subtitle included for internal richness
    df["metadata_text"] = [
        join_non_empty(vals)
        for vals in zip(
            df["title"], subtitle, df["creators"], df["categories"], df["description"]
        )
    ]

    # embedding_text — title + authors + categories + description
    df["embedding_text"] = [
        join_non_empty(vals)
        for vals in zip(
            df["title"], df["creators"], df["categories"], df["description"]
        )
    ]

    df["text_hash"] = df["embedding_text"].apply(make_text_hash)

    df = _filter_rows(df, content_type, source)
    return df[CONTENT_COLUMNS]


def normalize_music(raw_df: pd.DataFrame, dataset_config: dict) -> pd.DataFrame:
    df = pd.DataFrame()

    source = dataset_config["source"]
    content_type = dataset_config["content_type"]

    source_id = raw_df[dataset_config["id_column"]].fillna("").astype(str)
    df["source_id"] = source_id
    df["source"] = source
    df["content_type"] = content_type
    df["global_id"] = source_id.apply(
        lambda sid: make_global_id(content_type, source, sid)
    )

    df["title"] = raw_df[dataset_config["title_column"]].apply(clean_text)
    # The film a song is from is the one thing known about what it belongs to.
    films = raw_df.get("film", pd.Series("", index=raw_df.index)).apply(clean_text)
    df["description"] = [f'From the soundtrack of "{film}".' if film else "" for film in films]

    playlist_genre = raw_df["playlist_genre"].apply(clean_text)
    playlist_subgenre = raw_df["playlist_subgenre"].apply(clean_text)
    album_name = raw_df["track_album_name"].apply(clean_text)

    df["categories"] = [
        join_non_empty(vals, separator=", ")
        for vals in zip(playlist_genre, playlist_subgenre)
    ]
    df["creators"] = raw_df["track_artist"].apply(clean_text)
    df["release_date"] = raw_df[dataset_config["release_date_column"]].apply(clean_release_date)
    df["popularity"] = raw_df[dataset_config["popularity_column"]]
    df["rating"] = ""

    # metadata_text — album name included for internal richness
    df["metadata_text"] = [
        join_non_empty(vals)
        for vals in zip(
            df["title"], df["creators"], album_name, playlist_genre, playlist_subgenre
        )
    ]

    # embedding_text — title + artist + genre + subgenre + film
    df["embedding_text"] = [
        join_non_empty(vals)
        for vals in zip(df["title"], df["creators"], playlist_genre, playlist_subgenre, df["description"])
    ]

    # The Spotify export and Last.fm carry no artwork; Apple's charts do.
    df["image_url"] = raw_df.get("image_url", pd.Series("", index=raw_df.index)).fillna("").astype(str)
    df["text_hash"] = df["embedding_text"].apply(make_text_hash)

    df = _filter_rows(df, content_type, source)
    return df[CONTENT_COLUMNS]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_amazon_meta(raw_df: pd.DataFrame, dataset_config: dict) -> pd.DataFrame:
    """Normalize an Amazon Reviews 2023 metadata export.

    Shared by every Amazon vertical, because the metadata schema is identical
    across categories: which vertical a file becomes is decided purely by
    ``content_type`` in config/datasets.yaml.
    """
    df = pd.DataFrame()

    source = dataset_config["source"]
    content_type = dataset_config["content_type"]

    source_id = raw_df[dataset_config["id_column"]].fillna("").astype(str)
    df["source_id"] = source_id
    df["source"] = source
    df["content_type"] = content_type
    df["global_id"] = source_id.apply(
        lambda sid: make_global_id(content_type, source, sid)
    )

    df["title"] = raw_df[dataset_config["title_column"]].apply(clean_text)
    df["description"] = raw_df[dataset_config["description_column"]].apply(clean_text)
    df["categories"] = raw_df["categories"].apply(clean_text)
    # "store" is the brand or manufacturer, the closest analogue a physical
    # product has to an author or an artist.
    df["creators"] = raw_df["store"].apply(clean_text)
    df["image_url"] = raw_df.get(
        "image_url", pd.Series("", index=raw_df.index)
    ).fillna("").astype(str)
    # Amazon item metadata carries no release date.
    df["release_date"] = None
    df["popularity"] = raw_df[dataset_config["popularity_column"]]
    df["rating"] = raw_df[dataset_config["rating_column"]]

    main_category = raw_df["main_category"].apply(clean_text)

    df["metadata_text"] = [
        join_non_empty(vals)
        for vals in zip(
            df["title"], df["creators"], main_category, df["categories"], df["description"]
        )
    ]
    df["embedding_text"] = [
        join_non_empty(vals)
        for vals in zip(
            df["title"], df["creators"], df["categories"], df["description"]
        )
    ]

    df["text_hash"] = df["embedding_text"].apply(make_text_hash)

    df = _filter_rows(df, content_type, source)
    return df[CONTENT_COLUMNS]


def _load_credits(
    dataset_config: dict,
    id_series: pd.Series,
    top_n: int,
) -> tuple[pd.Series, pd.Series]:
    """Load the credits CSV and return (cast_series, director_series) aligned to id_series.

    Each element is a comma-joined string of names (empty string when unavailable).
    """
    credits_path_str = dataset_config.get("credits_path", "")
    if not credits_path_str:
        empty = pd.Series([""] * len(id_series), dtype=str)
        return empty.reset_index(drop=True), empty.reset_index(drop=True)

    credits_path = resolve_project_path(credits_path_str)
    if not credits_path.exists():
        print(f"  [WARNING] Credits file not found: {credits_path}. Skipping.")
        empty = pd.Series([""] * len(id_series), dtype=str)
        return empty.reset_index(drop=True), empty.reset_index(drop=True)

    print(f"  Loading credits: {credits_path}")
    credits_df = pd.read_csv(credits_path)
    # Build lookup: movie_id → (cast_str, director_str)
    cast_map: dict[str, str] = {}
    director_map: dict[str, str] = {}
    for _, row in credits_df.iterrows():
        mid = str(row["movie_id"])
        cast_map[mid] = _parse_credits_cast(row.get("cast", ""), top_n)
        director_map[mid] = _parse_credits_director(row.get("crew", ""))

    id_strs = id_series.fillna("").astype(str)
    cast_series = id_strs.map(lambda mid: cast_map.get(mid, ""))
    director_series = id_strs.map(lambda mid: director_map.get(mid, ""))
    return cast_series.reset_index(drop=True), director_series.reset_index(drop=True)


def _parse_credits_cast(value: object, top_n: int) -> str:
    """Return a comma-joined string of the top-N cast names from the JSON blob."""
    names = parse_name_list(value)  # reuse existing AST parser
    return ", ".join(names[:top_n])


def _parse_credits_director(value: object) -> str:
    """Extract the first Director name from the crew JSON blob."""
    text = clean_text(value)
    if not text:
        return ""
    try:
        import ast as _ast
        crew = _ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return ""
    if not isinstance(crew, list):
        return ""
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            name = clean_text(member.get("name", ""))
            if name:
                return name
    return ""


def _filter_rows(df: pd.DataFrame, content_type: str, source: str) -> pd.DataFrame:
    """Drop rows with empty or malformed global_id, title, or embedding_text."""
    empty_global_id = f"{content_type}:{source}:"
    df = df[df["global_id"] != empty_global_id]
    df = df[df["title"].str.strip() != ""]
    df = df[df["embedding_text"].str.strip() != ""]
    df = df.drop_duplicates(subset=["global_id"])
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    catalog = build_content_catalog()
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(DEFAULT_OUTPUT_PATH, index=False)

    print("Content catalog built successfully.")
    print(f"  Rows    : {len(catalog)}")
    print(f"  Columns : {catalog.columns.tolist()}")
    print(f"  Output  : {DEFAULT_OUTPUT_PATH}")
    print("\nContent types:")
    print(catalog["content_type"].value_counts().to_string())
    print("\nSample global_ids:")
    for ctype in catalog["content_type"].unique():
        sample = catalog[catalog["content_type"] == ctype]["global_id"].iloc[0]
        print(f"  {sample}")


if __name__ == "__main__":
    main()
