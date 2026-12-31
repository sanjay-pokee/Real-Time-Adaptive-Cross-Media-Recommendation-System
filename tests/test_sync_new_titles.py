"""New films and shows join an existing catalogue without disturbing what is in it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from preprocessing import build_content_catalog as builder
from scripts import sync_new_titles as sync

FILM = {
    "belongs_to_collection": {"name": "Clay Collection"},
    "keywords": {"keywords": [{"name": "Shapeshifter"}, {"name": "based on comic"}]},
    "credits": {"cast": [{"name": "Lead Actor"}], "crew": [{"name": "The Director", "job": "Director"}]},
    "release_dates": {"results": [{"iso_3166_1": "US", "release_dates": [{"type": 3, "certification": "R"}]}]},
    "backdrop_path": "/wide.jpg",
}
SHOW = {
    "keywords": {"results": [{"name": "robot"}]},
    "content_ratings": {"results": [{"iso_3166_1": "US", "rating": "TV-MA"}]},
    "backdrop_path": None,
}


def _title(tmdb_id: str, name: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "id": tmdb_id, "title": name, "overview": "An actor finds that his body has turned into living clay.",
        "genres": "Horror, Thriller", "release_date": "2026-10-19", "popularity": "88.5",
        "vote_average": "7.1", "vote_count": "900", "poster_url": "https://image.tmdb.org/p.jpg",
    }])


@pytest.fixture()
def files(tmp_path, monkeypatch):
    """Every file the run writes, moved to an empty folder."""
    config = sync.load_dataset_config()
    config["movies"]["credits_path"] = str(tmp_path / "credits.csv")
    monkeypatch.setattr(sync, "load_dataset_config", lambda: config)
    for name in ("FRANCHISE_PATH", "AGE_RATINGS_PATH", "BACKDROP_PATH", "SHOW_BACKDROP_PATH", "CERTIFICATION_PATH"):
        monkeypatch.setattr(builder, name, tmp_path / f"{name}.csv")
    monkeypatch.setattr(sync, "NPY_PATH", tmp_path / "items.npy")
    monkeypatch.setattr(sync, "INDEX_PATH", tmp_path / "items.csv")
    monkeypatch.setattr(sync, "CATALOG_PATH", tmp_path / "catalog.csv")
    monkeypatch.setattr(sync, "get_settings", lambda: SimpleNamespace(
        embedding_model="m", plot_embeddings_path=tmp_path / "plots.npy", plot_embedding_index_path=tmp_path / "plots.csv",
        qdrant_path=str(tmp_path / "store"), qdrant_collection="c"))

    class Model:
        def __init__(self, name): ...
        def encode(self, texts, **_): return np.full((len(texts), 4), 9.0)

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", Model)
    return tmp_path


def _rows(kind: str, titles: pd.DataFrame, payload: dict) -> pd.DataFrame:
    for path, row in sync.detail_rows(kind, titles.iloc[0], payload).items():
        sync.append_rows(path, [row])
    return sync.catalog_rows(kind, titles)


def test_a_film_arrives_with_the_labels_a_full_build_gives(files):
    row = _rows("movie", _title("7", "Clayface"), FILM).iloc[0]
    assert row["global_id"] == "movie:tmdb_api:7"
    assert row["creators"] == "The Director, Lead Actor"
    assert "Clay Collection" in row["categories"] and "shapeshifter" in row["categories"]
    assert (row["maturity"], row["audience_min_age"]) == ("adult", 18)
    assert row["backdrop_url"].endswith("/wide.jpg")


def test_a_show_takes_its_age_from_its_own_boards(files):
    # A film with the same number, rated for everyone, must not lend it its rating.
    sync.append_rows(builder.CERTIFICATION_PATH, [{"movie_id": "7", "title": "Other", "certification": "G"}])
    row = _rows("show", _title("7", "Robots"), SHOW).iloc[0]
    assert row["global_id"] == "show:tmdb_tv_api:7"
    assert row["maturity"] == "adult"
    assert row["backdrop_url"] == ""


def test_a_dataset_file_keeps_one_row_per_title(files):
    path = files / "FRANCHISE_PATH.csv"
    old = {"media_id": "7", "media": "movie", "collection": "", "keywords": "NA"}
    sync.append_rows(path, [old, {**old, "media": "show"}])
    sync.append_rows(path, [{**old, "collection": "New"}])
    kept = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert sorted(zip(kept["media"], kept["collection"], kept["keywords"])) == [("movie", "New", "NA"), ("show", "", "NA")]


def test_recent_titles_get_todays_numbers_and_others_keep_theirs():
    catalog = pd.DataFrame({"content_type": ["movie", "show", "movie"], "source_id": ["7", "7", "8"],
                            "popularity": ["1", "2", "3"], "rating": ["5", "6", "7"]})
    live = pd.DataFrame({"id": ["7"], "popularity": ["99"], "vote_average": [""]})
    after, changed = sync.with_live_numbers(catalog, {"movie": live})
    assert after["popularity"].tolist() == ["99", "2", "3"]
    assert after["rating"].tolist() == ["5", "6", "7"]
    assert changed == 1


def _existing(files, extra: int) -> pd.DataFrame:
    """A two-title catalogue whose vector files also hold ``extra`` rows of a stopped run."""
    ids = [f"movie:tmdb_api:{n}" for n in range(1, 3 + extra)]
    np.save(files / "items.npy", np.arange(len(ids) * 4, dtype=np.float32).reshape(-1, 4))
    np.save(files / "plots.npy", np.arange(len(ids) * 4, dtype=np.float32).reshape(-1, 4))
    pd.DataFrame({column: ids if column == "global_id" else range(len(ids)) for column in sync.INDEX_COLUMNS}).to_csv(files / "items.csv", index=False)
    pd.DataFrame({"global_id": ids}).to_csv(files / "plots.csv", index=False)
    return pd.DataFrame({"global_id": ids[:2]})


@pytest.mark.parametrize("extra", [0, 1])
def test_vectors_stay_in_step_with_the_catalogue(files, extra):
    catalog = _existing(files, extra)
    new = sync.as_text(_rows("movie", _title("3", "Clayface"), FILM))
    sync.add_vectors(catalog, new)
    items, index = np.load(files / "items.npy"), pd.read_csv(files / "items.csv")
    assert index["global_id"].tolist() == [*catalog["global_id"], "movie:tmdb_api:3"]
    assert index["embedding_row"].tolist() == [0, 1, 2]
    assert items[:, 0].tolist() == [0, 4, 9]
    assert np.load(files / "plots.npy")[:, 0].tolist() == [0, 4, 9]
    assert pd.read_csv(files / "plots.csv")["global_id"].tolist() == index["global_id"].tolist()


def test_vectors_of_another_catalogue_are_refused(files):
    _existing(files, 0)
    with pytest.raises(SystemExit):
        sync.add_vectors(pd.DataFrame({"global_id": ["movie:tmdb_api:2", "movie:tmdb_api:1"]}), pd.DataFrame())


def test_the_store_gets_only_what_it_lacks(files, monkeypatch):
    from qdrant_client import QdrantClient, models

    rows = pd.concat([_rows("movie", _title(n, f"Film {n}"), FILM) for n in ("1", "2", "3")], ignore_index=True)
    rows.to_csv(files / "catalog.csv", index=False)
    np.save(files / "items.npy", np.eye(3, 4, dtype=np.float32))
    client = QdrantClient(path=str(files / "store"))
    client.create_collection("c", vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE))
    client.upsert("c", points=[models.PointStruct(id=1, vector=[1.0, 0, 0, 0], payload={"title": "Film 1"})])
    assert "locked" in sync.catch_up_store()
    client.close()

    assert sync.catch_up_store() == "2 points added"
    assert sync.catch_up_store() == "0 points added"
    client = QdrantClient(path=str(files / "store"))
    best = client.query_points("c", query=[0.0, 0, 1, 0], limit=1).points[0].payload
    client.close()
    assert (best["title"], best["source_id"], best["audience_min_age"]) == ("Film 3", "3", 18)


def test_a_stopped_download_of_details_goes_on_from_there(files, monkeypatch):
    titles = pd.concat([_title(str(n), f"Film {n}") for n in range(1, 6)], ignore_index=True)
    asked = []

    def details_of(session, key, kind, tmdb_id):
        asked.append(tmdb_id)
        return None if tmdb_id == "4" and len(asked) <= 5 else FILM

    monkeypatch.setattr(sync, "details_of", details_of)
    assert sync.fetch_details(None, "", "movie", titles, at_a_time=2)["id"].tolist() == ["1", "2", "3", "5"]
    assert sync.fetch_details(None, "", "movie", titles, at_a_time=2)["id"].tolist() == ["1", "2", "3", "4", "5"]
    assert sorted(asked) == ["1", "2", "3", "4", "4", "5"]
    assert len(pd.read_csv(builder.AGE_RATINGS_PATH)) == 5


def test_a_new_column_is_empty_in_the_rows_that_were_there(tmp_path):
    path = tmp_path / "titles.csv"
    pd.DataFrame({"id": ["1", "2"], "title": ["Old", "Older"]}).to_csv(path, index=False)
    sync.append_rows(path, [{"id": "2", "title": "Renamed", "original_language": "ta"}, {"id": "3", "title": "New", "original_language": "ko"}])
    assert pd.read_csv(path, dtype=str, keep_default_na=False).values.tolist() == [
        ["1", "Old", ""], ["2", "Renamed", "ta"], ["3", "New", "ko"]]


def test_a_book_that_got_its_english_title_keeps_its_place(monkeypatch):
    source = sync.load_dataset_config()[sync.DATASETS["book"]]["source"]
    columns = sync.CATALOG_COLUMNS
    blank = dict.fromkeys(columns, "") | {"content_type": "book", "source": source}
    rows = [blank | {"global_id": f"book:{n}", "source_id": n, "title": title, "text_hash": title} for n, title in (("1", "Sein und Zeit"), ("2", "Emma"))]
    catalog = pd.DataFrame([blank | {"global_id": "song", "content_type": "music", "source": "x"}, *rows], columns=columns)
    named = pd.DataFrame([rows[1], rows[0] | {"title": "Being and Time", "text_hash": "new"}], columns=columns)
    monkeypatch.setattr(sync, "titles_on_file", lambda kind: pd.DataFrame({"book_id": ["1", "2"]}) if kind == "book" else pd.DataFrame())
    monkeypatch.setattr(sync, "catalog_rows", lambda kind, books: named)
    out, changed = sync.with_new_names(catalog)
    assert out["title"].tolist() == ["", "Being and Time", "Emma"] and changed == [1]
    assert catalog["title"].tolist()[1] == "Sein und Zeit"


def test_a_song_found_to_be_explicit_is_for_adults(monkeypatch):
    blank = dict.fromkeys(sync.CATALOG_COLUMNS, "") | {"content_type": "music", "categories": "pop", "maturity": "teen", "audience_min_age": "13"}
    catalog = pd.DataFrame([blank | {"source_id": n, "title": f"Song {n}"} for n in ("1", "2", "3")], columns=sync.CATALOG_COLUMNS)
    catalog.loc[2, ["maturity", "audience_min_age"]] = ["adult", "18"]
    monkeypatch.setattr(builder, "explicit_songs", lambda: {"2", "3"})
    out, changed = sync.with_explicit_songs(catalog)
    assert changed == [1] and out["audience_min_age"].tolist() == ["13", "18", "18"] and out["title"].tolist() == ["Song 1", "Song 2", "Song 3"]
    assert (out.dtypes == object).all() and sync.with_explicit_songs(out)[1] == []


def test_an_unreachable_tmdb_ends_the_run_without_showing_the_key(files, monkeypatch, capsys):
    import requests

    def refuse(*_, **__):
        raise requests.ConnectionError("https://api.themoviedb.org/3/genre?api_key=SECRET")

    pd.DataFrame(columns=["global_id"]).to_csv(files / "catalog.csv", index=False)
    monkeypatch.setenv("TMDB_API_KEY", "SECRET")
    monkeypatch.setattr("sys.argv", ["sync", "--apply"])
    monkeypatch.setattr(requests.Session, "get", refuse)
    with pytest.raises(SystemExit) as stop:
        sync.main()
    assert "Nothing was changed" in str(stop.value)
    assert stop.value.__suppress_context__
    assert "SECRET" not in str(stop.value) + capsys.readouterr().out
