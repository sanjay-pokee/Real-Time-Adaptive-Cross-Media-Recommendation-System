"""Age labels from the rating boards of many countries, and their update in place."""

import uuid
from types import SimpleNamespace

import pandas as pd
import pytest

from preprocessing import build_content_catalog
from preprocessing.age_ratings import board_age, board_ages, maturity_from_ratings
from preprocessing.audience_tagging import maturity_for_row
from scripts import refresh_age_labels
from scripts.fetch_tmdb_age_ratings import ratings_of, wanted


@pytest.mark.parametrize("country, rating, age", [
    ("US", "R", 18), ("US", "TV-MA", 18), ("US", "TV-14", 13), ("GB", "12A", 12), ("GB", "U", 0), ("IT", "VM18", 18),
    ("PT", "M/16", 16), ("AU", "MA 15+", 15), ("FI", "K-16", 16), ("IN", "U/A 16+", 16), ("HK", "III", 18), ("SG", "NC16", 16),
    ("KR", "청소년 관람불가", 18), ("BR", "E LIVRE", 0),
])
def test_a_board_code_becomes_an_age(country, rating, age):
    assert board_age(country, rating) == age


@pytest.mark.parametrize("country, rating", [("US", "NR"), ("US", "12"), ("FR", ""), ("RU", "DVD PREMIERE"), ("DE", "2002"), ("GB", "?")])
def test_a_code_that_says_nothing_is_not_read_as_harmless(country, rating):
    assert board_age(country, rating) is None


@pytest.mark.parametrize("kind, ratings, level", [
    ("movie", "FR=16|GB=18|US=NR", "adult"),          # Irreversible
    ("show", "DE=16|GB=18|US=TV-MA", "adult"),        # Game of Thrones
    ("show", "GB=18|US=TV-14", "teen"),               # the US rating counts alone
    ("movie", "DE=12|FR=TP|GB=12A|SE=15", "teen"),    # the British rating before the rest
    ("movie", "DE=16|ES=12|NL=12", "adult"),          # a third of the boards is enough for a film
    ("show", "DE=16|ES=12|NL=12", "teen"),            # but not for a show
    ("show", "KR=15", ""), ("show", "AU=MA 15+", "adult"),
    ("movie", "DE=0|NL=AL", "child"),                 # never lower than 7+ without a US rating
    ("movie", "FR=TP|IT=T", ""),                      # the two lenient boards settle nothing
    ("show", "CZ=18+|DE=16|FR=18|GB=15|US=TV-PG", "adult"),   # Collateral: a wrong US entry
    ("show", "DE=12|ES=7|FR=12|GB=PG|US=TV-PG", "child"),     # Columbo
    ("movie", "GB=R18", "adult"), ("movie", "US=NR", ""), ("movie", "", ""),
])
def test_the_boards_are_combined(kind, ratings, level):
    assert maturity_from_ratings(kind, ratings) == level


def test_answers_are_kept_per_country():
    film = {"results": [
        {"iso_3166_1": "GB", "release_dates": [{"certification": "15", "type": 5}, {"certification": "18", "type": 3}]},
        {"iso_3166_1": "US", "release_dates": [{"certification": "", "type": 3}]}]}
    assert ratings_of("movie", film) == "GB=18"        # the cinema rating, and no empty ones
    assert ratings_of("show", {"results": [{"iso_3166_1": "US", "rating": "TV-MA"}, {"iso_3166_1": "DE", "rating": "16"}]}) == "DE=16|US=TV-MA"
    assert board_ages("DE=16|US=NR|XX=") == {"DE": 16}


def test_only_titles_without_a_us_rating_are_asked_for():
    catalog = pd.DataFrame({"content_type": ["movie", "movie", "movie", "show", "book"], "source_id": list("12345"), "title": "t"})
    us = {"1": "R", "2": "NR"}
    assert wanted(catalog, us, 0)["source_id"].tolist() == ["2", "3", "4"]
    assert sorted(wanted(catalog, us, 5)["source_id"]) == ["1", "2", "3", "4"]


@pytest.fixture
def sources(tmp_path, monkeypatch):
    us, boards = tmp_path / "us.csv", tmp_path / "boards.csv"
    pd.DataFrame([("1", "x", "PG-13"), ("2", "x", "NR")], columns=["movie_id", "title", "certification"]).to_csv(us, index=False)
    pd.DataFrame([("movie", "1", "x", "GB=18"), ("movie", "2", "x", "GB=18"), ("show", "2", "x", "US=TV-PG"), ("show", "3", "x", ""), ("show", "5", "x", "US=TV-G")],
                 columns=["content_type", "tmdb_id", "title", "ratings"]).to_csv(boards, index=False)
    monkeypatch.setattr(build_content_catalog, "CERTIFICATION_PATH", us)
    monkeypatch.setattr(build_content_catalog, "AGE_RATINGS_PATH", boards)


def _catalog() -> pd.DataFrame:
    rows = [("movie", "1", "Drama"), ("movie", "2", "Drama"), ("show", "2", "Horror"), ("show", "3", "Horror"), ("show", "4", "Animation"),
            ("book", "2", "Juvenile fiction"), ("show", "5", "Comedy, pornography, spoof")]
    frame = pd.DataFrame(rows, columns=["content_type", "source_id", "categories"])
    frame["global_id"] = frame["content_type"] + ":" + frame["source_id"]
    return frame.assign(title="t", release_date="2010", domain="entertainment", maturity="teen", audience_min_age="13", risk_tier="0")


def test_labels_are_refreshed_and_nothing_else(sources):
    before = _catalog()
    after = refresh_age_labels.relabel(before)
    assert after["maturity"].tolist() == ["teen", "adult", "child", "adult", "teen", "all_ages", "restricted"]
    assert after["audience_min_age"].tolist() == ["13", "18", "7", "18", "13", "0", "21"]
    rest = [column for column in before if column not in refresh_age_labels.LABELS]
    pd.testing.assert_frame_equal(before[rest], after[rest])
    assert list(before.columns) == list(after.columns)


def test_the_store_gets_the_labels_and_keeps_the_rest(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    import backend.settings

    point = str(uuid.uuid5(uuid.NAMESPACE_URL, "show:9"))
    store = str(tmp_path / "store")
    client = QdrantClient(path=store)
    client.create_collection("c", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    client.upsert("c", [PointStruct(id=point, vector=[0.6, 0.8], payload={"title": "T", "maturity": "teen", "audience_min_age": 13})])
    client.close()
    monkeypatch.setattr(backend.settings, "get_settings", lambda: SimpleNamespace(qdrant_path=store, qdrant_collection="c"))
    refresh_age_labels.update_store(pd.DataFrame({"global_id": ["show:9"], "maturity": ["adult"], "audience_min_age": ["18"]}))
    client = QdrantClient(path=store)
    [found] = client.retrieve("c", [point], with_vectors=True)
    client.close()
    assert found.payload == {"title": "T", "maturity": "adult", "audience_min_age": 18}
    assert found.vector == pytest.approx([0.6, 0.8], abs=1e-5)


def test_tags_speak_for_a_film_no_board_rated():
    assert maturity_for_row("movie", "Action, Drama, women's prison, rape, revenge") == "adult"
    assert maturity_for_row("show", "Drama, serial killer, hentai") == "restricted"
    assert maturity_for_row("movie", "Drama, grape harvest") == "teen"
    assert maturity_for_row("book", "Fiction, Rape, Trials") == "teen"   # subjects of a book, "To Kill a Mockingbird"


@pytest.mark.parametrize("categories, level", [
    ("Juvenile fiction, Wizards", "all_ages"),
    ("Families, Fiction, Afghanistan", "teen"),
    ("Juvenile fiction, Love stories, Fairies", "teen"),
    ("Children's fiction, Self-mutilation, fiction", "teen"),
    ("Fiction, romance, new adult, contemporary", "adult"),
    ("Dark romance, Stalkers", "adult"),
])
def test_a_book_is_for_children_only_if_nothing_speaks_against_it(categories, level):
    assert maturity_for_row("book", categories) == level
