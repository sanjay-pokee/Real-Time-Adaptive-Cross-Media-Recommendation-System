"""Searching and browsing by language: what a query asks for, and what the answers hold."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import browse
from backend.app import app, get_mysql_store, get_recommender
from backend.audience import AudienceContext
from backend.languages import INDIAN, language_name, parse_language, search_words
from backend.qdrant_recommender import TYPE_WORDS, Only, QdrantRecommender, _tokenize_lookup_text
from backend.suggest import suggest
from preprocessing import build_content_catalog as builder

# Titles tagged with these, as the catalogue's graph would count them.
TOPICS = {"horror": 900, "samurai": 40, "village": 60, "war": 500, "french revolution": 12, "revolution": 80, "korean war": 25}


def asked(query):
    return parse_language(query.split(), TYPE_WORDS, lambda text: TOPICS.get(text, 0))


@pytest.mark.parametrize("query, languages, kind, rest", [
    ("tamil movies", ("ta",), "movie", "movies"),
    ("movies in telugu", ("te",), "movie", "movies"),
    ("sad hindi songs", ("hi",), "music", "sad songs"),
    ("tamil village movies", ("ta",), "movie", "village movies"),
    ("japanese samurai movies", ("ja",), "movie", "samurai movies"),
    ("korean drama", ("ko",), "show", ""),
    ("kdrama about revenge", ("ko",), "show", "about revenge"),
    ("hindi web series", ("hi",), "show", "series"),
    ("bollywood hits", ("hi",), "movie", ""),
    ("k pop", ("ko",), "music", ""),
    ("russian literature", ("ru",), "book", ""),
    ("japanese horror", ("ja",), None, "horror"),
    ("german war movies", ("de",), "movie", "war movies"),
    ("kannada", ("kn",), None, ""),
])
def test_a_language_is_taken_out_of_the_query(query, languages, kind, rest):
    request = asked(query)
    assert (request.languages, request.kind, request.rest) == (languages, kind, rest)


def test_indian_asks_for_every_indian_language():
    assert asked("indian movies").languages == INDIAN
    assert asked("indian songs").kind == "music"


@pytest.mark.parametrize("query", [
    "a movie about a french chef",        # the chef is French, the film need not be
    "french revolution movies",           # a subject of its own
    "korean war movies",
    "greek mythology books",
    "indian cooking books",
    "german shepherd toys",
    "the italian job",
    "swedish massage oil",
    "inception",
    "",
])
def test_a_language_word_that_is_part_of_the_subject_filters_nothing(query):
    assert asked(query) is None


def item(number, title, language, *, kind="movie", genre="Drama", original="", popularity=None, year=2020, **more):
    return {
        "global_id": f"{kind}:s:{number}", "content_type": kind, "source": "s", "source_id": str(number), "title": title,
        "description": "", "creators": f"Person {number}", "categories": genre, "release_date": f"{year}-01-01",
        "popularity": 1000 - number if popularity is None else popularity, "rating": 7.0, "image_url": f"https://x/{number}.jpg",
        "backdrop_url": f"https://x/w{number}.jpg", "maturity": "teen", "audience_min_age": 13, "domain": "entertainment",
        "risk_tier": 0, "language": language, "original_title": original, **more,
    }


@pytest.fixture
def catalogue():
    rows = [item(n, f"Tamil film {n}", "ta", genre="Action" if n % 2 else "Drama") for n in range(20)]
    rows += [item(100 + n, f"English film {n}", "en") for n in range(8)]
    rows += [item(200 + n, f"Tamil song {n}", "ta", kind="music") for n in range(6)]
    rows += [item(300 + n, f"Finnish film {n}", "fi") for n in range(3)]
    rows += [item(400, "Parasite", "ko", original="기생충"), item(401, "Money Heist", "es", kind="show", original="La casa de papel")]
    rec = QdrantRecommender.__new__(QdrantRecommender)
    rec.catalog = pd.DataFrame(rows)
    return rec


def test_a_language_page_holds_that_language_alone(catalogue):
    rows = browse.browse_rows(catalogue, AudienceContext(), language="ta")
    shelves = {row["title"]: [entry["title"] for entry in row["items"]] for row in rows}

    assert shelves["Top 10 Tamil films"] == [f"Tamil film {n}" for n in range(10)]
    assert shelves["Tamil songs everyone knows"] == [f"Tamil song {n}" for n in range(6)]
    assert all(entry["language"] == "ta" for row in rows for entry in row["items"])
    films = browse.browse_rows(catalogue, AudienceContext(), "movie", "ta")
    assert {row["content_type"] for row in films} == {"movie"}
    hero = browse.hero_items(catalogue, AudienceContext(), language="ta", today=date(2026, 12, 31))
    assert hero and all(entry["language"] == "ta" for entry in hero)


def test_only_languages_with_a_full_row_are_listed(catalogue):
    listed = browse.languages(catalogue, AudienceContext())
    tamil = {"code": "ta", "name": "Tamil", "types": ["movie", "music"]}
    assert listed == [{**tamil, "titles": 26}]                 # Finnish has three films; English is the default
    assert browse.languages(catalogue, AudienceContext(), "music") == [{**tamil, "titles": 6}]
    assert browse.languages(catalogue, AudienceContext(), "book") == []
    assert browse.languages(catalogue, AudienceContext(age=5)) == []


def test_the_browse_endpoint_takes_a_language(catalogue):
    app.dependency_overrides[get_recommender] = lambda: catalogue
    app.dependency_overrides[get_mysql_store] = lambda: object()
    try:
        client = TestClient(app)
        page = client.get("/browse", params={"language": "ta"}).json()
        assert page["rows"][0]["title"] == "Top 10 Tamil films" and page["languages"][0]["name"] == "Tamil"
        assert page["rows"][0]["items"][0]["language"] == "ta"
        assert client.get("/browse", params={"language": "klingon"}).status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_a_title_is_suggested_by_its_original_name(catalogue):
    found = suggest(catalogue, "la casa", AudienceContext())["suggestions"]
    assert (found[0]["label"], found[0]["hint"]) == ("Money Heist", "Show - La casa de papel")
    assert suggest(catalogue, "기생", AudienceContext())["suggestions"][0]["label"] == "Parasite"
    assert suggest(catalogue, "paras", AudienceContext())["suggestions"][0]["hint"] == "Movie - Drama"


def test_every_code_has_a_name():
    assert language_name("ta") == "Tamil"
    assert language_name("xx") == "" and language_name("") == ""


def test_the_engine_keeps_to_the_language_asked_for(catalogue):
    asked_for = catalogue._language_asked("tamil action movies", None)
    assert (asked_for.languages, asked_for.kind) == (("ta",), "movie")
    kept = catalogue.catalog.loc[catalogue._only_mask(Only(languages=asked_for.languages)), "language"]
    assert len(kept) == 26 and set(kept) == {"ta"}
    assert catalogue._language_asked("icelandic movies", None) is None      # it has none
    assert catalogue._language_asked("korean songs", "music") is None       # nor any of that type


def test_a_title_is_found_by_its_original_name(catalogue):
    for query, title in (("la casa de papel", "Money Heist"), ("기생충", "Parasite")):
        assert catalogue.catalog.loc[catalogue._title_matches(_tokenize_lookup_text(query)), "title"].tolist() == [title]


def test_the_catalogue_takes_languages_from_each_source(tmp_path, monkeypatch):
    (tmp_path / "films.csv").write_text("id,lang,original\n1,ko,기생충\n2,xx,Silence\n3,en,Heat\n", encoding="utf-8")
    (tmp_path / "songs.csv").write_text("id,title\n9,Old\n", encoding="utf-8")   # written before the column existed
    config = {"films": {"source": "f", "path": "films.csv", "id_column": "id", "language_column": "lang", "original_title_column": "original"},
              "songs": {"source": "s", "path": "songs.csv", "id_column": "id", "language_column": "lang"}}
    monkeypatch.setattr(builder, "load_dataset_config", lambda: config)
    monkeypatch.setattr(builder, "resolve_project_path", lambda path: tmp_path / path)
    made = builder.apply_languages(pd.DataFrame({"source": ["f", "f", "f", "s"], "source_id": ["1", "2", "3", "9"],
                                                 "title": ["Parasite", "Silence", "Heat", "Old"]}))
    assert made["language"].tolist() == ["ko", "", "en", ""]
    assert made["original_title"].tolist() == ["기생충", "", "", ""]             # only where it differs


def test_the_demo_gets_the_words_the_engine_knows():
    words = search_words()
    assert words["tamil"][0] == ["ta"] and words["from iran"] == [["fa"], None]
    assert "bollywood" in words and all(language_name(code) for codes, _ in words.values() for code in codes)


def test_new_songs_are_recent_ones_or_else_the_best_known(catalogue, monkeypatch):
    for step in ("_graph_rerank", "_ema_rerank", "_personalize_results"):
        monkeypatch.setattr(QdrantRecommender, step, lambda self, results, *more: results)
    monkeypatch.setattr(QdrantRecommender, "_knowledge_graph_rerank", lambda self, query, results, user, **more: results)
    catalogue.catalog.loc[catalogue.catalog["title"].isin(["Tamil song 4", "Tamil film 3"]), "release_date"] = f"{date.today().year}-01-01"

    def titles(query):
        return [entry["title"] for entry in catalogue.recommend(query, top_k=3, audience=AudienceContext(age=30))]

    assert titles("new tamil songs") == ["Tamil song 4"]
    assert titles("new finnish movies") == ["Finnish film 0", "Finnish film 1", "Finnish film 2"]     # nothing new
