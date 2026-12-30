import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app import app, get_people_lookup, get_recommender
from backend.people import PeopleLookup, first_paragraphs, ids_by_name, screen_credits, screen_jobs
from backend.qdrant_recommender import QdrantRecommender
from backend.web_lookup import LookupUnavailable

KEY = "not-a-real-key"


class Web:
    """Answers by the start of the address; an address nobody planned for is a 404."""

    def __init__(self, **answers):
        self.answers = answers
        self.asked = []

    def get(self, url, params=None, timeout=None):
        self.asked.append((url, params))
        for part, answer in self.answers.items():
            if part in url:
                answer = answer(params) if callable(answer) else answer
                if isinstance(answer, Exception):
                    raise answer
                return Answer(answer)
        return Answer({}, 404)


class Answer:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def row(global_id, title, creators="", age=13, popularity=10.0):
    return {
        "global_id": global_id, "content_type": global_id.split(":")[0], "source": global_id.split(":")[1],
        "source_id": global_id.split(":")[2], "title": title, "description": "", "creators": creators, "categories": "",
        "release_date": "2010", "popularity": popularity, "rating": 7.0, "risk_tier": 0, "image_url": "https://x/1.jpg",
        "backdrop_url": "", "maturity": "adult" if age >= 18 else "teen", "audience_min_age": age, "domain": "entertainment",
    }


@pytest.fixture
def api():
    def build(web, rows):
        recommender = QdrantRecommender.__new__(QdrantRecommender)
        recommender.catalog = pd.DataFrame(rows)
        app.dependency_overrides[get_recommender] = lambda: recommender
        app.dependency_overrides[get_people_lookup] = lambda: PeopleLookup(KEY, session=web)
        return TestClient(app)
    yield build
    app.dependency_overrides.clear()


def credit(number, votes, media="movie", **more):
    return {"id": number, "media_type": media, "vote_count": votes, "order": 0, **more}


ACTOR = {
    "name": "An Actor", "known_for_department": "Acting", "birthday": "1962-07-03", "profile_path": "/a.jpg",
    "biography": "Known for a lot.", "imdb_id": "nm1", "external_ids": {"instagram_id": "actor", "twitter_id": None},
    "combined_credits": {
        "cast": [credit(1, 100), credit(2, 5000), credit(3, 9000), credit(9, 99999)],
        "crew": [{**credit(n, 1), "department": "Production", "job": "Producer"} for n in (1, 2, 3)],
    },
}
FILMS = [row("movie:tmdb_api:1", "Small"), row("movie:tmdb_api:2", "Big"), row("movie:tmdb_api:3", "Grown up", age=18)]


def test_an_actors_page_lists_this_catalogues_titles_best_known_first(api):
    client = api(Web(**{"/person/500": ACTOR}), FILMS)
    page = client.get("/people/tmdb:500", params={"age": 30}).json()

    assert [item["title"] for item in page["items"]] == ["Grown up", "Big", "Small"]      # 9 is not in the catalogue
    assert page["hidden"] == 0
    assert (page["jobs"], page["born"]) == (["Actor", "Producer"], "1962-07-03")
    assert page["photo_url"] == "https://image.tmdb.org/t/p/h632/a.jpg"
    assert [link["name"] for link in page["links"]] == ["IMDb", "Instagram"]


@pytest.mark.parametrize("params,shown,hidden", [
    ({}, ["Big", "Small"], 1), ({"age": 13}, ["Big", "Small"], 0), ({"age": 40, "safe_mode": True}, [], 0),
])
def test_a_page_keeps_to_the_viewers_age_and_says_so_only_when_none_is_set(api, params, shown, hidden):
    page = api(Web(**{"/person/500": ACTOR}), FILMS).get("/people/tmdb:500", params=params).json()

    assert [item["title"] for item in page["items"]] == shown
    assert page["hidden"] == hidden


def test_a_guest_part_and_an_interview_count_for_less_than_a_lead():
    person = {"known_for_department": "Acting", "combined_credits": {"cast": [
        credit(1, 9000, "tv", episode_count=1, character="Waiter"), credit(2, 9000, character="Self"),
        credit(3, 2000, character="The lead"), credit(4, 3000, "tv", episode_count=60, character="The lead"),
    ]}}

    assert screen_credits(person)[:2] == ["show:tmdb_tv_api:4", "movie:tmdb_api:3"]
    assert screen_jobs(person) == ["Actor"]


def test_a_studio_lists_its_films_and_shows(api):
    web = Web(**{
        "/company/420": {"name": "Marvel Studios", "logo_path": "/m.png", "origin_country": "US"},
        "/discover/movie": {"results": [{"id": 1, "vote_count": 5}, {"id": 2, "vote_count": 50}], "total_pages": 1},
        "/discover/tv": {"results": [{"id": 7, "vote_count": 20}], "total_pages": 1},
    })
    page = api(web, [*FILMS, row("show:tmdb_tv_api:7", "A show")]).get("/studios/company:420").json()

    assert (page["name"], page["kind"], page["country"]) == ("Marvel Studios", "Studio", "US")
    assert [item["title"] for item in page["items"]] == ["Big", "A show", "Small"]


def test_a_channel_is_asked_for_shows_only():
    web = Web(**{"/network/49": {"name": "HBO"}, "/discover/tv": {"results": [{"id": 7}], "total_pages": 1}})

    assert PeopleLookup(KEY, session=web).studio("network:49")["credits"] == ["show:tmdb_tv_api:7"]
    assert not any("/discover/movie" in url for url, _ in web.asked)


def books_web(**more):
    documents = {
        "/works/OL1W": {"authors": [{"author": {"key": "/authors/OL9A"}}]},
        "/authors/OL9A": {"name": "J. K. Rowling", "bio": {"value": "Wrote."}, "photos": [-1, 77], "birth_date": "31 July 1965",
                          "remote_ids": {"wikidata": "Q1"}},
    }
    return Web(**{
        "get_many": lambda params: {"result": {key: documents[key] for key in json.loads(params["keys"]) if key in documents}},
        **more,
    })


def test_a_book_names_its_author_with_wikipedias_text_and_photo(api):
    web = books_web(**{
        "wikidata.org": {"entities": {"Q1": {"sitelinks": {"enwiki": {"title": "J. K. Rowling"}}}}},
        "wikipedia.org": {"query": {"pages": [{
            "title": "J. K. Rowling", "extract": "A British author.", "fullurl": "https://en.wikipedia.org/wiki/J._K._Rowling",
            "thumbnail": {"source": "https://thumb.wikimedia.org/jk.jpg?utm_source=x"},
        }]}},
    })
    rows = [row("book:openlibrary_api:OL1W", "First", "J.K. Rowling"), row("book:openlibrary_api:OL2W", "Second", "Someone, J. K. Rowling"),
            row("music:spotify_songs:x", "A song", "J. K. Rowling")]
    client = api(web, rows)
    author = client.get("/credits/book:openlibrary_api:OL1W").json()["people"][0]
    page = client.get("/people/author:OL9A").json()

    assert (author["bio"], author["source"]["name"]) == ("A British author.", "Wikipedia")
    assert author["photo_url"] == "https://thumb.wikimedia.org/jk.jpg"
    assert {item["title"] for item in page["items"]} == {"First", "Second"}


def test_an_author_is_still_shown_when_wikipedia_cannot_be_reached():
    web = books_web(**{"wikidata.org": requests.ConnectionError("down")})
    author = PeopleLookup(None, session=web).credits("book:openlibrary_api:OL1W", "book", "")[0]

    assert (author["bio"], author["source"]["name"]) == ("Wrote.", "Open Library")
    assert author["photo_url"] == "https://covers.openlibrary.org/a/id/77-L.jpg"


def test_a_musicians_article_must_be_about_a_musician():
    web = Web(**{"wikipedia.org": {"query": {"pages": [
        {"title": "Dope", "description": "Topics referred to by the same term", "extract": "Dope may refer to"},
        {"title": "Dope (band)", "description": "American industrial metal band", "extract": "Dope is a band."},
        {"title": "Fisher", "description": "Person who catches fish", "extract": "A fisher catches fish."},
    ]}}})
    artists = PeopleLookup(None, session=web).artists(["Dope", "Fisher"])

    assert artists["Dope"]["bio"] == "Dope is a band."
    assert (artists["Fisher"]["name"], artists["Fisher"]["bio"], artists["Fisher"]["source"]) == ("Fisher", "", None)


def test_a_musicians_songs_are_shown_while_wikipedia_is_busy_and_it_is_asked_again():
    web = Web(**{"wikipedia.org": requests.ConnectionError("busy")})
    people = PeopleLookup(KEY, session=web)
    assert people.artists(["A Singer"])["A Singer"]["name"] == "A Singer"
    with pytest.raises(LookupUnavailable):
        people.artists(["A Singer"], whole=True)
    web.answers = {"wikipedia.org": {"query": {"pages": [{"title": "A Singer", "description": "American singer", "extract": "Sings."}]}}}
    assert people.artists(["A Singer"])["A Singer"]["bio"] == "Sings."


def test_a_name_in_capitals_is_also_looked_for_the_way_it_is_written():
    web = Web(**{"wikipedia.org": {"query": {"pages": [
        {"title": "Nayeon", "description": "South Korean singer (born 1995)", "extract": "Im Na-yeon is a singer."},
    ]}}})

    assert PeopleLookup(None, session=web).artists(["NAYEON"])["NAYEON"]["bio"] == "Im Na-yeon is a singer."


def test_the_same_person_is_asked_about_once():
    web = Web(**{"/person/500": ACTOR})
    lookup = PeopleLookup(KEY, session=web)

    assert lookup.person("tmdb:500") is lookup.person("tmdb:500")
    assert len(web.asked) == 1


@pytest.mark.parametrize("path", [
    "/people/tmdb:404", "/people/tmdb:1/../2", "/people/nonsense", "/studios/company:404", "/studios/420", "/credits/book:s:none",
])
def test_an_unknown_reference_is_a_404(api, path):
    assert api(Web(), FILMS).get(path).status_code == 404


def test_a_failed_lookup_hides_the_key(api):
    client = api(Web(**{"themoviedb": requests.ConnectionError(f"/3/person/1?api_key={KEY}")}), FILMS)
    for path in ("/people/tmdb:1", "/studios/company:1"):
        failed = client.get(path)
        assert failed.status_code == 503
        assert KEY not in failed.text


def test_names_match_without_accents_or_dots():
    recommender = QdrantRecommender.__new__(QdrantRecommender)
    recommender.catalog = pd.DataFrame([row("music:s:1", "Halo", "Beyoncé"), row("music:s:2", "Other", "Beyonce Tribute")])

    assert ids_by_name(recommender, "Beyonce", "music") == ["music:s:1"]


def test_a_long_biography_ends_at_a_sentence():
    text = first_paragraphs("One sentence here. " * 200)
    assert len(text) <= 1500 and text.endswith("here.")
