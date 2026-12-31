"""Songs in every language: whose they are, what language they are in, and which are there already."""

import numpy as np
import pandas as pd
import pytest

from scripts import fetch_world_songs as songs_of

TAMIL = ["Kannana Kanne", "Munbe Vaa En Anbe", "Vaathi Coming", "Nenjukkul Peidhidum", "Enna Solla Pogirai", "Kadhal Rojave", "Uyire Uyire",
         "Anbil Avan", "Vennilave Vennilave", "Oru Naalil Vazhkai", "Pachai Nirame", "Malargal Kaettaen", "Ennodu Nee Irundhaal"]
ENGLISH = ["Drinking and Driving", "The Way You Are", "Love of My Life", "Into the Night", "All of the Lights", "The Night We Met",
           "Save Your Tears", "Someone Like You", "Rolling in the Deep", "The Sound of Silence", "Wings of the Night", "Love Me Like You Do"]


def song(number: int, title: str, artist: str, artist_id: str = "", genre: str = "Pop", album: str = "", **more) -> dict:
    return {"id": str(number), "title": title, "artist": artist, "artist_id": artist_id or artist, "album": album, "released": "2026-01-01",
            "genre": genre, "explicit": False, "cover": f"https://x/{number}/100x100bb.jpg", "store": "us"} | more


class Detector:
    """Stands in for langid: it knows Spanish by its articles and calls the rest English."""

    def knows(self, language: str) -> bool:
        return language in {"es", "en", "fr"}

    def __call__(self, text, languages=()):
        return ("es" if " el " in f" {text.lower()} " else "en"), 0.99


@pytest.fixture(scope="module")
def labeller():
    made = songs_of.Labeller(Detector(), {"minnale": {"ta"}})
    learned = [(song(n, f"{title} {part}", "x", genre="Tamil"), "") for n, title in enumerate(TAMIL) for part in "abcdef"]
    made.learn(learned, [f"{title} {part}" for title in ENGLISH for part in "abcdef"])
    return made


@pytest.mark.parametrize("text, letters", [("Hello", "LATIN"), ("사랑", "HANGUL"), ("東京の夜", "HIRAGANA"), ("காதல் (Love)", "TAMIL"), ("123", "")])
def test_the_alphabet_of_a_title(text, letters):
    assert songs_of.alphabet(text) == letters


@pytest.mark.parametrize("title, album, expected", [
    ('Vellichudare (From "Irandu Vaanam")', "", ("Vellichudare", "Irandu Vaanam")),
    ("Tum Hi Ho", "Aashiqui 2 (Original Motion Picture Soundtrack)", ("Tum Hi Ho", "Aashiqui 2")),
    ("Halo", "I Am... Sasha Fierce", ("Halo", "")),
])
def test_the_film_a_song_is_from(title, album, expected):
    assert songs_of.film_of(title, album) == expected


def test_duets_are_two_people_and_bands_are_one():
    lines = [("Simon & Garfunkel", "1")] * 5 + [("Earth, Wind & Fire", "2")] * 5 + [("Dave", "3")] * 3 + [("Dave & Tems", "3")] * 4
    lines += [("The Weeknd", "4"), ("Ariana Grande", "5"), ("Ariana Grande & The Weeknd", "5"), ("Bob Marley & The Wailers", "6")]
    lines += [("Pritam", "7")] * 9 + [("Arijit Singh", "8")] * 9 + [("Pritam & Arijit Singh", "9")] * 4
    apart = songs_of.written_separately(song(n, "t", *line) for n, line in enumerate(lines))
    assert {line: apart[line] for line in apart if "&" in line} == {
        "Simon & Garfunkel": "Simon & Garfunkel", "Earth, Wind & Fire": "Earth, Wind & Fire", "Dave & Tems": "Dave, Tems",
        "Ariana Grande & The Weeknd": "Ariana Grande, The Weeknd", "Bob Marley & The Wailers": "Bob Marley & The Wailers",
        "Pritam & Arijit Singh": "Pritam, Arijit Singh"}


def test_a_genre_an_alphabet_or_a_film_settles_a_language(labeller):
    assert labeller.own_language(song(1, "Anything", "x", genre="K-Pop")) == "ko"
    assert labeller.own_language(song(1, "Αγάπη", "x")) == "el"
    assert labeller.film_language(song(1, 'Vaseegara (From "Minnale")', "x")) == "ta"
    assert labeller.own_language(song(1, "Vaseegara", "x")) == ""


def test_titles_spelled_in_latin_letters_are_told_apart_by_what_was_learned(labeller):
    language, sure = labeller.model("Kannana Uyire Anbe", ("ta", "en"))
    assert type(language) is str and (language, sure > songs_of.TitleModel.SURE) == ("ta", True)
    assert labeller.model("Kannana", ("ta", "sw")) == ("", 0.0)                    # nothing learned about Swahili


def test_a_singer_of_several_languages_gets_none(labeller):
    both = [song(n, "a", "x", genre=genre) for n, genre in enumerate(["Tamil", "Tamil", "Telugu", "Telugu", "Pop"])]
    assert labeller.of_artist(both, ["ta", "te"]) == ""
    assert labeller.of_artist(both[:2] + both[4:], ["ta", "te"]) == "ta"


def test_one_song_abroad_does_not_give_an_english_singer_that_language(labeller):
    theirs = [song(n, title, "x") for n, title in enumerate(ENGLISH)] + [song(99, "Together", "x", genre="Tamil")]
    assert labeller.of_artist(theirs, []) == "en"


def test_english_songs_of_a_singer(labeller):
    assert labeller.looks_english(song(1, "The Night", "x"))
    assert not labeller.looks_english(song(1, "Vennilave", "x"))
    assert not labeller.clearly_another(song(1, "Love of My Life", "x"), "ta")     # English titles are the custom there


def test_words_from_film_descriptions_count_as_english_unless_songs_elsewhere_use_them(monkeypatch):
    monkeypatch.setattr(songs_of.TitleModel, "FEWEST_TITLES", 1)
    made = songs_of.Labeller(Detector(), {})
    made.learn([(song(1, "La Vida", "x"), "es")], ENGLISH, ["housewife", "cure", "vida"])
    assert {"housewife", "cure"} <= made.english_words and "vida" not in made.english_words
    hits = [song(1, "Housewife", "x"), song(2, "Greedy", "x")]
    assert made.of_artist(hits, [], worldwide=True) == "en"        # in the charts all over the world, half of them are enough
    assert made.of_artist(hits, []) == ""


def test_a_namesake_from_another_country_is_turned_away(labeller):
    assert not labeller.fits("ta", [song(n, title, "Дeva") for n, title in enumerate(["Két Szál", "Át", "Hiába", "Galambok"])])
    assert labeller.fits("ta", [song(n, title, "Deva") for n, title in enumerate(["Oru El Vazhkai", "Un El Kannai"])])


def test_a_few_russian_songs_do_not_turn_a_singer_from_elsewhere_away(labeller):
    songs = [song(n, title, "x") for n, title in enumerate(["El amor", "El camino", "Todo el mundo", "Там нет меня"])]
    assert labeller.fits("es", songs)
    assert not labeller.fits("es", songs[-1:] * 4)


def test_a_namesake_who_sings_in_another_countrys_alphabet(labeller):
    korean = [song(n, title, "EVE") for n, title in enumerate(["너 그럴 때면", "아가페", "소녀", "다시 만나는 날"])]
    assert not labeller.fits("ja", korean)
    assert labeller.fits("ko", korean)


def test_what_a_film_singer_sings_mostly(labeller):
    hindi = [song(n, f"Tere {n}", "x", genre="Bollywood") for n in range(4)]
    assert labeller.sings_mostly(hindi + [song(9, "Ninna", "x")]) == "hi"
    assert labeller.sings_mostly(hindi[:1] + [song(n, "Ninna", "x") for n in range(5)]) == ""


def store_of(tmp_path, songs: list[dict], top: dict[str, list[str]], artists: dict[str, list[str]]):
    store = songs_of.Store(tmp_path)
    store.songs, store.top_songs, store.artists = {one["id"]: one for one in songs}, top, artists
    return store


def test_the_list_of_songs(tmp_path, labeller, monkeypatch):
    monkeypatch.setattr(songs_of.TitleModel, "FEWEST_TITLES", 1)
    catalogue = [
        song(1, "Kannana Kanne", "Sid", "s", genre="Tamil"), song(2, "Kannana Kanne", "Sid", "s", album="Deluxe"),
        song(3, "Vaathi Coming", "Sid", "s", genre="Tamil", explicit=True), song(4, "Uyire (Karaoke Version)", "Sid", "s", genre="Tamil"),
        song(5, "Rain Sounds", "Noise", "n", genre="Sound Effects"), song(6, "Brand New", "Aoi", "a"), song(7, "Lilac", "Aoi", "a"),
    ]
    store = store_of(tmp_path, catalogue, {"s": ["1", "2", "3", "4"], "a": ["6", "7"]}, {"in|Sid": ["s"], "jp|Aoi": ["a"]})
    listed = {"ta": {"store": "in", "songs": 20, "artists": ["Sid"]}, "ja": {"store": "jp", "songs": 20, "artists": ["Aoi"]}}
    found, languages = songs_of.choose_songs(store, labeller, listed, {"in": [catalogue[0], catalogue[4]], "jp": [catalogue[5]]}, {}, ENGLISH)
    found = found.set_index("track_id")
    assert sorted(found.index) == ["1", "3", "6", "7"]                             # no second edition, karaoke or rain
    assert found["language"].to_dict() == {"1": "ta", "3": "ta", "6": "ja", "7": "ja"}   # at home in Japan, whatever the titles say
    assert found["explicit"].to_dict() == {"1": "", "3": "yes", "6": "", "7": ""}
    assert found.loc["1", "track_popularity"] == 75 and found.loc["1", "image_url"].endswith("400x400bb.jpg")
    assert languages["3"] == "ta"


def test_older_songs_learn_from_apples_answers_and_are_not_added_twice(tmp_path, labeller):
    store = store_of(tmp_path, [
        song(1, "Vaathi Coming", "Sid", genre="Tamil", album="Master", explicit=True), song(2, "Halo", "Bee", album="One", explicit=True),
        song(3, "Halo", "Bee", album="Two")], {}, {})
    older = pd.DataFrame([("a1", "Vaathi Coming", "Sid", "Master", "pop", "", "spotify"), ("a2", "사랑", "Kim", "", "pop", "", "spotify"),
                          ("a3", "Xyz", "Nobody", "", "pop", "", "lastfm"), ("a4", "Halo", "Bee", "One", "pop", "", "spotify")],
                         columns=["track_id", "track_name", "track_artist", "track_album_name", "playlist_genre", "playlist_subgenre", "source"])
    details, covers, have = songs_of.describe_older(older, store, {"1": "ta", "2": "en"}, labeller)
    assert details.values.tolist() == [["a1", "ta", "yes"], ["a2", "ko", ""], ["a4", "en", ""]]   # Halo has a clean version too
    assert covers == {"music:spotify:a1": "https://x/1/400x400bb.jpg", "music:spotify:a4": "https://x/2/400x400bb.jpg"}
    new = pd.DataFrame({"track_name": ["Vaathi Coming", "Vaathi Coming"], "track_artist": ["Sid", "Someone Else"]})
    assert songs_of.without(new, have)["track_artist"].tolist() == ["Someone Else"]


def test_every_listed_language_has_a_store_and_artists():
    listed = songs_of.listed_artists()
    assert len(listed) > 100
    assert all(entry["store"] and entry["artists"] and entry["songs"] > 0 for entry in listed.values())
    assert np.mean([len(entry["artists"]) for entry in listed.values()]) > 10


def test_the_older_singers_songs_are_asked_for_once_and_kept_apart(tmp_path, monkeypatch):
    store = store_of(tmp_path, [song(1, "Halo", "Bee", "b")], {}, {})
    asked = []

    def ask(path, **params):
        asked.append(params["id"])
        return [{"wrapperType": "artist", "artistId": "b"},
                {"wrapperType": "track", "kind": "song", "trackId": 7, "trackName": "Crazy", "artistName": "Bee", "artistId": "b"}]

    monkeypatch.setattr(store, "ask", ask)
    monkeypatch.setattr(songs_of, "numbers_from_wikidata", lambda session, names: {})
    songs_of.fetch_older_songs(store, ["Bee", "Nobody", "Bee"])
    songs_of.fetch_older_songs(store, ["Bee"])
    assert asked == ["b"] and store.more_songs == {"b": ["7"]} and store.top_songs == {}
    assert songs_of.Store(tmp_path).songs["7"]["title"] == "Crazy"          # on disk
