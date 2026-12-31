"""Album covers are matched by name, so a match has to be the same song by the same artist."""

import json

import pandas as pd
import pytest

from preprocessing import build_content_catalog as builder
from scripts import backfill_cover_art as covers
from scripts import refresh_covers


@pytest.mark.parametrize("ours, found", [
    (("SLOW DANCING IN THE DARK", "Joji"), ("SLOW DANCING IN THE DARK", "Joji")),
    (("2 Die 4 (feat. Charli XCX)", "Addison Rae"), ("2 die 4", "Addison Rae & Charli XCX")),
    (("530", "¥$"), ("530", "¥$, Kanye West & Ty Dolla $ign")),
    (("唱", "Ado"), ("唱", "ADO")),
    (("n.h.i.e.", "21 Savage"), ("n.h.i.e", "21 Savage & Doja Cat")),
    (("Déjà Vu - 2011 Remaster", "Beyoncé"), ("Deja Vu", "Beyonce")),
    (("RITMO (Bad Boys For Life) (Remix) *", "The Black Eyed Peas"), ("RITMO (Remix)", "Black Eyed Peas & J Balvin")),
    (("Live Forever", "Oasis"), ("Live Forever", "Oasis")),
])
def test_the_same_song_written_differently_matches(ours, found):
    assert covers.is_same_song(*ours, *found)


@pytest.mark.parametrize("ours, found", [
    (("SLOW DANCING IN THE DARK", "Joji"), ("SLOW DANCING IN THE DARK (Loud Luxury Remix)", "Joji")),
    (("SLOW DANCING IN THE DARK", "Joji"), ("Joji - Slow Dancing in the Dark (BRENDXN Cover)", "BRENDXN")),
    (("2 Die 4 (feat. Charli XCX)", "Addison Rae"), ("2 Die 4", "Tove Lo")),
    (("Show", "Ado"), ("Show (Live)", "Ado")),
    (("Runaway, Pt. 2", "Kygo"), ("Runaway, Pt. 1", "Kygo")),
    (("530", "¥$"), ("530", "ANARCHY")),
])
def test_another_recording_or_artist_does_not(ours, found):
    assert not covers.is_same_song(*ours, *found)


class Answer:
    status_code = 200

    def __init__(self, results):
        self.results = results

    def raise_for_status(self):
        pass

    def json(self):
        return {"results": self.results}


class Session:
    def __init__(self, *results):
        self.results = list(results)

    def get(self, url, params, timeout):
        return Answer(self.results)


def result(title, artist, art, album_artist=None):
    return {"trackName": title, "artistName": artist, "collectionArtistName": album_artist,
            "artworkUrl100": f"https://is1-ssl.mzstatic.com/image/thumb/{art}/100x100bb.jpg"}


def test_the_lookup_skips_a_remix_and_prefers_the_artists_own_release():
    session = Session(result("Animal (Remix)", "Las Villa", "remix"), result("Animal", "Las Villa", "hits", "Various Artists"),
                      result("Animal", "Las Villa", "own"))
    assert covers._itunes_artwork(session, "Animal", "Las Villa").endswith("/own/400x400bb.jpg")


def test_no_match_is_a_miss_not_somebody_elses_cover():
    assert covers._itunes_artwork(Session(result("Animal", "Neon Trees", "other")), "Animal", "Las Villa") == ""


def test_the_requests_say_nothing_about_the_project():
    assert covers.new_session().headers["User-Agent"] == "catalogue-lookup/1.0"


def test_a_failed_lookup_leaves_the_picture_empty(tmp_path, monkeypatch):
    cache = tmp_path / "cache.csv"
    pd.DataFrame({"global_id": ["music:a:1", "music:a:2"], "image_url": ["", "https://x/y.jpg"]}).to_csv(cache, index=False)
    monkeypatch.setattr(builder, "COVER_ART_CACHE_PATH", cache)
    catalog = pd.DataFrame({"global_id": ["music:a:1", "music:a:2"], "image_url": ["", ""]})
    assert list(builder.apply_cover_art_cache(catalog)["image_url"]) == ["", "https://x/y.jpg"]


def test_the_demo_list_holds_only_items_without_a_picture(tmp_path, monkeypatch):
    path = tmp_path / "demo.json"
    path.write_text(json.dumps({"items": {"music:a:1": {"image_url": None}, "music:a:2": {"image_url": "https://x"}}}))
    monkeypatch.setattr(covers, "DEMO_PATH", path)
    assert covers.without_cover_in_demo() == {"music:a:1"}


def test_found_covers_fill_correct_and_clear():
    covers = {"m:1": "https://new/1", "m:2": "https://right/2", "m:3": "", "m:4": ""}
    ids = ["m:1", "m:2", "m:3", "m:4", "b:5"]
    after = refresh_covers.with_covers(pd.DataFrame(
        {"global_id": ids, "image_url": ["nan", "https://wrong/2", "https://wrong/3", "nan", "https://book/5"]}), covers)
    assert list(after["image_url"]) == ["https://new/1", "https://right/2", "", "", "https://book/5"]

    demo = {"items": dict(zip(ids, [{"image_url": url} for url in (None, "https://wrong/2", "https://wrong/3", None, "https://book/5")]))}
    demo["browse"] = {"all|18": {"hero": ["m:2", "m:3"], "rows": [{"title": "New", "items": ["m:1", "m:3", "b:5"]}]}}
    assert refresh_covers.update_demo(demo, covers) == 3
    assert demo["browse"]["all|18"] == {"hero": ["m:2"], "rows": [{"title": "New", "items": ["m:1", "b:5"]}]}
    assert [item["image_url"] for item in demo["items"].values()] == ["https://new/1", "https://right/2", None, None, "https://book/5"]


class MusicBrainz:
    """Busy once, then one answer; the archive holds a cover for the groups named in `covered`."""

    def __init__(self, recordings, covered):
        self.recordings, self.covered, self.busy, self.asked = recordings, covered, 1, []

    def get(self, url, timeout, params=None, allow_redirects=True):
        answer = Answer([])
        answer.headers = {"Retry-After": "0"}
        if "musicbrainz" in url:
            self.asked.append(params["query"])
            answer.status_code, self.busy = (503, 0) if self.busy else (200, 0)
            answer.json = lambda: {"recordings": self.recordings}
        else:
            answer.status_code = 307 if any(f"/{group}/" in url for group in self.covered) else 404
        return answer


def release(group, *kinds, by="Lana Del Rey", status="Official"):
    return {"status": status, "artist-credit": [{"name": by}], "release-group": {"id": group, "secondary-types": list(kinds)}}


def test_musicbrainz_takes_the_artists_own_record_that_has_a_cover(monkeypatch):
    monkeypatch.setattr(covers.time, "sleep", lambda seconds: None)
    unsuitable = next(iter(covers.UNSUITABLE_COVERS))
    session = MusicBrainz([
        {"title": "A&W", "artist-credit": [{"name": "Somebody Else"}], "releases": [release("other")]},
        {"title": "A&W", "artist-credit": [{"name": "Lana Del Rey"}], "releases": [
            release("hits", by="Various Artists"), release("best", "Compilation"), release("boot", status="Bootleg"),
            release("bare"), release(unsuitable), release("own")]},
    ], covered={"other", "hits", "best", "boot", unsuitable, "own"})
    assert covers._musicbrainz_artwork(session, "A&W", "Lana Del Rey") == f"{covers.COVER_ARCHIVE}/own/front-500"
    assert session.asked == ['recording:"A&W" AND artist:"Lana Del Rey"'] * 2


def test_lastfm_without_a_paid_key_stops_at_once():
    class Refused:
        def get(self, url, params, timeout):
            answer = Answer([])
            answer.status_code, answer.json = 403, lambda: {"error": 33, "message": "Pro Required"}
            return answer
    with pytest.raises(SystemExit, match="Pro Required"):
        covers._lastfm_artwork(Refused(), "A&W", "Lana Del Rey", "key")


def test_a_lookup_adds_to_what_another_program_wrote_meanwhile(tmp_path, monkeypatch):
    monkeypatch.setattr(covers, "CACHE_PATH", tmp_path / "cache.csv")
    monkeypatch.setattr(covers, "CATALOG_PATH", tmp_path / "catalog.csv")
    pd.DataFrame({"global_id": ["music:a:1", "music:a:2"], "content_type": "music", "title": ["One", "Two"], "creators": "Bee",
                  "popularity": [2, 1], "image_url": ["", "https://x/own.jpg"]}).to_csv(tmp_path / "catalog.csv", index=False)
    covers.save_cache({"music:a:1": ""})

    def lookup(session, title, artist):
        covers.save_cache(covers.load_cache() | {"music:a:9": "https://x/9.jpg"})
        return "https://x/1.jpg"

    monkeypatch.setattr(covers, "_musicbrainz_artwork", lookup)
    covers.backfill("music", 10, 6000, "musicbrainz", again=True)
    assert covers.load_cache() == {"music:a:1": "https://x/1.jpg", "music:a:9": "https://x/9.jpg"}   # and 2 has its own


def test_nothing_found_does_not_replace_a_cover_another_search_found(tmp_path, monkeypatch):
    monkeypatch.setattr(covers, "CACHE_PATH", tmp_path / "cache.csv")
    covers.save_cache({"music:a:1": "https://x/1.jpg", "music:a:2": ""})
    covers.add_answers({"music:a:1": "", "music:a:2": "https://x/2.jpg", "music:a:3": ""})
    assert covers.load_cache() == {"music:a:1": "https://x/1.jpg", "music:a:2": "https://x/2.jpg", "music:a:3": ""}
