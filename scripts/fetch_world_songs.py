"""Songs in every language, and this week's new ones, from Apple's public song charts.

The Spotify export stops in 2020 and the Last.fm list is mostly in English: the catalogue had
4,000 Latin and 560 K-pop songs, but none by A. R. Rahman, Fairuz, Tarkan or Jay Chou.

Three sources, none of which needs a key:

* the daily "most played" chart of every country, 100 songs each;
* the store's own chart of each genre that belongs to one language ("Tamil", "J-Pop", "Sertanejo");
* the best-known songs of the artists in config/world_artists.yaml, and of the artists in the
  charts of countries that sing in another language than English.

Apple does not say what language a song is in. It is taken from, in this order: the genre, the
alphabet of the title, the film the song is from, and the artist, whose language is read from all
of their titles together (one title is too short to tell). A song none of these settle keeps an
empty language: it can be found, but not by "turkish songs".

Songs the two older lists already have are left out. Those get their language, cover and explicit
mark from here instead, in datasets/music/song_details.csv and the cover cache.

Answers are kept in datasets/music/apple, so a run that stops is continued by the next one, and a
later run only asks for the new charts. Searches are paced to Apple's limit of 20 a minute; the
first run has a few thousand artists to find and takes a while.

    python -m scripts.fetch_world_songs                      # charts, artists and songs
    python -m scripts.fetch_world_songs --find-artists 200   # looks up at most 200 more names
    python -m scripts.sync_new_titles --apply                # adds the songs to the catalogue
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yaml

from backend.languages import INDIAN, language_name
from backend.web_lookup import new_session
from scripts.backfill_cover_art import (
    OTHER_RECORDINGS, _artist_names, _plain, _title_parts, _without_guests, load_cache, save_cache,
)
from scripts.fetch_world_books import english_words

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTISTS_PATH = PROJECT_ROOT / "config" / "world_artists.yaml"
FILMS_PATH = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_movies.csv"
DEFAULT_OUT = PROJECT_ROOT / "datasets" / "music" / "apple" / "world_songs.csv"
# The older lists by the name of their source, and what is found out about their songs.
OLDER_LISTS = {
    "spotify_songs": PROJECT_ROOT / "datasets" / "music" / "songs" / "spotify_songs.csv",
    "lastfm_api": PROJECT_ROOT / "datasets" / "music" / "lastfm" / "lastfm_tracks.csv",
}
DETAILS_PATH = PROJECT_ROOT / "datasets" / "music" / "song_details.csv"

OUTPUT_COLUMNS = [
    "track_id", "track_name", "track_artist", "track_album_name", "track_album_release_date",
    "playlist_genre", "playlist_subgenre", "track_popularity", "language", "film", "explicit", "image_url",
]

MOST_PLAYED = "https://rss.applemarketingtools.com/api/v2/{country}/music/most-played/100/songs.json"
GENRE_CHART = "https://itunes.apple.com/{country}/rss/topsongs/limit=200/genre={genre}/json"
ITUNES = "https://itunes.apple.com/"
WIKIDATA = "https://query.wikidata.org/sparql"
SECONDS_BETWEEN = 3.1

# Every country with a chart, and the languages its own songs are likely to be in.
COUNTRIES = {
    "in": "hi pa ta te ml kn bn mr", "pk": "ur pa", "lk": "si ta", "np": "ne", "mv": "", "bt": "dz", "af": "fa ps",
    "kr": "ko", "jp": "ja", "cn": "zh", "hk": "cn zh", "mo": "cn zh", "tw": "zh nan", "mn": "mn",
    "th": "th", "vn": "vi", "id": "id jv", "my": "ms zh", "sg": "zh ms", "bn": "ms", "ph": "tl", "kh": "km", "la": "lo", "mm": "my",
    "kz": "kk ru", "uz": "uz ru", "kg": "ky ru", "tj": "tg ru", "tm": "tk ru", "az": "az tr ru", "am": "hy ru", "ge": "ka ru",
    "sa": "ar", "ae": "ar", "eg": "ar", "jo": "ar", "lb": "ar", "kw": "ar", "qa": "ar", "om": "ar", "bh": "ar", "iq": "ar ku",
    "ye": "ar", "ly": "ar", "dz": "ar fr", "tn": "ar fr", "ma": "ar fr", "mr": "ar fr", "il": "he ar", "tr": "tr ku",
    "fr": "fr", "be": "nl fr", "ch": "de fr it", "lu": "fr de lb", "de": "de", "at": "de", "it": "it", "es": "es ca eu gl",
    "pt": "pt", "nl": "nl", "se": "sv", "no": "no", "dk": "da", "fi": "fi sv", "is": "is", "pl": "pl", "cz": "cs sk", "sk": "sk cs",
    "hu": "hu", "ro": "ro", "md": "ro ru", "bg": "bg", "gr": "el", "cy": "el", "mt": "mt", "ru": "ru", "ua": "uk ru", "by": "ru be",
    "rs": "sr hr bs", "hr": "hr sr bs", "ba": "bs sr hr", "me": "sr hr", "si": "sl hr sr", "mk": "mk sr sq", "al": "sq", "xk": "sq",
    "lt": "lt ru", "lv": "lv ru", "ee": "et ru",
    "br": "pt", "mx": "es", "ar": "es", "co": "es", "cl": "es", "pe": "es", "ve": "es", "ec": "es", "bo": "es", "py": "es gn",
    "uy": "es", "gt": "es", "sv": "es", "hn": "es", "ni": "es", "cr": "es", "pa": "es", "do": "es", "ht": "ht fr",
    "ng": "yo ig ha", "gh": "ak", "ke": "sw", "tz": "sw", "ug": "lg sw", "rw": "rw", "et": "am", "za": "zu xh af st tn", "zw": "sn",
    "zm": "bem ny", "mw": "ny", "mg": "mg fr", "sn": "wo fr", "ml": "bm fr", "ci": "fr", "cm": "fr", "cd": "ln fr", "cg": "ln fr",
    "ga": "fr", "bj": "fr", "bf": "fr", "ne": "ha fr", "ao": "pt", "mz": "pt", "cv": "kea pt", "gm": "wo", "na": "af", "bw": "tn",
    "us": "", "gb": "", "ca": "fr", "au": "", "ie": "", "nz": "mi", "jm": "", "tt": "", "bb": "", "fj": "fj",
}

# Genres that are sung in one language, by the name they carry in the English stores ...
GENRE_LANGUAGE = {
    name: code for code, names in {
        "ta": "Tamil", "te": "Telugu", "hi": "Bollywood", "ml": "Malayalam", "kn": "Kannada", "mr": "Marathi", "gu": "Gujarati",
        "bn": "Bengali|Rabindra Sangeet", "bho": "Bhojpuri", "bgc": "Haryanvi", "or": "Odia", "as": "Assamese", "pa": "Punjabi|Punjabi Pop",
        "raj": "Rajasthani", "ur": "Urdu|Ghazals", "ko": "K-Pop|Korean Folk-Pop|Korean Indie|Korean Rock|Korean Hip-Hop|Korean Trad Song|Trot",
        "ja": "J-Pop|Enka|Kayokyoku|Anime|Japanese Pop", "zh": "Mandopop|C-Pop|Chinese Alt|Chinese Hip-Hop|Chinese Rock|Chinese Regional Folk",
        "cn": "Cantopop/HK-Pop", "nan": "Tai-Pop|Taiwanese Folk", "th": "Thai Pop|Thai Country|T-Pop", "id": "Indo Pop|Dangdut",
        "ms": "Malaysian Pop|Dini", "tl": "Pinoy Pop|Original Pilipino Music|Manilla Sound", "fa": "Farsi", "he": "Israeli",
        "ar": "Arabic|Arabic Pop|Khaleeji|Khaleeji Jalsat|Khaleeji Shailat|Levant|Dabke|North African|Maghreb Rai|Egyptian Pop|Iraqi Pop|"
              "Khaleeji Pop|Levant Pop|Maghreb Pop|Egyptian Hip-Hop|Khaleeji Hip-Hop|Levant Hip-Hop|Maghreb Hip-Hop|Indie Egyptian|"
              "Indie Levant|Indie Maghreb|Egyptian Tarab|Iraqi Tarab|Khaleeji Tarab|Tarab|Electro-Cha'abi|Iraqi Folk|Khaleeji Folk",
        "tr": "Turkish|Turkish Pop|Turkish Rock|Turkish Alternative|Turkish Hip-Hop/Rap|Arabesque|Fantezi|Halk|Sanat|Özgün",
        "ru": "Russian|Bard in Russian|Chanson in Russian|Romance in Russian|Pop in Russian|Rock in Russian|Hip-Hop in Russian",
        "pt": "Axé|Baile Funk|Bossa Nova|Forró|Frevo|MPB|Pagode|Samba|Sertanejo|Fado|Brazilian",
        "es": "Baladas y Boleros|Urbano latino|Pop Latino|Raíces|Música Mexicana|Música tropical|Rock y Alternativo|Flamenco|Latin Rap|"
              "Pop in Spanish|Regional Mexican|Salsa and Tropical",
        "de": "Deutschpop|Deutschrap|German Pop|German Folk", "fr": "French Pop", "af": "Afrikaans", "zu": "Maskandi", "sw": "Bongo-Flava",
        "wo": "Mbalax", "ln": "Soukous|Ndombolo|Kwassa", "sn": "Chimurenga", "yo": "Fuji", "bo": "Tibetan Native Music",
    }.items() for name in names.split("|")
}
# ... and the number each has in the store's charts, with the countries to ask.
GENRE_CHARTS = {
    "in us gb ca au ae sg my": "1264 1265 1263 100035 100036 100037 100038 100046 100034 100040 100041 100042 100039 100045 100033 "
                               "100043 100044 1278 1185 1266",
    "us jp hk tw gb": "51 1252 1231 1249 1242", "jp us": "27 28 29 30", "tw hk sg my us": "1253 1250 1251 1230 1241 1248 1254 1239",
    "th us": "1260 1294 50000163", "id my sg": "1259 1274", "my sg": "1255 1271", "ph us ca": "1256 1257 1258",
    "us gb de ca se": "1282", "il us": "1283", "tr de": "100069 100070 100071 100072 1280 1272 1273 100066",
    "ae sa eg lb jo us": "1286 1284 100079 1285 100081 100090 100089 100092 100088 100091 100094 100093 100095 100086 100085 100087",
    "ru kz us de": "100075 1270 100074 100076 100077 100078", "br pt us": "1220 1229 1221 1223 1225 1226 1227 1228", "pt": "1297",
    "mx es ar co us": "1121 1120 1119 1117 1118 1123 1124", "es": "1295", "de at ch": "50000133 50000136 50000066", "fr ca be": "50000064",
    "za": "1281 100073", "ke tz ug": "100053", "fr sn": "100060 100063 100061", "zw": "50000142", "ng": "50000145", "us": "1240",
}
# The language of a title written in an alphabet of its own. The rest need the artist.
ALPHABET_LANGUAGE = {
    "HANGUL": "ko", "HIRAGANA": "ja", "KATAKANA": "ja", "THAI": "th", "KHMER": "km", "MYANMAR": "my", "LAO": "lo", "TAMIL": "ta",
    "TELUGU": "te", "KANNADA": "kn", "MALAYALAM": "ml", "BENGALI": "bn", "GURMUKHI": "pa", "GUJARATI": "gu", "ORIYA": "or",
    "SINHALA": "si", "GEORGIAN": "ka", "ARMENIAN": "hy", "HEBREW": "he", "GREEK": "el", "ETHIOPIC": "am", "TIBETAN": "bo",
}
# Alphabets shared by several languages: the likeliest, unless the country or the artist says otherwise.
SHARED_ALPHABETS = {
    "CJK": "zh cn nan ja", "CYRILLIC": "ru uk be bg sr mk kk ky mn tg", "ARABIC": "ar fa ur ps sd ku", "DEVANAGARI": "hi mr ne bho raj",
}
NOT_MUSIC = {"Karaoke", "Fitness & Workout", "Comedy", "Spoken Word", "Sound Effects", "Audiobooks", "Standup Comedy", "Tribute"}
OTHER_CUTS = OTHER_RECORDINGS | set("8d lofi mashup mashups ringtone dialogue dialogues jukebox teaser trailer reverb bgm medley".split())
# In this many countries' charts at once, an artist says nothing about any one country.
WORLDWIDE = 12

_FROM_FILM = re.compile(r"\s*[(\[]\s*(?:from|music from)\s+(?:the\s+(?:film|movie|motion picture)\s+)?[\"“‘'](.+?)[\"”’'].*$", re.IGNORECASE)
_SOUNDTRACK = re.compile(
    r"\s*(?:[(\[]|-\s)\s*(?:original\s+(?:motion\s+picture\s+)?(?:soundtrack|score)|music from the|original background|ost\b).*$", re.IGNORECASE)


# ------------------------------------------------------------------ asking Apple
class Store:
    """The iTunes store's search and lookup, no faster than Apple allows, with what it said kept on disk."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.session = new_session(patient=True)
        self.songs: dict[str, dict] = self._read("songs.json")          # song number: its details
        self.top_songs: dict[str, list[str]] = self._read("top_songs.json")  # artist number: song numbers, best known first
        self.artists: dict[str, list[str]] = self._read("artists.json")  # "store|name": artist numbers
        self.more_songs: dict[str, list[str]] = self._read("more_songs.json")  # as top_songs, asked for the older songs
        self._next = 0.0

    def _read(self, name: str) -> dict:
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for name in ("songs", "top_songs", "artists", "more_songs"):
            draft = self.folder / f"{name}.tmp"
            draft.write_text(json.dumps(getattr(self, name), ensure_ascii=False), encoding="utf-8")
            os.replace(draft, self.folder / f"{name}.json")

    def ask(self, path: str, **params) -> list[dict] | None:
        """The results, or None when Apple would not answer."""
        for pause in (0, 30, 90):
            time.sleep(max(0.0, self._next - time.monotonic()) + pause)
            self._next = time.monotonic() + SECONDS_BETWEEN
            try:
                response = self.session.get(ITUNES + path, params={"lang": "en_us", **params}, timeout=90)
                if response.ok:
                    return response.json().get("results") or []
            except (requests.RequestException, ValueError):
                pass
        return None

    def _keep(self, found: Iterable[dict], store: str) -> list[dict]:
        kept = []
        for item in found:
            if item.get("wrapperType") != "track" or item.get("kind") != "song" or not item.get("trackName"):
                continue
            song = {
                "id": str(item["trackId"]), "title": item["trackName"], "artist": item.get("artistName", ""),
                "artist_id": str(item.get("artistId", "")), "album": item.get("collectionName", ""),
                "released": str(item.get("releaseDate", ""))[:10], "genre": item.get("primaryGenreName", ""),
                "explicit": item.get("trackExplicitness") == "explicit", "cover": item.get("artworkUrl100", ""), "store": store,
            }
            self.songs.setdefault(song["id"], song)
            kept.append(song)
        return kept

    def fetch_songs(self, numbers: Iterable[str], stores: Iterable[str]) -> None:
        """Details of songs known by number, from the first of these stores that sells each."""
        for store in stores:
            missing = [number for number in dict.fromkeys(numbers) if number not in self.songs]
            for start in range(0, len(missing), 150):
                self._keep(self.ask("lookup", id=",".join(missing[start:start + 150]), country=store, entity="song") or [], store)

    def fetch_top_songs(self, numbers: Iterable[str], store: str, limit: int, into: dict[str, list[str]] | None = None) -> None:
        """The best-known songs of artists, many artists to a question."""
        into = self.top_songs if into is None else into
        missing = [number for number in dict.fromkeys(numbers) if number not in into]
        at_once = max(10, min(50, 1000 // limit))
        for start in range(0, len(missing), at_once):
            part = missing[start:start + at_once]
            found = self.ask("lookup", id=",".join(part), country=store, entity="song", limit=limit)
            if found is None:
                continue
            # Each artist comes before their songs; a song's own artist number may be a duet partner's.
            songs: dict[str, list[str]] = {number: [] for number in part}
            current = ""
            for item in found:
                if item.get("wrapperType") == "artist":
                    current = str(item.get("artistId", ""))
                elif current in songs:
                    songs[current] += [song["id"] for song in self._keep([item], store)]
            into.update({number: list(dict.fromkeys(found)) for number, found in songs.items()})
            self.save()

    def find_artist(self, name: str, store: str) -> list[str] | None:
        """The numbers of up to three artists of exactly this name."""
        found = self.ask("search", term=name, country=store, media="music", entity="musicArtist", limit=25)
        if found is None:
            return None
        same = [str(item["artistId"]) for item in found if _plain(item.get("artistName", "")) == _plain(name)]
        return list(dict.fromkeys(same))[:3]


def country_charts(session: requests.Session) -> dict[str, list[dict]]:
    """Today's 100 most played songs of every country that has a chart. The others answer with an error."""

    def chart(country: str) -> tuple[str, list[dict]]:
        try:
            response = session.get(MOST_PLAYED.format(country=country), timeout=25)
            return country, response.json()["feed"]["results"] if response.ok else []
        except (requests.RequestException, ValueError, KeyError):
            return country, []

    with ThreadPoolExecutor(8) as pool:
        return {country: songs for country, songs in pool.map(chart, COUNTRIES) if songs}


def genre_charts(session: requests.Session) -> dict[tuple[str, str], list[str]]:
    """(genre, country): the numbers of its best-selling songs, best first."""

    def chart(key: tuple[str, str]) -> tuple[tuple[str, str], list[str]]:
        try:
            response = session.get(GENRE_CHART.format(country=key[1], genre=key[0]), timeout=25)
            entries = response.json()["feed"].get("entry", []) if response.ok else []
        except (requests.RequestException, ValueError, KeyError):
            return key, []
        entries = entries if isinstance(entries, list) else [entries]
        return key, [entry["id"]["attributes"]["im:id"] for entry in entries]

    keys = [(genre, country) for countries, genres in GENRE_CHARTS.items() for genre in genres.split() for country in countries.split()]
    with ThreadPoolExecutor(4) as pool:
        return {key: songs for key, songs in pool.map(chart, keys) if songs}


def numbers_from_wikidata(session: requests.Session, names: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Name: the Apple artist numbers Wikidata has under it, the best-known bearer first."""

    def ask(part: list[tuple[str, str]]) -> list[dict]:
        labels = " ".join(
            json.dumps(name, ensure_ascii=False) + "@" + tag
            for name, language in part for tag in dict.fromkeys(("en", "mul", language if len(language) == 2 and language != "cn" else "en"))
        )
        query = ("SELECT ?name ?number ?known WHERE { VALUES (?name) { (%s) } ?artist rdfs:label|skos:altLabel ?name ; "
                 "wdt:P2850 ?number ; wikibase:sitelinks ?known . }" % labels.replace(" \"", ") (\""))
        try:
            response = session.post(WIKIDATA, data={"query": query, "format": "json"}, timeout=70)
            return response.json()["results"]["bindings"] if response.ok else []
        except (requests.RequestException, ValueError):
            return []

    found: dict[str, set[tuple[int, str]]] = defaultdict(set)
    with ThreadPoolExecutor(3) as pool:
        for rows in pool.map(ask, [names[start:start + 120] for start in range(0, len(names), 120)]):
            for row in rows:
                found[row["name"]["value"]].add((int(row["known"]["value"]), row["number"]["value"]))
    return {name: [number for _, number in sorted(numbers, reverse=True)][:3] for name, numbers in found.items()}


# ------------------------------------------------------------------ what language a song is in
def alphabet(text: str) -> str:
    """The alphabet most of its letters are in: "LATIN", "TAMIL", "CJK" ..."""
    letters = Counter(unicodedata.name(ch, "?").split()[0] for ch in text if ch.isalpha())
    # "Sekong" beside its Khmer spelling: the Latin letters are there for foreigners.
    if len(letters) > 1 and sum(letters.values()) - letters["LATIN"] > 1:
        del letters["LATIN"]
    # Japanese titles are mostly Chinese characters; a single kana settles it.
    for kana in ("HIRAGANA", "KATAKANA"):
        if letters.get(kana):
            return kana
    return letters.most_common(1)[0][0] if letters else ""


def film_of(title: str, album: str) -> tuple[str, str]:
    """(the song's own title, the film it is from or "")."""
    match = _FROM_FILM.search(title)
    if match and match.start():
        return title[:match.start()].strip(), match.group(1).strip()
    if _SOUNDTRACK.search(album):
        return title, _SOUNDTRACK.sub("", album).strip(" -\"“”")
    return title, ""


class Detector:
    """Which of a few languages a text in Latin or another shared alphabet is most likely in."""

    def __init__(self):
        from langid.langid import LanguageIdentifier, model

        self._model = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self._all = set(self._model.nb_classes)

    def knows(self, language: str) -> bool:
        return language in self._all

    def __call__(self, text: str, languages: Iterable[str] = ()) -> tuple[str, float]:
        languages = [language for language in languages if language in self._all]
        self._model.set_languages(languages or None)
        return self._model.classify(text)


class TitleModel:
    """Which of a few languages an artist's titles are in, learned from songs whose language is settled.

    The detector knows languages as they are written. In the stores a Tamil or Greek title is
    mostly in Latin letters, and only other titles spelled that way show what those look like.
    On artists it had not seen, 95% of the languages it gave were right (English put aside).
    """

    SURE = 6.0  # natural log of how much likelier the first language is than the second
    FEWEST_TITLES = 60  # fewer do not show what a language looks like

    def __init__(self, examples: Iterable[tuple[str, str]]):
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.naive_bayes import MultinomialNB

        examples = list(dict.fromkeys(examples))
        counts = Counter(language for _, language in examples)
        titles, languages = zip(*(example for example in examples if counts[example[1]] >= self.FEWEST_TITLES))
        self._pieces = CountVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=min(3, 1 + len(titles) // 1000), binary=True)
        model = MultinomialNB(alpha=0.02, fit_prior=False).fit(self._pieces.fit_transform(titles), languages)
        self._weights = model.feature_log_prob_.T  # a row for each piece: a title needs a few dozen of them
        self._place = {language: place for place, language in enumerate(model.classes_)}

    def __call__(self, text: str, languages: Iterable[str] = ()) -> tuple[str, float]:
        """The likeliest of these languages, or of all, and how far it is ahead of the next."""
        languages = list(dict.fromkeys(languages or self._place))
        # With one of them unknown, the best of the others proves nothing.
        if len(languages) < 2 or any(language not in self._place for language in languages):
            return "", 0.0
        scores = self._weights[self._pieces.transform([text]).indices].sum(axis=0)[[self._place[language] for language in languages]]
        second, first = scores.argsort()[-2:]
        return str(languages[first]), float(scores[first] - scores[second])


# Languages without charts of their own, and those their singers are filed under.
_SPOKEN_BESIDE = ("ber ar fr", "su jv id", "ku tr ar fa", "bo zh ug", "yi he", "rom ro sr hu", "ps fa ur")


def _sung_together(one: str, other: str) -> bool:
    """Whether one singer may well sing in both: Kannada and Hindi, Javanese and Indonesian."""
    pair, subcontinent = {one, other}, {*INDIAN, "ur", "ne", "si"}
    return pair <= subcontinent or any(pair <= set(spoken.split()) for spoken in (*COUNTRIES.values(), *_SPOKEN_BESIDE))


def _accented(song: dict) -> bool:
    """Whether a title in Latin letters has one with an accent."""
    return any(ord(char) > 127 and unicodedata.name(char, "").startswith("LATIN") for char in unicodedata.normalize("NFC", _title_words(song["title"])))


class Labeller:
    """The language of each song, from its genre, its alphabet, its film and its artist."""

    def __init__(self, detect, film_languages: dict[str, set[str]]):
        self.detect = detect
        self.film_languages = film_languages
        self.model: TitleModel | None = None
        self.english_words: set[str] = set()

    def learn(self, songs: Iterable[tuple[dict, str]], english: Iterable[str], vocabulary: Iterable[str] = ()) -> None:
        """Learn what titles look like from (song, the language its artist is listed for or ""), and what words
        are English: those of English titles, and those of ``vocabulary`` that no song elsewhere is called."""
        examples = [(_title_words(song["title"]), self.own_language(song) or language) for song, language in songs]
        elsewhere = {word for title, language in examples if language not in ("", "en") and language not in _USUALLY_ROMANISED
                     for word in _words(title)}
        english = [_title_words(title) for title in english]
        examples += [(title, "en") for title in english]
        counts = Counter(word for title in english for word in set(_words(title)))
        self.english_words = {word for word, count in counts.items() if count >= 3} | (set(vocabulary) - elsewhere)
        self.model = TitleModel((title, language) for title, language in examples if language and alphabet(title) == "LATIN")

    def own_language(self, song: dict) -> str:
        """What the song itself settles, or ""."""
        by_genre = GENRE_LANGUAGE.get(song["genre"], "")
        if by_genre:
            return by_genre
        return ALPHABET_LANGUAGE.get(alphabet(song["title"]), "")

    def film_language(self, song: dict) -> str:
        languages = self.film_languages.get(_plain(film_of(song["title"], song["album"])[1]), set())
        return next(iter(languages)) if len(languages) == 1 else ""

    def _titles(self, songs: list[dict]) -> str:
        return " . ".join(dict.fromkeys(_title_words(song["title"]) for song in songs))

    def fits(self, language: str, songs: list[dict]) -> bool:
        """Whether songs found under a listed artist's name are in the language they are listed for."""
        if not songs:
            return False
        settled = [self.own_language(song) for song in songs]
        if settled.count(language) >= max(2, 0.2 * len(songs)):
            return True
        text = self._titles(songs)
        script = alphabet(text)
        if language in SHARED_ALPHABETS.get(script, "").split():
            return True
        if script in SHARED_ALPHABETS and sum(alphabet(song["title"]) == script for song in songs) >= 0.8 * len(songs):
            return False  # a few Russian songs are no surprise from a singer in Tallinn; nothing else is
        other = self.sings_mostly(songs, share=0.8)
        elsewhere = other and not _sung_together(language, other)
        if script == "LATIN" and self.detect.knows(language) and language not in _USUALLY_ROMANISED:
            return self.detect(text, (language, "en"))[0] == language and not (elsewhere and self.detect(text)[0] == other)
        if elsewhere:
            return False  # EVE of Seoul, not Eve of Tokyo
        if script == "LATIN" and language in _WITHOUT_ACCENTS and sum(map(_accented, songs)) >= 0.15 * len(songs):
            return False  # Deva of Budapest, not the composer of Chennai
        # Nothing here can tell Igbo from Shona, or Greek in Latin letters. English it can tell: a namesake.
        found, sure = self.detect(text)
        return not (found == "en" and sure > 0.8)

    def sings_mostly(self, songs: list[dict], share: float = 0.4) -> str:
        """The language that the genres or alphabets of many of these songs settle, or ""."""
        settled = Counter(filter(None, map(self.own_language, songs)))
        language, count = settled.most_common(1)[0] if settled else ("", 0)
        return language if count >= max(2, share * len(songs)) else ""

    def of_artist(self, songs: list[dict], candidates: Iterable[str], worldwide: bool = False) -> str:
        """The language an artist in the charts sings in, out of those of the countries they chart in.

        In the charts all over the world, a few titles in English words are enough.
        """
        if not songs:
            return ""
        settled = Counter(filter(None, map(self.own_language, songs)))
        if settled:
            (language, count), *others = settled.most_common()
            if others and 2 * others[0][1] > count:
                return ""  # a film singer with songs in several languages
            if count >= 0.4 * len(songs):
                return language
            if count > 1:
                candidates = [language]
        candidates = list(dict.fromkeys(candidates))
        titles = {_title_words(song["title"]) for song in songs}
        in_english = sum(self._english_part(title) >= (0.5 if worldwide else 1) for title in titles) / len(titles)
        if in_english >= 0.5 if worldwide else in_english >= 0.7 and len(titles) >= 4 and _USUALLY_ROMANISED.isdisjoint(candidates):
            return "en"
        text = self._titles(songs)
        script = alphabet(text)
        if script in SHARED_ALPHABETS:
            possible = [code for code in SHARED_ALPHABETS[script].split() if code in candidates] or SHARED_ALPHABETS[script].split()[:1]
            return possible[0] if len(possible) == 1 else self.detect(text, possible)[0]
        if script != "LATIN" or len(text) < 25 or self.model is None:
            return ""
        if candidates and all(self.detect.knows(code) and code not in _USUALLY_ROMANISED for code in candidates):
            language, sure = self.detect(text, [*candidates, "en"])
            return language if sure > 0.9 else ""
        language, sure = self.model(text, [*candidates, "en"] if candidates else ())
        # Without a country to go by, only English is common enough to be told from everything else.
        return language if sure >= TitleModel.SURE and (candidates or language == "en") else ""

    def _english_part(self, title: str) -> float:
        words = _words(title)
        return sum(word in self.english_words for word in words) / len(words) if words else 0.0

    def looks_english(self, song: dict) -> bool:
        """For a singer known to sing in English: a title half in English words, or one that looks like them."""
        title = _title_words(song["title"])
        part = self._english_part(title)
        if part == 1 or self.model is None:
            return part == 1
        among = ("en", "es", "fr", "pt", "it", "de") if part >= 0.5 else ()  # "Hay que venir al sur" is half English to a word list
        return self.model(title, among)[0] in (("en", "") if among else ("en",))

    def clearly_another(self, song: dict, language: str) -> bool:
        """Whether a title says that a singer of this language sings in English or French for once.

        Not where English titles are the custom: "Love Shot" is sung in Korean.
        """
        title = _title_words(song["title"])
        if self.model is None or language in _USUALLY_ROMANISED or alphabet(title) != "LATIN":
            return False
        found, sure = self.model(title, (language, "en", "fr"))
        return found != language and sure >= TitleModel.SURE


# Written in Latin letters in the stores, their titles look like no language the detector knows.
_USUALLY_ROMANISED = frozenset("hi ta te ml kn bn mr pa gu or as ur ne si ar fa he el ru uk bg mk th ka hy am ko ja zh km mn kk ky".split())
# ... of which these, spelled in Latin letters, have next to no accents.
_WITHOUT_ACCENTS = frozenset(INDIAN) | {"ur", "uz", "kk", "ky", "tg", "ar", "fa", "he", "ka", "hy", "km", "my", "lo", "th", "ne", "si"}


_NEIGHBOURS = {"sr": "rs", "hr": "hr", "bs": "ba"}


def _words(title: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", title.lower().replace("'", "").replace("’", ""))


def _title_words(title: str) -> str:
    return re.sub(r"[(\[].*?[)\]]", " ", _without_guests(title)).strip()


def is_other_cut(title: str) -> bool:
    """Karaoke, remixes, ringtones and the like, of which every hit has dozens."""
    return bool(set(re.findall(r"[a-z0-9]+", title.casefold().replace("lo-fi", "lofi"))) & OTHER_CUTS)


def written_separately(songs: Iterable[dict]) -> dict[str, str]:
    """Artist line: the same with commas between people. "Simon & Garfunkel" stay one name."""
    lines = Counter((song["artist"], song["artist_id"]) for song in songs)
    songs_under: Counter[str] = Counter()
    for (line, _), count in lines.items():
        songs_under[line.casefold()] += count
    apart: dict[str, str] = {}
    # The number with most songs under a line comes last and decides.
    for (line, number), count in sorted(lines.items(), key=lambda entry: entry[1]):
        first, *others = re.split(r", | & ", line)
        # A band keeps its own number and name; the first singer of a duet has songs of their own under theirs,
        # or everyone in it has at least as many without the others.
        alone = [songs_under[name.casefold()] for name in (first, *others)]
        band = count >= 3 and (first, number) not in lines and (
            min(alone) < songs_under[line.casefold()] if len(alone) == 2 else not any(alone))
        backing = {name for name in others if name.lower().startswith("the ") and name.casefold() not in songs_under}
        apart[line] = line if band else re.sub(
            r" & (?=(.*))", lambda found: " & " if re.split(r", | & ", found[1])[0] in backing else ", ", line)
    return apart


# ------------------------------------------------------------------ putting it together
def popularity_in_charts(places: dict[str, int]) -> float:
    """0-100, the scale of the catalogue's other songs, from {country: place}.

    A number one at home stands at 75, among the well-known songs but below the ones the
    whole world plays; every further country adds to it.
    """
    return 45 + 30 * (1 - (min(places.values()) - 1) / 100) + min(20, 2 * (len(places) - 1))


def listed_artists(path: Path = ARTISTS_PATH) -> dict[str, dict]:
    """Language: its store, how many songs of each artist to take, and the artists' names."""
    listed = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        language: {"store": entry.get("store", "us"), "songs": int(entry.get("songs", 20)),
                   "artists": [name.strip() for name in entry["artists"].split(";") if name.strip()]}
        for language, entry in listed.items()
    }


def choose_songs(
    store: Store,
    labeller: Labeller,
    listed: dict[str, dict],
    charts: dict[str, list[dict]],
    by_genre: dict[tuple[str, str], list[str]],
    english: Iterable[str] = (),
    vocabulary: Iterable[str] = (),
    chart_artist_songs: int = 6,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every song worth adding, with its language and popularity, one row per song.

    Also the language of every song Apple told of, by its number.
    """
    places: dict[str, dict[str, int]] = defaultdict(dict)
    for country, songs in charts.items():
        for place, song in enumerate(songs, 1):
            places[song["id"]][country] = place
    points: dict[str, float] = {number: popularity_in_charts(where) for number, where in places.items()}
    for songs in by_genre.values():
        for place, number in enumerate(songs):
            points[number] = max(points.get(number, 0.0), 60 - 0.2 * place)

    # The artists people named, checked against the language they are listed for.
    languages_of: dict[str, set[str]] = defaultdict(set)
    best_known: dict[str, int] = {}
    for language, entry in listed.items():
        for name in entry["artists"]:
            for number in store.artists.get(f"{entry['store']}|{name}", []):
                songs = [store.songs[song] for song in store.top_songs.get(number, []) if song in store.songs]
                # In the charts at home nobody is a mere namesake, however many of the titles are in English.
                at_home = any(language in COUNTRIES[country].split() for song in songs for country in places.get(song["id"], ()))
                if at_home or labeller.fits(language, songs):
                    languages_of[number].add(language)
                    if language in INDIAN:  # listed for Kannada, but most of what Sonu Nigam sings is Hindi: a song of his can be either
                        languages_of[number] |= {labeller.sings_mostly(songs)} - {""}
                    best_known[number] = max(best_known.get(number, 0), entry["songs"])
                    break  # the best-known bearer of the name who sings in this language
    listed_numbers = set(languages_of)
    labeller.learn(
        ((song, next(iter(languages_of[song["artist_id"]])) if len(languages_of.get(song["artist_id"], ())) == 1 else "")
         for song in store.songs.values()), english, vocabulary)

    # The artists in the charts, and those who sing with a listed one.
    charted: dict[str, set[str]] = defaultdict(set)
    likely: dict[str, set[str]] = defaultdict(set)
    songs_of: dict[str, list[str]] = defaultdict(list)
    for number, song in store.songs.items():
        songs_of[song["artist_id"]].append(number)
        if number in places:
            charted[song["artist_id"]] |= set(places[number])
    for (_, country), songs in by_genre.items():
        for number in songs:
            if number in store.songs:
                likely[store.songs[number]["artist_id"]] |= set(COUNTRIES[country].split())
    for artist in listed_numbers:
        for number in store.top_songs.get(artist, []):
            likely[store.songs[number]["artist_id"]] |= languages_of[artist]
    for artist in sorted(set(charted) | set(likely)):
        if artist in listed_numbers:
            continue
        countries = charted.get(artist, set())
        candidates = set(likely.get(artist, ()))
        if len(countries) <= WORLDWIDE:
            candidates.update(code for country in countries for code in COUNTRIES[country].split())
        known = dict.fromkeys(store.top_songs.get(artist, []) + songs_of[artist])
        language = labeller.of_artist([store.songs[number] for number in known if number in store.songs], sorted(candidates),
                                      worldwide=len(countries) > WORLDWIDE)
        if language in _NEIGHBOURS:  # one language to a detector; the charts say where the singer is from
            language = next((code for code, home in _NEIGHBOURS.items() if home in countries), language)
        if language:
            languages_of[artist].add(language)
            if language != "en" and artist in charted:
                best_known[artist] = chart_artist_songs

    for artist, count in best_known.items():
        start, step = (64, 0.6) if artist in listed_numbers else (52, 1.5)
        for place, number in enumerate(store.top_songs.get(artist, [])[:count]):
            points[number] = max(points.get(number, 0.0), start - step * place)

    def language_of(song: dict) -> str:
        settled = labeller.own_language(song) or labeller.film_language(song)
        known = languages_of.get(song["artist_id"], set())
        if settled or len(known) != 1:
            return settled
        language = next(iter(known))
        if language == "en":
            return language if song["artist_id"] in listed_numbers or labeller.looks_english(song) else ""
        return "" if labeller.clearly_another(song, language) else language

    rows = []
    apart = written_separately(store.songs.values())
    for number, value in points.items():
        song = store.songs.get(number)
        if song is None or song["genre"] in NOT_MUSIC or is_other_cut(song["title"]):
            continue
        title, film = film_of(song["title"], song["album"])
        language = language_of(song)
        name = language_name(language)
        rows.append({
            "track_id": number, "track_name": title, "track_artist": apart[song["artist"]],
            "track_album_name": song["album"], "track_album_release_date": song["released"], "playlist_genre": song["genre"],
            "playlist_subgenre": "" if language in ("", "en") or name.lower() in song["genre"].lower() else name,
            "track_popularity": round(min(value, 95)), "language": language, "film": film, "explicit": "yes" if song["explicit"] else "",
            "image_url": song["cover"].replace("100x100bb", "400x400bb"),
        })
    return one_of_each(pd.DataFrame(rows, columns=OUTPUT_COLUMNS)), {number: language_of(song) for number, song in store.songs.items()}


# Tags of the older lists that name a language. "latin" is Spanish, Portuguese or English.
TAG_LANGUAGE = {"k-pop": "ko", "kpop": "ko", "j-pop": "ja", "c-pop": "zh"}


def older_songs() -> pd.DataFrame:
    """The songs the catalogue had before Apple's, one row for each."""
    columns = ["track_id", "track_name", "track_artist", "track_album_name", "playlist_genre", "playlist_subgenre"]
    lists = [pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns).assign(source=source)
             for source, path in OLDER_LISTS.items() if path.exists()]
    return pd.concat(lists, ignore_index=True).drop_duplicates("track_id", ignore_index=True)


def describe_older(older: pd.DataFrame, store: Store, languages: dict[str, str], labeller: Labeller) -> tuple[pd.DataFrame, dict[str, str], set]:
    """What Apple's answers say about the older songs.

    Returns the details file's rows, {global id: cover}, and the (title, singer) keys not to add again.
    """
    same: dict[tuple, list[dict]] = defaultdict(list)
    sings_in: dict[str, set[str]] = defaultdict(set)
    for number, song in store.songs.items():
        if is_other_cut(song["title"]):
            continue
        parts = _title_parts(film_of(song["title"], song["album"])[0])
        for name in _artist_names(song["artist"]):
            same[parts, name].append(song)
        if languages.get(number):
            sings_in[_plain(song["artist"])].add(languages[number])

    of_singer: dict[str, str] = {}
    for singer, rows in older.groupby("track_artist"):
        tags = {tag.strip().lower() for column in ("playlist_genre", "playlist_subgenre") for line in rows[column] for tag in line.split(",")}
        known = {TAG_LANGUAGE[tag] for tag in tags if tag in TAG_LANGUAGE} or sings_in.get(_plain(singer), set())
        text = " . ".join(dict.fromkeys(map(_title_words, rows["track_name"])))
        if not known and alphabet(text) == "LATIN" and len(text) >= 25:
            language, sure = labeller.model(text, ("es", "pt", "en") if "latin" in tags else ())
            # Two opinions, as there is no country to go by.
            if sure >= TitleModel.SURE and labeller.detect(text)[0] == language:
                known = {language}
        of_singer[singer] = next(iter(known)) if len(known) == 1 else ""

    details, covers, have = [], {}, set()
    for row in older.itertuples(index=False):
        parts = _title_parts(row.track_name)
        keys = [(parts, name) for name in _artist_names(row.track_artist)]
        have.update(keys)
        matches = [song for key in keys for song in same.get(key, [])]
        song = next((song for song in matches if _plain(song["album"]) == _plain(row.track_album_name)), matches[0] if matches else None)
        language = labeller.own_language({"title": row.track_name, "genre": ""}) or (languages.get(song["id"], "") if song else "")
        if not language:
            language = of_singer[row.track_artist]
            as_song = {"title": row.track_name}
            if language and (not labeller.looks_english(as_song) if language == "en" else labeller.clearly_another(as_song, language)):
                language = ""
        if language or song:
            # Stores sell many songs in a clean version too, and the older lists do not say which one is theirs.
            explicit = "yes" if matches and all(match["explicit"] for match in matches) else ""
            details.append({"track_id": row.track_id, "language": language, "explicit": explicit})
        if song and song["cover"]:
            covers[f"music:{row.source}:{row.track_id}"] = song["cover"].replace("100x100bb", "400x400bb")
    return pd.DataFrame(details, columns=["track_id", "language", "explicit"]), covers, have


def without(songs: pd.DataFrame, have: set) -> pd.DataFrame:
    """The songs that are not among these (title, singer) keys."""
    known = [any((_title_parts(title), name) in have for name in _artist_names(artist))
             for title, artist in zip(songs["track_name"], songs["track_artist"])]
    return songs[[not one for one in known]].reset_index(drop=True)


def one_of_each(songs: pd.DataFrame) -> pd.DataFrame:
    """One row per song: a single, its album and its deluxe edition are the same recording."""
    songs = songs.sort_values("track_popularity", ascending=False, kind="stable")
    seen: set[tuple[str, str]] = set()
    keep = []
    for title, artist in zip(songs["track_name"], songs["track_artist"]):
        name = _title_parts(title)[0]
        keys = {(name, who) for who in _artist_names(artist)}
        keep.append(bool(keys) and not keys & seen)
        seen |= keys
    return songs[keep].reset_index(drop=True)


def english_vocabulary(path: Path = FILMS_PATH) -> set[str]:
    """The words TMDb describes films with."""
    return english_words(pd.read_csv(path, dtype=str, keep_default_na=False)["overview"]) if path.exists() else set()


def film_languages(path: Path = FILMS_PATH) -> dict[str, set[str]]:
    """Film title: the languages films of that title are in. Only the ones a song can be told from."""
    if not path.exists():
        return {}
    films = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "original_language" not in films:
        return {}
    languages: dict[str, set[str]] = defaultdict(set)
    for title, language in zip(films["title"], films["original_language"]):
        languages[_plain(title)].add(language)
    return languages


def known_numbers(store: Store, listed: dict[str, dict]) -> None:
    """Numbers for the listed names that need no search: from the charts, then from Wikidata."""
    in_charts: dict[str, list[str]] = defaultdict(list)
    for song in store.songs.values():
        if song["artist_id"] and song["artist_id"] not in in_charts[_plain(song["artist"])]:
            in_charts[_plain(song["artist"])].append(song["artist_id"])
    wanted = [(f"{entry['store']}|{name}", name, language) for language, entry in listed.items() for name in entry["artists"]]
    missing = [item for item in wanted if item[0] not in store.artists]
    for key, name, _ in missing:
        if in_charts.get(_plain(name)):
            store.artists[key] = in_charts[_plain(name)][:3]
    asked = [(name, language) for key, name, language in missing if key not in store.artists and "wikidata|" + name not in store.artists]
    if asked:
        found = numbers_from_wikidata(store.session, asked)
        store.artists.update({"wikidata|" + name: found.get(name, []) for name, _ in asked})
    for key, name, _ in missing:
        if key not in store.artists and store.artists.get("wikidata|" + name):
            store.artists[key] = store.artists["wikidata|" + name]
    store.save()


def names_to_search(store: Store, listed: dict[str, dict]) -> list[tuple[str, str]]:
    """(store, name) of the artists still without a number: every language's best-known first, Indian languages ahead."""
    waiting = []
    for language, entry in listed.items():
        names = [name for name in entry["artists"] if f"{entry['store']}|{name}" not in store.artists]
        waiting += [(place - 100 * (language in INDIAN), entry["store"], name) for place, name in enumerate(names)]
    return [(shop, name) for _, shop, name in sorted(waiting, key=lambda item: item[0])]


def fetch_listed_songs(store: Store, listed: dict[str, dict]) -> None:
    for entry in listed.values():
        numbers = [number for name in entry["artists"] for number in store.artists.get(f"{entry['store']}|{name}", [])]
        store.fetch_top_songs(numbers, entry["store"], entry["songs"])


def fetch_older_songs(store: Store, singers: Iterable[str]) -> None:
    """The best-known songs of the singers the catalogue already had, for the covers and languages of theirs."""
    names = list(dict.fromkeys(singers))
    known_numbers(store, {"en": {"store": "us", "artists": names, "songs": 50}})
    numbers = [number for name in names for number in store.artists.get(f"us|{name}", [])]
    print(f"{len(numbers):,} artists behind {len(names):,} names of the older songs", flush=True)
    store.fetch_top_songs(numbers, "us", 50, into=store.more_songs)


def fetch(store: Store, listed: dict[str, dict], charts: dict[str, list[dict]], by_genre: dict[tuple[str, str], list[str]]) -> None:
    """The songs of the charts, and the best-known songs of their artists and of the listed ones."""
    indian_genres = set(GENRE_CHARTS["in us gb ca au ae sg my"].split())
    store.fetch_songs([number for (genre, _), songs in by_genre.items() if genre in indian_genres for number in songs], ("in",))
    # The American store has English spellings of most names; what it does not sell keeps its own.
    store.fetch_songs([song["id"] for songs in charts.values() for song in songs] + [n for songs in by_genre.values() for n in songs], ("us",))
    for country, songs in charts.items():
        store.fetch_songs([song["id"] for song in songs], (country,))
    store.save()
    print(f"{len(store.songs):,} songs in the charts", flush=True)

    known_numbers(store, listed)
    fetch_listed_songs(store, listed)
    print(f"{len(store.top_songs):,} listed artists' songs", flush=True)

    countries_of: Counter = Counter()
    abroad = set()
    for country, songs in charts.items():
        artists = {store.songs[song["id"]]["artist_id"] for song in songs if song["id"] in store.songs} - {""}
        countries_of.update(artists)
        abroad |= artists if COUNTRIES[country] else set()
    store.fetch_top_songs(sorted(artist for artist in abroad if countries_of[artist] <= WORLDWIDE), "us", 15)
    print(f"{len(store.top_songs):,} artists' songs with those in the charts", flush=True)


def search_artists(store: Store, listed: dict[str, dict], limit: int) -> int:
    """Look the remaining names up one at a time. Returns how many are left."""
    waiting = names_to_search(store, listed)
    print(f"{min(limit, len(waiting)):,} artists to look up, about {min(limit, len(waiting)) * SECONDS_BETWEEN / 60:.0f} minutes", flush=True)
    for done, (shop, name) in enumerate(waiting[:limit], 1):
        numbers = store.find_artist(name, shop)
        if numbers is not None:
            store.artists[f"{shop}|{name}"] = numbers
        if done % 200 == 0:
            fetch_listed_songs(store, listed)
            store.save()
            print(f"  {done:,} looked up", flush=True)
    fetch_listed_songs(store, listed)
    store.save()
    return max(0, len(waiting) - limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--find-artists", type=int, default=10_000, help="look up at most this many listed names (default all)")
    parser.add_argument("--no-charts", action="store_true", help="only label again what is already on disk")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--details", type=Path, default=DETAILS_PATH, help="where to write what is found about the older songs")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    store = Store(args.out.parent)
    listed = listed_artists()
    today = args.out.parent / "charts.json"
    saved = json.loads(today.read_text(encoding="utf-8")) if today.exists() else {"on": ""}
    if not args.no_charts and saved["on"] != date.today().isoformat():  # an interrupted run goes on with its charts
        quick = new_session()
        charts = country_charts(quick)
        print(f"{len(charts)} country charts", flush=True)
        by_genre = genre_charts(quick)
        saved = {"on": date.today().isoformat(), "charts": charts, "genres": {"|".join(key): songs for key, songs in by_genre.items()}}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        today.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    charts = saved["charts"]
    by_genre = {tuple(key.split("|")): songs for key, songs in saved["genres"].items()}
    print(f"{len(charts)} country charts and {len(by_genre)} language charts of {saved['on']}", flush=True)

    def write() -> None:
        labeller = Labeller(Detector(), film_languages())
        older = older_songs()
        english = older.loc[older["playlist_genre"].isin(["rock", "r&b", "rap"]), "track_name"].unique()
        songs, languages = choose_songs(store, labeller, listed, charts, by_genre, english, english_vocabulary())
        details, covers, have = describe_older(older, store, languages, labeller)
        songs = without(songs, have)
        for table, path in ((songs, args.out), (details, args.details)):
            draft = path.with_suffix(".tmp")
            table.to_csv(draft, index=False, lineterminator="\n")
            os.replace(draft, path)
        cache = load_cache()
        missing = {song: cover for song, cover in covers.items() if not cache.get(song)}
        save_cache(cache | missing)
        print(f"older songs: {details['language'].ne('').sum():,} of {len(older):,} with a language, {len(missing):,} new covers", flush=True)
        named = songs["language"].replace("", pd.NA)
        print(f"{len(songs):,} songs, {named.notna().sum():,} with a language, in {named.nunique()} languages", flush=True)
        print(named.fillna("unknown").value_counts().head(60).to_dict(), flush=True)

    if not args.no_charts:
        fetch(store, listed, charts, by_genre)
        older, known = older_songs(), load_cache()
        without_cover = [not known.get(f"music:{source}:{number}") for source, number in zip(older["source"], older["track_id"])]
        fetch_older_songs(store, older.loc[without_cover, "track_artist"].value_counts().index)
        if args.find_artists:
            write()
            left = search_artists(store, listed, args.find_artists)
            if left:
                print(f"{left:,} listed artists still to look up", flush=True)
    write()


if __name__ == "__main__":
    main()
