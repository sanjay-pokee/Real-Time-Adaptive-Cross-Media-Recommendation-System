"""The languages in the catalogue: their names, and how a search asks for them.

"tamil movies", "korean thrillers", "sad hindi songs" and "movies in french" name a
language the way "90s movies" names a decade: it filters the results and leaves the
query. Matched as text it finds nothing useful, because no synopsis of a Tamil film
says that the film is in Tamil.

Codes are ISO 639-1, as TMDb gives them for films and shows, and ISO 639-3 for
languages without a two-letter code. TMDb writes Cantonese ``cn``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

NAMES = {
    "en": "English",
    # South Asia
    "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada", "bn": "Bengali",
    "mr": "Marathi", "pa": "Punjabi", "gu": "Gujarati", "or": "Odia", "as": "Assamese", "bho": "Bhojpuri",
    "bgc": "Haryanvi", "raj": "Rajasthani", "ks": "Kashmiri", "sa": "Sanskrit", "ur": "Urdu", "sd": "Sindhi",
    "ps": "Pashto", "ne": "Nepali", "si": "Sinhala", "dz": "Dzongkha",
    # East and South-East Asia
    "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "cn": "Cantonese", "nan": "Taiwanese", "mn": "Mongolian",
    "bo": "Tibetan", "ug": "Uyghur", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "jv": "Javanese",
    "su": "Sundanese", "ms": "Malay", "tl": "Filipino", "km": "Khmer", "my": "Burmese", "lo": "Lao",
    # Middle East and Central Asia
    "ar": "Arabic", "fa": "Persian", "he": "Hebrew", "ku": "Kurdish", "tr": "Turkish", "az": "Azerbaijani",
    "kk": "Kazakh", "uz": "Uzbek", "ky": "Kyrgyz", "tg": "Tajik", "tk": "Turkmen", "hy": "Armenian", "ka": "Georgian",
    # Europe
    "fr": "French", "es": "Spanish", "it": "Italian", "de": "German", "pt": "Portuguese", "nl": "Dutch",
    "ru": "Russian", "uk": "Ukrainian", "be": "Belarusian", "pl": "Polish", "cs": "Czech", "sk": "Slovak",
    "hu": "Hungarian", "ro": "Romanian", "mo": "Romanian", "bg": "Bulgarian", "sr": "Serbian", "hr": "Croatian",
    "bs": "Bosnian", "sh": "Serbo-Croatian", "sl": "Slovenian", "mk": "Macedonian", "sq": "Albanian", "el": "Greek",
    "sv": "Swedish", "no": "Norwegian", "nb": "Norwegian", "da": "Danish", "fi": "Finnish", "is": "Icelandic",
    "fo": "Faroese", "se": "Sami", "et": "Estonian", "lv": "Latvian", "lt": "Lithuanian", "ca": "Catalan",
    "eu": "Basque", "gl": "Galician", "ga": "Irish", "gd": "Scottish Gaelic", "cy": "Welsh", "br": "Breton",
    "co": "Corsican", "oc": "Occitan", "lb": "Luxembourgish", "li": "Limburgish", "fy": "Frisian", "rm": "Romansh",
    "mt": "Maltese", "yi": "Yiddish", "rom": "Romani", "os": "Ossetian", "ce": "Chechen", "ab": "Abkhaz",
    "tt": "Tatar", "la": "Latin", "eo": "Esperanto", "ia": "Interlingua",
    # Africa
    "sw": "Swahili", "yo": "Yoruba", "ig": "Igbo", "ha": "Hausa", "ak": "Akan", "tw": "Twi", "wo": "Wolof",
    "ff": "Fula", "bm": "Bambara", "ln": "Lingala", "rw": "Kinyarwanda", "lg": "Luganda", "ki": "Kikuyu",
    "am": "Amharic", "ti": "Tigrinya", "om": "Oromo", "so": "Somali", "aa": "Afar", "zu": "Zulu", "xh": "Xhosa",
    "af": "Afrikaans", "st": "Sotho", "tn": "Tswana", "ts": "Tsonga", "ve": "Venda", "sn": "Shona", "ny": "Chichewa",
    "bem": "Bemba", "hz": "Herero", "mg": "Malagasy", "sg": "Sango", "ber": "Amazigh", "kea": "Cape Verdean Creole",
    # Americas and the Pacific
    "ht": "Haitian Creole", "qu": "Quechua", "ay": "Aymara", "gn": "Guarani", "iu": "Inuktitut", "ik": "Inupiaq",
    "cr": "Cree", "nv": "Navajo", "kl": "Greenlandic", "mi": "Maori", "haw": "Hawaiian", "sm": "Samoan",
    "fj": "Fijian", "bi": "Bislama", "mh": "Marshallese",
}

INDIAN = ("hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as", "bho", "bgc", "raj")
NORDIC = ("sv", "no", "nb", "da", "fi", "is", "fo")
YUGOSLAV = ("sr", "hr", "bs", "sh")

# What people type besides the plain name, and the kind of thing the word implies.
_WORDS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "indian": (INDIAN, None), "desi": (INDIAN, None),
    "chinese": (("zh", "cn", "nan"), None), "mandarin": (("zh",), None),
    "hokkien": (("nan",), None), "hong kong": (("cn",), None),
    "scandinavian": (("sv", "no", "nb", "da"), None), "nordic": (NORDIC, None), "norwegian": (("no", "nb"), None),
    "serbian": (YUGOSLAV[:1] + ("sh",), None), "croatian": (("hr", "sh"), None), "bosnian": (("bs", "sh"), None),
    "yugoslav": (YUGOSLAV, None), "romanian": (("ro", "mo"), None), "moldovan": (("mo", "ro"), None),
    "farsi": (("fa",), None), "iranian": (("fa",), None), "israeli": (("he",), None),
    "tagalog": (("tl",), None), "pinoy": (("tl",), None), "opm": (("tl",), "music"),
    "brazilian": (("pt",), None), "pakistani": (("ur",), None),
    "bangla": (("bn",), None), "sri lankan": (("si",), None), "oriya": (("or",), None),
    "malaysian": (("ms",), None), "myanmar": (("my",), None), "cambodian": (("km",), None), "laotian": (("lo",), None),
    "burmese": (("my",), None), "ethiopian": (("am",), None), "slovene": (("sl",), None), "flemish": (("nl",), None),
    "gaelic": (("ga", "gd"), None), "twi": (("ak", "tw"), None),
    "ghanaian": (("ak", "tw"), None), "rwandan": (("rw",), None), "georgian": (("ka",), None), "berber": (("ber",), None),
    # The film industries and formats that go by a name of their own.
    "bollywood": (("hi",), "movie"), "kollywood": (("ta",), "movie"), "tollywood": (("te",), "movie"),
    "mollywood": (("ml",), "movie"), "sandalwood": (("kn",), None), "pollywood": (("pa",), "movie"),
    "k drama": (("ko",), "show"), "kdrama": (("ko",), "show"), "j drama": (("ja",), "show"), "jdrama": (("ja",), "show"),
    "c drama": (("zh", "cn"), "show"), "cdrama": (("zh", "cn"), "show"), "lakorn": (("th",), "show"),
    "telenovela": (("es", "pt"), "show"), "k pop": (("ko",), "music"), "kpop": (("ko",), "music"),
    "j pop": (("ja",), "music"), "jpop": (("ja",), "music"), "c pop": (("zh", "cn"), "music"), "cpop": (("zh", "cn"), "music"),
    "mandopop": (("zh",), "music"), "cantopop": (("cn",), "music"),
}
_WORDS |= {plural + "s": _WORDS[plural] for plural in
           ("k drama", "kdrama", "j drama", "jdrama", "c drama", "cdrama", "lakorn", "telenovela")}
_WORDS |= {name.lower(): ((code,), None) for code, name in NAMES.items()
           if name.lower() not in _WORDS and code not in ("mo", "nb", "la", "ga")}
# "latin" is a genre of songs here, and films people call Irish are mostly in English.

# "movies from korea": countries with a language of their own. "Mexican movies" are not
# here: a filter for Spanish would answer with films from Spain.
_COUNTRIES = {
    "india": INDIAN, "korea": ("ko",), "south korea": ("ko",), "japan": ("ja",), "china": ("zh", "cn"), "hong kong": ("cn",),
    "thailand": ("th",), "vietnam": ("vi",), "indonesia": ("id",), "malaysia": ("ms",),
    "philippines": ("tl",), "the philippines": ("tl",), "pakistan": ("ur",), "nepal": ("ne",),
    "sri lanka": ("si",), "iran": ("fa",), "turkey": ("tr",), "israel": ("he",),
    "france": ("fr",), "spain": ("es", "ca", "eu", "gl"), "italy": ("it",), "germany": ("de",), "brazil": ("pt",), "netherlands": ("nl",),
    "the netherlands": ("nl",), "russia": ("ru",), "ukraine": ("uk",), "poland": ("pl",), "hungary": ("hu",), "romania": ("ro", "mo"),
    "bulgaria": ("bg",), "serbia": ("sr", "sh"), "croatia": ("hr", "sh"), "greece": ("el",), "sweden": ("sv",),
    "norway": ("no", "nb"), "denmark": ("da",), "finland": ("fi",), "iceland": ("is",), "scandinavia": ("sv", "no", "nb", "da"),
    "kerala": ("ml",), "tamil nadu": ("ta",), "punjab": ("pa",), "bengal": ("bn",),
}

# "drama" next to one of these languages means a series: a Korean drama is a show.
_DRAMA_IS_SHOW = frozenset({"ko", "ja", "zh", "cn", "nan", "th", "tr"})
# Kinds of item only a query about a language is likely to name this way.
_KINDS = {
    "cinema": "movie", "cinemas": "movie", "flick": "movie", "flicks": "movie",
    "serial": "show", "serials": "show", "sitcom": "show", "sitcoms": "show", "webseries": "show",
    "telenovela": "show", "telenovelas": "show", "dizi": "show",
    "album": "music", "albums": "music", "singer": "music", "singers": "music", "artist": "music", "artists": "music",
    "playlist": "music", "tunes": "music",
    "literature": "book", "poetry": "book", "poems": "book",
}
# Of these, the ones that are also what the item is about.
_KINDS_KEPT = frozenset({"poetry", "poems"})
# Styles only songs come in: "tamil rap" asks for songs without saying so.
_SONG_STYLES = frozenset(
    "rap hip hop rock pop folk jazz metal edm electronic lofi acoustic instrumental melody melodies soul ghazal ghazals".split())
# Words that say nothing about what the item is about.
_FILLERS = frozenset("a an the some any me show give find play of for with and in from to list".split())
_NOISE = frozenset("language web original originals dubbed subtitled must watch all time hit hits trending famous latest recent newest".split())
# Words that may stand between the language and what is asked for without changing whose
# language it is: "a french chef movie" is not about a French film.
_DESCRIBING = _NOISE | _SONG_STYLES | frozenset("""
    new old older oldest classic classics best top great good popular award winning favourite favorite underrated modern
    contemporary action adventure animated animation anime biopic comedy comedies crime cop dark detective devotional
    disaster documentary documentaries drama dramas epic family fantasy feel funny gangster ghost heist historical history
    horror indie kids children love martial arts monster murder musical musicals mystery mysteries mythological noir
    period political psychological revenge rom com romcom romance romantic scary sci fi scifi science fiction
    short silent slasher spy sports superhero supernatural survival suspense teen thriller thrillers travel
    vampire war western zombie sad happy party dance danceable sleep chill calm upbeat emotional wedding workout r b
""".split())
# The same for books, which are far more often about a country: "indian history books".
_DESCRIBING_BOOKS = _NOISE | frozenset("""
    new old older oldest classic classics best top great good popular modern contemporary short love romance romantic
    crime detective mystery mysteries thriller thrillers horror fantasy science fiction sci fi literary graphic
""".split())
# "german war movies" are war films from Germany, but "korean war movies" are about one war.
_SUBJECTS = frozenset({"korean war"})
# This many titles tagged with a word make it something titles are about ("samurai").
_TOPIC_TITLES = 5
# Names of a language and of nothing else. "tamil village movies" can only mean films in Tamil,
# while "french revolution movies" are about the French Revolution.
_ONLY_LANGUAGES = frozenset("""
    hindi tamil telugu malayalam kannada marathi gujarati odia oriya assamese bhojpuri haryanvi bangla urdu sanskrit sindhi
    sinhala farsi mandarin cantonese tagalog hokkien swahili yoruba igbo hausa zulu xhosa afrikaans amharic hebrew yiddish
    catalan bollywood kollywood tollywood mollywood pollywood
""".split())
# Names that mean something else when nothing says what is asked for: "danish", "polish".
_ALSO_THINGS = frozenset({"sandalwood", "georgian", "english", "thai", "hong kong", "danish", "polish", "maltese", "afar"})


class LanguageRequest(NamedTuple):
    """Which languages a query asks for, the kind of item its wording implies, and the query without it."""

    languages: tuple[str, ...]
    kind: str | None
    rest: str


def language_name(code: str) -> str:
    """The language's English name, or "" for a code that names none ("xx" is TMDb's "no language")."""
    return NAMES.get(str(code or "").strip(), "")


def language_words() -> set[str]:
    """Every single word that asks for a language, so that the typo fixer knows them."""
    return {word for phrase in _WORDS for word in phrase.split() if len(word) > 3}


def search_words() -> dict[str, list]:
    """{phrase: [codes, implied kind]} and, after "in" or "from", countries: for the demo, which searches without this file."""
    words = {phrase: [list(codes), kind] for phrase, (codes, kind) in _WORDS.items()}
    return {**{f"from {country}": [list(codes), None] for country, codes in _COUNTRIES.items()}, **words}


def parse_language(
    words: list[str], type_words: dict[str, str], titles_about: Callable[[str], int] = lambda text: 0
) -> LanguageRequest | None:
    """The language a query filters by, or None when it names none or only mentions one.

    ``words`` is the query cut into lowercase words, ``type_words`` the words that name a
    kind of item ("movies": "movie"), ``titles_about`` counts the titles tagged with a text.

    "tamil movies"                 -> ta, "movies"
    "best korean zombie films"     -> ko, "best zombie films"
    "love songs in hindi"          -> hi, "love songs"
    "korean drama"                 -> ko, a show
    "japanese horror"              -> ja, "horror"
    "a movie about a french chef"  -> None: the chef is French, not the film
    "greek mythology books"        -> None: a subject of its own
    "learn spanish"                -> None
    """
    kinds = {**_KINDS, **type_words}
    if words[1:2] == ["me"]:
        words = words[2:]  # "show me tamil films" does not ask for a show
    if words[-1:] == ["language"]:
        words = words[:-1]

    def plain(word: str) -> bool:
        return word in _DESCRIBING or word in _FILLERS or word in kinds or word.isdigit()

    for start in range(len(words)):
        for size in (2, 1):
            phrase = " ".join(words[start:start + size])
            before, after = words[:start], words[start + size:]
            if len(words) < start + size:
                continue
            # "movies in korean", "songs from india", "films from the philippines"
            if not after and before and before[-1] in ("in", "from") and any(word in kinds for word in before):
                languages = _COUNTRIES.get(phrase) or _WORDS.get(phrase, ((), None))[0]
                if languages:
                    return _request(languages, None, before[:-1], kinds)
            if phrase not in _WORDS or not all(map(plain, before)):
                continue
            if f"{phrase} {' '.join(after[:1])}" in _SUBJECTS:
                continue
            languages, implied = _WORDS[phrase]
            asked = next((at for at, word in enumerate(after) if word in kinds), None)
            if asked is not None:
                # What stands before the word for what is wanted has to describe that, and not
                # be a subject together with the language's name ("french revolution").
                between = after[:asked]
                if kinds[after[asked]] == "book":
                    describes = all(word in _DESCRIBING_BOOKS for word in between)
                elif phrase in _ONLY_LANGUAGES:
                    describes = True
                else:
                    subject = bool(between) and not plain(between[0]) and titles_about(f"{phrase} {between[0]}") > 0
                    describes = not subject and all(plain(word) or titles_about(word) >= _TOPIC_TITLES for word in between)
                if describes:
                    return _request(languages, implied, before + after, kinds)
            elif after == ["war"]:
                continue
            elif all(map(plain, after)):
                if implied or phrase not in _ALSO_THINGS or any(word in kinds for word in before):
                    return _request(languages, implied, before + after, kinds)
            elif implied in ("movie", "show"):
                # "kdrama about revenge": the name is itself the word for what is wanted
                return _request(languages, implied, before + after, kinds)
    return None


def _request(languages: tuple[str, ...], implied: str | None, rest: list[str], kinds: dict[str, str]) -> LanguageRequest:
    named = {kinds[word] for word in rest if word in kinds}
    kind = named.pop() if len(named) == 1 else implied
    if kind is None and not named and rest and rest[-1] in ("drama", "dramas") and _DRAMA_IS_SHOW & set(languages):
        kind, rest = "show", rest[:-1]
    if kind is None and not named and _SONG_STYLES & set(rest):
        kind = "music"
    rest = [word for word in rest if word not in _NOISE or word in ("latest", "recent", "newest")]
    rest = [word for word in rest if word not in _KINDS or word in _KINDS_KEPT]
    return LanguageRequest(tuple(languages), kind, " ".join(rest))
