"""Books in every language, by their best-known writers, and the language of the books we have.

The book list came from English subject searches at Open Library, so it held Murakami but not
Kalki, Premchand or Mahfouz. Open Library cannot say what language a book was written in: it
lists the languages of all editions, and what it has "in Tamil" is mostly translated from
English. The writer can. Wikidata knows which languages people write in, what a good many
books were written in, and the numbers of both at Open Library.

* Every book in the two Open Library files gets a language: Wikidata's for the book, else its
  writer's if they write in only one. A writer of several (Nabokov) proves nothing.
* A book listed under a foreign title gets its English one, as TMDb does with films:
  "Преступление и наказание" becomes "Crime and Punishment". The first title is kept beside
  it, and both can be searched.
* Of the best-known writers of each language, the most read books with a cover and an English
  description join the file. The search model reads English only.

Both sources are free and need no key. The first run takes about half an hour, most of it at
Open Library's three requests a second; what it learns is kept in book_languages.csv.

    python -m scripts.fetch_world_books
    python -m scripts.sync_new_titles --apply     # takes both into the catalogue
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
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from backend.languages import NAMES, language_name
from backend.web_lookup import new_session
from scripts.fetch_openlibrary_books import API, DEFAULT_OUT, FIELDS, OUTPUT_COLUMNS, build_row, clean_description, passes

FINANCE_BOOKS = DEFAULT_OUT.with_name("openlibrary_finance.csv")
LANGUAGES_PATH = DEFAULT_OUT.with_name("book_languages.csv")
WIKIDATA = "https://query.wikidata.org/sparql"
WRITES_IN, SPEAKS, WRITTEN_IN = "P6886", "P1412", "P407"
MIN_DESCRIPTION = 40
# A word in this many of the descriptions we have is taken for English.
ENGLISH_WORD_IN = 5
# Without the edition's key the whole request fails.
WORK_FIELDS = FIELDS + ",author_key,editions,editions.key,editions.title,editions.language,editions.description,editions.cover_i"
# Requests at a time, each of at least a second: Open Library asks for no more than three a second.
AT_ONCE = 3

# Codes Wikidata uses for what the catalogue files under another one.
SAME_LANGUAGE = {"nb": "no", "nn": "no", "fil": "tl", "cmn": "zh", "arz": "ar", "pes": "fa", "mo": "ro"}
# Library codes of the editions, for books whose writer nobody has described.
EDITION_LANGUAGES = {
    "eng": "en", "spa": "es", "fre": "fr", "ger": "de", "ita": "it", "por": "pt", "dut": "nl", "swe": "sv", "dan": "da",
    "nor": "no", "fin": "fi", "ice": "is", "pol": "pl", "cze": "cs", "hun": "hu", "rum": "ro", "gre": "el", "rus": "ru",
    "ukr": "uk", "tur": "tr", "ara": "ar", "per": "fa", "heb": "he", "hin": "hi", "tam": "ta", "tel": "te", "mal": "ml",
    "kan": "kn", "ben": "bn", "mar": "mr", "guj": "gu", "pan": "pa", "urd": "ur", "jpn": "ja", "kor": "ko", "chi": "zh",
    "tha": "th", "vie": "vi", "ind": "id", "may": "ms", "cat": "ca",
}


def in_parts(items: Iterable, size: int) -> list[list]:
    items = list(items)
    return [items[start:start + size] for start in range(0, len(items), size)]


def number_of(work: dict) -> str:
    return str(work["key"]).rsplit("/", 1)[-1]


def one_a_second(call: Callable, item):
    """What the call returns, but not sooner than a second after it began."""
    ends = time.monotonic() + 1
    try:
        return call(item)
    finally:
        time.sleep(max(0.0, ends - time.monotonic()))


# --- Wikidata ---------------------------------------------------------------------------------


def ask_wikidata(session: requests.Session, query: str) -> list[dict[str, str]]:
    """The rows of an answer as plain text, or none when the service is busy three times running."""
    for pause in (0, 5, 15):
        time.sleep(pause)
        try:
            response = session.post(WIKIDATA, data={"query": query, "format": "json"}, timeout=70)
            if response.ok:
                return [{name: cell["value"] for name, cell in row.items()} for row in response.json()["results"]["bindings"]]
        except (requests.RequestException, ValueError):
            pass
    return []


def ask_about(session: requests.Session, numbers: Iterable[str], about: str) -> list[dict[str, str]]:
    """The same question about each of many Open Library numbers, 400 at a time."""

    def ask(part: list[str]) -> list[dict[str, str]]:
        wanted = " ".join(json.dumps(number) for number in part)
        return ask_wikidata(session, f"SELECT * WHERE {{ VALUES ?number {{ {wanted} }} ?item wdt:P648 ?number . {about} }}")

    with ThreadPoolExecutor(AT_ONCE) as pool:
        return [row for rows in pool.map(ask, in_parts(sorted(set(numbers)), 400)) for row in rows]


def languages_by_number(session: requests.Session, numbers: Iterable[str], link: str) -> dict[str, set[str]]:
    """Open Library number: the languages Wikidata links it to by this property."""
    found: dict[str, set[str]] = defaultdict(set)
    for row in ask_about(session, numbers, f"?item wdt:{link} ?language . "
                         "OPTIONAL { ?language wdt:P218 ?short } OPTIONAL { ?language wdt:P220 ?long }"):
        code = row.get("short") or row.get("long") or "?"
        found[row["number"]].add(SAME_LANGUAGE.get(code, code))
    return dict(found)


def names_by_number(session: requests.Session, numbers: Iterable[str]) -> dict[str, str]:
    """Open Library number: what English calls the writer or the book."""
    return {row["number"]: row["name"]
            for row in ask_about(session, numbers, '?item rdfs:label ?name . FILTER(LANG(?name) = "en")')}


def writers_of(session: requests.Session, language: str, how_many: int) -> list[str]:
    """The Open Library numbers of the writers in this language with the most Wikipedia articles."""
    code = "P218" if len(language) == 2 else "P220"
    rows = ask_wikidata(session, (
        f'SELECT ?number ?known WHERE {{ ?language wdt:{code} "{language}" . ?writer wdt:{WRITES_IN} ?language ; '
        f"wdt:P648 ?number ; wikibase:sitelinks ?known . }} ORDER BY DESC(?known) LIMIT {how_many}"
    ))
    return list(dict.fromkeys(row["number"] for row in rows if row["number"].endswith("A")))


# --- Open Library -----------------------------------------------------------------------------


def search_books(session: requests.Session, query: str) -> list[dict]:
    """The most read works that match, with their authors' numbers and their English edition."""
    try:
        response = session.get(API, params={"q": query, "fields": WORK_FIELDS, "limit": 100, "sort": "readinglog", "lang": "en"},
                               timeout=(30, 120))
        return response.json().get("docs", []) if response.ok else []
    except (requests.RequestException, ValueError):
        return []


def works_by_number(session: requests.Session, books: Iterable[str]) -> dict[str, dict]:
    queries = ["key:(" + " OR ".join(f'"/works/{book}"' for book in part) + ")" for part in in_parts(books, 80)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = pool.map(lambda query: one_a_second(lambda text: search_books(session, text), query), queries)
        return {number_of(work): work for works in found for work in works}


def english_edition(work: dict) -> dict:
    edition = next(iter((work.get("editions") or {}).get("docs") or []), {})
    return edition if "eng" in (edition.get("language") or []) else {}


def title_of_editions(session: requests.Session, book: str) -> str:
    """The title most English editions of a work carry, or "".

    One edition alone will not do: people file a book under the wrong work now and then.
    """
    try:
        response = session.get(f"https://openlibrary.org/works/{book}/editions.json", params={"limit": 200}, timeout=(30, 60))
        editions = response.json().get("entries", []) if response.ok else []
    except (requests.RequestException, ValueError):
        return ""
    return most_common_title(str(edition.get("title") or "") for edition in editions
                             if {"key": "/languages/eng"} in (edition.get("languages") or []))


def most_common_title(titles: Iterable[str]) -> str:
    spelled: dict[str, list[str]] = defaultdict(list)
    for title in titles:
        title = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip(" .=/")  # "(Large Print Edition)"
        if plain(title) and is_latin(title):
            spelled[plain(title)].append(title)
    if not spelled:
        return ""
    # Library cards write "The periodic table", shops "THE PERIODIC TABLE".
    best = max(spelled.values(), key=len)
    return max(best, key=lambda title: (not title.isupper(), sum(word[0].isupper() for word in title.split())))


# --- Titles and names -------------------------------------------------------------------------


def plain(title: str) -> str:
    return re.sub(r"\W+", " ", title.split("(")[0].casefold()).strip()


def words_of(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.casefold())


def is_latin(text: str) -> bool:
    return all(unicodedata.name(letter, "").startswith("LATIN") for letter in text if letter.isalpha())


def english_words(descriptions: Iterable[str]) -> set[str]:
    seen = Counter(word for text in descriptions for word in set(words_of(text)))
    return {word for word, texts in seen.items() if texts >= ENGLISH_WORD_IN}


def is_foreign(title: str, english: set[str], written_in_english: bool = True) -> bool:
    """Whether a title is not one an English reader would type: at most half of its words are.

    One such word is enough in a book from another language: "Sein und Zeit".
    """
    words = words_of(title)
    known = sum(word in english for word in words)
    return bool(words) and (not is_latin(title) or (2 * known <= len(words) if written_in_english else known < len(words)))


def with_volume(title: str, own: str) -> str:
    """"鋼の錬金術師 1" is "Fullmetal Alchemist 1", though every edition of the series matches."""
    volume = re.search(r"\s(\d{1,3})$", own)
    return f"{title} {volume.group(1)}" if volume and not re.search(r"\d", title) else title


def english_titles(session: requests.Session, books: dict[str, str], works: dict[str, dict]) -> dict[str, str]:
    """{book: its English title} for those of these foreign titles that have another one."""

    def differs(title: str, own: str) -> bool:
        # "Maus" is the series that "Maus II" is a part of, and not another title for it.
        return bool(plain(title)) and not f"{plain(own)} ".startswith(f"{plain(title)} ")

    names = {book: name for book, name in names_by_number(session, books).items() if is_latin(name)}
    waiting = [book for book, own in books.items()
               if book not in names and differs(str(english_edition(works[book]).get("title") or ""), own)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        names.update(zip(waiting, pool.map(lambda book: one_a_second(lambda work: title_of_editions(session, work), book), waiting)))
    return {book: with_volume(name, books[book]) for book, name in names.items() if differs(name, books[book])}


def english_authors(authors: str, first: str) -> str:
    """The author line with the first name as English writes it: "村上春樹" is Haruki Murakami."""
    names = [name.strip() for name in authors.split(",") if name.strip()]
    if not names or not first or is_latin(names[0]):
        return authors
    return ", ".join(dict.fromkeys([first, *names[1:]]))


# --- Languages --------------------------------------------------------------------------------


def language_of(
    book: str, writers: list[str], editions: str, written: dict[str, set[str]], writes: dict[str, set[str]], speaks: dict[str, set[str]]
) -> str:
    """The language a book was written in, or "" when that is not certain."""
    if len(written.get(book, ())) == 1:
        return known_code(written[book])
    for writer in writers[:1]:
        for languages in (writes, speaks):
            if writer in languages:
                return known_code(languages[writer]) if len(languages[writer]) == 1 else ""
    # Nobody has described the writer. These books were found by searching in English.
    codes = [code.strip() for code in editions.split(",") if code.strip()]
    if "eng" in codes or not codes:
        return "en"
    return EDITION_LANGUAGES.get(codes[0], "") if len(codes) == 1 else ""


def known_code(codes: set[str]) -> str:
    code = next(iter(codes))
    return code if code in NAMES else ""


def choose_books(
    works: Iterable[dict], language: str, label: Callable[[str, list[str], str], str], is_english: Callable[[str], bool],
    per_writer: int, per_language: int,
) -> list[tuple[dict, list[str]]]:
    """The most read books written in this language, a few of each writer, as (row, its writers)."""
    of_writer: Counter = Counter()
    chosen = []
    for work in sorted(works, key=lambda work: -(work.get("ratings_count") or 0)):
        edition = english_edition(work)
        described = clean_description(work.get("description"))
        if len(described) < MIN_DESCRIPTION or not is_english(described):
            described = clean_description(edition.get("description"))
        writers = work.get("author_key") or []
        row = build_row({**work, "description": described, "cover_i": work.get("cover_i") or edition.get("cover_i")},
                        f"{language_name(language)} literature", 12)
        if row is None or not writers or not passes(row, work, MIN_DESCRIPTION, "") or not is_english(described):
            continue
        if of_writer[writers[0]] >= per_writer or label(row["book_id"], writers, row["language"]) != language:
            continue
        of_writer[writers[0]] += 1
        chosen.append((row, writers))
        if len(chosen) == per_language:
            break
    return chosen


def without_repeats(chosen: list[tuple[dict, list[str]]], have: set[tuple[str, str]]) -> list[tuple[dict, list[str]]]:
    """Open Library lists a well-known book once for every careless import of it. The first stays."""
    kept, seen = [], set(have)
    for row, writers in chosen:
        name = (plain(row["title"]), writers[0])
        if name not in seen:
            seen.add(name)
            kept.append((row, writers))
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--writers", type=int, default=60, help="writers to look at per language (default 60)")
    parser.add_argument("--per-writer", type=int, default=8, help="books to take of each (default 8)")
    parser.add_argument("--per-language", type=int, default=120, help="books to take in each language (default 120)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from scripts.fetch_world_songs import Detector

    started = time.perf_counter()

    def report(text: str) -> None:
        print(f"{text} ({time.perf_counter() - started:.0f} s)", flush=True)

    session = new_session(patient=True)
    detect = Detector()
    files = {path: pd.read_csv(path, dtype=str, keep_default_na=False) for path in (DEFAULT_OUT, FINANCE_BOOKS) if path.exists()}
    editions = {book: codes for frame in files.values() for book, codes in zip(frame["book_id"], frame["language"])}
    by_book: dict[str, list[str]] = {}
    own_titles: dict[str, str] = {}
    if LANGUAGES_PATH.exists():
        known = pd.read_csv(LANGUAGES_PATH, dtype=str, keep_default_na=False)
        by_book = {book: writers.split() for book, writers in zip(known["book_id"], known["writers"])}
        own_titles = {book: own for book, own in zip(known["book_id"], known["original_title"]) if own}

    works = works_by_number(session, [book for book in editions if book not in by_book])
    by_book.update({book: work.get("author_key") or [] for book, work in works.items()})
    report(f"{sum(map(bool, by_book.values())):,} of {len(editions):,} books have a writer")

    languages = [code for code in NAMES if code not in {"en", "cn", *SAME_LANGUAGE}]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        writers = dict(zip(languages, pool.map(lambda code: writers_of(session, code, args.writers), languages)))
    report(f"{sum(map(len, writers.values())):,} writers in {sum(map(bool, writers.values()))} languages")
    parts = [(code, part) for code, numbers in writers.items() for part in in_parts(numbers, 5)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = list(pool.map(lambda item: one_a_second(
            lambda numbers: search_books(session, "author_key:(" + " OR ".join(numbers) + ")"), item[1]), parts))
    of_language: dict[str, dict[str, dict]] = defaultdict(dict)
    for (code, _), part in zip(parts, found):
        of_language[code].update({number_of(work): work for work in part if number_of(work) not in editions})
    theirs = {book: work for part in of_language.values() for book, work in part.items()}
    report(f"{len(theirs):,} other books by them")

    first_writers = {authors[0] for authors in by_book.values() if authors} | {
        work["author_key"][0] for work in theirs.values() if work.get("author_key")}
    writes = languages_by_number(session, first_writers, WRITES_IN)
    speaks = languages_by_number(session, first_writers - set(writes), SPEAKS)
    written = languages_by_number(session, {*editions, *theirs}, WRITTEN_IN)
    report(f"Wikidata knows the language of {len(written):,} books and {len(writes) + len(speaks):,} writers")

    def label(book: str, authors: list[str], codes: str) -> str:
        return language_of(book, authors, codes, written, writes, speaks)

    new = [pair for code in languages for pair in choose_books(
        of_language[code].values(), code, label, lambda text: detect(text)[0] == "en", args.per_writer, args.per_language)]
    works.update({row["book_id"]: theirs[row["book_id"]] for row, _ in new})
    english = english_words(text for frame in files.values() for text in frame["description"])
    foreign = {row["book_id"]: row["title"] for row in [
        *(row for frame in files.values() for row in frame.to_dict("records") if row["book_id"] in works), *(row for row, _ in new)
    ] if is_foreign(row["title"], english, label(row["book_id"], works[row["book_id"]].get("author_key") or [], row["language"]) in ("en", ""))}
    report(f"{len(new):,} books chosen; asking for the English title of {len(foreign):,} old and new ones")
    titles = english_titles(session, foreign, works)
    own_titles.update({book: foreign[book] for book in titles})
    report(f"{len(titles):,} have one")

    for frame in files.values():
        frame["title"] = [titles.get(book, title) for book, title in zip(frame["book_id"], frame["title"])]
    for row, _ in new:
        row["title"] = titles.get(row["book_id"], row["title"])
    new = without_repeats(new, {(plain(title), by_book[book][0]) for frame in files.values()
                                for book, title in zip(frame["book_id"], frame["title"]) if by_book.get(book)})
    before = len(files[DEFAULT_OUT])
    rows = pd.DataFrame([row for row, _ in new], columns=OUTPUT_COLUMNS).astype(str)
    files[DEFAULT_OUT] = pd.concat([files[DEFAULT_OUT], rows], ignore_index=True)
    by_book.update({row["book_id"]: authors for row, authors in new})
    editions.update({row["book_id"]: row["language"] for row, _ in new})

    names = names_by_number(session, {by_book[book][0] for frame in files.values()
                                      for book, line in zip(frame["book_id"], frame["authors"]) if not is_latin(line) and by_book.get(book)})
    for frame in files.values():
        frame["authors"] = [english_authors(line, names.get((by_book.get(book) or [""])[0], ""))
                            for book, line in zip(frame["book_id"], frame["authors"])]

    labels = pd.DataFrame([
        {"book_id": book, "writers": " ".join(by_book.get(book, [])), "language": label(book, by_book.get(book, []), codes),
         "original_title": own_titles.get(book, "")}
        for book, codes in editions.items()
    ])
    for path, frame in {**files, LANGUAGES_PATH: labels}.items():
        draft = path.with_suffix(".tmp")
        frame.to_csv(draft, index=False, lineterminator="\n")
        os.replace(draft, path)
    print(labels["language"].map(lambda code: language_name(code) or "unknown").value_counts().head(70).to_dict())
    report(f"{len(files[DEFAULT_OUT]) - before:,} books added to the {before:,} in {DEFAULT_OUT.name}")


if __name__ == "__main__":
    main()
