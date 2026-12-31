"""Books from every language, and the English titles of those the catalogue had under a foreign one."""

import pytest

from scripts import fetch_world_books as books

ENGLISH = {"the", "and", "time", "of", "one", "hundred", "years", "a", "maus"}


@pytest.mark.parametrize("title, written_in_english, foreign", [
    ("One Hundred Years of Solitude", True, False), ("Cien años de soledad", True, True), ("鋼の錬金術師 1", True, True),
    ("Sein und Zeit of", False, True), ("The Time", False, False), ("1984", True, False),
])
def test_a_foreign_title(title, written_in_english, foreign):
    assert books.is_foreign(title, ENGLISH, written_in_english) is foreign


def test_the_title_most_editions_carry():
    titles = ["THE PERIODIC TABLE", "The periodic table", "The Periodic Table (Large Print Edition)", "If This Is a Man", "Периодическая система"]
    assert books.most_common_title(titles) == "The Periodic Table"
    assert books.most_common_title(["Система", ""]) == ""


def test_a_volume_keeps_its_number():
    assert books.with_volume("Fullmetal Alchemist", "鋼の錬金術師 1") == "Fullmetal Alchemist 1"
    assert books.with_volume("Catch-22", "Catch 22") == "Catch-22"


def test_the_first_writer_is_named_as_english_does():
    assert books.english_authors("村上春樹, Jay Rubin", "Haruki Murakami") == "Haruki Murakami, Jay Rubin"
    assert books.english_authors("Haruki Murakami", "Murakami H.") == "Haruki Murakami"
    assert books.english_authors("村上春樹", "") == "村上春樹"


def test_the_language_a_book_was_written_in():
    written, writes, speaks = {"b1": {"ja"}}, {"w1": {"fr"}, "w2": {"en", "ru"}}, {"w3": {"ta"}}
    ask = lambda book, writer, editions="eng": books.language_of(book, [writer], editions, written, writes, speaks)  # noqa: E731
    assert ask("b1", "w1") == "ja"                                                 # said of the book itself
    assert ask("b2", "w1") == "fr" and ask("b2", "w3") == "ta"
    assert ask("b2", "w2") == ""                                                   # Nabokov wrote in two
    assert ask("b2", "nobody") == "en" and ask("b2", "nobody", "xxx,yyy") == ""


def test_a_book_listed_twice_stays_once():
    chosen = [({"title": "Kokoro"}, ["w1"]), ({"title": "Kokoro (Penguin)"}, ["w1"]), ({"title": "Kokoro"}, ["w2"]), ({"title": "Emma"}, ["w3"])]
    assert books.without_repeats(chosen, {("emma", "w3")}) == [chosen[0], chosen[2]]


def test_english_titles_come_from_wikidata_then_from_the_editions(monkeypatch):
    monkeypatch.setattr(books, "names_by_number", lambda session, numbers: {"b1": "Being and Time", "b2": "Maus", "b4": "Преступление"})
    monkeypatch.setattr(books, "title_of_editions", lambda session, book: {"b3": "The Trial"}.get(book, ""))
    monkeypatch.setattr(books, "one_a_second", lambda call, item: call(item))
    own = {"b1": "Sein und Zeit", "b2": "Maus II", "b3": "Der Prozess", "b4": "Prestuplenie"}
    works = {book: {"editions": {"docs": [{"title": "Any", "language": ["eng"]}]}} if book == "b3" else {} for book in own}
    assert books.english_titles(None, own, works) == {"b1": "Being and Time", "b3": "The Trial"}
