"""The loose-description check: which catalogue items count as the described title."""

import pandas as pd

from scripts.evaluate_descriptions import Answers, load_descriptions, place, summary

CATALOG = pd.DataFrame([
    ("movie:1", "movie", "Life of Pi"), ("book:1", "book", "Life of Pi"), ("movie:2", "movie", "Lost"), ("show:2", "show", "Lost"),
    ("book:3", "book", "Sapiens: A Brief History of Humankind"), ("book:4", "book", "Dune (Dune Chronicles, #1)"), ("movie:4", "movie", "Dune"),
    ("movie:5", "movie", "Dune: Part Two"), ("music:6", "music", "Life of Pi"), ("movie:7", "movie", "WALL·E"),
], columns=["global_id", "content_type", "title"])


def test_the_same_story_in_another_form_is_right():
    right = Answers(CATALOG)
    assert right.of("movie", "Life of Pi") == {"movie:1", "book:1"}              # not the song
    assert right.of("show", "Lost") == {"show:2"}                                # one word: the film is another story
    assert right.of("book", "Nineteen;Sapiens") == {"book:3"}
    assert right.of("movie", "Dune") == {"movie:4", "book:4"}                    # not its sequel
    assert right.of("movie", "WALL·E") == {"movie:7"} and right.of("movie", "Nowhere") == set()


def test_places_and_their_summary():
    results = [{"global_id": "a"}, {"global_id": "b"}]
    assert place(results, {"b"}) == 2 and place(results, {"c"}) == 0
    found = summary([{"place": 1, "ms": 1}, {"place": 2, "ms": 3}, {"place": 0, "ms": 2}, {"place": 5, "ms": 2}])
    assert (found["first"], found["top3"], found["top10"], found["mrr"]) == (0.25, 0.5, 0.75, (1 + 0.5 + 0.2) / 4)


def test_the_two_halves_share_no_description():
    halves = [set(load_descriptions(half=half)["description"]) for half in ("try", "check")]
    assert min(map(len, halves)) > 100 and not halves[0] & halves[1]
    table = load_descriptions()
    for row in table.itertuples():   # a description that says the title tests nothing
        assert all(title.casefold() not in row.description.casefold().split() for title in row.titles.split(";")), row.titles
