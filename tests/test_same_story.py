"""A search that names a title or a franchise brings the rest of that story (backend/qdrant_recommender)."""

import pandas as pd
import pytest

from backend.audience import AudienceContext
from backend.kg_graph import TypedKnowledgeGraph
from backend.knowledge_graph import CatalogKnowledgeGraph, load_franchises
from scripts.fetch_wikidata_franchises import FRANCHISE, SERIES, UNIVERSE, clean
from tests.test_ranking_quality import _recommender, _row

QUERY = [1.0, 0.0]
TOPICAL = [1.0, 0.65]   # cosine 0.84, about the most real text reaches
UNRELATED = [0.2, 1.0]


def _links(*rows):
    return pd.DataFrame(rows, columns=["content_type", "source_id", "franchise"])


def _search(rows, links, query, *, close=(), top_k=10, **kwargs):
    """Search ``rows``; the titles in ``close`` read like the query, the others do not."""
    vectors = {row["global_id"]: TOPICAL if row["title"] in close else UNRELATED for row in rows}
    rec = _recommender(rows, vectors, QUERY)
    rec.knowledge_graph = CatalogKnowledgeGraph(rec.catalog, links)
    results = rec.recommend(query, top_k=top_k, audience=AudienceContext(age=30), **kwargs)
    return results, [item["title"] for item in results]


THRONES = [
    _row("show:t:1", "A Knight of the Seven Kingdoms", "show", categories="Drama, knight", popularity=50),
    _row("show:t:2", "Game of Thrones", "show", categories="Drama, dragon", popularity=20000),
    _row("show:t:3", "House of the Dragon", "show", categories="Drama, dragon", popularity=9000),
    _row("movie:t:4", "Kingdom of Heaven", categories="Drama, knight", popularity=5000),
    _row("movie:t:5", "A Knight's Tale", categories="Comedy, knight", popularity=5000),
]
THRONES_LINKS = _links(*[("show", str(n), "Game of Thrones") for n in (1, 2, 3)])


def test_the_rest_of_the_story_follows_the_title_and_the_title_stays_first():
    results, titles = _search(THRONES, THRONES_LINKS, "a knight of the seven kingdoms",
                              close=("Kingdom of Heaven", "A Knight's Tale"))

    assert titles[:3] == ["A Knight of the Seven Kingdoms", "Game of Thrones", "House of the Dragon"]
    assert results[1]["kg_explanation"] == "Part of Game of Thrones, like A Knight of the Seven Kingdoms"
    assert "story_link" not in results[1]


def test_without_franchise_links_nothing_is_claimed():
    results, titles = _search(THRONES, None, "a knight of the seven kingdoms", close=("Kingdom of Heaven",))
    assert titles[0] == "A Knight of the Seven Kingdoms"
    assert not any(item.get("match_kind") == "franchise" for item in results)


def test_a_franchise_searched_by_name_may_fill_the_page():
    films = [_row(f"movie:t:{n}", f"Hero {n}", popularity=1000 - n) for n in range(12)]
    links = _links(*[("movie", str(n), "Marvel Cinematic Universe") for n in range(12)])
    _, titles = _search(films, links, "marvel")
    assert titles == [f"Hero {n}" for n in range(10)]


def test_after_a_title_the_story_leaves_room_for_other_items():
    films = [_row("movie:t:0", "Iron Man", popularity=900)]
    films += [_row(f"movie:t:{n}", f"Hero {n}", popularity=800) for n in range(1, 12)]
    films += [_row(f"movie:o:{n}", f"Robot {n}", popularity=10) for n in range(20, 26)]
    results, _ = _search(films, _links(*[("movie", str(n), "Marvel Cinematic Universe") for n in range(12)]), "iron man",
                         close=[f"Robot {n}" for n in range(20, 26)])
    assert sum(item.get("match_kind") == "franchise" for item in results) == 6


def test_a_titles_own_series_comes_before_its_wider_world():
    films = [
        _row("movie:t:1", "Iron Man", categories="Action, Iron Man Collection", popularity=900),
        _row("movie:t:2", "Iron Man 2", categories="Action, Iron Man Collection", popularity=500),
        _row("movie:t:3", "The Avengers", categories="Action", popularity=700),
    ]
    links = _links(*[("movie", str(n), "Marvel Cinematic Universe") for n in (1, 2, 3)])
    assert _search(films, links, "iron man")[1] == ["Iron Man", "Iron Man 2", "The Avengers"]


def test_what_the_viewer_may_not_see_is_not_offered():
    rows = [dict(row) for row in THRONES]
    rows[1].update(audience_min_age=18, maturity="adult")
    vectors = {row["global_id"]: UNRELATED for row in rows}
    rec = _recommender(rows, vectors, QUERY)
    rec.knowledge_graph = CatalogKnowledgeGraph(rec.catalog, THRONES_LINKS)
    story = rec._same_story_items("a knight of the seven kingdoms", None, AudienceContext(), 10)
    assert [item["title"] for item in story] == ["House of the Dragon"]


def test_a_subject_does_not_bring_the_sequels_of_an_obscure_film():
    rows = [_row("movie:t:1", "Zombie", categories="Horror, zombie", popularity=2),
            _row("movie:t:2", "Zombie 3", categories="Horror, zombie", popularity=1)]
    rows += [_row(f"movie:z:{n}", f"Outbreak {n}", categories="Horror, zombie", popularity=5000) for n in range(120)]
    links = _links(("movie", "1", "Zombie"), ("movie", "2", "Zombie"))
    results, titles = _search(rows, links, "zombie", close=[f"Outbreak {n}" for n in range(120)])
    assert "Zombie 3" not in titles
    assert not any(item.get("match_kind") == "franchise" for item in results)


@pytest.mark.parametrize("query, first", [("odyssey", "The Odyssey"), ("the odyssey", "The Odyssey"),
                                          ("game of thrones", "Game of Thrones")])
def test_a_title_is_found_without_its_article_but_a_literal_match_wins(query, first):
    rows = [
        _row("movie:t:1", "The Odyssey", popularity=9000),
        _row("music:s:2", "Odyssey", "music", popularity=20),
        _row("show:t:3", "Game of Thrones", "show", popularity=9000),
        _row("book:o:4", "A Game of Thrones", "book", popularity=9000),
    ]
    assert _search(rows, None, query)[1][0] == first


def test_a_collection_joins_the_franchise_most_of_its_films_have():
    films = [_row(f"movie:t:{n}", title, categories="Action, The Dark Knight Collection")
             for n, title in ((1, "Batman Begins"), (2, "The Dark Knight"), (3, "The Dark Knight Rises"))]
    films.append(_row("movie:t:4", "Batman Returns", categories="Action"))
    graph = TypedKnowledgeGraph.from_catalog(pd.DataFrame(films), _links(("movie", "1", "Batman"), ("movie", "3", "Batman"), ("movie", "4", "Batman")))
    members = graph.franchise_members(graph.franchises_named("batman"))
    assert {graph.item_titles[row] for row in members} == {"Batman Begins", "The Dark Knight", "The Dark Knight Rises", "Batman Returns"}


def test_one_name_per_story_and_no_lists():
    raw = pd.DataFrame([
        ("show", "1396", "Breaking Bad", FRANCHISE), ("show", "1396", "Gilliverse", UNIVERSE),
        ("book", "OL1W", "Discworld", SERIES), ("book", "OL1W", "list of Discworld novels", SERIES),
    ], columns=["content_type", "source_id", "franchise", "property"])
    assert clean(raw).to_records(index=False).tolist() == [("book", "OL1W", "Discworld"), ("show", "1396", "Breaking Bad")]


def test_missing_links_file_is_not_an_error(tmp_path):
    assert load_franchises(tmp_path / "none.csv") is None
