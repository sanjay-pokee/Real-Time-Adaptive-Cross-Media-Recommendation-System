"""How raw interactions become a domain of the benchmark, and what a resumed download and stored vectors give."""

import numpy as np
import pandas as pd
import pytest
import requests

from models.graph.datasets import SMALL_CORE, filter_interactions
from models.graph.evaluate_learned_fusion import stored_vectors
from models.graph.kg_entities import ALBUM, with_people
from scripts import fetch_amazon_metadata


def likes(users: int, each: int, items: int, prefix: str = "u") -> pd.DataFrame:
    rows = [(f"{prefix}{user}", f"i{(user + n) % items}", n) for user in range(users) for n in range(each)]
    return pd.DataFrame(rows, columns=["user_id", "entity_id", "timestamp"])


def test_a_domain_with_enough_users_keeps_the_strict_filter():
    frame = pd.concat([likes(40, 10, 20), likes(40, 6, 20, "casual")])
    assert filter_interactions(frame, 10, 10, min_users=40)["user_id"].nunique() == 40


def test_a_small_domain_falls_back_to_the_looser_filter():
    assert SMALL_CORE == 5
    frame = pd.concat([likes(40, 10, 20), likes(40, 6, 20, "casual")])
    assert filter_interactions(frame, 10, 10, min_users=41)["user_id"].nunique() == 80


def test_the_sample_of_users_is_the_same_every_time():
    frame = likes(60, 10, 20)
    first, second = (filter_interactions(frame, 10, 1, max_users=30, min_users=1) for _ in range(2))
    assert first["user_id"].nunique() == 30
    pd.testing.assert_frame_equal(first, second)


def test_stored_vectors_come_in_the_order_asked_for(tmp_path):
    np.savez(tmp_path / "v.npz", item_ids=np.array(["b", "a", "zero"]), vectors=np.array([[0, 2.0], [3.0, 0], [0, 0]], np.float32),
             encoder=np.array("sound"))
    vectors, known, name = stored_vectors(tmp_path / "v.npz", ["a", "missing", "b", "zero"])
    assert name == "sound" and known.tolist() == [True, False, True, False]
    np.testing.assert_allclose(vectors, [[1, 0], [0, 0], [0, 1], [0, 0]])


@pytest.mark.parametrize("store, node", [
    ("Miles Davis  (Artist)    Format: Audio CD", "miles davis"),
    ("Miles Davis (Artist), John Coltrane (Artist)  Format: Vinyl", "john coltrane"),
])
def test_the_artists_of_an_album_are_nodes_of_the_graph(store, node):
    linked = with_people([{ALBUM}], [store])[0]
    assert any(node in entity.lower() for entity in linked), linked


class Answer:
    def __init__(self, body: bytes, status: int, breaks: bool):
        self.body, self.status_code, self.breaks = body, status, breaks

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def iter_content(self, chunk_size):
        yield self.body[: len(self.body) // 2] if self.breaks else self.body
        if self.breaks:
            raise requests.ConnectionError("cut off")


def test_a_broken_download_continues_where_it_stopped(monkeypatch):
    body, asked = b"".join(b'{"n": %d}\n' % n for n in range(500)), []

    def get(url, headers=None, **_):
        start = int((headers or {}).get("Range", "bytes=0-")[6:-1])
        asked.append(start)
        return Answer(body[start:], 206 if start else 200, breaks=len(asked) < 4)

    monkeypatch.setattr(fetch_amazon_metadata.requests, "get", get)
    monkeypatch.setattr(fetch_amazon_metadata.time, "sleep", lambda _: None)
    assert list(fetch_amazon_metadata.stream_lines("https://example.org/meta.jsonl")) == body.splitlines()
    assert len(asked) == 4 and asked == sorted(asked)
