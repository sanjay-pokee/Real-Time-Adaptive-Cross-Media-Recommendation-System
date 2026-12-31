"""The music-streaming domain: likes, links and audio vectors, from a small copy of the dataset's files."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from models.graph.datasets import prepare_interactions
from models.graph.evaluate_hybrid_ablation import item_entities, load_item_metadata
from models.graph.evaluate_learned_fusion import stored_vectors
from scripts import fetch_yambda


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "yambda"
    (folder / "flat" / "50m").mkdir(parents=True)
    # 8 users like the same 8 songs, user 1 one of them twice; song 99 has a single like.
    likes = [(user, song, 100 * song + user) for user in range(1, 9) for song in range(10, 18)]
    likes += [(1, 10, 5000), (1, 99, 5001)]
    pd.DataFrame(likes, columns=["uid", "item_id", "timestamp"]).astype("uint32").to_parquet(folder / "flat/50m/likes.parquet")
    songs = np.arange(10, 18)
    pd.DataFrame({"artist_id": songs % 3, "item_id": songs}).to_parquet(folder / "artist_item_mapping.parquet")
    pd.DataFrame({"album_id": songs // 2, "item_id": songs}).to_parquet(folder / "album_item_mapping.parquet")
    vectors = np.random.default_rng(0).normal(size=(100, 4))
    table = pa.table({"item_id": pa.array(np.arange(100), pa.uint32()), "embed": pa.array(vectors.tolist(), pa.list_(pa.float64()))})
    pq.write_table(table.filter(pa.compute.not_equal(table["item_id"], 17)), folder / "embeddings.parquet", row_group_size=16)
    return folder, vectors


def test_three_files_come_out_in_the_benchmarks_own_format(source, tmp_path):
    folder, vectors = source
    prepared, songs, audio = fetch_yambda.fetch(tmp_path / "out", source=str(folder), core=5, min_users=1)

    likes = prepare_interactions(prepared)                        # what the experiments call
    assert len(likes) == 64 and set(likes["entity_id"]) == {str(song) for song in range(10, 18)}
    assert likes.loc[(likes["user_id"] == "1") & (likes["entity_id"] == "10"), "timestamp"].tolist() == [1001]   # the first like

    ids = sorted(likes["entity_id"].unique())
    links = item_entities(load_item_metadata(songs, ids))
    assert links[0] == {"PERFORMED_BY@person:1", "PART_OF@album:5"}

    found, known, name = stored_vectors(audio, ids)
    assert name == "yambda audio" and known.tolist() == [True] * 7 + [False]     # song 17 has no audio
    np.testing.assert_allclose(found[0], vectors[10] / np.linalg.norm(vectors[10]), atol=1e-6)
    assert not found[7].any()


def test_no_song_with_audio_is_an_error(source, tmp_path):
    with pytest.raises(ValueError, match="no audio"):
        fetch_yambda.read_audio(str(source[0]), np.array([5000]))
