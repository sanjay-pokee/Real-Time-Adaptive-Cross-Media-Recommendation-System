"""Spotify audio features: mood words and standardised vectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing.music_audio import AUDIO_FEATURES, audio_vectors, mood_terms, mood_text


def test_calm_acoustic_slow_song():
    row = {"energy": 0.2, "valence": 0.2, "acousticness": 0.9, "tempo": 72.0,
           "danceability": 0.4, "instrumentalness": 0.0, "speechiness": 0.04, "liveness": 0.1}
    assert mood_terms(row) == ["calm", "chill", "sad", "melancholic", "acoustic", "slow", "tempo"]


def test_party_track_and_spotify_cut_offs():
    row = {"energy": 0.9, "valence": 0.8, "danceability": 0.8, "acousticness": 0.01,
           "instrumentalness": 0.7, "speechiness": 0.4, "liveness": 0.85, "tempo": 150.0}
    words = mood_terms(row)
    for expected in ("energetic", "happy", "upbeat", "danceable", "instrumental", "rap", "live", "fast"):
        assert expected in words
    assert words.count("tempo") == 1  # no repeats
    assert "spoken" not in words      # 0.4 is music with speech, not spoken word


def test_missing_or_bad_values_give_no_words():
    assert mood_terms({}) == []
    assert mood_terms({"energy": "n/a", "tempo": float("nan")}) == []
    assert mood_text({"energy": 0.9}) == "energetic intense"


def test_audio_vectors_are_unit_length_and_scale_free():
    frame = pd.DataFrame({
        feature: [0.1, 0.5, 0.9] for feature in AUDIO_FEATURES
    })
    frame["loudness"] = [-30.0, -10.0, -2.0]   # dB
    frame["tempo"] = [60.0, 120.0, 180.0]      # BPM
    vectors, has_audio = audio_vectors(frame)
    assert vectors.shape == (3, len(AUDIO_FEATURES))
    assert has_audio.all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    # The low and high songs point in opposite directions once standardised.
    assert vectors[0] @ vectors[2] < -0.9


def test_song_without_audio_gets_a_zero_vector():
    frame = pd.DataFrame({feature: [0.3, np.nan] for feature in AUDIO_FEATURES})
    frame.loc[0, "energy"] = 0.8
    frame = pd.concat([frame, pd.DataFrame({f: [0.6] for f in AUDIO_FEATURES})], ignore_index=True)
    vectors, has_audio = audio_vectors(frame)
    assert has_audio.tolist() == [True, False, True]
    assert not vectors[1].any()
