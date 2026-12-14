"""Spotify audio features of the songs export: mood words and a numeric vector.

The Spotify songs export (``datasets/music/songs/spotify_songs.csv``) carries
features that Spotify computed from each track's audio. The catalogue drops
them, so a song is embedded from its title, artist and genre alone. This module
turns them into

* words ("calm", "upbeat", "acoustic", ...) that can join a song's embedding
  text and become knowledge-graph entities, so a typed query such as "calm
  acoustic songs" can reach songs whose metadata never says so, and
* a standardised numeric vector for song-to-song similarity.

Cut-offs: speechiness, liveness and instrumentalness use the thresholds Spotify
documents for them (0.33 / 0.66, 0.8 and 0.5); the other 0-1 scales use round
fixed cut-offs, and tempo uses 90 and 140 BPM.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

# Continuous features, in a fixed order. Key and mode are left out: they are
# categorical, and two songs in the same key are not therefore alike.
AUDIO_FEATURES = (
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
)

# (feature, test, words). A song gets the words of every test it passes.
MOOD_RULES: tuple[tuple[str, Any, tuple[str, ...]], ...] = (
    ("energy", lambda v: v >= 0.8, ("energetic", "intense")),
    ("energy", lambda v: v <= 0.4, ("calm", "chill")),
    ("valence", lambda v: v >= 0.7, ("happy", "upbeat")),
    ("valence", lambda v: v <= 0.3, ("sad", "melancholic")),
    ("danceability", lambda v: v >= 0.75, ("danceable",)),
    ("acousticness", lambda v: v >= 0.6, ("acoustic",)),
    ("instrumentalness", lambda v: v >= 0.5, ("instrumental",)),
    ("speechiness", lambda v: v >= 0.66, ("spoken", "word")),
    ("speechiness", lambda v: 0.33 <= v < 0.66, ("rap", "vocals")),
    ("liveness", lambda v: v >= 0.8, ("live", "recording")),
    ("tempo", lambda v: 0 < v < 90, ("slow", "tempo")),
    ("tempo", lambda v: v > 140, ("fast", "tempo")),
)


def mood_terms(row: Mapping[str, Any]) -> list[str]:
    """Mood and style words for one song, in rule order, without repeats."""
    words: list[str] = []
    for feature, test, rule_words in MOOD_RULES:
        try:
            value = float(row[feature])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isnan(value) or not test(value):
            continue
        for word in rule_words:
            if word not in words:
                words.append(word)
    return words


def mood_text(row: Mapping[str, Any]) -> str:
    return " ".join(mood_terms(row))


def audio_vectors(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Unit-length z-scored audio vectors, so a dot product is a cosine.

    Returns ``(vectors, has_audio)``. Each feature is standardised over the
    songs given, because loudness (dB) and tempo (BPM) would otherwise swamp the
    0-1 features. A song with a missing feature gets the mean (0 after scaling)
    for it; a song with none gets a zero vector and ``has_audio`` False.
    """
    values = frame.reindex(columns=list(AUDIO_FEATURES)).apply(pd.to_numeric, errors="coerce")
    has_audio = values.notna().any(axis=1).to_numpy()
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0).replace(0.0, 1.0)
    scaled = ((values - mean) / std).fillna(0.0).to_numpy(dtype=np.float32)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    vectors = scaled / np.clip(norms, 1e-12, None)
    vectors[~has_audio] = 0.0
    return vectors.astype(np.float32), has_audio
