"""Do Spotify's audio features improve song-to-song recommendation?

The music catalogue embeds a song from its title, artist and playlist genre
only. The Spotify songs export also carries audio features (energy, valence,
tempo, ...) that the catalogue drops. This script measures, offline, whether
they help the "more like this song" task.

Ground truth: the export lists, for every track, the curated Spotify playlist(s)
it was taken from (471 playlists, about 70 songs each). For a seed song, the
relevant songs are the other songs of its playlist(s): a curator put them
together. Every other song of the export is a candidate. The seed itself and
other releases of the same song (same normalised title and artist) are removed
from both the candidates and the relevant set.

Variants, all scored as cosine similarity to the seed:

  popularity         Spotify track popularity (ignores the seed)
  text (deployed)    title, artist, genre, subgenre: the catalogue's embedding text
  text (plain)       title, artist, album: no playlist-derived labels
  audio              z-scored audio features
  plain + mood       plain text with the mood words of preprocessing.music_audio
  plain + audio      text (plain) + w * audio
  deployed + audio   text (deployed) + w * audio

Genre and subgenre are labels of the *playlist* a track came from, not of the
track, so "text (deployed)" partly sees the answer; "text (plain)" vs
"plain + audio" is the clean test of the audio features. The weight w is chosen
on validation seeds from a fixed grid, and every variant is then scored once on
the disjoint test seeds.

    python -m scripts.evaluate_music_audio --report reports/music_audio_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocessing.music_audio import AUDIO_FEATURES, audio_vectors, mood_terms, mood_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SONGS = PROJECT_ROOT / "datasets" / "music" / "songs" / "spotify_songs.csv"
WEIGHT_GRID = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
KS = (10, 20)
_NON_WORD = re.compile(r"[^a-z0-9]+")


def _norm(text: object) -> str:
    return _NON_WORD.sub(" ", str(text).lower()).strip()


def _join(*parts: object) -> str:
    return " ".join(str(p).strip() for p in parts if isinstance(p, str) and p.strip())


def load_tracks(path: Path) -> tuple[pd.DataFrame, list[list[int]]]:
    """One row per track (its first listing) and the playlists each track is in."""
    raw = pd.read_csv(path)
    playlist_codes, _ = pd.factorize(raw["playlist_id"])
    raw = raw.assign(playlist=playlist_codes)
    memberships = raw.groupby("track_id", sort=False)["playlist"].apply(lambda s: sorted(set(s)))
    tracks = raw.drop_duplicates(subset=["track_id"], keep="first").set_index("track_id")
    tracks = tracks.loc[memberships.index].reset_index()
    return tracks, memberships.tolist()


def build_texts(tracks: pd.DataFrame) -> dict[str, list[str]]:
    deployed, plain, plain_mood = [], [], []
    for row in tracks.to_dict("records"):
        # Same order as preprocessing.build_content_catalog.normalize_music.
        deployed.append(_join(row["track_name"], row["track_artist"], row["playlist_genre"], row["playlist_subgenre"]))
        base = _join(row["track_name"], row["track_artist"], row["track_album_name"])
        plain.append(base)
        plain_mood.append(_join(base, mood_text(row)))
    return {"deployed": deployed, "plain": plain, "plain_mood": plain_mood}


def encode(texts: list[str], model_name: str, device: torch.device) -> torch.Tensor:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=str(device))
    vectors = model.encode(texts, batch_size=512, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return torch.as_tensor(vectors, dtype=torch.float32, device=device)


def per_seed_metrics(scores: torch.Tensor, relevant: torch.Tensor) -> dict[str, torch.Tensor]:
    top = torch.topk(scores, max(KS), dim=1).indices
    hits = relevant.gather(1, top).float()
    num_rel = relevant.sum(dim=1).float()
    ranks = torch.arange(1, max(KS) + 1, device=scores.device, dtype=torch.float32)
    discounts = 1.0 / torch.log2(ranks + 1.0)
    out: dict[str, torch.Tensor] = {}
    for k in KS:
        h = hits[:, :k]
        ideal = torch.minimum(num_rel, torch.tensor(float(k), device=scores.device))
        ideal_dcg = torch.cumsum(discounts[:k], dim=0)[(ideal - 1).long().clamp(min=0)]
        out[f"precision@{k}"] = h.sum(dim=1) / k
        out[f"recall@{k}"] = h.sum(dim=1) / num_rel
        out[f"ndcg@{k}"] = (h * discounts[:k]).sum(dim=1) / ideal_dcg
        out[f"hit_rate@{k}"] = (h.sum(dim=1) > 0).float()
    return out


class Scorer:
    """Batches of seed rows -> masked score matrices and relevance masks."""

    def __init__(self, tracks: pd.DataFrame, memberships: list[list[int]], signals: dict[str, torch.Tensor],
                 popularity: torch.Tensor, device: torch.device):
        self.device = device
        n = len(tracks)
        num_playlists = 1 + max(p for ps in memberships for p in ps)
        member = torch.zeros(n, num_playlists, device=device)
        for row, playlists in enumerate(memberships):
            member[row, playlists] = 1.0
        self.member = member
        keys = (tracks["track_name"].map(_norm) + "|" + tracks["track_artist"].map(_norm)).to_numpy()
        self.song_key = torch.as_tensor(pd.factorize(keys)[0], device=device)
        self.signals = signals
        self.popularity = popularity

    def batch(self, rows: np.ndarray) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        idx = torch.as_tensor(rows, device=self.device)
        same_song = self.song_key[idx].unsqueeze(1) == self.song_key.unsqueeze(0)
        relevant = ((self.member[idx] @ self.member.T) > 0) & ~same_song
        scores = {name: matrix[idx] @ matrix.T for name, matrix in self.signals.items()}
        scores["popularity"] = self.popularity.unsqueeze(0).expand(len(rows), -1)
        # Ties (many songs share a popularity value) break by popularity everywhere.
        tie = 1e-6 * self.popularity.unsqueeze(0)
        scores = {name: (s + tie).masked_fill(same_song, float("-inf")) for name, s in scores.items()}
        return scores, relevant


VARIANTS = {
    "Popularity": {"popularity": 1.0},
    "Text (deployed: title, artist, genre)": {"deployed": 1.0},
    "Text (plain: title, artist, album)": {"plain": 1.0},
    "Audio features only": {"audio": 1.0},
    "Plain text + mood words": {"plain_mood": 1.0},
    "Plain text + audio": {"plain": 1.0, "audio": None},
    "Deployed text + audio": {"deployed": 1.0, "audio": None},
}


def combine(scores: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
    total = None
    for name, weight in weights.items():
        term = weight * scores[name]
        total = term if total is None else total + term
    return total


def evaluate(scorer: Scorer, seeds: np.ndarray, configs: dict[str, dict[str, float]], batch_size: int):
    collected: dict[str, dict[str, list[np.ndarray]]] = {name: {} for name in configs}
    for start in range(0, len(seeds), batch_size):
        scores, relevant = scorer.batch(seeds[start:start + batch_size])
        for name, weights in configs.items():
            for metric, values in per_seed_metrics(combine(scores, weights), relevant).items():
                collected[name].setdefault(metric, []).append(values.cpu().numpy())
    return {name: {m: np.concatenate(v) for m, v in metrics.items()} for name, metrics in collected.items()}


def run(args: argparse.Namespace) -> dict:
    clock = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracks, memberships = load_tracks(args.songs)
    texts = build_texts(tracks)
    signals = {name: encode(values, args.encoder, device) for name, values in texts.items()}
    audio, has_audio = audio_vectors(tracks)
    signals["audio"] = torch.as_tensor(audio, device=device)
    popularity = torch.as_tensor(
        pd.to_numeric(tracks["track_popularity"], errors="coerce").fillna(0).to_numpy(np.float32) / 100.0,
        device=device,
    )
    scorer = Scorer(tracks, memberships, signals, popularity, device)

    # Seeds: songs with at least one relevant song. Validation and test are disjoint.
    rng = np.random.default_rng(args.seed)
    has_relevant = []
    for start in range(0, len(tracks), args.batch):
        _, relevant = scorer.batch(np.arange(start, min(start + args.batch, len(tracks))))
        has_relevant.append(relevant.any(dim=1).cpu().numpy())
    candidates = np.flatnonzero(np.concatenate(has_relevant))
    order = rng.permutation(candidates)
    val_seeds = np.sort(order[: args.val_seeds])
    test_seeds = np.sort(order[args.val_seeds: args.val_seeds + args.test_seeds] if args.test_seeds else order[args.val_seeds:])

    # Validation: the audio weight of each "+ audio" variant.
    chosen: dict[str, dict[str, float]] = {}
    boards: dict[str, list[dict]] = {}
    for name, weights in VARIANTS.items():
        if None not in weights.values():
            chosen[name] = dict(weights)
            continue
        trials = {w: {k: (w if v is None else v) for k, v in weights.items()} for w in WEIGHT_GRID}
        result = evaluate(scorer, val_seeds, {str(w): cfg for w, cfg in trials.items()}, args.batch)
        board = sorted(((float(result[str(w)]["ndcg@20"].mean()), w) for w in WEIGHT_GRID), key=lambda t: -t[0])
        chosen[name] = trials[board[0][1]]
        boards[name] = [{"audio_weight": w, "val_ndcg@20": s} for s, w in board]

    per_seed = evaluate(scorer, test_seeds, chosen, args.batch)
    from scipy.stats import wilcoxon

    def p_value(a: str, b: str) -> float:
        x, y = per_seed[a]["ndcg@20"], per_seed[b]["ndcg@20"]
        return 1.0 if not np.any(x - y) else float(wilcoxon(x, y).pvalue)

    tests = {
        "plain + audio vs plain": p_value("Plain text + audio", "Text (plain: title, artist, album)"),
        "plain + mood words vs plain": p_value("Plain text + mood words", "Text (plain: title, artist, album)"),
        "deployed + audio vs deployed": p_value("Deployed text + audio", "Text (deployed: title, artist, genre)"),
    }
    mood_counts = [len(mood_terms(r)) for r in tracks.to_dict("records")]
    report = {
        "data": {
            "file": str(args.songs.relative_to(PROJECT_ROOT) if args.songs.is_relative_to(PROJECT_ROOT) else args.songs),
            "tracks": len(tracks),
            "playlists": int(scorer.member.shape[1]),
            "tracks_with_audio": int(has_audio.sum()),
            "tracks_with_a_mood_word": int(sum(c > 0 for c in mood_counts)),
            "mean_mood_words": float(np.mean(mood_counts)),
            "seeds_with_relevant": int(len(candidates)),
            "validation_seeds": int(len(val_seeds)),
            "test_seeds": int(len(test_seeds)),
            "mean_relevant_per_test_seed": None,
        },
        "protocol": {
            "relevant": "other songs of the seed's playlist(s); same title+artist removed",
            "candidates": "every other song of the export",
            "encoder": args.encoder, "audio_features": list(AUDIO_FEATURES),
            "weight_grid": WEIGHT_GRID, "selected_by": "validation NDCG@20", "seed": args.seed,
        },
        "weights": chosen,
        "validation": boards,
        "results": {name: {m: float(v.mean()) for m, v in metrics.items()} for name, metrics in per_seed.items()},
        "wilcoxon_ndcg@20": tests,
        "seconds": time.perf_counter() - clock,
    }
    rel_counts = []
    for start in range(0, len(test_seeds), args.batch):
        _, relevant = scorer.batch(test_seeds[start:start + args.batch])
        rel_counts.append(relevant.sum(dim=1).cpu().numpy())
    report["data"]["mean_relevant_per_test_seed"] = float(np.concatenate(rel_counts).mean())

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        args.report.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(f"report -> {args.report}")
    print(markdown(report))
    return report


def markdown(report: dict) -> str:
    cols = ["precision@10", "recall@10", "ndcg@10", "recall@20", "ndcg@20", "hit_rate@10"]
    d = report["data"]
    lines = [
        "# Song-to-song recommendation with Spotify audio features",
        "",
        f"{d['tracks']:,} tracks from {d['playlists']} curated playlists; a seed's relevant songs are the other "
        f"songs of its playlist(s) (mean {d['mean_relevant_per_test_seed']:.0f} per test seed). "
        f"{d['validation_seeds']:,} validation seeds choose the audio weight; {d['test_seeds']:,} test seeds. "
        f"Encoder: {report['protocol']['encoder']}. {d['tracks_with_a_mood_word']:,} tracks "
        f"({d['tracks_with_a_mood_word'] / d['tracks']:.0%}) get at least one mood word "
        f"(mean {d['mean_mood_words']:.1f}).",
        "",
        "| Variant | weights | " + " | ".join(c.replace("_", " ").upper() for c in cols) + " |",
        "|---" * (len(cols) + 2) + "|",
    ]
    for name, metrics in report["results"].items():
        weights = ", ".join(f"{k}={v:g}" for k, v in report["weights"][name].items())
        lines.append(f"| {name} | {weights} | " + " | ".join(f"{metrics[c]:.4f}" for c in cols) + " |")
    lines += ["", "Wilcoxon signed-rank on per-seed NDCG@20:", ""]
    lines += [f"- {k}: p = {v:.1e}" for k, v in report["wilcoxon_ndcg@20"].items()]
    lines += ["", "Genre and subgenre are labels of the playlist a track was taken from, so the deployed text "
              "partly sees the answer; plain text vs plain text + audio is the clean comparison."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--songs", type=Path, default=DEFAULT_SONGS)
    parser.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--val-seeds", type=int, default=3000)
    parser.add_argument("--test-seeds", type=int, default=0, help="0 = every remaining seed")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
