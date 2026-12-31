"""Music streaming with audio: Yambda (Yandex, 2025) in the benchmark's own file formats.

Amazon sells albums, but says nothing about how they sound. Yambda is a public log of a music
service (Apache 2.0, https://huggingface.co/datasets/yandex/yambda) with what the audio module
needs: the songs users liked and when, each song's artists and albums, and a vector for the
sound of 7.7 million songs, computed by its authors with a contrastive audio network. Users,
songs and artists are numbers; there are no titles, so what a song is like can only come from
its audio.

A like is the positive event, as a rating of 4 or 5 is on Amazon. The smallest published
version (10,000 users) is used whole, filtered by the rule of every other domain. Written to
``--out``, all named after ``--name``:

    prepared_<name>.parquet   who liked what, when (seconds since the log began)
    <name>_benchmark.csv      the songs, with their artists and albums as graph links
    <name>_audio.npz          unit-length audio vectors, for evaluate_learned_fusion --item-vectors

    python -m scripts.fetch_yambda --out datasets/yambda

The audio file is 13.8 GB; only the columns that are needed are read (about 6 GB), so run it
where the network is fast.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from models.graph.datasets import describe, filter_interactions
from scripts.fetch_amazon_metadata import OUTPUT_COLUMNS

SOURCE = "hf://datasets/yandex/yambda"
ENCODER = "yambda audio"
PREPARED_COLUMNS = ["user_id", "entity_id", "event_type", "event_value", "timestamp"]  # as models.graph.datasets --out
# Mapping file -> (id column, graph node). Relations as in backend.kg_graph.
LINKS = {
    "artist_item_mapping.parquet": ("artist_id", "PERFORMED_BY@person:"),
    "album_item_mapping.parquet": ("album_id", "PART_OF@album:"),
}


def read_likes(source: str, size: str) -> pd.DataFrame:
    """Every user's first like of a song; one repeated after an unlike is not a new find."""
    likes = pd.read_parquet(f"{source}/flat/{size}/likes.parquet", columns=["uid", "item_id", "timestamp"])
    likes = likes.sort_values(["uid", "timestamp", "item_id"], kind="stable").drop_duplicates(["uid", "item_id"])
    return pd.DataFrame({
        "user_id": likes["uid"].astype(str), "entity_id": likes["item_id"].astype(str),
        "timestamp": likes["timestamp"].astype("int64"),
    })


def read_links(source: str, items: np.ndarray) -> pd.Series:
    """Graph links per song, as ``item_entities`` reads them: ``PERFORMED_BY@person:3|PART_OF@album:8``."""
    parts = []
    for name, (column, node) in LINKS.items():
        table = pd.read_parquet(f"{source}/{name}", columns=[column, "item_id"])
        table = table[table["item_id"].isin(items)].drop_duplicates()
        parts.append(pd.DataFrame({"item_id": table["item_id"], "link": node + table[column].astype(str)}))
    return pd.concat(parts).groupby("item_id")["link"].agg("|".join)


def read_audio(source: str, items: np.ndarray, max_groups: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ids and unit-length audio vectors of the wanted songs, reading one block of the file at a time."""
    wanted, ids, vectors = pa.array(np.sort(items).astype(np.uint32)), [], []
    with fsspec.open(f"{source}/embeddings.parquet", "rb") as handle:
        file = pq.ParquetFile(handle)
        groups = range(file.metadata.num_row_groups)
        for group in groups[:max_groups] if max_groups else groups:
            table = file.read_row_group(group, columns=["item_id", "embed.list.element"])
            table = table.filter(pc.is_in(table["item_id"], value_set=wanted))
            if table.num_rows:
                column = table["embed"].combine_chunks()
                ids.append(table["item_id"].to_numpy())
                vectors.append(column.flatten().to_numpy().reshape(table.num_rows, -1).astype(np.float32))
            print(f"  audio block {group + 1} of {len(groups)}: {sum(map(len, ids)):,} songs found", flush=True)
    if not ids:
        raise ValueError("no audio vector for any of the songs")
    found = np.concatenate(vectors)
    return np.concatenate(ids), found / np.maximum(np.linalg.norm(found, axis=1, keepdims=True), 1e-12)


def fetch(out: Path, name: str = "yambda", size: str = "50m", source: str = SOURCE, core: int = 10,
          min_users: int = 10_000, max_users: int = 50_000, max_groups: int = 0) -> tuple[Path, Path, Path]:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    paths = out / f"prepared_{name}.parquet", out / f"{name}_benchmark.csv", out / f"{name}_audio.npz"

    likes = filter_interactions(read_likes(source, size), core, core, max_users=max_users, min_users=min_users)
    print("after filtering:\n  " + describe(likes), flush=True)
    items = np.sort(likes["entity_id"].astype("int64").unique())

    links = read_links(source, items).reindex(items).fillna("")
    songs = pd.DataFrame("", index=range(len(items)), columns=OUTPUT_COLUMNS)
    songs["parent_asin"], songs["entities"] = items, links.to_numpy()
    print(f"songs with an artist: {links.str.contains('PERFORMED_BY').mean():.1%}, "
          f"with an album: {links.str.contains('PART_OF').mean():.1%}", flush=True)

    ids, vectors = read_audio(source, items, max_groups)
    print(f"songs with audio: {len(ids) / len(items):.1%}", flush=True)
    # The interactions come last: whoever finds them can rely on the other two files.
    songs.to_csv(paths[1], index=False)
    np.savez(paths[2], item_ids=ids.astype(str), vectors=vectors, encoder=np.array(ENCODER))
    likes.assign(event_type="like", event_value=1.0)[PREPARED_COLUMNS].to_parquet(paths[0], index=False)
    print(f"written to {out} in {time.perf_counter() - started:.0f}s", flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("datasets/yambda"))
    parser.add_argument("--name", default="yambda")
    parser.add_argument("--size", choices=("50m", "500m", "5b"), default="50m", help="published version of the log")
    parser.add_argument("--source", default=SOURCE, help="another copy of the dataset, e.g. a local folder")
    parser.add_argument("--max-groups", type=int, default=0, help="read only the first blocks of the audio file (smoke test)")
    args = parser.parse_args()
    fetch(args.out, args.name, args.size, args.source, max_groups=args.max_groups)


if __name__ == "__main__":
    main()
