"""Count which catalogue items people buy close together, for the live engine.

The live counterpart of the benchmark's nearby-purchases signal (models/graph/nearby.py): the
Amazon ratings of 4 and 5 are mapped to catalogue items, put in time order per user, and two
items are linked by how often and how closely they were bought together. The engine reads the
result through backend/purchase_links.py and works without it.

Links stay within a domain. Across domains (a film and the book bought after it) they put the
book bought next no higher than another shopper's films did, so they held no taste.

Products are matched by Amazon id, films, shows and books by title and a shared credited person
(scripts/evaluate_live_histories.py). Every purchase that the benchmark validates or tests on is
left out, so replaying histories through the engine stays a fair check.

    python -m scripts.build_purchase_links       # then restart the backend

Songs have no links: the Amazon music files sell albums, not songs.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import scipy.sparse as sp

from backend.qdrant_recommender import CATALOG_PATH
from backend.settings import get_settings
from models.graph.evaluate_hybrid_ablation import split_train_val_test
from models.graph.nearby import nearby_counts
from scripts.evaluate_live_histories import AMAZON, SOURCES, Source, match_by_title

RATINGS = AMAZON / "benchmark" / "5core" / "rating_only"
# Every shopper of a domain, where the file is at hand; otherwise the benchmark's own sample.
FULL_RATINGS = {"film": "Movies_and_TV.csv", "book": "Books.csv", "industrial": "Industrial_and_Scientific.csv",
                "health": "Health_and_Household.csv"}
TITLES = {"film": ("kaggle_dec14/Movies_and_TV_benchmark.csv", "kaggle_cross/Movies_and_TV_cross.csv"),
          "book": ("kaggle_cross/Books_cross.csv",)}
LIKED = 4.0
MAX_LINKS = 200  # per item, the strongest
MIN_SHOPPERS = 2  # one person buying a drill and a film says nothing about either


def live_ids(name: str, source: Source, catalog: pd.DataFrame, folder: Path = AMAZON) -> dict[str, str]:
    """Amazon id -> catalogue id for one domain."""
    live = catalog[catalog["content_type"].isin(source.content_types)]
    if name not in TITLES:
        return dict(zip(live["source_id"].astype(str), live["global_id"].astype(str)))
    titles = [pd.read_csv(folder / path, usecols=["parent_asin", "title", "store"]).fillna("") for path in TITLES[name]]
    return match_by_title(pd.concat(titles).drop_duplicates("parent_asin"), live)


def read_ratings(path: Path, ids: dict[str, str]) -> pd.DataFrame:
    """(user, item, at) of the liked purchases of catalogue items, from a rating file of any size."""
    wanted = pc.SetLookupOptions(value_set=pa.array(list(ids)))
    parts = []
    with pacsv.open_csv(path, convert_options=pacsv.ConvertOptions(
            include_columns=["user_id", "parent_asin", "rating", "timestamp"],
            column_types={"user_id": "string", "parent_asin": "string", "rating": "float32", "timestamp": "int64"})) as reader:
        for batch in reader:
            keep = pc.and_(pc.greater_equal(batch["rating"], LIKED), pc.is_in(batch["parent_asin"], options=wanted))
            parts.append(batch.filter(keep).to_pandas())
    frame = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({"user": frame["user_id"], "item": frame["parent_asin"].map(ids), "at": frame["timestamp"]})


def from_benchmark(frame: pd.DataFrame, ids: dict[str, str]) -> pd.DataFrame:
    at = pd.to_datetime(frame["timestamp"], utc=True).dt.as_unit("ms").astype("int64")
    out = pd.DataFrame({"user": frame["user_id"].astype(str), "item": frame["entity_id"].astype(str).map(ids), "at": at})
    return out.dropna(subset=["item"])


def held_out(source: Source, ids: dict[str, str]) -> pd.DataFrame:
    """The (user, item) pairs that the benchmark validates or tests on."""
    frame = pd.read_parquet(source.histories)
    if "domain" in frame:
        frame = frame[frame["domain"] == "target"]
    _, validation, test = split_train_val_test(frame)
    return from_benchmark(pd.concat([validation, test]), ids)[["user", "item"]].drop_duplicates()


def without(purchases: pd.DataFrame, hidden: pd.DataFrame) -> pd.DataFrame:
    """Whichever edition of a hidden item the user bought, and in whichever domain's file."""
    marked = purchases.merge(hidden.drop_duplicates(), on=["user", "item"], how="left", indicator=True)
    return marked[marked["_merge"] == "left_only"].drop(columns="_merge")


def histories_of(purchases: pd.DataFrame, item_ids: list[str]) -> list[np.ndarray]:
    """One array of item numbers per user and domain, oldest first; an item bought twice counts once."""
    number = {item: n for n, item in enumerate(item_ids)}
    ordered = purchases.sort_values(["domain", "user", "at", "item"], kind="stable").drop_duplicates(["domain", "user", "item"])
    items = ordered["item"].map(number).to_numpy(dtype=np.int64)
    owner = ordered.groupby(["domain", "user"], sort=False).ngroup().to_numpy()
    starts = np.flatnonzero(owner[1:] != owner[:-1]) + 1
    return [history for history in np.split(items, starts) if len(history) > 1]


def strongest(links, most: int = MAX_LINKS):
    """Keep the ``most`` largest values of each row."""
    links = links.tocsr()
    keep = np.ones(links.nnz, dtype=bool)
    for start, end in zip(links.indptr[:-1], links.indptr[1:]):
        if end - start > most:
            row = links.data[start:end]
            keep[start:end] = False
            keep[start + np.argpartition(-row, most)[:most]] = True
    links.data[~keep] = 0.0
    links.eliminate_zeros()
    return links


def link(histories: list[np.ndarray], num_items: int) -> tuple[sp.csr_matrix, float]:
    """(links, what a typical shopper's best item reaches), as backend/purchase_links.py scores them."""
    shoppers = nearby_counts(histories, num_items, closeness=False)
    counts = nearby_counts(histories, num_items).multiply(shoppers >= MIN_SHOPPERS).tocsr()
    rows = np.asarray(counts.sum(axis=1)).ravel()
    # An item bought next to thousands of others says less about each of them.
    scale = np.divide(1.0, np.sqrt(rows), out=np.zeros_like(rows), where=rows > 0)
    links = strongest((sp.diags(scale) @ counts).tocsr().astype(np.float32))
    best = [links[history].sum(axis=0).max() / np.sqrt(len(history)) for history in histories[:: max(1, len(histories) // 2000)]]
    best = [value for value in best if value > 0]
    return links, float(np.median(best)) if best else 1.0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path(get_settings().purchase_links_path))
    args = parser.parse_args(argv)

    begun = time.perf_counter()
    catalog = pd.read_csv(CATALOG_PATH, low_memory=False,
                          usecols=["global_id", "content_type", "source_id", "title", "creators", "popularity"])
    purchases, hidden = [], []
    for name, source in SOURCES.items():
        ids = live_ids(name, source, catalog)
        full = RATINGS / FULL_RATINGS[name]
        found = read_ratings(full, ids) if full.exists() else from_benchmark(pd.read_parquet(source.histories), ids)
        purchases.append(found.assign(domain=name))
        hidden.append(held_out(source, ids))
        print(f"{time.perf_counter() - begun:4.0f}s  {name}: {len(found):,} purchases of {found['item'].nunique():,} catalogue items"
              f"{'' if full.exists() else ' (benchmark sample only)'}", flush=True)
    kept = without(pd.concat(purchases, ignore_index=True), pd.concat(hidden, ignore_index=True))
    item_ids = sorted(kept["item"].unique())
    histories = histories_of(kept, item_ids)
    links, typical = link(histories, len(item_ids))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, item_ids=np.array(item_ids), data=links.data.astype(np.float32), indices=links.indices.astype(np.int32),
                        indptr=links.indptr.astype(np.int64), typical=np.float32(typical))
    linked = int((np.diff(links.indptr) > 0).sum())
    print(f"{time.perf_counter() - begun:4.0f}s  {len(histories):,} shopper histories, {linked:,} items with {links.nnz:,} links -> {args.out}")


if __name__ == "__main__":
    main()
