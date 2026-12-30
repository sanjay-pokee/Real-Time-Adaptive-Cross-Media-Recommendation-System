"""Recompute the age labels of an already built catalogue, in the CSV and in Qdrant.

The labels depend only on the ratings and on each row's categories and title, so a change to
either does not need the whole catalogue rebuilt or embedded again. Everything else in the
file and in the store stays as it is.

    python -m scripts.refresh_age_labels            # shows what would change
    python -m scripts.refresh_age_labels --apply    # stop the backend first
"""

from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import pandas as pd

from preprocessing.audience_tagging import annotate_audience
from preprocessing.build_content_catalog import DEFAULT_OUTPUT_PATH, apply_age_ratings, apply_certification_ratings

LABELS = ["maturity", "audience_min_age"]


def relabel(catalog: pd.DataFrame) -> pd.DataFrame:
    """The catalogue (all columns as text) with its age labels derived afresh."""
    fresh = annotate_audience(apply_age_ratings(apply_certification_ratings(catalog.drop(columns=["maturity"]))))
    out = catalog.copy()
    for column in LABELS:
        out[column] = fresh[column].astype(str)
    return out


def update_store(changed: pd.DataFrame) -> int:
    """Write the new labels to the points of the Qdrant collection; vectors are not touched."""
    from qdrant_client import QdrantClient

    from backend.settings import get_settings

    settings = get_settings()
    client = (QdrantClient(path=settings.qdrant_path) if settings.qdrant_path
              else QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key))
    try:
        for (maturity, age), rows in changed.groupby(LABELS):
            ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, gid)) for gid in rows["global_id"]]
            for start in range(0, len(ids), 1000):
                client.set_payload(settings.qdrant_collection, points=ids[start:start + 1000],
                                   payload={"maturity": maturity, "audience_min_age": int(age)})
    finally:
        client.close()
    return len(changed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    before = pd.read_csv(args.catalog, dtype=str, keep_default_na=False)
    after = relabel(before)
    moved = (before[LABELS] != after[LABELS]).any(axis=1)
    summary = pd.DataFrame({"type": before["content_type"], "from": before["maturity"], "to": after["maturity"]})[moved]
    print(f"\n{int(moved.sum()):,} of {len(before):,} items change")
    print(summary.value_counts(["type", "from", "to"]).to_string())
    if not args.apply:
        print("\nNothing written. Add --apply to write it.")
        return
    # The store first: if it is locked by a running backend, the file must not get ahead of it.
    print(f"Qdrant: {update_store(after[moved]):,} points updated")
    draft = args.catalog.with_suffix(".tmp")
    after.to_csv(draft, index=False, lineterminator="\r\n")
    os.replace(draft, args.catalog)
    print(f"Catalogue: {args.catalog}")


if __name__ == "__main__":
    main()
