"""Put newly fetched wide photos into an already built catalogue, in the CSV and in Qdrant.

    python -m scripts.refresh_backdrops            # shows what would change
    python -m scripts.refresh_backdrops --apply    # stop the backend first
"""

from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import pandas as pd

from preprocessing.build_content_catalog import DEFAULT_OUTPUT_PATH, apply_backdrops


def update_store(changed: pd.DataFrame, column: str = "backdrop_url") -> int:
    """Write the new picture links to the points of the Qdrant collection; vectors are not touched."""
    from qdrant_client import QdrantClient, models

    from backend.settings import get_settings

    settings = get_settings()
    client = (QdrantClient(path=settings.qdrant_path) if settings.qdrant_path
              else QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key))
    operations = [
        models.SetPayloadOperation(set_payload=models.SetPayload(
            payload={column: url}, points=[str(uuid.uuid5(uuid.NAMESPACE_URL, gid))]))
        for gid, url in zip(changed["global_id"], changed[column])
    ]
    try:
        for start in range(0, len(operations), 500):
            client.batch_update_points(settings.qdrant_collection, operations[start:start + 500])
    finally:
        client.close()
    return len(changed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    before = pd.read_csv(args.catalog, dtype=str, keep_default_na=False)
    after = apply_backdrops(before)
    moved = before["backdrop_url"] != after["backdrop_url"]
    lost = moved & after["backdrop_url"].eq("")
    print(f"{int(moved.sum()):,} of {len(before):,} items change, {int(lost.sum()):,} of them losing a photo")
    print(before["content_type"][moved].value_counts().to_string())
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
