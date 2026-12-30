"""Put newly found covers into an already built catalogue: the CSV, Qdrant and the public demo.

    python -m scripts.refresh_covers            # shows what would change
    python -m scripts.refresh_covers --apply    # stop the backend first

Covers come from scripts.backfill_cover_art, which only writes its own cache.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from preprocessing.build_content_catalog import DEFAULT_OUTPUT_PATH, apply_cover_art_cache
from scripts.backfill_cover_art import DEMO_PATH
from scripts.refresh_backdrops import update_store


def with_covers(catalog: pd.DataFrame) -> pd.DataFrame:
    """The catalogue with its empty pictures filled; older builds wrote "nan" for an empty one."""
    return apply_cover_art_cache(catalog.assign(image_url=catalog["image_url"].replace("nan", "")))


def fill_demo(demo: dict, covers: dict[str, str]) -> int:
    """Give the demo's items without a picture the one the catalogue has now."""
    filled = 0
    for gid, item in demo["items"].items():
        if not item.get("image_url") and covers.get(gid):
            item["image_url"] = covers[gid]
            filled += 1
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    before = pd.read_csv(args.catalog, dtype=str, keep_default_na=False)
    after = with_covers(before)
    moved = before["image_url"] != after["image_url"]
    new = moved & after["image_url"].ne("")
    print(f"{int(new.sum()):,} of {len(before):,} items get a cover, "
          f"{int((moved & ~new).sum()):,} lose the word \"nan\"")

    demo = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    filled = fill_demo(demo, dict(zip(after["global_id"], after["image_url"])))
    print(f"{filled:,} of them are in the public demo")
    if not args.apply:
        print("\nNothing written. Add --apply to write it.")
        return
    # The store first: if it is locked by a running backend, the files must not get ahead of it.
    print(f"Qdrant: {update_store(after[moved], 'image_url'):,} points updated")
    draft = args.catalog.with_suffix(".tmp")
    after.to_csv(draft, index=False, lineterminator="\r\n")
    os.replace(draft, args.catalog)
    DEMO_PATH.write_text(json.dumps(demo, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="")
    print(f"Catalogue: {args.catalog}\nDemo: {DEMO_PATH}")


if __name__ == "__main__":
    main()
