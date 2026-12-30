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

from preprocessing.build_content_catalog import DEFAULT_OUTPUT_PATH
from scripts.backfill_cover_art import DEMO_PATH, load_cache
from scripts.refresh_backdrops import update_store

# The whole recording, and the smaller file its front page reads first.
DEMO_PATHS = (DEMO_PATH, DEMO_PATH.with_name("demo-front.json"))


def with_covers(catalog: pd.DataFrame, covers: dict[str, str]) -> pd.DataFrame:
    """The catalogue with the covers found for it, a corrected one in place of the old.

    An empty answer clears a cover that turned out to be another song's. Items
    nobody looked up keep their picture; older builds wrote "nan" for an empty one.
    """
    known = catalog["image_url"].replace("nan", "")
    return catalog.assign(image_url=catalog["global_id"].map(covers).fillna(known))


def update_demo(demo: dict, covers: dict[str, str]) -> int:
    """Give the demo's items the same covers; how many changed."""
    changed = 0
    for gid, item in demo["items"].items():
        if gid in covers and (item.get("image_url") or "") != covers[gid]:
            item["image_url"] = covers[gid] or None
            changed += 1
    # The front page only shows what has a picture, as backend.browse builds it.
    bare = {gid for gid, item in demo["items"].items() if not item.get("image_url")}
    for page in demo.get("browse", {}).values():
        for shown in (page, *page["rows"]):
            key = "items" if "items" in shown else "hero"
            shown[key] = [gid for gid in shown[key] if gid not in bare]
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalog", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    covers = load_cache()
    before = pd.read_csv(args.catalog, dtype=str, keep_default_na=False)
    after = with_covers(before, covers)
    moved = before["image_url"] != after["image_url"]
    had, has = ~before["image_url"].isin(["", "nan"]), after["image_url"].ne("")
    print(f"Of {len(before):,} items, {int((moved & ~had & has).sum()):,} get a cover, "
          f"{int((moved & had & has).sum()):,} a corrected one, {int((moved & had & ~has).sum()):,} lose a wrong one")

    demos = {path: json.loads(path.read_text(encoding="utf-8")) for path in DEMO_PATHS}
    for path, demo in demos.items():
        print(f"{path.name}: {update_demo(demo, covers):,} change")
    if not args.apply:
        print("\nNothing written. Add --apply to write it.")
        return
    # The store first: if it is locked by a running backend, the files must not get ahead of it.
    print(f"Qdrant: {update_store(after[moved], 'image_url'):,} points updated")
    draft = args.catalog.with_suffix(".tmp")
    after.to_csv(draft, index=False, lineterminator="\r\n")
    os.replace(draft, args.catalog)
    for path, demo in demos.items():
        path.write_text(json.dumps(demo, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="")
    print(f"Catalogue: {args.catalog}\nDemo: {', '.join(path.name for path in DEMO_PATHS)}")


if __name__ == "__main__":
    main()
