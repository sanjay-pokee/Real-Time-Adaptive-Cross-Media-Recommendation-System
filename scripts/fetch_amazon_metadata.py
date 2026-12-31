"""Stream one Amazon Reviews 2023 *metadata* category into a catalog-ready CSV.

The rating-only files that ``scripts.fetch_amazon_dataset`` grabs carry no text,
so they can train LightGCN but cannot populate the content catalogue. The item
metadata lives in ``raw/meta_categories/meta_<Category>.jsonl`` instead.

Those files are large - Health_and_Household is 2.5 GB - and the catalogue only
needs a sample of them. So this streams the file over HTTP and stops as soon as
it has collected ``--limit`` usable records, which reads tens of megabytes
rather than gigabytes and needs no local disk for the original.

Usage:
    python -m scripts.fetch_amazon_metadata --category Industrial_and_Scientific
    python -m scripts.fetch_amazon_metadata --category Health_and_Household --limit 20000
    python -m scripts.fetch_amazon_metadata --category Movies_and_TV \
        --asins-from /kaggle/working/prepared_movies_and_tv_50000.parquet

The printed path is what you register under ``path:`` in config/datasets.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections.abc import Iterator
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "datasets" / "amazon" / "meta"

OUTPUT_COLUMNS = [
    "parent_asin",
    "title",
    "description",
    "categories",
    "store",
    "image_url",
    "average_rating",
    "rating_number",
    "main_category",
]


# As it stands in the raw line, so an item nobody asked for is skipped without parsing it.
_ASIN = re.compile(rb'"parent_asin": "([^"]*)"')


def stream_lines(url: str, retries: int = 20) -> Iterator[bytes]:
    """The lines of a remote file. A dropped connection continues where it stopped: the
    Books file is 14.7 GB, and one lost connection must not cost the whole download."""
    done, pending, failures = 0, b"", 0
    while True:
        try:
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, stream=True, timeout=120, headers=headers) as response:
                if done and response.status_code == 416:  # nothing left after the last byte
                    break
                response.raise_for_status()
                if done and response.status_code != 206:
                    raise RuntimeError("the server cannot continue an interrupted download")
                for chunk in response.iter_content(chunk_size=1 << 20):
                    done += len(chunk)
                    failures = 0
                    *lines, pending = (pending + chunk).split(b"\n")
                    yield from lines
            break
        except requests.RequestException as error:
            status = getattr(error.response, "status_code", None)
            failures += 1
            if failures > retries or (status and status < 500 and status != 429):
                raise
            print(f"  connection lost after {done / 1e6:,.0f} MB, continuing ({type(error).__name__})", flush=True)
            time.sleep(min(60, 2 ** failures))
    if pending:
        yield pending


def _flatten(value: object) -> str:
    """Amazon ships description/features/categories as lists of strings."""
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    if value is None:
        return ""
    return str(value).strip()


def _pick_image(record: dict) -> str:
    """Best available image URL for an item.

    Amazon ships a list of image objects per item, each with thumb/large/hi_res
    and a variant tag. The MAIN variant is the primary product shot; prefer it,
    then fall back to whatever the first entry offers. Preferring "large" over
    "hi_res" keeps the card grid light - hi_res images are several hundred KB.
    """
    images = record.get("images") or []
    if not images:
        return ""
    main = next(
        (i for i in images if str(i.get("variant", "")).upper() == "MAIN"),
        images[0],
    )
    for key in ("large", "hi_res", "thumb"):
        url = main.get(key)
        if url:
            return str(url)
    return ""


def _matches_categories(record: dict, pattern: "re.Pattern[str] | None") -> bool:
    """Keep only rows whose Amazon category path matches.

    Some verticals have no category file of their own but do exist as a branch
    inside another one: finance is not one of the 28 top-level categories, yet
    Software carries a real "Accounting & Finance" subtree (Personal Finance,
    Tax Preparation, Payroll, Investment Tools). Filtering on the category path
    rather than the description keeps that precise - matching prose pulls in
    an idle-clicker game called Oil Tycoon.
    """
    if pattern is None:
        return True
    return any(pattern.search(str(c)) for c in (record.get("categories") or []))


def _is_usable(record: dict) -> bool:
    """Keep rows that can actually be embedded and shown."""
    title = _flatten(record.get("title"))
    if len(title) < 3:
        return False
    # An item with no prose at all embeds to noise, so require some text.
    body = _flatten(record.get("description")) + _flatten(record.get("features"))
    return len(body) >= 20


def fetch_metadata(
    category: str,
    limit: int,
    out_dir: Path,
    category_filter: str | None = None,
    out_name: str | None = None,
    wanted: set[str] | None = None,
) -> Path:
    """Stream ``category``'s metadata to CSV.

    With ``wanted`` the job is different: collect text for exactly those
    parent ASINs (the items of a benchmark graph), so ``limit`` and the
    usability filter are ignored and the scan stops once every one is found.
    """
    remote = "raw/meta_categories/meta_" + category + ".jsonl"
    url = hf_hub_url(REPO_ID, remote, repo_type="dataset")
    print("streaming " + remote)

    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(category_filter, re.I) if category_filter else None
    out_path = out_dir / ((out_name or category) + ".csv")

    kept = 0
    seen = 0
    lines = stream_lines(url)
    try:
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for line in lines:
                if not line.strip():
                    continue
                seen += 1
                if wanted is not None:
                    asin = _ASIN.search(line)
                    if asin and asin[1].decode("utf-8") not in wanted:
                        continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if wanted is not None:
                    asin = _flatten(record.get("parent_asin"))
                    if asin not in wanted:
                        continue
                    wanted.discard(asin)
                elif not _matches_categories(record, pattern):
                    continue
                elif not _is_usable(record):
                    continue
                # description and features are both prose about the product;
                # concatenating them gives the embedder more to work with.
                body = " ".join(
                    part for part in (
                        _flatten(record.get("description")),
                        _flatten(record.get("features")),
                    ) if part
                )
                writer.writerow({
                    "parent_asin": _flatten(record.get("parent_asin")),
                    "title": _flatten(record.get("title")),
                    "description": body,
                    "categories": ", ".join(
                        str(c).strip() for c in (record.get("categories") or [])
                        if str(c).strip()
                    ),
                    "store": _flatten(record.get("store")),
                    "image_url": _pick_image(record),
                    "average_rating": record.get("average_rating") or "",
                    "rating_number": record.get("rating_number") or "",
                    "main_category": _flatten(record.get("main_category")),
                })
                kept += 1
                if kept % 2500 == 0:
                    print("  kept " + str(kept) + " of " + str(seen) + " scanned")
                if wanted is not None:
                    if not wanted:
                        break
                elif kept >= limit:
                    break
    finally:
        lines.close()

    size_mb = out_path.stat().st_size / 1e6
    print("")
    print("wrote " + str(out_path))
    print("  rows: " + str(kept) + "  (scanned " + str(seen) + " records)")
    print("  size: " + format(size_mb, ".1f") + " MB")
    if wanted:
        print("  not found in metadata: " + str(len(wanted)) + " items")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream an Amazon Reviews 2023 metadata category to CSV."
    )
    parser.add_argument("--category", required=True,
                        help="e.g. Industrial_and_Scientific, Health_and_Household")
    parser.add_argument("--limit", type=int, default=20000,
                        help="stop after this many usable records (default 20000)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--category-filter",
        default=None,
        help="Regex on the Amazon category path, to carve a vertical out of "
             "a broader category (e.g. \"Accounting & Finance|Tax Preparation\").",
    )
    parser.add_argument(
        "--out-name",
        default=None,
        help="Output stem, when the carved vertical is not the category name.",
    )
    parser.add_argument(
        "--asins-from",
        type=Path,
        default=None,
        help="Prepared interactions file (models.graph.datasets --out); fetch "
             "metadata for exactly its items instead of the first --limit rows.",
    )
    args = parser.parse_args()

    wanted = None
    if args.asins_from:
        from models.graph.datasets import read_prepared_cache

        wanted = set(read_prepared_cache(args.asins_from)["entity_id"].astype(str))
        print("looking for " + str(len(wanted)) + " items")

    fetch_metadata(args.category, args.limit, args.out,
                   args.category_filter, args.out_name, wanted)


if __name__ == "__main__":
    main()
