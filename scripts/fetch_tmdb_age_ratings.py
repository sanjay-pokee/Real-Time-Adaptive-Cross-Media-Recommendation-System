"""Fetch every country's age rating for the titles that have no usable US one.

``scripts.fetch_tmdb_certifications`` reads the US rating of films only. A film shown
unrated in the US (Irreversible, Nymphomaniac) and every TV show therefore fell back to the
content type's default, and were offered to 13-year-olds. Most of them were rated somewhere:
this keeps what each board said, and ``preprocessing.age_ratings`` turns it into one age.

Asked for: all shows, and the films without a usable US rating. ``--check`` adds films that do
have one, so the other boards can be compared with it. Saved as it goes; a second run only
fetches what is missing.

    python -m scripts.fetch_tmdb_age_ratings --check 1500
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from preprocessing.build_content_catalog import CERTIFICATION_MATURITY, CERTIFICATION_PATH
from scripts.fetch_tmdb_certifications import API, THROTTLE_GIVE_UP, _pick_certification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG = PROJECT_ROOT / "data" / "processed" / "content_catalog.csv"
OUT = PROJECT_ROOT / "datasets" / "tmdb" / "tmdb_age_ratings.csv"
COLUMNS = ["content_type", "tmdb_id", "title", "ratings"]
ENDPOINT = {"movie": "movie/{}/release_dates", "show": "tv/{}/content_ratings"}


def ratings_of(content_type: str, payload: dict) -> str:
    """One rating per country, as "FR=16|GB=18"."""
    results = payload.get("results") or []
    found = {}
    for entry in results:
        country = str(entry.get("iso_3166_1") or "").upper()
        value = _pick_certification(results, country) if content_type == "movie" else str(entry.get("rating") or "").strip().upper()
        if country and value:
            found[country] = value.replace("|", "/").replace("=", "-")
    return "|".join(f"{country}={value}" for country, value in sorted(found.items()))


def fetch(session: requests.Session, key: str, content_type: str, tmdb_id: str, pause: float) -> str | None:
    """The ratings (possibly none), or None when TMDb would not answer right now."""
    time.sleep(pause)
    try:
        answer = session.get(f"{API}/{ENDPOINT[content_type].format(tmdb_id)}", params={"api_key": key}, timeout=25)
        if answer.status_code == 404:
            return ""
        answer.raise_for_status()
        return ratings_of(content_type, answer.json())
    except (requests.RequestException, ValueError):
        return None  # never printed: the message would hold the key


def wanted(catalog: pd.DataFrame, us_ratings: dict[str, str], check: int) -> pd.DataFrame:
    titles = catalog[catalog["content_type"].isin(ENDPOINT)]
    rated = titles["content_type"].eq("movie") & titles["source_id"].map(us_ratings).isin(CERTIFICATION_MATURITY)
    sample = titles[rated]
    return pd.concat([titles[~rated], sample.sample(min(check, len(sample)), random_state=42)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", type=int, default=0, help="also fetch this many films that have a US rating")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pause", type=float, default=0.3, help="seconds each worker waits before a request")
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("TMDB_API_KEY", "").strip()
    if not key:
        raise SystemExit("TMDB_API_KEY is not set in .env")

    catalog = pd.read_csv(CATALOG, usecols=["content_type", "source_id", "title"], dtype=str)
    us = pd.read_csv(CERTIFICATION_PATH, dtype=str).fillna("")
    todo = wanted(catalog, dict(zip(us["movie_id"], us["certification"].str.strip().str.upper())), args.check)
    rows = pd.read_csv(OUT, dtype=str).fillna("").to_dict("records") if OUT.exists() else []
    done = {(row["content_type"], row["tmdb_id"]) for row in rows}
    todo = [t for t in todo.itertuples(index=False) if (t.content_type, t.source_id) not in done]
    todo = todo[: args.limit] if args.limit else todo
    print(f"{len(done):,} already fetched, {len(todo):,} to go", flush=True)

    sessions = []
    for _ in range(args.workers):
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])))
        sessions.append(session)

    size, refused, started = args.workers * 50, 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(todo), size):
            part = todo[start:start + size]
            answers = list(pool.map(
                lambda job: fetch(sessions[job[0] % args.workers], key, job[1].content_type, job[1].source_id, args.pause),
                enumerate(part)))
            rows += [dict(zip(COLUMNS, (t.content_type, t.source_id, t.title, a))) for t, a in zip(part, answers) if a is not None]
            pd.DataFrame(rows, columns=COLUMNS).to_csv(OUT, index=False)
            missing = answers.count(None)
            refused += missing
            print(f"{start + len(part):,}/{len(todo):,}  {time.time() - started:.0f}s  refused {refused}", flush=True)
            if missing > max(THROTTLE_GIVE_UP, len(part) // 2):
                raise SystemExit("TMDb is refusing requests; run it again later, nothing is lost.")
    print(f"{len(rows):,} titles saved, {sum(bool(row['ratings']) for row in rows):,} with a rating somewhere")


if __name__ == "__main__":
    main()
