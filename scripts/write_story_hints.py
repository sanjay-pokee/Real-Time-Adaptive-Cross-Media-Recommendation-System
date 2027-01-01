"""How would someone who forgot the title describe it? An open language model answers for the known titles.

A synopsis leaves out what people remember. Loki's never says he wears green, Edward Scissorhands'
never mentions blades, so no search over our text can find them. A language model knows such things
about well-known works. Its answers are only ever searched, never shown.

    python -m scripts.write_story_hints titles      # on the laptop: the titles to describe
    python -m scripts.write_story_hints write ...   # on Kaggle: notebooks/story_hints_kaggle.ipynb

One JSON line per title: {"global_id": ..., "hints": [up to six descriptions]}.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TITLES = PROJECT_ROOT / "config" / "story_titles.jsonl.gz"
KINDS = {"movie": "Film", "show": "TV show", "book": "Book"}
KNOWN = 0.6            # prominence from which a title is described: about 12,600 of 88,000
SYNOPSIS_CHARS = 350
HINTS, MIN_WORDS, MAX_WORDS = 6, 3, 30
MODEL = "Qwen/Qwen2.5-7B-Instruct"   # Apache 2.0

SYSTEM = "You know films, TV shows and books well, and how people talk about one whose title they forgot."
ASK = """{work}

Six people forgot the title of this work and type what they remember into a search box. Write one line for each:
1. what the main character looks like and does
2. the scene or image everybody remembers
3. the whole story in one simple sentence
4. the main character's job or problem, and where it happens
5. how it turns out, or what is special about it
6. a short, clumsy, funny description

Everyday words, 5 to 15 words a line. Use what you know about the work beyond the text above; if you do not know it, \
use only the text. Never write the title or any name of a character, actor or author. Write only the six lines."""


def describe(work: dict) -> str:
    """What the model is told about a title."""
    year = f" ({work['year']})" if work.get("year") else ""
    lines = [f"{KINDS[work['type']]}: {work['title']}{year}"]
    if work.get("original") and work["original"] != work["title"]:
        lines.append(f"Original title: {work['original']}")
    for label, key in (("By or with", "people"), ("About", "topics"), ("Synopsis", "synopsis")):
        if work.get(key):
            lines.append(f"{label}: {work[key]}")
    return "\n".join(lines)


def clean(answer: str, title: str) -> list[str]:
    """The usable lines of an answer: no numbering, no title, no refusals or repeats."""
    name, kept = " ".join(re.findall(r"\w+", title.casefold())), []
    for line in str(answer).splitlines():
        line = re.sub(r"^\W*(?:\d+\s*[.):-]\s*)?", "", line).strip(" \"'*-\u201c\u201d")
        plain = " ".join(re.findall(r"\w+", line.casefold()))
        says_title = len(name.split()) > 1 and name in plain    # "it" and "up" are also everyday words
        if MIN_WORDS <= len(plain.split()) <= MAX_WORDS and not says_title and line not in kept:
            kept.append(line)
    return kept[:HINTS]


def read_lines(path: Path) -> Iterator[dict]:
    with (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")) as file:
        for line in file:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:   # where an earlier run was cut off
                continue


def export_titles(out: Path = TITLES) -> int:
    import pandas as pd

    from backend.prominence import compute_prominence
    from backend.qdrant_recommender import CATALOG_PATH
    from backend.settings import get_settings

    settings = get_settings()
    catalog = pd.read_csv(CATALOG_PATH, low_memory=False)
    known = compute_prominence(catalog, {"movies": Path(settings.tmdb_movies_path), "shows": Path(settings.tmdb_shows_path)})
    chosen = catalog[catalog["content_type"].isin(KINDS) & (known >= KNOWN)].assign(known=known[catalog["content_type"].isin(KINDS) & (known >= KNOWN)])
    chosen = chosen.sort_values("known", ascending=False, kind="stable").fillna("")   # best known first, should a run be cut short
    first = lambda text, count: ", ".join(part.strip() for part in str(text).split(",")[:count] if part.strip())  # noqa: E731
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as file:
        for row in chosen.itertuples():
            year = re.match(r"\s*(\d{4})", str(row.release_date))
            work = {"global_id": str(row.global_id), "type": row.content_type, "title": str(row.title), "year": year.group(1) if year else "",
                    "original": str(getattr(row, "original_title", "")), "people": first(row.creators, 3), "topics": first(row.categories, 6),
                    "synopsis": " ".join(str(row.description).split())[:SYNOPSIS_CHARS]}
            file.write((json.dumps({key: value for key, value in work.items() if value}, ensure_ascii=False) + "\n").encode("utf-8"))
    return len(chosen)


def load_model(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    # 15 GB at half precision: a little more than one T4 holds, so it is spread over both.
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto")
    return model.eval(), tokenizer


def answers(model, tokenizer, works: list[dict], max_new_tokens: int = 170) -> list[str]:
    import torch

    chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": ASK.format(work=describe(work))}] for work in works]
    texts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) for chat in chats]
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        made = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                              pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(made[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)


def write(model, tokenizer, works: list[dict], out: Path, batch_size: int, max_hours: float) -> int:
    """Append the hints of every work that has none yet; returns how many are still missing."""
    import torch

    torch.manual_seed(0)
    started, done = time.time(), {line["global_id"] for line in read_lines(out)} if out.exists() else set()
    todo = [work for work in works if work["global_id"] not in done]
    print(f"{len(done):,} done before, {len(todo):,} to go", flush=True)
    place, reported = 0, started
    # A cut-off last line must not swallow the first new one.
    if out.exists() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with open(out, "a", encoding="utf-8") as file:
            file.write("\n")
    with open(out, "a", encoding="utf-8") as file:
        while place < len(todo) and time.time() - started < 3600 * max_hours:
            some = todo[place:place + batch_size]
            try:
                replies = answers(model, tokenizer, some)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"out of memory: {batch_size} at a time from here", flush=True)
                continue
            for work, reply in zip(some, replies):
                file.write(json.dumps({"global_id": work["global_id"], "hints": clean(reply, work["title"])}, ensure_ascii=False) + "\n")
            file.flush()
            place += len(some)
            if place == len(some) or time.time() - reported > 120:
                reported, rate = time.time(), place / max(time.time() - started, 1e-6)
                print(f"{place:,} of {len(todo):,}, {(len(todo) - place) / rate / 60:.0f} minutes left. {some[0]['title']}: {clean(replies[0], some[0]['title'])}", flush=True)
    return len(todo) - place


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("titles", "write"))
    parser.add_argument("--titles", type=Path, default=TITLES)
    parser.add_argument("--out", type=Path, default=Path("story_hints.jsonl"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-hours", type=float, default=8.0)
    parser.add_argument("--first", type=int, default=None, help="only the best known so many")
    args = parser.parse_args(argv)
    if args.step == "titles":
        print(f"{export_titles(args.titles):,} titles -> {args.titles} ({args.titles.stat().st_size / 1e6:.1f} MB)")
        return
    works = list(read_lines(args.titles))[: args.first]
    missing = write(*load_model(args.model), works, args.out, args.batch_size, args.max_hours)
    print("finished" if not missing else f"{missing:,} titles left: attach this output and run again")


if __name__ == "__main__":
    main()
