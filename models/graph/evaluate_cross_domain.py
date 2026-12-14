"""Cross-domain benchmark: does a user's history in one domain help in another?

Users who rated items in both a source domain (e.g. Amazon Movies & TV) and a
target domain (e.g. Books) are ranked against the *target* catalogue only, in two
settings that share one split, one candidate set and one metric code path:

  target   every signal sees the user's target-domain history only, and
           LightGCN is trained on the target graph alone (the single-domain
           benchmark of evaluate_hybrid_ablation, restricted to these users)
  both     every signal also sees the source-domain history: LightGCN is
           trained on one joint user-item graph, the semantic and EMA signals
           read movie and book embeddings from one text space, and the
           knowledge graph links items of both domains through shared
           entities (genres, and people: a director or actor of a film and the
           author of a book are one node)

The difference between the two settings is the value of the cross-domain
transfer, signal by signal and for all 16 signal combinations, each tuned on
validation users in its own setting.

Split. The target domain is split chronologically per user exactly as in the
single-domain benchmark (last two positives -> test, the one before ->
validation). By default the source history keeps only events from before the
user's first held-out target event, so no future behaviour leaks into the
input; ``--source-all`` keeps all of it, as many cross-domain papers do.

Usage, two stages (the Kaggle notebook runs both):

    python -m models.graph.evaluate_cross_domain prepare \\
        --source datasets/amazon/benchmark/5core/rating_only/Movies_and_TV.csv \\
        --target datasets/amazon/benchmark/5core/rating_only/Books.csv \\
        --source-name Movies_and_TV --target-name Books \\
        --out /kaggle/working/cross_movies_books.parquet

    python -m models.graph.evaluate_cross_domain evaluate \\
        --dataset /kaggle/working/cross_movies_books.parquet \\
        --metadata datasets/amazon/meta/Movies_and_TV_cross.csv datasets/amazon/meta/Books_cross.csv \\
        --graph-scoring dot --kg-mode typed --report reports/cross_movies_books.json

``prepare`` also writes one item file per domain next to ``--out``
(``<stem>_<domain>_items.parquet``) for ``scripts.fetch_amazon_metadata
--asins-from``.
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

from models.graph.datasets import (
    PREPARED_COLUMNS,
    k_core_filter,
    load_raw,
    read_prepared_cache,
    write_prepared_cache,
)
from models.graph.evaluate_hybrid_ablation import (
    COMBINATION_PREFIX,
    CORE_SIGNALS,
    FULL_SUBSET,
    GRAPH_SCORINGS,
    KG_MODES,
    MAX_ENTITY_SHARE,
    PAPER_WEIGHTS,
    RATIO_GRID,
    Context,
    _graph_embeddings,
    _index_rows,
    embed_items,
    entity_key,
    entity_matrix,
    evaluate_configs,
    graph_vectors,
    item_texts,
    paired_tests,
    resolve_pooling,
    signal_subsets,
    split_train_val_test,
    subset_label,
    tune_subsets,
    typed_entity_matrix,
)
from models.graph.lightgcn import LightGCNConfig

SETTINGS = ("target", "both")
DOMAIN_COLUMN = "domain"

# Credited roles in the Amazon ``store`` field that become person entities, and
# the relation of the deployed typed graph (backend.kg_graph) each one maps to.
# Editors, narrators, illustrators and the like are left out.
ROLE_RELATIONS = {
    "author": "WRITTEN_BY",
    "writer": "WRITTEN_BY",
    "screenwriter": "WRITTEN_BY",
    "director": "DIRECTED_BY",
    "actor": "STARS",
}
_STORE_TAIL = re.compile(r"\s+(?:Format|Rated)\s*:.*$", re.S)
_MORE = re.compile(r"&\s*\d+\s*more", re.I)
_CREDIT = re.compile(r"([^()]+?)\s*\(([A-Za-z ]+)\)")
_SPACES = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Data: shared users of two domains
# ---------------------------------------------------------------------------

def _positives(path: Path, domain: str, min_rating: float, core: int) -> pd.DataFrame:
    raw = load_raw(path)
    frame = raw.loc[raw["rating"] >= float(min_rating), ["user_id", "entity_id", "timestamp"]].copy()
    del raw
    frame = frame.drop_duplicates(subset=["user_id", "entity_id"], keep="last")
    frame = k_core_filter(frame, user_core=core, item_core=core)
    frame[DOMAIN_COLUMN] = domain
    return frame


def _counts(frame: pd.DataFrame, domain: str) -> pd.Series:
    return frame.loc[frame[DOMAIN_COLUMN] == domain].groupby("user_id").size()


def select_shared_users(
    source: pd.DataFrame,
    target: pd.DataFrame,
    min_source: int,
    min_target: int,
    min_item: int,
    max_users: int,
    seed: int,
    rounds: int = 3,
) -> pd.DataFrame:
    """Joint frame of users active in both domains, sampled and re-filtered.

    A user needs ``min_target`` target positives (two test, one validation and
    at least two to learn from) and ``min_source`` source positives; after the
    user sample, items with fewer than ``min_item`` positives in it are dropped,
    and the two filters are repeated a few times so they settle.
    """
    source_users = source.groupby("user_id").size()
    target_users = target.groupby("user_id").size()
    shared = sorted(
        set(source_users[source_users >= min_source].index) & set(target_users[target_users >= min_target].index)
    )
    if max_users and len(shared) > max_users:
        rng = np.random.default_rng(seed)
        shared = sorted(rng.choice(np.array(shared, dtype=object), size=max_users, replace=False).tolist())
    joint = pd.concat([source, target], ignore_index=True)
    joint = joint[joint["user_id"].isin(set(shared))]
    for _ in range(rounds):
        item_counts = joint.groupby("entity_id").size()
        joint = joint[joint["entity_id"].isin(set(item_counts[item_counts >= min_item].index))]
        src = _counts(joint, "source")
        tgt = _counts(joint, "target")
        keep = set(src[src >= min_source].index) & set(tgt[tgt >= min_target].index)
        joint = joint[joint["user_id"].isin(keep)]
    return joint.reset_index(drop=True)


def sidecar_path(dataset: Path, suffix: str) -> Path:
    """``x.parquet`` / ``x.csv.gz`` -> ``x<suffix>``: the files written next to a prepared frame."""
    name = Path(dataset).name
    for ending in (".parquet", ".csv.gz", ".csv"):
        if name.endswith(ending):
            name = name[: -len(ending)]
            break
    return Path(dataset).with_name(name + suffix)


def prepare(args: argparse.Namespace) -> pd.DataFrame:
    started = time.perf_counter()
    source = _positives(args.source, "source", args.min_rating, args.core)
    target = _positives(args.target, "target", args.min_rating, args.core)
    clash = set(source["entity_id"]) & set(target["entity_id"])
    if clash:
        # An ASIN listed in both categories would merge two items into one node.
        print(f"dropping {len(clash):,} items present in both domains", flush=True)
        source = source[~source["entity_id"].isin(clash)]
        target = target[~target["entity_id"].isin(clash)]
    joint = select_shared_users(
        source, target, args.min_source, args.min_target, args.min_item, args.max_users, args.seed
    )
    joint["event_type"] = "like"
    joint["event_value"] = 1.0
    joint = joint[PREPARED_COLUMNS + [DOMAIN_COLUMN]]
    out = write_prepared_cache(joint, args.out)
    names = {"source": args.source_name, "target": args.target_name}
    for role, name in names.items():
        items = joint[joint[DOMAIN_COLUMN] == role][PREPARED_COLUMNS].drop_duplicates(subset=["entity_id"])
        write_prepared_cache(items, sidecar_path(out, f"_{name}_items" + "".join(Path(out).suffixes)))
    meta = {"source": args.source_name, "target": args.target_name, "seed": args.seed,
            "min_source": args.min_source, "min_target": args.min_target, "min_item": args.min_item,
            "max_users": args.max_users, "users": int(joint["user_id"].nunique())}
    sidecar_path(out, ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    users = joint["user_id"].nunique()
    for role in ("source", "target"):
        part = joint[joint[DOMAIN_COLUMN] == role]
        print(f"{names[role]} ({role}): {len(part):,} positives, {part['entity_id'].nunique():,} items", flush=True)
    print(f"shared users: {users:,}  ->  {out}  ({time.perf_counter() - started:.0f}s)", flush=True)
    return joint


def split_cross_domain(
    frame: pd.DataFrame,
    source_all: bool = False,
    test_per_user: int = 2,
    val_per_user: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(target train, target validation, target test, source history).

    The target domain is split as the single-domain benchmark splits it. Unless
    ``source_all``, a user's source events from the first held-out target event
    on are dropped, so neither validation nor test sees later behaviour.
    """
    target = frame[frame[DOMAIN_COLUMN] == "target"]
    source = frame[frame[DOMAIN_COLUMN] == "source"]
    train, val, test = split_train_val_test(target, test_per_user, val_per_user)
    if not source_all:
        held_out = pd.concat([val, test])
        cutoff = held_out.groupby("user_id")["timestamp"].min()
        limit = source["user_id"].map(cutoff)
        source = source[limit.isna() | (source["timestamp"] < limit)]
    return train, val, test, source.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Item side: entities that can link items of two domains
# ---------------------------------------------------------------------------

def _person_name(raw: str) -> str:
    name = _SPACES.sub(" ", raw.strip(" ,;&")).strip()
    if name.count(",") == 1:  # "Bill, Kristina" -> "Kristina Bill"
        last, first = (part.strip() for part in name.split(","))
        name = f"{first} {last}".strip()
    return name.lower()


def store_credits(store: str) -> list[tuple[str, str]]:
    """``(name, relation)`` pairs from an Amazon ``store`` string.

    Movies: ``"Clint Eastwood (Actor), Buddy Van Horn (Director) ... Format: DVD"``;
    books: ``"Peter Ackroyd (Author)   Format: Kindle Edition"``. Roles outside
    ``ROLE_RELATIONS`` and names without a role are skipped.
    """
    text = _MORE.sub(" ", _STORE_TAIL.sub("", str(store or "")))
    credits = []
    for match in _CREDIT.finditer(text):
        relation = ROLE_RELATIONS.get(match.group(2).strip().lower())
        name = _person_name(match.group(1))
        if relation and len(name) >= 3 and (name, relation) not in credits:
            credits.append((name, relation))
    return credits


def genre_labels(categories: str) -> set[str]:
    """Category labels, with "A & B" also split into A and B.

    "Science Fiction & Fantasy" (books) then shares "science fiction" with the
    film genre "Science Fiction".
    """
    labels: set[str] = set()
    for piece in str(categories or "").split(", "):
        piece = _SPACES.sub(" ", piece).strip().lower()
        if piece.startswith("and "):
            piece = piece[4:]
        if len(piece) < 3:
            continue
        labels.add(piece)
        if " & " in piece:
            labels.update(part.strip() for part in piece.split(" & ") if len(part.strip()) >= 3)
    return labels


def cross_item_entities(meta: pd.DataFrame, domains: list[str]) -> list[set[str]]:
    """Typed entities per item: ``IN_GENRE@cat:...`` and ``<relation>@person:...``.

    A label on more than ``MAX_ENTITY_SHARE`` of one domain's items ("Books",
    "Movies & TV") marks the domain, not a taste, and is dropped for that domain.
    """
    labels = [genre_labels(c) for c in meta["categories"]]
    domain_arr = np.asarray(domains)
    stop: dict[str, set[str]] = {}
    for domain in set(domains):
        rows = np.flatnonzero(domain_arr == domain)
        counts: dict[str, int] = {}
        for row in rows:
            for label in labels[row]:
                counts[label] = counts.get(label, 0) + 1
        stop[domain] = {label for label, c in counts.items() if c > MAX_ENTITY_SHARE * len(rows)}
    entities = []
    for row, (found, store) in enumerate(zip(labels, meta["store"])):
        items = {f"IN_GENRE@cat:{label}" for label in found - stop[domains[row]]}
        items.update(f"{relation}@person:{name}" for name, relation in store_credits(store))
        entities.append(items)
    return entities


def bridge_stats(entities: list[set[str]], domains: list[str]) -> dict[str, int]:
    """How many entity nodes appear in both domains, and how many items reach one."""
    keys_by_domain: dict[str, set[str]] = {}
    for found, domain in zip(entities, domains):
        keys_by_domain.setdefault(domain, set()).update(entity_key(e)[0] for e in found)
    shared = keys_by_domain.get("source", set()) & keys_by_domain.get("target", set())
    linked = {domain: 0 for domain in ("source", "target")}
    for found, domain in zip(entities, domains):
        if any(entity_key(e)[0] in shared for e in found):
            linked[domain] = linked.get(domain, 0) + 1
    return {
        "shared_entities": len(shared),
        "shared_people": sum(k.startswith("person:") for k in shared),
        "shared_genres": sum(k.startswith("cat:") for k in shared),
        "source_items_on_a_shared_entity": linked["source"],
        "target_items_on_a_shared_entity": linked["target"],
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def load_metadata(paths: list[Path], item_ids: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    meta = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["parent_asin"])
    return meta.set_index("parent_asin").reindex(item_ids).fillna("")


def run_setting(
    setting: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    source: pd.DataFrame,
    target_items: set[str],
    meta_all: pd.DataFrame,
    text_all: np.ndarray,
    has_text_all: np.ndarray,
    entities_all: list[set[str]],
    users: tuple[list[str], list[str]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """One setting: train LightGCN on its graph, tune all combinations, score test."""
    graph_rows = train if setting == "target" else pd.concat([train, source], ignore_index=True)
    config = LightGCNConfig(
        embedding_dim=args.embedding_dim, num_layers=args.layers, learning_rate=args.lr,
        weight_decay=args.weight_decay, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
    )
    cache = args.graph_cache.with_name(f"{args.graph_cache.stem}_{setting}{args.graph_cache.suffix}") \
        if args.graph_cache else None
    user_raw, item_raw, user_ids, item_ids, train_seconds, raw = _graph_embeddings(graph_rows, config, cache)
    user_graph, item_graph, scale = graph_vectors(user_raw, item_raw, raw, args.graph_scoring, device, args.seed)
    user_rows = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {it: i for i, it in enumerate(item_ids)}

    pos = meta_all.index.get_indexer(item_ids)
    texts_present = has_text_all[pos]
    item_text = text_all[pos]
    entities = [entities_all[p] for p in pos]
    if args.kg_mode == "typed":
        by_entity, by_item, typed_norms, num_entities = typed_entity_matrix(entities, device)
        per_item = torch.zeros(len(item_ids), device=device)
    else:
        plain = [{entity_key(e)[0] for e in found} for found in entities]
        by_entity, by_item, per_item, num_entities = entity_matrix(plain, device)
        typed_norms = None

    counts = graph_rows["entity_id"].astype(str).map(item_to_idx).dropna().astype(int).value_counts()
    popularity = np.zeros(len(item_ids), dtype=np.float32)
    popularity[counts.index.to_numpy()] = np.log1p(counts.to_numpy())
    exclude = torch.as_tensor([it not in target_items for it in item_ids], device=device)

    ctx = Context(
        device=device,
        item_text=torch.as_tensor(item_text, device=device),
        has_text=torch.as_tensor(texts_present, device=device),
        user_graph=torch.as_tensor(user_graph, dtype=torch.float32, device=device),
        item_graph=torch.as_tensor(item_graph, dtype=torch.float32, device=device),
        item_by_entity=by_entity,
        entity_by_item=by_item,
        entities_per_item=per_item,
        popularity=torch.as_tensor(popularity, device=device),
        kg_mode=args.kg_mode,
        typed_norms=typed_norms,
        exclude=exclude,
    )
    history_extra = [] if setting == "target" else [source]
    train_hist = _index_rows(pd.concat([train, *history_extra]), item_to_idx)
    test_hist = _index_rows(pd.concat([train, val, *history_extra]), item_to_idx)
    val_rel = _index_rows(val, item_to_idx)
    test_rel = _index_rows(test, item_to_idx)
    val_users, test_users = users
    val_users = [u for u in val_users if u in user_rows and u in train_hist and u in val_rel]
    test_users = [u for u in test_users if u in user_rows and u in test_hist and u in test_rel]

    stage = time.perf_counter()
    subset_weights, boards = tune_subsets(val_users, user_rows, train_hist, val_rel, ctx, args.eval_batch)
    tune_seconds = time.perf_counter() - stage
    configs: dict[str, dict[str, float]] = {
        "Hybrid (paper weights)": dict(PAPER_WEIGHTS),
        COMBINATION_PREFIX + "none": {},
    }
    for label, weights in subset_weights.items():
        configs[COMBINATION_PREFIX + label] = weights
    stage = time.perf_counter()
    per_user = evaluate_configs(configs, test_users, user_rows, test_hist, test_rel, ctx, args.eval_batch)
    print(f"[{setting}] tuned weights {subset_weights[FULL_SUBSET]}; "
          f"tune {tune_seconds:.0f}s, test {time.perf_counter() - stage:.0f}s", flush=True)
    return {
        "per_user": per_user,
        "test_users": test_users,
        "weights": {"none": {}, **subset_weights},
        "validation_leaderboard": boards[FULL_SUBSET],
        "graph": {
            "users": len(user_ids), "items": len(item_ids), "target_items": int((~exclude).sum()),
            "edges": int(len(graph_rows)), "kg_entities": num_entities, "lightgcn_train_s": train_seconds,
            "graph_dot_scale": scale, "val_users": len(val_users), "test_users": len(test_users),
        },
    }


def evaluate(args: argparse.Namespace) -> dict:
    clock = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = read_prepared_cache(args.dataset)
    if DOMAIN_COLUMN not in frame:
        raise ValueError(f"{args.dataset} has no '{DOMAIN_COLUMN}' column; run the prepare stage first.")
    names = {"source": "source", "target": "target"}
    sidecar = sidecar_path(args.dataset, ".json")
    if sidecar.exists():
        names.update({k: v for k, v in json.loads(sidecar.read_text(encoding="utf-8")).items() if k in names})

    train, val, test, source = split_cross_domain(frame, args.source_all)
    print(f"split: target train={len(train):,} val={len(val):,} test={len(test):,}; "
          f"source history={len(source):,}", flush=True)

    # Items of both domains share one text space and one entity space.
    item_ids_all = sorted(set(frame["entity_id"].astype(str)))
    domain_of = frame.drop_duplicates("entity_id").set_index("entity_id")[DOMAIN_COLUMN]
    domains_all = [domain_of[i] for i in item_ids_all]
    meta_all = load_metadata(args.metadata, item_ids_all)
    texts = item_texts(meta_all)
    has_text_all = np.array([bool(t) for t in texts])
    if has_text_all.any():
        text_all = embed_items(texts, args.encoder, device, args.encoder_pooling)
    else:  # no metadata at all (a smoke test): every text signal is zero
        text_all = np.zeros((len(item_ids_all), 1), dtype=np.float32)
    entities_all = cross_item_entities(meta_all, domains_all)
    bridges = bridge_stats(entities_all, domains_all)
    print(f"knowledge-graph bridges: {bridges}", flush=True)

    target_items = set(train["entity_id"].astype(str))
    rng = np.random.default_rng(args.seed)
    val_users = sorted(set(val["user_id"]) & set(train["user_id"]))
    if args.val_users and len(val_users) > args.val_users:
        val_users = sorted(rng.choice(np.array(val_users, dtype=object), size=args.val_users, replace=False).tolist())
    test_users = sorted(set(test["user_id"]) & set(train["user_id"]))

    outcome = {
        setting: run_setting(setting, train, val, test, source, target_items, meta_all, text_all,
                             has_text_all, entities_all, (val_users, test_users), args, device)
        for setting in SETTINGS
    }

    # Compare the settings on the users both could score (normally all of them).
    common = sorted(set(outcome["target"]["test_users"]) & set(outcome["both"]["test_users"]))
    results: dict[str, dict[str, dict[str, float]]] = {}
    wilcoxon: dict[str, float] = {}
    from scipy.stats import wilcoxon as _wilcoxon

    for setting in SETTINGS:
        order = {u: i for i, u in enumerate(outcome[setting]["test_users"])}
        outcome[setting]["aligned"] = np.array([order[u] for u in common], dtype=np.int64)
    labels = ["Hybrid (paper weights)", COMBINATION_PREFIX + "none"] + [
        COMBINATION_PREFIX + subset_label(s) for s in signal_subsets()
    ]
    for name in labels:
        short = name[len(COMBINATION_PREFIX):] if name.startswith(COMBINATION_PREFIX) else name
        results[short] = {}
        per = {}
        for setting in SETTINGS:
            metrics = outcome[setting]["per_user"][name]
            idx = outcome[setting]["aligned"]
            per[setting] = metrics["ndcg@20"][idx]
            results[short][setting] = {m: float(v[idx].mean()) for m, v in metrics.items()}
        diff = per["both"] - per["target"]
        wilcoxon[short] = 1.0 if not np.any(diff) else float(_wilcoxon(per["both"], per["target"]).pvalue)

    within = {
        setting: paired_tests(
            {k[len(COMBINATION_PREFIX):]: v for k, v in outcome[setting]["per_user"].items()
             if k.startswith(COMBINATION_PREFIX)},
            FULL_SUBSET, "ndcg@20",
        )
        for setting in SETTINGS
    }
    report = {
        "dataset": Path(args.dataset).name,
        "domains": names,
        "device": str(device),
        "data": {
            "shared_users": int(frame["user_id"].nunique()),
            "target_train": len(train), "target_val": len(val), "target_test": len(test),
            "source_history": len(source),
            "users_with_source_history": int(source["user_id"].nunique()),
            "items_with_text": int(sum(bool(t) for t in texts)),
            "knowledge_graph_bridges": bridges,
            "compared_test_users": len(common),
        },
        "protocol": {
            "settings": {"target": "target-domain history and graph only",
                         "both": "target and source history; one joint LightGCN graph"},
            "source_history": "all" if args.source_all else "events before the first held-out target event",
            "candidates": "target-domain training catalogue minus the user's history",
            "selected_by": "validation NDCG@20, per setting and combination",
            "grid": {"first signal": 1.0, "others": RATIO_GRID},
            "graph_scoring": args.graph_scoring, "kg_mode": args.kg_mode,
            "encoder": args.encoder, "encoder_pooling": resolve_pooling(args.encoder, args.encoder_pooling),
            "seed": args.seed, "signals": CORE_SIGNALS,
        },
        "settings": {s: {"graph": outcome[s]["graph"], "weights": outcome[s]["weights"],
                         "validation_leaderboard": outcome[s]["validation_leaderboard"],
                         "wilcoxon_vs_full_ndcg@20": within[s]} for s in SETTINGS},
        "results": results,
        "wilcoxon_both_vs_target_ndcg@20": wilcoxon,
        "seconds": time.perf_counter() - clock,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        args.report.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(f"report -> {args.report}")
    print(markdown(report), flush=True)
    return report


def markdown(report: dict) -> str:
    d, p, names = report["data"], report["protocol"], report["domains"]
    lines = [
        f"# Cross-domain: {names['source']} -> {names['target']}",
        "",
        f"{d['shared_users']:,} shared users; target train/val/test {d['target_train']:,}/{d['target_val']:,}/"
        f"{d['target_test']:,}; source history {d['source_history']:,} events "
        f"({p['source_history']}). Graph scoring: {p['graph_scoring']}; KG: {p['kg_mode']}; "
        f"encoder: {p['encoder']}. KG bridges: {d['knowledge_graph_bridges']}.",
        "",
        "| Signals | NDCG@20 target | NDCG@20 both | change | p | Recall@20 target | Recall@20 both |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, by_setting in report["results"].items():
        t, b = by_setting["target"], by_setting["both"]
        change = (b["ndcg@20"] / t["ndcg@20"] - 1.0) if t["ndcg@20"] else float("nan")
        p_value = report["wilcoxon_both_vs_target_ndcg@20"][label]
        lines.append(
            f"| {label} | {t['ndcg@20']:.4f} | {b['ndcg@20']:.4f} | {change:+.1%} | {p_value:.1e} | "
            f"{t['recall@20']:.4f} | {b['recall@20']:.4f} |"
        )
    lines += ["", "Each row is tuned on validation separately in each setting; p is the Wilcoxon "
              "signed-rank test on per-user NDCG@20, both vs target, over the same test users."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)

    prep = sub.add_parser("prepare", help="shared users of two rating files -> one joint frame")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--target", type=Path, required=True)
    prep.add_argument("--source-name", default="source")
    prep.add_argument("--target-name", default="target")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--min-rating", type=float, default=4.0)
    prep.add_argument("--core", type=int, default=5, help="k-core of each domain before matching users")
    prep.add_argument("--min-source", type=int, default=5)
    prep.add_argument("--min-target", type=int, default=5)
    prep.add_argument("--min-item", type=int, default=5)
    prep.add_argument("--max-users", type=int, default=0, help="0 = every shared user (the default)")
    prep.add_argument("--seed", type=int, default=42)

    ev = sub.add_parser("evaluate", help="target-only vs both-domain ranking on a prepared frame")
    ev.add_argument("--dataset", type=Path, required=True)
    ev.add_argument("--metadata", type=Path, nargs="+", required=True)
    ev.add_argument("--report", type=Path, default=None)
    ev.add_argument("--graph-cache", type=Path, default=None)
    ev.add_argument("--source-all", action="store_true",
                    help="keep source events after the first held-out target event")
    ev.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ev.add_argument("--encoder-pooling", choices=("auto", "native", "cls", "mean"), default="auto")
    ev.add_argument("--graph-scoring", choices=GRAPH_SCORINGS, default="dot")
    ev.add_argument("--kg-mode", choices=KG_MODES, default="typed")
    ev.add_argument("--val-users", type=int, default=10000)
    ev.add_argument("--eval-batch", type=int, default=512)
    ev.add_argument("--embedding-dim", type=int, default=64)
    ev.add_argument("--layers", type=int, default=3)
    ev.add_argument("--epochs", type=int, default=60)
    ev.add_argument("--batch-size", type=int, default=4096)
    ev.add_argument("--lr", type=float, default=0.001)
    ev.add_argument("--weight-decay", type=float, default=0.0001)
    ev.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
