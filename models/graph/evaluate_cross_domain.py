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
  gated    each of the EMA, LightGCN and knowledge-graph signals is a mix of
           its target-setting and both-setting scores, (1 - w) x target +
           w x both, with w chosen from SOURCE_WEIGHTS on validation for that
           signal alone (w = 0 ignores the source history); the semantic query
           stays the latest target item. All w = 0 is the target setting,
           all w = 1 the both setting

The difference between the settings is the value of the cross-domain
transfer, signal by signal and for all 16 signal combinations, each tuned on
validation users in its own setting. The full hybrid is also broken down by how
many target items a user has (TARGET_HISTORY_BUCKETS): transfer should matter
most to users with the fewest.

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
import time
from dataclasses import dataclass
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
    _batches,
    _graph_embeddings,
    _index_rows,
    _relevant_mask,
    batch_signals,
    combine,
    embed_items,
    entity_key,
    entity_matrix,
    evaluate_configs,
    graph_vectors,
    item_texts,
    paired_tests,
    per_user_metrics,
    resolve_pooling,
    signal_subsets,
    split_train_val_test,
    subset_label,
    tune_subsets,
    typed_entity_matrix,
)
from models.graph.kg_entities import ROLE_RELATIONS, genre_labels, store_credits  # noqa: F401 (re-exported)
from models.graph.lightgcn import LightGCNConfig

SETTINGS = ("target", "both", "gated")
SIGNAL_NAMES = {"sem": "semantic", "ema": "EMA", "graph": "LightGCN", "kg": "KG"}
DOMAIN_COLUMN = "domain"
# Weights the gated setting tries for the source side of each signal; 0 ignores it.
SOURCE_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
GATED_SIGNALS = ("ema", "graph", "kg")
# Upper bounds of the target-history groups (target items at test time); None: no bound.
TARGET_HISTORY_BUCKETS = (3, 5, 9, 19, None)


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
    stage = time.perf_counter()
    per_user = evaluate_configs(test_configs(subset_weights), test_users, user_rows, test_hist, test_rel, ctx,
                                args.eval_batch)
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
        # Reused by the gated setting; not part of the report.
        "ctx": ctx, "item_ids": item_ids, "user_rows": user_rows, "val_users": val_users,
        "train_hist": train_hist, "test_hist": test_hist, "val_rel": val_rel, "test_rel": test_rel,
    }


def test_configs(subset_weights: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """What every setting scores on test: the paper's weights, no signal, and each tuned combination."""
    configs: dict[str, dict[str, float]] = {
        "Hybrid (paper weights)": dict(PAPER_WEIGHTS),
        COMBINATION_PREFIX + "none": {},
    }
    for label, weights in subset_weights.items():
        configs[COMBINATION_PREFIX + label] = weights
    return configs


# ---------------------------------------------------------------------------
# Gated setting: each signal's source history weighted on validation
# ---------------------------------------------------------------------------

@dataclass
class GatedContext:
    """The target and both settings' contexts, joined for ``gated_signals``."""

    target: Context
    joint: Context
    target_columns: torch.Tensor  # target item index -> joint item index
    target_item_of: np.ndarray  # joint item index -> target item index, -1 for a source item
    target_row_of: np.ndarray  # joint user row -> target user row
    weights: dict[str, float]  # source weight per gated signal; a missing one counts as 1

    @property
    def device(self) -> torch.device:
        return self.joint.device

    @property
    def num_items(self) -> int:
        return self.joint.num_items


def endpoint_signals(user_rows: list[int], histories: list[np.ndarray], ctx: GatedContext):
    """Target-setting signals (target columns only), both-setting signals and the both-setting mask."""
    rows_target = ctx.target_row_of[np.asarray(user_rows, dtype=np.int64)].tolist()
    target_histories = []
    for history in histories:
        mapped = ctx.target_item_of[history]
        target_histories.append(mapped[mapped >= 0])
    target, _ = batch_signals(rows_target, target_histories, ctx.target)
    joint, seen = batch_signals(user_rows, histories, ctx.joint)
    return target, joint, seen


def mix_signal(target: torch.Tensor, joint: torch.Tensor, columns: torch.Tensor, weight: float) -> torch.Tensor:
    """(1 - weight) x the target-setting score + weight x the both-setting score, in joint columns."""
    if weight == 1.0:
        return joint
    mixed = joint * weight
    mixed[:, columns] += (1.0 - weight) * target
    return mixed


def gated_signals(user_rows: list[int], histories: list[np.ndarray], ctx: GatedContext):
    target, joint, seen = endpoint_signals(user_rows, histories, ctx)
    signals = {"sem": mix_signal(target["sem"], joint["sem"], ctx.target_columns, 0.0), "pop": joint["pop"]}
    for name in GATED_SIGNALS:
        signals[name] = mix_signal(target[name], joint[name], ctx.target_columns, ctx.weights.get(name, 1.0))
    return signals, seen


def choose_source_weights(
    users: list[str],
    user_rows: dict[str, int],
    histories: dict[str, np.ndarray],
    relevant: dict[str, np.ndarray],
    ctx: GatedContext,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Each gated signal's source weight: the best validation NDCG@20 of that signal alone.

    Ties go to the smaller weight, so a source history that changes nothing is ignored.
    """
    totals = np.zeros((len(GATED_SIGNALS), len(SOURCE_WEIGHTS)))
    for batch in _batches(users, batch_size):
        target, joint, seen = endpoint_signals([user_rows[u] for u in batch], [histories[u] for u in batch], ctx)
        mask = _relevant_mask(batch, relevant, ctx.num_items, ctx.device)
        for i, name in enumerate(GATED_SIGNALS):
            for k, weight in enumerate(SOURCE_WEIGHTS):
                mixed = mix_signal(target[name], joint[name], ctx.target_columns, weight)
                scores = combine({name: mixed, "pop": joint["pop"]}, {name: 1.0}, seen)
                totals[i, k] += float(per_user_metrics(scores, mask)["ndcg@20"].sum())
    totals /= max(len(users), 1)
    chosen = {name: SOURCE_WEIGHTS[int(np.argmax(totals[i]))] for i, name in enumerate(GATED_SIGNALS)}
    board = {name: {str(w): float(totals[i, k]) for k, w in enumerate(SOURCE_WEIGHTS)}
             for i, name in enumerate(GATED_SIGNALS)}
    return chosen, board


def run_gated(target: dict, both: dict, args: argparse.Namespace) -> dict:
    """The gated setting, built from the other two: no new graph training or embeddings."""
    joint_index = {it: i for i, it in enumerate(both["item_ids"])}
    columns = np.array([joint_index[it] for it in target["item_ids"]], dtype=np.int64)
    item_of = np.full(len(both["item_ids"]), -1, dtype=np.int64)
    item_of[columns] = np.arange(len(columns))
    row_of = np.full(len(both["user_rows"]), -1, dtype=np.int64)
    for user, row in both["user_rows"].items():
        row_of[row] = target["user_rows"].get(user, -1)
    ctx = GatedContext(
        target=target["ctx"], joint=both["ctx"],
        target_columns=torch.as_tensor(columns, device=both["ctx"].device),
        target_item_of=item_of, target_row_of=row_of, weights={},
    )
    val_users = [u for u in both["val_users"] if u in target["user_rows"]]
    test_users = [u for u in both["test_users"] if u in target["user_rows"]]

    stage = time.perf_counter()
    ctx.weights, board = choose_source_weights(val_users, both["user_rows"], both["train_hist"], both["val_rel"],
                                               ctx, args.eval_batch)
    print(f"[gated] source weights {ctx.weights}", flush=True)
    subset_weights, boards = tune_subsets(val_users, both["user_rows"], both["train_hist"], both["val_rel"], ctx,
                                          args.eval_batch, signal_fn=gated_signals)
    tune_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    per_user = evaluate_configs(test_configs(subset_weights), test_users, both["user_rows"], both["test_hist"],
                                both["test_rel"], ctx, args.eval_batch, signal_fn=gated_signals)
    print(f"[gated] tuned weights {subset_weights[FULL_SUBSET]}; "
          f"tune {tune_seconds:.0f}s, test {time.perf_counter() - stage:.0f}s", flush=True)
    return {
        "per_user": per_user,
        "test_users": test_users,
        "weights": {"none": {}, **subset_weights},
        "validation_leaderboard": boards[FULL_SUBSET],
        "source_weights": dict(ctx.weights),
        "source_weight_validation": board,
        "graph": {**both["graph"], "val_users": len(val_users), "test_users": len(test_users)},
    }


def history_buckets(
    sizes: np.ndarray,
    per_setting: dict[str, np.ndarray],
    upper_bounds=TARGET_HISTORY_BUCKETS,
) -> list[dict]:
    """Per-user NDCG@20 of each setting, averaged within target-history groups.

    ``sizes`` and every array of ``per_setting`` are aligned over the same users; each
    non-target setting gets a Wilcoxon p against the target setting within the group.
    """
    from scipy.stats import wilcoxon as _wilcoxon

    rows = []
    lower = 0
    for upper in upper_bounds:
        member = (sizes > lower) & (sizes <= upper if upper is not None else True)
        if upper is None:
            label = f"{lower + 1}+"
        elif lower == 0:
            label = f"up to {upper}"
        else:
            label = f"{lower + 1}-{upper}" if upper > lower + 1 else str(upper)
        lower = upper if upper is not None else lower
        if not member.any():
            continue
        row = {"history": label, "users": int(member.sum()),
               "ndcg@20": {s: float(v[member].mean()) for s, v in per_setting.items()}}
        for setting, values in per_setting.items():
            if setting != "target":
                diff = values[member] - per_setting["target"][member]
                row[f"p_{setting}"] = 1.0 if not np.any(diff) else float(
                    _wilcoxon(values[member], per_setting["target"][member]).pvalue)
        rows.append(row)
    return rows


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
        for setting in ("target", "both")
    }
    outcome["gated"] = run_gated(outcome["target"], outcome["both"], args)

    # Compare the settings on the users all could score (normally all of them).
    common = sorted(set.intersection(*(set(outcome[s]["test_users"]) for s in SETTINGS)))
    results: dict[str, dict[str, dict[str, float]]] = {}
    wilcoxon: dict[str, dict[str, float]] = {setting: {} for setting in SETTINGS[1:]}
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
        for setting in SETTINGS[1:]:
            diff = per[setting] - per["target"]
            wilcoxon[setting][short] = 1.0 if not np.any(diff) else float(
                _wilcoxon(per[setting], per["target"]).pvalue)
    full = COMBINATION_PREFIX + FULL_SUBSET
    sizes = np.array([len(outcome["target"]["test_hist"][u]) for u in common])
    by_history = history_buckets(sizes, {s: outcome[s]["per_user"][full]["ndcg@20"][outcome[s]["aligned"]]
                                         for s in SETTINGS})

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
                         "both": "target and source history; one joint LightGCN graph",
                         "gated": "per signal, (1 - w) x target + w x both, w chosen on validation "
                                  "for that signal alone; semantic query from the target history"},
            "source_weights_grid": SOURCE_WEIGHTS,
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
                         "wilcoxon_vs_full_ndcg@20": within[s],
                         **{k: outcome[s][k] for k in ("source_weights", "source_weight_validation")
                            if k in outcome[s]}} for s in SETTINGS},
        "results": results,
        **{f"wilcoxon_{s}_vs_target_ndcg@20": wilcoxon[s] for s in SETTINGS[1:]},
        "by_target_history": by_history,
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
    settings = [s for s in SETTINGS if s in report["settings"]]
    others = settings[1:]
    lines = [
        f"# Cross-domain: {names['source']} -> {names['target']}",
        "",
        f"{d['shared_users']:,} shared users; target train/val/test {d['target_train']:,}/{d['target_val']:,}/"
        f"{d['target_test']:,}; source history {d['source_history']:,} events "
        f"({p['source_history']}). Graph scoring: {p['graph_scoring']}; KG: {p['kg_mode']}; "
        f"encoder: {p['encoder']}. KG bridges: {d['knowledge_graph_bridges']}.",
        "",
    ]
    if "gated" in settings:
        chosen = report["settings"]["gated"]["source_weights"]
        lines += [
            "Gated source weights, chosen on validation with each signal alone (0 ignores the source): "
            + ", ".join(f"{SIGNAL_NAMES[name]} {chosen[name]:g}" for name in GATED_SIGNALS) + ".",
            "",
        ]
    header = ["Signals", "NDCG@20 target"]
    for setting in others:
        header += [f"NDCG@20 {setting}", "change", "p"]
    header += [f"Recall@20 {setting}" for setting in settings]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, by_setting in report["results"].items():
        base = by_setting["target"]["ndcg@20"]
        cells = [label, f"{base:.4f}"]
        for setting in others:
            value = by_setting[setting]["ndcg@20"]
            change = (value / base - 1.0) if base else float("nan")
            p_value = report[f"wilcoxon_{setting}_vs_target_ndcg@20"][label]
            cells += [f"{value:.4f}", f"{change:+.1%}", f"{p_value:.1e}"]
        cells += [f"{by_setting[setting]['recall@20']:.4f}" for setting in settings]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Each row is tuned on validation separately in each setting; p is the Wilcoxon "
              "signed-rank test on per-user NDCG@20 against the target setting, over the same test users."]
    if report.get("by_target_history"):
        header = ["Target items at test time", "users", "target"]
        for setting in others:
            header += [setting, "change", "p"]
        lines += ["", f"## Full hybrid ({FULL_SUBSET}) by target history, NDCG@20", "",
                  "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for row in report["by_target_history"]:
            base = row["ndcg@20"]["target"]
            cells = [row["history"], f"{row['users']:,}", f"{base:.4f}"]
            for setting in others:
                value = row["ndcg@20"][setting]
                change = (value / base - 1.0) if base else float("nan")
                cells += [f"{value:.4f}", f"{change:+.1%}", f"{row[f'p_{setting}']:.1e}"]
            lines.append("| " + " | ".join(cells) + " |")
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

    ev = sub.add_parser("evaluate", help="target-only, both-domain and gated ranking on a prepared frame")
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
