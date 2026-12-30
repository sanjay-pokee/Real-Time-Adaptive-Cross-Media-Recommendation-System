"""Tune, train and test the published baselines on the hybrid benchmark's exact setting.

Split, user and item numbering, validation users, candidate set and metrics are those of
``evaluate_learned_fusion``, so the per-user scores of the two can be paired
(``scripts.compare_baselines``). Each model's settings are chosen by validation NDCG@20 at
the first seed and reused at the others; the number of epochs is chosen the same way at
every seed. As for the hybrid, training stops at the validation item, and at test time the
validation item is part of the user's history (only the sequential model can use it).

    python -m models.graph.evaluate_baselines \\
        --dataset datasets/amazon/kaggle_dec14/prepared_industrial_and_scientific_0.parquet \\
        --metadata datasets/amazon/kaggle_dec14/Industrial_and_Scientific_benchmark.csv \\
        --domain industrial_and_scientific --models sasrec_ce --seeds 42 43 44 \\
        --report-dir reports/benchmarks/journal/baselines --per-user-dir datasets/amazon/baselines_peruser

A run that finds its own finished reports skips them, so it can be continued. ``--split date``
cuts every user at the same calendar day (``models.graph.splits``); give it its own ``--domain``
name, since the settings are tuned again.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from models.graph.baselines import GRIDS, MODELS, Baseline, BaselineConfig, build, fit
from models.graph.evaluate_hybrid_ablation import (
    _batches,
    _index_rows,
    item_entities,
    load_item_metadata,
    per_user_metrics,
)
from models.graph.evaluate_learned_fusion import free_gpu
from models.graph.kg_entities import with_people
from models.graph.learned_fusion import history_mask
from models.graph.lightgcn import build_training_interactions
from models.graph.splits import SPLITS, split_interactions


@dataclass
class Data:
    user_rows: dict[str, int]
    item_ids: list[str]
    train_hist: dict[str, np.ndarray]
    val_hist: dict[str, np.ndarray]
    val_rel: dict[str, np.ndarray]
    test_hist: dict[str, np.ndarray]
    test_rel: dict[str, np.ndarray]
    entities: list[set[str]]
    about: dict  # how the data was split

    @property
    def histories(self) -> list[np.ndarray]:
        return [self.train_hist[u] for u in self.user_rows]

    def val_users(self, count: int, seed: int) -> list[str]:
        """The validation users evaluate_learned_fusion draws for this seed."""
        users = sorted(u for u in self.val_rel if u in self.user_rows and u in self.val_hist)
        if count and len(users) > count:
            users = sorted(np.random.default_rng(seed).choice(users, size=count, replace=False).tolist())
        return users

    def test_users(self) -> list[str]:
        return sorted(u for u in self.test_rel if u in self.user_rows and u in self.test_hist)


def load_data(dataset: Path, metadata: Path, sample_users: int = 0, how: str = "last-out") -> Data:
    from models.graph.datasets import prepare_interactions

    frame = prepare_interactions(dataset)
    if sample_users:
        users = np.sort(frame["user_id"].unique())
        chosen = np.random.default_rng(0).choice(users, size=min(sample_users, len(users)), replace=False)
        frame = frame[frame["user_id"].isin(chosen)]
    split = split_interactions(frame, how)
    _, user_rows, item_rows = build_training_interactions(split.train)  # the numbering LightGCN uses
    item_ids = list(item_rows)
    meta = load_item_metadata(metadata, item_ids)
    return Data(
        user_rows=user_rows, item_ids=item_ids,
        train_hist=_index_rows(split.train, item_rows),
        val_hist=_index_rows(split.val_history, item_rows), val_rel=_index_rows(split.val, item_rows),
        test_hist=_index_rows(split.test_history, item_rows), test_rel=_index_rows(split.test, item_rows),
        entities=with_people(item_entities(meta), meta["store"]), about=split.about,
    )


@torch.no_grad()
def score_users(model: Baseline, users: list[str], data: Data, histories: dict, relevant: dict,
                device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    """Every metric per user, ranking the whole catalogue minus the user's history."""
    encode, items = model.vectors()
    collected: dict[str, list] = {}
    for batch in _batches(users, batch_size):
        past = [histories[u] for u in batch]
        scores = encode([data.user_rows[u] for u in batch], past) @ items.T
        scores = scores.masked_fill(history_mask(past, len(items), device), float("-inf"))
        for metric, values in per_user_metrics(scores, history_mask([relevant[u] for u in batch], len(items), device)).items():
            collected.setdefault(metric, []).append(values.cpu().numpy())
    return {metric: np.concatenate(parts) for metric, parts in collected.items()}


@torch.no_grad()
def save_vectors(path: Path, model: Baseline, data: Data, groups: dict[str, tuple[list[str], dict]], batch_size: int) -> None:
    """User and item vectors, so the model can later be tried as a signal without retraining."""
    encode, items = model.vectors()
    arrays = {"items": items.half().cpu().numpy(), "item_ids": np.array(data.item_ids)}
    for name, (users, histories) in groups.items():
        parts = [encode([data.user_rows[u] for u in b], [histories[u] for u in b]).half().cpu() for b in _batches(users, batch_size)]
        arrays[f"{name}_users"], arrays[f"{name}_vectors"] = np.array(users), torch.cat(parts).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def run_model(name: str, data: Data, args: argparse.Namespace, device: torch.device, log) -> None:
    def paths(seed: int) -> tuple[Path, Path, Path | None]:
        stem = f"{args.domain}_{name}_seed{seed}"
        return (args.report_dir / f"{stem}.json", args.per_user_dir / f"{stem}.npz",
                args.vectors_dir / f"{stem}_vectors.npz" if args.vectors_dir else None)

    def train(config: BaselineConfig) -> tuple[Baseline, dict]:
        if args.max_epochs:
            config = replace(config, max_epochs=min(args.max_epochs, config.max_epochs))
        users = data.val_users(args.val_users, config.seed)
        model = build(name, data.histories, len(data.item_ids), config, device, data.entities)
        fitted = fit(model, lambda m: float(
            score_users(m, users, data, data.val_hist, data.val_rel, device, args.eval_batch)["ndcg@20"].mean()))
        log(f"{name} seed {config.seed} {changed(config)}: validation NDCG@20 {fitted['validation_ndcg@20']:.4f} "
            f"at epoch {fitted['best_epoch']} of {fitted['epochs']}, {fitted['seconds']:.0f}s")
        return model, fitted

    chosen = None
    for seed in args.seeds:
        tuning = None  # only the report of the seed the settings were tuned at has one
        report_path, per_user_path, vectors_path = paths(seed)
        if report_path.exists() and per_user_path.exists():
            stored = json.loads(report_path.read_text(encoding="utf-8"))
            if stored["protocol"]["split"] != data.about["split"]:
                raise ValueError(f"{report_path} holds results of another split; use another --domain name or folder")
            chosen = chosen or BaselineConfig(**stored["config"])
            log(f"{name} seed {seed}: already done")
            continue
        if chosen is None:
            best_state, tuning = None, []
            for config in GRIDS[name][: args.max_configs or None]:
                try:
                    model, fitted = train(replace(config, seed=seed))
                except torch.cuda.OutOfMemoryError:
                    # One setting too large for the card must not cost the others; it stays in the report.
                    log(f"{name} {changed(config)}: out of GPU memory, skipped")
                    tuning.append({"config": asdict(config), "error": "out of GPU memory"})
                    free_gpu(device)
                    continue
                tuning.append({"config": asdict(model.config), **{k: v for k, v in fitted.items() if k != "curve"}})
                if best_state is None or fitted["validation_ndcg@20"] > best_state[1]["validation_ndcg@20"]:
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}, fitted, model.config
                del model
                free_gpu(device)
            if best_state is None:
                raise RuntimeError(f"{name}: no setting could be trained")
            state, fitted, chosen = best_state
            model = build(name, data.histories, len(data.item_ids), chosen, device, data.entities)
            model.load_state_dict(state)
            model.eval()
        else:
            model, fitted = train(replace(chosen, seed=seed))

        test_users = data.test_users()
        metrics = score_users(model, test_users, data, data.test_hist, data.test_rel, device, args.eval_batch)
        report = {
            "domain": args.domain, "dataset": args.dataset.name, "model": name, "seed": seed,
            "config": asdict(model.config), "tuned_at_seed": args.seeds[0],
            "protocol": {
                **data.about,
                "candidates": "full training catalogue minus the user's history", "selected_by": "validation NDCG@20",
                "val_users": len(data.val_users(args.val_users, seed)), "test_users": len(test_users),
                "users": len(data.user_rows), "items": len(data.item_ids), "sample_users": args.sample_users,
            },
            **fitted, "tuning": tuning,
            "results": {metric: float(values.mean()) for metric, values in metrics.items()},
        }
        if name == "lightkg":
            report["relation_scales"] = dict(zip(
                ["item>user", "user>item"] + [f"{r} {way}" for r in model.relations for way in ("entity>item", "item>entity")],
                model.scale.tolist()))
        if vectors_path:
            save_vectors(vectors_path, model, data, {
                "val": (data.val_users(args.val_users, seed), data.val_hist), "test": (test_users, data.test_hist),
            }, args.eval_batch)
        per_user_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(per_user_path, users=np.array(test_users),
                            history=np.array([len(data.test_hist[u]) for u in test_users]),
                            **{f"ndcg20_{name}": metrics["ndcg@20"].astype(np.float32),
                               f"recall20_{name}": metrics["recall@20"].astype(np.float32)})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"{name} seed {seed}: TEST NDCG@20 {report['results']['ndcg@20']:.4f}  Recall@20 {report['results']['recall@20']:.4f}")
        del model
        free_gpu(device)


def changed(config: BaselineConfig) -> str:
    """The settings that differ from the defaults, for the log."""
    default = asdict(BaselineConfig())
    return " ".join(f"{k}={v:g}" for k, v in asdict(config).items() if v != default[k] and k != "seed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--domain", required=True, help="name used in the output files")
    parser.add_argument("--split", choices=SPLITS, default="last-out", help="hold out each user's last items, or cut by date")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="settings are tuned at the first")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--per-user-dir", type=Path, required=True)
    parser.add_argument("--vectors-dir", type=Path, default=None, help="also save user and item vectors here")
    parser.add_argument("--val-users", type=int, default=10000, help="0 = all")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--sample-users", type=int, default=0, help="run on a random part of the users (smoke test)")
    parser.add_argument("--max-epochs", type=int, default=0, help="cap on every model's epochs (smoke test)")
    parser.add_argument("--max-configs", type=int, default=0, help="try only the first settings (smoke test)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    clock = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - clock:6.0f}s] {args.domain} {message}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data(args.dataset, args.metadata, args.sample_users, args.split)
    log(f"{len(data.user_rows):,} users, {len(data.item_ids):,} items, {len(data.test_users()):,} test users, {device}")
    for name in args.models:
        run_model(name, data, args, device, log)


if __name__ == "__main__":
    main()
