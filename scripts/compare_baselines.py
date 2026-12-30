"""Paired comparison of the hybrid with the published baselines, user by user.

Reads the per-user NDCG@20 of ``models.graph.evaluate_learned_fusion`` and
``models.graph.evaluate_baselines``, checks that both rank the same test users with the same
histories, and reports each system's mean over seeds and a Wilcoxon test per seed. Within a
domain and seed the p-values are Holm-corrected for the number of baselines.

    python -m scripts.compare_baselines --out reports/benchmarks/journal/baselines/comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.graph.baselines import MODELS
from models.graph.evaluate_learned_fusion import GATE, GATE_NEARBY, by_history, paired_steps

DOMAINS = ("industrial_and_scientific", "health_and_household", "movies_and_tv")
OURS = (GATE, "S+E+G+K+P")  # the full system, and the same without per-user weights
# The same two with the nearby-purchases signal, and that signal alone; in runs with --nearby.
NEARBY_OURS = (GATE_NEARBY, "N+S+E+G+K+P", "N")
GRAPH = "G"  # LightGCN, trained by the hybrid's own benchmark: a baseline too
PREFIX = "ndcg20_"


def load_seed(domain: str, seed: int, ours_dir: Path, baseline_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
    """Per-user NDCG@20 of every system available for one domain and seed, and history lengths."""
    ours = ours_dir / f"{domain}_seed{seed}.npz"
    found = {m: baseline_dir / f"{domain}_{m}_seed{seed}.npz" for m in MODELS}
    found = {m: p for m, p in found.items() if p.exists()}
    if not ours.exists() or not found:
        return None
    with np.load(ours, allow_pickle=False) as stored:
        users, history = stored["users"], stored["history"]
        nearby = [name for name in NEARBY_OURS if PREFIX + name in stored]
        scores = {name: stored[PREFIX + name] for name in (*nearby, *OURS, GRAPH)}
    for model, path in found.items():
        with np.load(path, allow_pickle=False) as stored:
            if not (np.array_equal(stored["users"], users) and np.array_equal(stored["history"], history)):
                raise ValueError(f"{path.name} and {ours.name} do not rank the same users with the same histories")
            scores[model] = stored[PREFIX + model]
    return scores, history


def holm(pvalues: list[float]) -> list[float]:
    order, adjusted, running = np.argsort(pvalues), [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare(domain: str, seeds: list[int], ours_dir: Path, baseline_dir: Path) -> dict | None:
    out: dict = {"seeds": [], "ndcg@20": {}, "paired": [], "by_history": {}}
    for seed in seeds:
        loaded = load_seed(domain, seed, ours_dir, baseline_dir)
        if loaded is None:
            continue
        scores, history = loaded
        out["seeds"].append(seed)
        for name, values in scores.items():
            out["ndcg@20"].setdefault(name, {})[seed] = float(values.mean())
        ours = [name for name in (*NEARBY_OURS, *OURS) if name in scores]
        baselines = [name for name in scores if name not in ours]
        for system in ours:
            steps = paired_steps(scores, [(system, b) for b in baselines])
            for step, p in zip(steps, holm([s["p"] for s in steps])):
                out["paired"].append({"seed": seed, **step, "p_holm": p})
        out["by_history"][seed] = by_history(scores, history, list(scores))
    return out if out["seeds"] else None


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ours", type=Path, default=Path("datasets/amazon/learned_peruser"))
    parser.add_argument("--baselines", type=Path, default=Path("datasets/amazon/baselines_peruser"))
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = {}
    for domain in args.domains:
        result = compare(domain, args.seeds, args.ours, args.baselines)
        if result is None:
            print(f"{domain}: no baseline scores yet")
            continue
        report[domain] = result
        print(f"\n{domain}, seeds {result['seeds']}")
        best = GATE_NEARBY if GATE_NEARBY in result["ndcg@20"] else GATE
        means = {name: np.mean(list(by_seed.values())) for name, by_seed in result["ndcg@20"].items()}
        for name in sorted(means, key=means.get, reverse=True):
            count = len(result["ndcg@20"][name])
            steps = [s for s in result["paired"] if s["new"] == best and s["reference"] == name]
            versus = "  ".join(f"{100 * s['change']:+.1f}% (p {s['p_holm']:.0e})" for s in steps)
            print(f"  {name:12s} {means[name]:.4f}  ({count} seeds)  {f'{best} vs it: ' + versus if versus else ''}")
    if args.out and report:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
