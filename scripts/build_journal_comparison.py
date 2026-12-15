"""Compare the journal-extension variants of the hybrid benchmark across domains.

Reads every ``<domain>_ablation*.json`` report in a folder (the Kaggle run writes one per
domain and variant), groups them by domain and by the variant's settings (LightGCN scoring,
knowledge-graph mode, encoder) and writes a markdown report:

* a headline table per domain: LightGCN alone, KG alone and the tuned four-signal hybrid,
  with the change against the paper's setting (cosine LightGCN, overlap KG, MiniLM);
* all 16 signal combinations side by side, one column per variant.

Several seeds of one variant are reported as mean and standard deviation. The Wilcoxon
tests in each report compare combinations within one run. Variants are separate runs; with
``--per-user`` (folders of ``<report stem>_peruser.npz`` files written by
``evaluate_hybrid_ablation --per-user-out``; the first folder holding a file wins) each variant
is also paired, user by user, with the variant that differs from it in one setting, and a
Wilcoxon signed-rank test is added: on the first seed, and, where both variants ran several
seeds, once per seed.

    python -m scripts.build_journal_comparison reports/benchmarks/journal --per-user \\
        datasets/amazon/kaggle_dec14/peruser datasets/amazon/kaggle_seeds/peruser datasets/amazon/kaggle_encoders/peruser
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

PAPER = ("cosine", "overlap", "all-MiniLM-L6-v2")
# Knowledge-graph variants in the order they extend each other: the paper's overlap
# score, the typed (relation x IDF) score on the same fields, then the typed score with
# a node per credited person added (``--kg-entities people``).
KG_CHAIN = ("overlap", "typed", "typed+people")
KG_LABELS = {"overlap": "overlap KG", "typed": "typed KG", "typed+people": "typed KG with people",
             "overlap+people": "overlap KG with people"}
DOMAIN_NAMES = {
    "movies_and_tv": "Movies & TV",
    "health_and_household": "Health & Household",
    "industrial_and_scientific": "Industrial & Scientific",
}
REPORT_NAME = re.compile(r"^(?P<domain>.+?)_ablation(?P<tag>_.*)?\.(json|txt)$")


def load_reports(folder: Path) -> dict[str, dict[tuple, list[dict]]]:
    """{domain: {(graph, kg, encoder): [report per seed]}}, reports sorted by seed."""
    grouped: dict[str, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.iterdir()):
        match = REPORT_NAME.match(path.name)
        if not match:
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if "factorial" not in report:
            continue
        protocol = report["protocol"]
        variant = (
            protocol.get("graph_scoring", "cosine"),
            protocol.get("kg_mode", "overlap") + ("+people" if protocol.get("kg_entities") == "people" else ""),
            protocol["encoder"].split("/")[-1],
        )
        report["_seed"] = protocol.get("seed", report.get("lightgcn", {}).get("seed", 42))
        report["_file"] = path.name
        grouped[match["domain"]][variant].append(report)
    for variants in grouped.values():
        for runs in variants.values():
            runs.sort(key=lambda r: r["_seed"])
    return grouped


def variant_label(variant: tuple) -> str:
    graph, kg, encoder = variant
    text = f"{graph} LightGCN, {KG_LABELS.get(kg, kg + ' KG')}"
    if encoder != PAPER[2]:
        text += f", {encoder}"
    return text + (" (paper)" if variant == PAPER else "")


def ordered(variants) -> list[tuple]:
    """Paper first, then the dot-product variants, overlap before typed."""
    return sorted(variants, key=lambda v: (v != PAPER, v[0] != "cosine", v[2] != PAPER[2], v[2], kg_rank(v[1])))


def kg_rank(kg: str) -> int:
    return KG_CHAIN.index(kg) if kg in KG_CHAIN else len(KG_CHAIN)


def values(runs: list[dict], combination: str, metric: str) -> list[float]:
    return [r["factorial"]["results"][combination][metric] for r in runs]


def cell(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{mean(vals):.4f} ± {stdev(vals):.4f}"


def change(vals: list[float], reference: list[float]) -> str:
    if not reference or mean(reference) == 0:
        return "--"
    return f"{(mean(vals) / mean(reference) - 1) * 100:+.0f}%"


def best_combination(runs: list[dict]) -> str:
    """The combination with the highest test NDCG@20 (first seed), for reading only."""
    results = runs[0]["factorial"]["results"]
    label = max(results, key=lambda c: results[c]["ndcg@20"])
    return f"{label} ({results[label]['ndcg@20']:.4f})"


def headline(domain: str, variants: dict[tuple, list[dict]]) -> list[str]:
    paper = variants.get(PAPER)
    lines = [
        f"### {DOMAIN_NAMES.get(domain, domain)}",
        "",
        "| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | "
        "tuned weights | best combination (test) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in ordered(variants):
        runs = variants[variant]
        cols = []
        for combination in ("G", "K", "S+E+G+K"):
            vals = values(runs, combination, "ndcg@20")
            ref = values(paper, combination, "ndcg@20") if paper else []
            cols += [cell(vals), "--" if variant == PAPER else change(vals, ref)]
        weights = ", ".join(f"{k}={v:g}" for k, v in runs[0]["factorial"]["weights"]["S+E+G+K"].items())
        lines.append(
            f"| {variant_label(variant)} | {len(runs)} | " + " | ".join(cols)
            + f" | {cell(values(runs, 'S+E+G+K', 'recall@20'))} | {weights} | {best_combination(runs)} |"
        )
    return lines + [""]


def factorial_table(domain: str, variants: dict[tuple, list[dict]]) -> list[str]:
    order = ordered(variants)
    labels = next(iter(variants.values()))[0]["factorial"]["order"]
    lines = [
        f"#### {DOMAIN_NAMES.get(domain, domain)}: all 16 combinations, NDCG@20",
        "",
        "| Combination | " + " | ".join(variant_label(v) for v in order) + " |",
        "|---" * (len(order) + 1) + "|",
    ]
    for label in labels:
        row = [cell(values(variants[v], label, "ndcg@20")) for v in order]
        lines.append(f"| {label.replace('none', 'none (popularity)')} | " + " | ".join(row) + " |")
    return lines + [""]


SETTING_SIGNAL = {"graph": ("LightGCN scoring", "G"), "kg": ("knowledge graph", "K"), "encoder": ("encoder", "S")}


def previous_kg(kg: str, available, graph: str, encoder: str) -> str:
    """The nearest earlier knowledge graph of ``KG_CHAIN`` that ran with the same graph/encoder."""
    for earlier in reversed(KG_CHAIN[: kg_rank(kg)]):
        if (graph, earlier, encoder) in available:
            return earlier
    return kg


def reference_of(variant: tuple, available) -> tuple[str, tuple] | None:
    """The variant one setting away from ``variant``, back towards the paper: encoder first,
    then the knowledge graph, then LightGCN scoring (the order the extensions are stacked)."""
    graph, kg, encoder = variant
    for setting, candidate in (
        ("encoder", (graph, kg, PAPER[2])),
        ("kg", (graph, previous_kg(kg, available, graph, encoder), encoder)),
        ("graph", (PAPER[0], kg, encoder)),
    ):
        if candidate != variant and candidate in available:
            return setting, candidate
    return None


def load_per_user(folders: list[Path], report: dict) -> dict[str, np.ndarray] | None:
    """The report's per-user scores from the first folder that holds them."""
    name = f"{Path(report['_file']).stem}_peruser.npz"
    for folder in folders:
        if (folder / name).exists():
            with np.load(folder / name, allow_pickle=False) as stored:
                return {key: stored[key] for key in stored.files}
    return None


def paired(a: dict, b: dict, label: str) -> dict:
    """Wilcoxon signed-rank on per-user NDCG@20 of one combination, users matched by id."""
    from scipy.stats import wilcoxon

    key = f"ndcg20_{label}"
    common, ia, ib = np.intersect1d(a["users"], b["users"], return_indices=True)
    x, y = a[key][ia].astype(np.float64), b[key][ib].astype(np.float64)
    diff = x - y
    p = 1.0 if not np.any(diff) else float(wilcoxon(x, y).pvalue)
    return {
        "users": len(common), "new": float(x.mean()), "ref": float(y.mean()), "p": p,
        "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
    }


def per_user_mismatch(runs: list[dict], scores: dict, label: str = "S+E+G+K") -> float:
    """Gap between a per-user file's mean and its report's NDCG@20 (both must be one run)."""
    return abs(float(scores[f"ndcg20_{label}"].mean()) - runs[0]["factorial"]["results"][label]["ndcg@20"])


def domains_of(grouped: dict) -> list[str]:
    return [d for d in DOMAIN_NAMES if d in grouped] + sorted(d for d in grouped if d not in DOMAIN_NAMES)


def paired_table(grouped: dict[str, dict[tuple, list[dict]]], folders: list[Path]) -> tuple[list[str], list[str]]:
    lines = [
        "| Domain | Change | Reference | Combination | Reference NDCG@20 | New NDCG@20 | change | "
        "users better / worse | Wilcoxon p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    warnings = []
    for domain in domains_of(grouped):
        variants = grouped[domain]
        for variant in ordered(variants):
            found = reference_of(variant, variants)
            if not found:
                continue
            setting, reference = found
            new, ref = load_per_user(folders, variants[variant][0]), load_per_user(folders, variants[reference][0])
            if new is None or ref is None:
                warnings.append(f"- {DOMAIN_NAMES.get(domain, domain)}, {variant_label(variant)}: no per-user file, not tested.")
                continue
            for runs, scores in ((variants[variant], new), (variants[reference], ref)):
                gap = per_user_mismatch(runs, scores)
                if gap > 1e-4:
                    warnings.append(f"- {runs[0]['_file']}: per-user mean differs from the report by {gap:.1e}.")
            name, single = SETTING_SIGNAL[setting]
            for label in (single, "S+E+G+K"):
                t = paired(new, ref, label)
                lines.append(
                    f"| {DOMAIN_NAMES.get(domain, domain)} | {name}: {variant_label(variant)} | {variant_label(reference)} | "
                    f"{label} | {t['ref']:.4f} | {t['new']:.4f} | {change([t['new']], [t['ref']])} | "
                    f"{t['better']:,} / {t['worse']:,} | {t['p']:.1e} |"
                )
    return lines, warnings


def seed_verdict(tests: list[dict], alpha: float = 0.05) -> str:
    if all(t["better"] == t["worse"] == 0 for t in tests):
        return "identical at every seed"
    signs = {np.sign(t["new"] - t["ref"]) for t in tests}
    direction = {1.0: "higher", -1.0: "lower"}.get(signs.pop(), "unchanged") if len(signs) == 1 else "mixed"
    significant = sum(t["p"] < alpha for t in tests)
    return f"{direction} at every seed, p < {alpha:g} at {significant} of {len(tests)}" if direction != "mixed" \
        else f"mixed, p < {alpha:g} at {significant} of {len(tests)}"


def seed_table(grouped: dict[str, dict[tuple, list[dict]]], folders: list[Path]) -> tuple[list[str], list[str]]:
    """The paired test of ``paired_table`` repeated on every seed both variants ran."""
    lines = [
        "| Domain | Change | Combination | seeds | NDCG@20 change per seed | Wilcoxon p per seed | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    warnings = []
    for domain in domains_of(grouped):
        variants = grouped[domain]
        for variant in ordered(variants):
            found = reference_of(variant, variants)
            if not found:
                continue
            setting, reference = found
            ref_by_seed = {r["_seed"]: r for r in variants[reference]}
            pairs = [(r, ref_by_seed[r["_seed"]]) for r in variants[variant] if r["_seed"] in ref_by_seed]
            if len(pairs) < 2:
                continue
            scores = [(load_per_user(folders, new), load_per_user(folders, ref)) for new, ref in pairs]
            if any(new is None or ref is None for new, ref in scores):
                warnings.append(f"- {DOMAIN_NAMES.get(domain, domain)}, {variant_label(variant)}: "
                                "a seed has no per-user file, not tested across seeds.")
                continue
            name, single = SETTING_SIGNAL[setting]
            for label in (single, "S+E+G+K"):
                tests = [paired(new, ref, label) for new, ref in scores]
                lines.append(
                    f"| {DOMAIN_NAMES.get(domain, domain)} | {name}: {variant_label(variant)} vs "
                    f"{variant_label(reference)} | {label} | {', '.join(str(new['_seed']) for new, _ in pairs)} | "
                    + " / ".join(f"{(t['new'] / t['ref'] - 1) * 100:+.1f}%" if t["ref"] else "--" for t in tests)
                    + " | " + " / ".join(f"{t['p']:.1e}" for t in tests) + f" | {seed_verdict(tests)} |"
                )
    return (lines if len(lines) > 2 else []), warnings


def consistency_notes(grouped: dict[str, dict[tuple, list[dict]]], published: Path | None = None) -> list[str]:
    """Combinations without G and K must not move between LightGCN/KG variants of one encoder,
    and the paper's setting must reproduce the published report (``published/<domain>_ablation.json``)."""
    notes = []
    for domain, variants in grouped.items():
        source = published / f"{domain}_ablation.json" if published else None
        if PAPER in variants and source and source.exists():
            old = json.loads(source.read_text(encoding="utf-8"))["factorial"]["results"]
            new = variants[PAPER][0]["factorial"]["results"]
            gap = max(abs(new[c]["ndcg@20"] - old[c]["ndcg@20"]) for c in old if c in new)
            notes.append(
                f"- {DOMAIN_NAMES.get(domain, domain)}: the paper's setting matches the published "
                f"`{source.as_posix()}` to {gap:.1e} NDCG@20 over all 16 combinations."
            )
        for encoder in {v[2] for v in variants}:
            same = [variants[v][0] for v in variants if v[2] == encoder]
            if len(same) < 2:
                continue
            spread = max(
                max(r["factorial"]["results"][c]["ndcg@20"] for r in same)
                - min(r["factorial"]["results"][c]["ndcg@20"] for r in same)
                for c in ("none", "S", "E", "S+E")
            )
            graphs = {r["graph"]["users"] for r in same}, {r["graph"]["items"] for r in same}
            notes.append(
                f"- {DOMAIN_NAMES.get(domain, domain)} ({encoder}): {len(same)} runs on one graph "
                f"({'same' if all(len(g) == 1 for g in graphs) else 'DIFFERENT'} users/items); "
                f"combinations without G or K differ by at most {spread:.1e}."
            )
    return notes


def build(folder: Path, published: Path | None = None, per_user: Path | list[Path] | None = None) -> str:
    grouped = load_reports(folder)
    if not grouped:
        raise SystemExit(f"no *_ablation*.json reports in {folder}")
    folders = [per_user] if isinstance(per_user, Path) else list(per_user or [])
    domains = domains_of(grouped)
    lines = [
        "# Journal extension: LightGCN scoring, knowledge-graph and encoder variants",
        "",
        "NDCG@20 on the paper's chronological split (last 2 positives test, previous 1 validation), every "
        "combination's weights tuned on validation users. *change* is relative to the paper's setting "
        "(cosine LightGCN, overlap KG, MiniLM). Variants are separate runs on the same graph, split and "
        "LightGCN training. With several seeds a cell is the mean ± standard deviation over seeds (the seed "
        "moves LightGCN's initialisation, its negative samples and the validation users); tuned weights and "
        "the best combination are those of the first seed. Each report's own Wilcoxon tests compare "
        "combinations within its run; the paired tests below compare variants user by user.",
        "",
        "## Headline",
        "",
    ]
    for domain in domains:
        lines += headline(domain, grouped[domain])
    warnings: list[str] = []
    if folders:
        table, warnings = paired_table(grouped, folders)
        lines += [
            "## Paired tests across variants",
            "",
            "Each variant against the one that differs from it in a single setting, on the same test users "
            "and the first seed: the changed signal alone and the tuned four-signal hybrid. Wilcoxon "
            "signed-rank on per-user NDCG@20; *users better / worse* counts users whose NDCG@20 rose or fell "
            "(the rest are tied, mostly at zero).",
            "",
        ] + table + [""]
        across, more = seed_table(grouped, folders)
        warnings += more
        if across:
            lines += [
                "## The same tests at every seed",
                "",
                "The paired test above repeated on each seed both variants ran, reference and variant from "
                "the same seed (same LightGCN training and validation users).",
                "",
            ] + across + [""]
    lines += ["## All 16 combinations", ""]
    for domain in domains:
        lines += factorial_table(domain, grouped[domain])
    lines += ["## Consistency checks", ""] + consistency_notes(grouped, published) + warnings + [""]
    lines += ["## Source reports", ""] + [
        f"- {DOMAIN_NAMES.get(d, d)}, {variant_label(v)}: "
        + ", ".join(f"`{r['_file']}` (seed {r['_seed']})" for r in grouped[d][v])
        for d in domains for v in ordered(grouped[d])
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, nargs="?", default=Path("reports/benchmarks/journal"))
    parser.add_argument("--out", type=Path, default=None, help="default: <folder>/variant_comparison.md")
    parser.add_argument("--published", type=Path, default=Path("reports/benchmarks"),
                        help="folder with the paper's <domain>_ablation.json, to check the reproduction")
    parser.add_argument("--per-user", type=Path, nargs="+", default=None,
                        help="folders of <report stem>_peruser.npz files, for paired tests across variants "
                             "(the first folder holding a file wins)")
    args = parser.parse_args()
    out = args.out or args.folder / "variant_comparison.md"
    out.write_text(build(args.folder, args.published, args.per_user), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
