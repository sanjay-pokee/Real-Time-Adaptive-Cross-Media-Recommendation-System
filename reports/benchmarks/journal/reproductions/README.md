# Reproductions

`scripts/build_journal_comparison.py` reads only the reports one level up, not these.

## Encoder run, MiniLM (Kaggle, 2026-12-15)

The encoder comparison (`notebooks/encoder_comparison_kaggle.ipynb`) scored MiniLM, BGE-small and
BLaIR on the seed-42 LightGCN caches of the December 14 run, with dot-product LightGCN and the typed
knowledge graph with people. Its MiniLM reports are kept here. They reproduce the main
`<domain>_ablation_dot_kgtyped_people.json` reports: all 16 combinations match on every metric and
tuned weight, except the KG alone, which moved by at most 5.9e-5 NDCG@20 (2 to 20 users per domain,
ties broken differently on the GPU). The BGE-small and BLaIR reports of that run sit one level up.
