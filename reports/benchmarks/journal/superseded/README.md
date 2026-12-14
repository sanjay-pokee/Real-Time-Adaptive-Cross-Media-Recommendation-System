# Superseded knowledge-graph variants

Runs kept as a record of how the people-aware knowledge graph was arrived at.
`scripts/build_journal_comparison.py` reads only the reports one level up, not these.
All are dot-product LightGCN with the typed KG, seed 42, on the December 14 caches.

## linked_v1: people, every split genre label, brands

`--kg-entities linked`, first version. Besides adding credited people, it parsed the
store field into brands and split every compound category ("Lubricants & Sealants")
into its two halves, keeping all three labels, so one category became three nodes on
the same items. It helped Movies & TV but lowered the KG signal on Industrial &
Scientific (K alone NDCG@20 0.0229 -> 0.0208; validation K 0.0273 -> 0.0249).
Health & Household was stopped before it finished.

## linked_v2: people, split genre labels only where a half is a category, brands

Same, but a half of "A & B" was kept only when it is a whole category somewhere.
Against the typed KG on validation (full hybrid NDCG@20): Movies & TV +0.4%,
Health & Household -0.1%, Industrial & Scientific -0.1%. On test the full hybrid
was +2% on Movies & TV and -1% on Health & Household (p 4.3e-4).

The people nodes carried the gain; the brand and category parsing did not help on
domains without credits. The current `--kg-entities people` keeps the paper's
entities and only adds the people, so a domain with no credited people keeps
exactly the typed graph.
