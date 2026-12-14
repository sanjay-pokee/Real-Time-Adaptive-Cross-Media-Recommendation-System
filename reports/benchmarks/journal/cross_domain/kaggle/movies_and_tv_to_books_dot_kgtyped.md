# Cross-domain: Movies_and_TV -> Books

48,027 shared users; target train/val/test 493,419/48,027/96,054; source history 546,565 events (events before the first held-out target event). Graph scoring: dot; KG: typed; encoder: sentence-transformers/all-MiniLM-L6-v2. KG bridges: {'shared_entities': 1069, 'shared_people': 1022, 'shared_genres': 47, 'source_items_on_a_shared_entity': 19589, 'target_items_on_a_shared_entity': 29999}.

| Signals | NDCG@20 target | NDCG@20 both | change | p | Recall@20 target | Recall@20 both |
|---|---|---|---|---|---|---|
| Hybrid (paper weights) | 0.0567 | 0.0544 | -4.0% | 1.5e-46 | 0.0925 | 0.0885 |
| none | 0.0051 | 0.0051 | +0.0% | 1.0e+00 | 0.0098 | 0.0098 |
| S | 0.0473 | 0.0473 | -0.0% | 3.2e-01 | 0.0762 | 0.0762 |
| E | 0.0271 | 0.0253 | -6.7% | 3.1e-11 | 0.0498 | 0.0457 |
| G | 0.0216 | 0.0163 | -24.6% | 7.1e-63 | 0.0406 | 0.0321 |
| K | 0.0383 | 0.0365 | -4.7% | 5.9e-28 | 0.0685 | 0.0650 |
| S+E | 0.0474 | 0.0476 | +0.4% | 1.2e-02 | 0.0762 | 0.0769 |
| S+G | 0.0558 | 0.0547 | -2.1% | 1.2e-08 | 0.0921 | 0.0892 |
| S+K | 0.0538 | 0.0529 | -1.8% | 1.2e-18 | 0.0889 | 0.0869 |
| E+G | 0.0360 | 0.0350 | -2.9% | 3.5e-03 | 0.0650 | 0.0622 |
| E+K | 0.0393 | 0.0387 | -1.4% | 6.7e-02 | 0.0715 | 0.0701 |
| G+K | 0.0455 | 0.0413 | -9.2% | 4.0e-44 | 0.0799 | 0.0731 |
| S+E+G | 0.0561 | 0.0549 | -2.2% | 3.5e-09 | 0.0925 | 0.0896 |
| S+E+K | 0.0542 | 0.0530 | -2.1% | 1.3e-15 | 0.0899 | 0.0877 |
| S+G+K | 0.0614 | 0.0589 | -4.1% | 1.9e-12 | 0.1029 | 0.0998 |
| E+G+K | 0.0476 | 0.0452 | -5.0% | 4.0e-12 | 0.0847 | 0.0798 |
| S+E+G+K | 0.0615 | 0.0591 | -3.9% | 3.7e-12 | 0.1033 | 0.1001 |

Each row is tuned on validation separately in each setting; p is the Wilcoxon signed-rank test on per-user NDCG@20 against the target setting, over the same test users.
