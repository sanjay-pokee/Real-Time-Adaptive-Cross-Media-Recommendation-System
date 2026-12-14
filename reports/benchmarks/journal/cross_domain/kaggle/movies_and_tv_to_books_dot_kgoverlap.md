# Cross-domain: Movies_and_TV -> Books

48,027 shared users; target train/val/test 493,419/48,027/96,054; source history 546,565 events (events before the first held-out target event). Graph scoring: dot; KG: overlap; encoder: sentence-transformers/all-MiniLM-L6-v2. KG bridges: {'shared_entities': 1069, 'shared_people': 1022, 'shared_genres': 47, 'source_items_on_a_shared_entity': 19589, 'target_items_on_a_shared_entity': 29999}.

| Signals | NDCG@20 target | NDCG@20 both | change | p | Recall@20 target | Recall@20 both |
|---|---|---|---|---|---|---|
| Hybrid (paper weights) | 0.0556 | 0.0540 | -2.8% | 1.1e-26 | 0.0904 | 0.0877 |
| none | 0.0051 | 0.0051 | +0.0% | 1.0e+00 | 0.0098 | 0.0098 |
| S | 0.0473 | 0.0473 | -0.0% | 3.2e-01 | 0.0762 | 0.0762 |
| E | 0.0271 | 0.0253 | -6.7% | 3.1e-11 | 0.0498 | 0.0457 |
| G | 0.0216 | 0.0163 | -24.6% | 7.1e-63 | 0.0406 | 0.0321 |
| K | 0.0121 | 0.0121 | -0.6% | 3.0e-08 | 0.0237 | 0.0235 |
| S+E | 0.0474 | 0.0476 | +0.4% | 1.2e-02 | 0.0762 | 0.0769 |
| S+G | 0.0558 | 0.0547 | -2.1% | 1.2e-08 | 0.0921 | 0.0892 |
| S+K | 0.0491 | 0.0491 | -0.1% | 8.9e-06 | 0.0792 | 0.0792 |
| E+G | 0.0360 | 0.0350 | -2.9% | 3.5e-03 | 0.0650 | 0.0622 |
| E+K | 0.0313 | 0.0313 | +0.1% | 9.9e-01 | 0.0574 | 0.0567 |
| G+K | 0.0294 | 0.0249 | -15.2% | 5.3e-47 | 0.0523 | 0.0459 |
| S+E+G | 0.0561 | 0.0549 | -2.2% | 3.5e-09 | 0.0925 | 0.0896 |
| S+E+K | 0.0493 | 0.0493 | -0.1% | 1.3e-02 | 0.0798 | 0.0799 |
| S+G+K | 0.0571 | 0.0541 | -5.3% | 2.4e-19 | 0.0941 | 0.0909 |
| E+G+K | 0.0393 | 0.0385 | -2.1% | 5.7e-02 | 0.0708 | 0.0683 |
| S+E+G+K | 0.0575 | 0.0555 | -3.4% | 6.5e-09 | 0.0951 | 0.0931 |

Each row is tuned on validation separately in each setting; p is the Wilcoxon signed-rank test on per-user NDCG@20 against the target setting, over the same test users.
