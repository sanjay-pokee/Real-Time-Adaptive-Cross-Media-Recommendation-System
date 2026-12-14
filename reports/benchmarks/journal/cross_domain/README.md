# Cross-domain: Movies & TV -> Books

48,027 users who rated both Movies & TV and Books, ranked against the Books catalogue
(`models/graph/evaluate_cross_domain.py`; dot-product LightGCN, typed KG with people, MiniLM, seed 42).

* `movies_and_tv_to_books_dot_kgtyped.json` / `.md`: the main report, three settings
  (target = books only, both = books plus movie history, gated = per-signal mix of the two
  with the movie side's weight chosen on validation), plus the full hybrid by how many
  books a user has. Run locally on 2026-12-14 from the Kaggle run's LightGCN caches,
  prepared data and metadata (`datasets/amazon/kaggle_cross/`, not in git).
* `kaggle/`: the Kaggle run ("Second December", 2026-12-14) as downloaded, target and both
  only, for the typed KG and for the paper's overlap KG. The local run reproduces its
  target and both settings exactly for every combination without the KG (difference 0,
  same tuned weights); with the KG they differ by at most 3.1e-5 NDCG@20, because the
  Kaggle code still linked placeholder credits ("Various", "N/A") as if they were a person.
