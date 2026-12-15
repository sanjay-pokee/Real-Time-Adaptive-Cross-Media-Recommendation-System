# Journal extension: LightGCN scoring, knowledge-graph and encoder variants

NDCG@20 on the paper's chronological split (last 2 positives test, previous 1 validation), every combination's weights tuned on validation users. *change* is relative to the paper's setting (cosine LightGCN, overlap KG, MiniLM). Variants are separate runs on the same graph, split and LightGCN training. With several seeds a cell is the mean ± standard deviation over seeds (the seed moves LightGCN's initialisation, its negative samples and the validation users); tuned weights and the best combination are those of the first seed. Each report's own Wilcoxon tests compare combinations within its run; the paired tests below compare variants user by user.

## Headline

### Movies & TV

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 3 | 0.0137 ± 0.0001 | -- | 0.0045 ± 0.0000 | -- | 0.0228 ± 0.0001 | -- | 0.0370 ± 0.0003 | sem=1, ema=0.2, graph=0.8, kg=0.05 | S+E+G+K (0.0227) |
| dot LightGCN, overlap KG | 3 | 0.0211 ± 0.0001 | +54% | 0.0045 ± 0.0000 | +0% | 0.0286 ± 0.0000 | +25% | 0.0502 ± 0.0022 | sem=1, ema=0.05, graph=0.8, kg=0.1 | S+G+K (0.0287) |
| dot LightGCN, typed KG | 3 | 0.0211 ± 0.0001 | +54% | 0.0081 ± 0.0000 | +83% | 0.0285 ± 0.0000 | +25% | 0.0501 ± 0.0020 | sem=1, ema=0.05, graph=0.8, kg=0.1 | S+G+K (0.0286) |
| dot LightGCN, typed KG with people | 3 | 0.0211 ± 0.0001 | +54% | 0.0123 ± 0.0000 | +175% | 0.0291 ± 0.0002 | +27% | 0.0534 ± 0.0005 | sem=1, ema=0.2, graph=1.6, kg=0.4 | S+E+G+K (0.0291) |
| dot LightGCN, typed KG with people, bge-small-en-v1.5 | 1 | 0.0210 | +53% | 0.0123 | +175% | 0.0286 | +25% | 0.0481 | sem=1, ema=0.05, graph=0.4, kg=0.2 | S+E+G+K (0.0286) |
| dot LightGCN, typed KG with people, blair-roberta-base | 1 | 0.0210 | +53% | 0.0123 | +175% | 0.0291 | +27% | 0.0477 | sem=1, ema=0.1, graph=0.2, kg=0.1 | S+E+G+K (0.0291) |

### Health & Household

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 3 | 0.0055 ± 0.0001 | -- | 0.0144 ± 0.0000 | -- | 0.0127 ± 0.0001 | -- | 0.0224 ± 0.0005 | sem=1, ema=0.4, graph=0.8, kg=0.1 | K (0.0144) |
| dot LightGCN, overlap KG | 3 | 0.0176 ± 0.0000 | +222% | 0.0144 ± 0.0000 | +0% | 0.0219 ± 0.0000 | +73% | 0.0404 ± 0.0003 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+E+G+K (0.0219) |
| dot LightGCN, typed KG | 3 | 0.0176 ± 0.0000 | +222% | 0.0092 ± 0.0000 | -36% | 0.0228 ± 0.0001 | +80% | 0.0421 ± 0.0004 | sem=1, ema=0.8, graph=1.6, kg=0.8 | S+G+K (0.0230) |
| dot LightGCN, typed KG with people | 3 | 0.0176 ± 0.0000 | +222% | 0.0092 ± 0.0000 | -36% | 0.0228 ± 0.0001 | +80% | 0.0421 ± 0.0004 | sem=1, ema=0.8, graph=1.6, kg=0.8 | S+G+K (0.0230) |
| dot LightGCN, typed KG with people, bge-small-en-v1.5 | 1 | 0.0176 | +221% | 0.0092 | -36% | 0.0230 | +81% | 0.0417 | sem=1, ema=1.6, graph=0.8, kg=0.4 | E+G+K (0.0230) |
| dot LightGCN, typed KG with people, blair-roberta-base | 1 | 0.0176 | +221% | 0.0092 | -36% | 0.0228 | +80% | 0.0419 | sem=1, ema=1.6, graph=1.6, kg=1.6 | S+E+G+K (0.0228) |

### Industrial & Scientific

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 3 | 0.0127 ± 0.0003 | -- | 0.0210 ± 0.0000 | -- | 0.0281 ± 0.0004 | -- | 0.0499 ± 0.0005 | sem=1, ema=0.4, graph=0.8, kg=0.1 | S+E+G+K (0.0283) |
| dot LightGCN, overlap KG | 3 | 0.0264 ± 0.0002 | +108% | 0.0210 ± 0.0000 | +0% | 0.0394 ± 0.0003 | +41% | 0.0695 ± 0.0007 | sem=1, ema=0.4, graph=1.6, kg=0.4 | S+E+G+K (0.0396) |
| dot LightGCN, typed KG | 3 | 0.0264 ± 0.0002 | +108% | 0.0229 ± 0.0000 | +9% | 0.0405 ± 0.0004 | +44% | 0.0711 ± 0.0003 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+G+K (0.0410) |
| dot LightGCN, typed KG with people | 3 | 0.0264 ± 0.0002 | +108% | 0.0229 ± 0.0000 | +9% | 0.0405 ± 0.0004 | +44% | 0.0711 ± 0.0003 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+G+K (0.0410) |
| dot LightGCN, typed KG with people, bge-small-en-v1.5 | 1 | 0.0266 | +109% | 0.0229 | +9% | 0.0418 | +49% | 0.0724 | sem=1, ema=0.4, graph=0.8, kg=0.4 | S+E+G+K (0.0418) |
| dot LightGCN, typed KG with people, blair-roberta-base | 1 | 0.0266 | +109% | 0.0229 | +9% | 0.0397 | +41% | 0.0696 | sem=1, ema=0.2, graph=0.8, kg=0.4 | S+E+G+K (0.0397) |

## Paired tests across variants

Each variant against the one that differs from it in a single setting, on the same test users and the first seed: the changed signal alone and the tuned four-signal hybrid. Wilcoxon signed-rank on per-user NDCG@20; *users better / worse* counts users whose NDCG@20 rose or fell (the rest are tied, mostly at zero).

| Domain | Change | Reference | Combination | Reference NDCG@20 | New NDCG@20 | change | users better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0136 | 0.0210 | +55% | 3,394 / 1,857 | 1.1e-81 |
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0227 | 0.0286 | +26% | 2,696 / 1,500 | 3.4e-99 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0045 | 0.0081 | +83% | 875 / 466 | 1.0e-48 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0286 | 0.0285 | -0% | 1,076 / 1,324 | 4.3e-02 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0081 | 0.0123 | +51% | 1,106 / 533 | 4.2e-58 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0285 | 0.0291 | +2% | 2,360 / 1,750 | 2.5e-08 |
| Movies & TV | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S | 0.0187 | 0.0200 | +7% | 1,175 / 844 | 1.2e-15 |
| Movies & TV | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S+E+G+K | 0.0291 | 0.0286 | -2% | 2,212 / 2,462 | 2.5e-03 |
| Movies & TV | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S | 0.0187 | 0.0210 | +13% | 1,519 / 921 | 9.6e-30 |
| Movies & TV | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S+E+G+K | 0.0291 | 0.0291 | -0% | 2,434 / 2,522 | 6.1e-01 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0054 | 0.0176 | +228% | 3,000 / 843 | 3.4e-248 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0126 | 0.0219 | +74% | 2,849 / 1,282 | 1.5e-168 |
| Health & Household | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0144 | 0.0092 | -36% | 1,247 / 2,063 | 2.1e-45 |
| Health & Household | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0219 | 0.0228 | +4% | 1,662 / 1,434 | 4.1e-10 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0092 | 0.0092 | -0% | 10 / 7 | 4.3e-01 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0228 | 0.0228 | +0% | 0 / 0 | 1.0e+00 |
| Health & Household | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S | 0.0096 | 0.0102 | +6% | 819 / 653 | 1.7e-06 |
| Health & Household | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S+E+G+K | 0.0228 | 0.0230 | +1% | 1,899 / 1,754 | 2.3e-01 |
| Health & Household | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S | 0.0096 | 0.0085 | -12% | 755 / 945 | 4.0e-10 |
| Health & Household | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S+E+G+K | 0.0228 | 0.0228 | -0% | 2,135 / 2,129 | 9.1e-01 |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0130 | 0.0266 | +105% | 2,718 / 1,026 | 3.1e-160 |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0283 | 0.0396 | +40% | 2,955 / 1,497 | 1.5e-119 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0210 | 0.0229 | +9% | 1,717 / 1,248 | 6.9e-07 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0396 | 0.0402 | +1% | 1,588 / 1,481 | 1.3e-03 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0229 | 0.0229 | +0% | 12 / 6 | 2.5e-02 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0402 | 0.0402 | +0% | 0 / 0 | 1.0e+00 |
| Industrial & Scientific | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S | 0.0223 | 0.0232 | +4% | 1,109 / 993 | 3.8e-04 |
| Industrial & Scientific | encoder: dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people | S+E+G+K | 0.0402 | 0.0418 | +4% | 2,054 / 1,641 | 4.5e-12 |
| Industrial & Scientific | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S | 0.0223 | 0.0206 | -8% | 1,086 / 1,264 | 5.8e-07 |
| Industrial & Scientific | encoder: dot LightGCN, typed KG with people, blair-roberta-base | dot LightGCN, typed KG with people | S+E+G+K | 0.0402 | 0.0397 | -1% | 1,900 / 2,022 | 6.3e-02 |

## The same tests at every seed

The paired test above repeated on each seed both variants ran, reference and variant from the same seed (same LightGCN training and validation users).

| Domain | Change | Combination | seeds | NDCG@20 change per seed | Wilcoxon p per seed | verdict |
|---|---|---|---|---|---|---|
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | G | 42, 43, 44 | +54.5% / +53.0% / +53.7% | 1.1e-81 / 4.4e-82 / 2.0e-80 | higher at every seed, p < 0.05 at 3 of 3 |
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | S+E+G+K | 42, 43, 44 | +25.9% / +24.7% / +25.3% | 3.4e-99 / 2.3e-88 / 6.4e-57 | higher at every seed, p < 0.05 at 3 of 3 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | K | 42, 43, 44 | +82.7% / +82.7% / +82.7% | 1.0e-48 / 1.0e-48 / 1.0e-48 | higher at every seed, p < 0.05 at 3 of 3 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | S+E+G+K | 42, 43, 44 | -0.3% / -0.3% / -0.3% | 4.3e-02 / 3.8e-02 / 8.2e-02 | lower at every seed, p < 0.05 at 2 of 3 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | K | 42, 43, 44 | +50.5% / +50.5% / +50.4% | 4.2e-58 / 4.1e-58 / 7.6e-58 | higher at every seed, p < 0.05 at 3 of 3 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | S+E+G+K | 42, 43, 44 | +1.9% / +1.5% / +2.8% | 2.5e-08 / 9.5e-05 / 1.5e-09 | higher at every seed, p < 0.05 at 3 of 3 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | G | 42, 43, 44 | +227.6% / +221.1% / +216.9% | 3.4e-248 / 8.8e-246 / 1.2e-242 | higher at every seed, p < 0.05 at 3 of 3 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | S+E+G+K | 42, 43, 44 | +74.4% / +73.8% / +71.1% | 1.5e-168 / 8.1e-150 / 7.5e-167 | higher at every seed, p < 0.05 at 3 of 3 |
| Health & Household | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | K | 42, 43, 44 | -36.2% / -36.3% / -36.2% | 2.1e-45 / 2.1e-45 / 2.3e-45 | lower at every seed, p < 0.05 at 3 of 3 |
| Health & Household | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | S+E+G+K | 42, 43, 44 | +3.8% / +4.2% / +3.7% | 4.1e-10 / 1.1e-09 / 1.7e-07 | higher at every seed, p < 0.05 at 3 of 3 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | K | 42, 43, 44 | -0.0% / -0.0% / +0.0% | 4.3e-01 / 9.2e-01 / 9.3e-01 | mixed, p < 0.05 at 0 of 3 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | S+E+G+K | 42, 43, 44 | +0.0% / +0.0% / +0.0% | 1.0e+00 / 1.0e+00 / 1.0e+00 | identical at every seed |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | G | 42, 43, 44 | +105.0% / +112.4% / +105.5% | 3.1e-160 / 1.3e-164 / 5.0e-150 | higher at every seed, p < 0.05 at 3 of 3 |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG vs cosine LightGCN, overlap KG (paper) | S+E+G+K | 42, 43, 44 | +40.0% / +41.7% / +40.1% | 1.5e-119 / 1.6e-137 / 1.6e-120 | higher at every seed, p < 0.05 at 3 of 3 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | K | 42, 43, 44 | +9.2% / +9.3% / +9.4% | 6.9e-07 / 6.1e-07 / 5.1e-07 | higher at every seed, p < 0.05 at 3 of 3 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG vs dot LightGCN, overlap KG | S+E+G+K | 42, 43, 44 | +1.5% / +3.6% / +3.1% | 1.3e-03 / 1.7e-10 / 1.3e-09 | higher at every seed, p < 0.05 at 3 of 3 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | K | 42, 43, 44 | +0.1% / +0.0% / -0.0% | 2.5e-02 / 2.4e-01 / 5.9e-01 | mixed, p < 0.05 at 1 of 3 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people vs dot LightGCN, typed KG | S+E+G+K | 42, 43, 44 | +0.0% / +0.0% / +0.0% | 1.0e+00 / 1.0e+00 / 1.0e+00 | identical at every seed |

## All 16 combinations

#### Movies & TV: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people | dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people, blair-roberta-base |
|---|---|---|---|---|---|---|
| none (popularity) | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0097 | 0.0097 |
| S | 0.0187 ± 0.0000 | 0.0187 ± 0.0000 | 0.0187 ± 0.0000 | 0.0187 ± 0.0000 | 0.0200 | 0.0210 |
| E | 0.0128 ± 0.0000 | 0.0128 ± 0.0000 | 0.0128 ± 0.0000 | 0.0128 ± 0.0000 | 0.0153 | 0.0133 |
| G | 0.0137 ± 0.0001 | 0.0211 ± 0.0001 | 0.0211 ± 0.0001 | 0.0211 ± 0.0001 | 0.0210 | 0.0210 |
| K | 0.0045 ± 0.0000 | 0.0045 ± 0.0000 | 0.0081 ± 0.0000 | 0.0123 ± 0.0000 | 0.0123 | 0.0123 |
| S+E | 0.0188 ± 0.0000 | 0.0188 ± 0.0000 | 0.0188 ± 0.0000 | 0.0188 ± 0.0000 | 0.0200 | 0.0211 |
| S+G | 0.0223 ± 0.0001 | 0.0285 ± 0.0001 | 0.0285 ± 0.0001 | 0.0285 ± 0.0001 | 0.0275 | 0.0280 |
| S+K | 0.0195 ± 0.0001 | 0.0195 ± 0.0001 | 0.0196 ± 0.0002 | 0.0205 ± 0.0001 | 0.0212 | 0.0223 |
| E+G | 0.0176 ± 0.0002 | 0.0241 ± 0.0002 | 0.0241 ± 0.0002 | 0.0241 ± 0.0002 | 0.0223 | 0.0205 |
| E+K | 0.0141 ± 0.0000 | 0.0141 ± 0.0000 | 0.0143 ± 0.0003 | 0.0160 ± 0.0001 | 0.0175 | 0.0168 |
| G+K | 0.0142 ± 0.0001 | 0.0217 ± 0.0001 | 0.0223 ± 0.0001 | 0.0243 ± 0.0001 | 0.0244 | 0.0244 |
| S+E+G | 0.0225 ± 0.0002 | 0.0283 ± 0.0001 | 0.0283 ± 0.0001 | 0.0283 ± 0.0001 | 0.0275 | 0.0280 |
| S+E+K | 0.0197 ± 0.0000 | 0.0197 ± 0.0000 | 0.0196 ± 0.0002 | 0.0208 ± 0.0002 | 0.0213 | 0.0224 |
| S+G+K | 0.0227 ± 0.0001 | 0.0288 ± 0.0000 | 0.0286 ± 0.0000 | 0.0290 ± 0.0002 | 0.0285 | 0.0288 |
| E+G+K | 0.0178 ± 0.0001 | 0.0244 ± 0.0002 | 0.0244 ± 0.0002 | 0.0255 ± 0.0001 | 0.0234 | 0.0222 |
| S+E+G+K | 0.0228 ± 0.0001 | 0.0286 ± 0.0000 | 0.0285 ± 0.0000 | 0.0291 ± 0.0002 | 0.0286 | 0.0291 |

#### Health & Household: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people | dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people, blair-roberta-base |
|---|---|---|---|---|---|---|
| none (popularity) | 0.0115 ± 0.0000 | 0.0115 ± 0.0000 | 0.0115 ± 0.0000 | 0.0115 ± 0.0000 | 0.0115 | 0.0115 |
| S | 0.0096 ± 0.0000 | 0.0096 ± 0.0000 | 0.0096 ± 0.0000 | 0.0096 ± 0.0000 | 0.0102 | 0.0085 |
| E | 0.0052 ± 0.0000 | 0.0052 ± 0.0000 | 0.0052 ± 0.0000 | 0.0052 ± 0.0000 | 0.0075 | 0.0033 |
| G | 0.0055 ± 0.0001 | 0.0176 ± 0.0000 | 0.0176 ± 0.0000 | 0.0176 ± 0.0000 | 0.0176 | 0.0176 |
| K | 0.0144 ± 0.0000 | 0.0144 ± 0.0000 | 0.0092 ± 0.0000 | 0.0092 ± 0.0000 | 0.0092 | 0.0092 |
| S+E | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0102 | 0.0085 |
| S+G | 0.0123 ± 0.0003 | 0.0187 ± 0.0001 | 0.0187 ± 0.0001 | 0.0187 ± 0.0001 | 0.0193 | 0.0193 |
| S+K | 0.0097 ± 0.0000 | 0.0097 ± 0.0000 | 0.0106 ± 0.0000 | 0.0106 ± 0.0000 | 0.0113 | 0.0094 |
| E+G | 0.0093 ± 0.0001 | 0.0202 ± 0.0001 | 0.0202 ± 0.0001 | 0.0202 ± 0.0001 | 0.0206 | 0.0194 |
| E+K | 0.0071 ± 0.0001 | 0.0071 ± 0.0001 | 0.0087 ± 0.0001 | 0.0087 ± 0.0001 | 0.0101 | 0.0079 |
| G+K | 0.0099 ± 0.0002 | 0.0204 ± 0.0002 | 0.0216 ± 0.0001 | 0.0216 ± 0.0001 | 0.0216 | 0.0216 |
| S+E+G | 0.0124 ± 0.0002 | 0.0207 ± 0.0001 | 0.0207 ± 0.0001 | 0.0207 ± 0.0001 | 0.0216 | 0.0198 |
| S+E+K | 0.0098 ± 0.0000 | 0.0098 ± 0.0000 | 0.0106 ± 0.0001 | 0.0106 ± 0.0001 | 0.0117 | 0.0098 |
| S+G+K | 0.0126 ± 0.0001 | 0.0217 ± 0.0001 | 0.0228 ± 0.0003 | 0.0228 ± 0.0003 | 0.0229 | 0.0221 |
| E+G+K | 0.0114 ± 0.0001 | 0.0216 ± 0.0005 | 0.0221 ± 0.0000 | 0.0221 ± 0.0000 | 0.0230 | 0.0223 |
| S+E+G+K | 0.0127 ± 0.0001 | 0.0219 ± 0.0000 | 0.0228 ± 0.0001 | 0.0228 ± 0.0001 | 0.0230 | 0.0228 |

#### Industrial & Scientific: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people | dot LightGCN, typed KG with people, bge-small-en-v1.5 | dot LightGCN, typed KG with people, blair-roberta-base |
|---|---|---|---|---|---|---|
| none (popularity) | 0.0147 ± 0.0000 | 0.0147 ± 0.0000 | 0.0147 ± 0.0000 | 0.0147 ± 0.0000 | 0.0147 | 0.0147 |
| S | 0.0223 ± 0.0000 | 0.0223 ± 0.0000 | 0.0223 ± 0.0000 | 0.0223 ± 0.0000 | 0.0232 | 0.0206 |
| E | 0.0135 ± 0.0000 | 0.0135 ± 0.0000 | 0.0135 ± 0.0000 | 0.0135 ± 0.0000 | 0.0157 | 0.0105 |
| G | 0.0127 ± 0.0003 | 0.0264 ± 0.0002 | 0.0264 ± 0.0002 | 0.0264 ± 0.0002 | 0.0266 | 0.0266 |
| K | 0.0210 ± 0.0000 | 0.0210 ± 0.0000 | 0.0229 ± 0.0000 | 0.0229 ± 0.0000 | 0.0229 | 0.0229 |
| S+E | 0.0224 ± 0.0001 | 0.0224 ± 0.0001 | 0.0224 ± 0.0001 | 0.0224 ± 0.0001 | 0.0234 | 0.0206 |
| S+G | 0.0266 ± 0.0001 | 0.0373 ± 0.0001 | 0.0373 ± 0.0001 | 0.0373 ± 0.0001 | 0.0383 | 0.0344 |
| S+K | 0.0226 ± 0.0001 | 0.0226 ± 0.0001 | 0.0242 ± 0.0002 | 0.0242 ± 0.0002 | 0.0249 | 0.0238 |
| E+G | 0.0203 ± 0.0004 | 0.0320 ± 0.0002 | 0.0320 ± 0.0002 | 0.0320 ± 0.0002 | 0.0335 | 0.0312 |
| E+K | 0.0162 ± 0.0001 | 0.0162 ± 0.0001 | 0.0205 ± 0.0000 | 0.0205 ± 0.0000 | 0.0213 | 0.0202 |
| G+K | 0.0205 ± 0.0004 | 0.0330 ± 0.0003 | 0.0365 ± 0.0002 | 0.0365 ± 0.0002 | 0.0367 | 0.0367 |
| S+E+G | 0.0270 ± 0.0011 | 0.0376 ± 0.0003 | 0.0376 ± 0.0003 | 0.0376 ± 0.0003 | 0.0389 | 0.0348 |
| S+E+K | 0.0228 ± 0.0001 | 0.0228 ± 0.0001 | 0.0248 ± 0.0001 | 0.0248 ± 0.0001 | 0.0255 | 0.0239 |
| S+G+K | 0.0271 ± 0.0004 | 0.0388 ± 0.0002 | 0.0407 ± 0.0003 | 0.0407 ± 0.0003 | 0.0416 | 0.0396 |
| E+G+K | 0.0224 ± 0.0004 | 0.0343 ± 0.0002 | 0.0366 ± 0.0003 | 0.0366 ± 0.0003 | 0.0372 | 0.0368 |
| S+E+G+K | 0.0281 ± 0.0004 | 0.0394 ± 0.0003 | 0.0405 ± 0.0004 | 0.0405 ± 0.0004 | 0.0418 | 0.0397 |

## Consistency checks

- Health & Household: the paper's setting matches the published `reports/benchmarks/health_and_household_ablation.json` to 0.0e+00 NDCG@20 over all 16 combinations.
- Health & Household (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.
- Industrial & Scientific: the paper's setting matches the published `reports/benchmarks/industrial_and_scientific_ablation.json` to 3.2e-07 NDCG@20 over all 16 combinations.
- Industrial & Scientific (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.
- Movies & TV: the paper's setting matches the published `reports/benchmarks/movies_and_tv_ablation.json` to 0.0e+00 NDCG@20 over all 16 combinations.
- Movies & TV (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.

## Source reports

- Movies & TV, cosine LightGCN, overlap KG (paper): `movies_and_tv_ablation.json` (seed 42), `movies_and_tv_ablation_seed43.json` (seed 43), `movies_and_tv_ablation_seed44.json` (seed 44)
- Movies & TV, dot LightGCN, overlap KG: `movies_and_tv_ablation_dot.json` (seed 42), `movies_and_tv_ablation_dot_seed43.json` (seed 43), `movies_and_tv_ablation_dot_seed44.json` (seed 44)
- Movies & TV, dot LightGCN, typed KG: `movies_and_tv_ablation_dot_kgtyped.json` (seed 42), `movies_and_tv_ablation_dot_kgtyped_seed43.json` (seed 43), `movies_and_tv_ablation_dot_kgtyped_seed44.json` (seed 44)
- Movies & TV, dot LightGCN, typed KG with people: `movies_and_tv_ablation_dot_kgtyped_people.json` (seed 42), `movies_and_tv_ablation_dot_kgtyped_people_seed43.json` (seed 43), `movies_and_tv_ablation_dot_kgtyped_people_seed44.json` (seed 44)
- Movies & TV, dot LightGCN, typed KG with people, bge-small-en-v1.5: `movies_and_tv_ablation_dot_kgtyped_people_bge-small-en-v1.5.json` (seed 42)
- Movies & TV, dot LightGCN, typed KG with people, blair-roberta-base: `movies_and_tv_ablation_dot_kgtyped_people_blair-roberta-base.json` (seed 42)
- Health & Household, cosine LightGCN, overlap KG (paper): `health_and_household_ablation.json` (seed 42), `health_and_household_ablation_seed43.json` (seed 43), `health_and_household_ablation_seed44.json` (seed 44)
- Health & Household, dot LightGCN, overlap KG: `health_and_household_ablation_dot.json` (seed 42), `health_and_household_ablation_dot_seed43.json` (seed 43), `health_and_household_ablation_dot_seed44.json` (seed 44)
- Health & Household, dot LightGCN, typed KG: `health_and_household_ablation_dot_kgtyped.json` (seed 42), `health_and_household_ablation_dot_kgtyped_seed43.json` (seed 43), `health_and_household_ablation_dot_kgtyped_seed44.json` (seed 44)
- Health & Household, dot LightGCN, typed KG with people: `health_and_household_ablation_dot_kgtyped_people.json` (seed 42), `health_and_household_ablation_dot_kgtyped_people_seed43.json` (seed 43), `health_and_household_ablation_dot_kgtyped_people_seed44.json` (seed 44)
- Health & Household, dot LightGCN, typed KG with people, bge-small-en-v1.5: `health_and_household_ablation_dot_kgtyped_people_bge-small-en-v1.5.json` (seed 42)
- Health & Household, dot LightGCN, typed KG with people, blair-roberta-base: `health_and_household_ablation_dot_kgtyped_people_blair-roberta-base.json` (seed 42)
- Industrial & Scientific, cosine LightGCN, overlap KG (paper): `industrial_and_scientific_ablation.json` (seed 42), `industrial_and_scientific_ablation_seed43.json` (seed 43), `industrial_and_scientific_ablation_seed44.json` (seed 44)
- Industrial & Scientific, dot LightGCN, overlap KG: `industrial_and_scientific_ablation_dot.json` (seed 42), `industrial_and_scientific_ablation_dot_seed43.json` (seed 43), `industrial_and_scientific_ablation_dot_seed44.json` (seed 44)
- Industrial & Scientific, dot LightGCN, typed KG: `industrial_and_scientific_ablation_dot_kgtyped.json` (seed 42), `industrial_and_scientific_ablation_dot_kgtyped_seed43.json` (seed 43), `industrial_and_scientific_ablation_dot_kgtyped_seed44.json` (seed 44)
- Industrial & Scientific, dot LightGCN, typed KG with people: `industrial_and_scientific_ablation_dot_kgtyped_people.json` (seed 42), `industrial_and_scientific_ablation_dot_kgtyped_people_seed43.json` (seed 43), `industrial_and_scientific_ablation_dot_kgtyped_people_seed44.json` (seed 44)
- Industrial & Scientific, dot LightGCN, typed KG with people, bge-small-en-v1.5: `industrial_and_scientific_ablation_dot_kgtyped_people_bge-small-en-v1.5.json` (seed 42)
- Industrial & Scientific, dot LightGCN, typed KG with people, blair-roberta-base: `industrial_and_scientific_ablation_dot_kgtyped_people_blair-roberta-base.json` (seed 42)
