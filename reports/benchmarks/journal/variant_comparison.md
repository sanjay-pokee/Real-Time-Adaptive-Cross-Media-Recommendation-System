# Journal extension: LightGCN scoring and knowledge-graph variants

NDCG@20 on the paper's chronological split (last 2 positives test, previous 1 validation), every combination's weights tuned on validation users. *change* is relative to the paper's setting (cosine LightGCN, overlap KG, MiniLM). Variants are separate runs on the same graph, split and LightGCN training. Each report's own Wilcoxon tests compare combinations within its run; the paired tests below compare variants user by user.

## Headline

### Movies & TV

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 1 | 0.0136 | -- | 0.0045 | -- | 0.0227 | -- | 0.0368 | sem=1, ema=0.2, graph=0.8, kg=0.05 | S+E+G+K (0.0227) |
| dot LightGCN, overlap KG | 1 | 0.0210 | +55% | 0.0045 | +0% | 0.0286 | +26% | 0.0489 | sem=1, ema=0.05, graph=0.8, kg=0.1 | S+G+K (0.0287) |
| dot LightGCN, typed KG | 1 | 0.0210 | +55% | 0.0081 | +83% | 0.0285 | +25% | 0.0489 | sem=1, ema=0.05, graph=0.8, kg=0.1 | S+G+K (0.0286) |
| dot LightGCN, typed KG with people | 1 | 0.0210 | +55% | 0.0123 | +175% | 0.0291 | +28% | 0.0535 | sem=1, ema=0.2, graph=1.6, kg=0.4 | S+E+G+K (0.0291) |

### Health & Household

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 1 | 0.0054 | -- | 0.0144 | -- | 0.0126 | -- | 0.0223 | sem=1, ema=0.4, graph=0.8, kg=0.1 | K (0.0144) |
| dot LightGCN, overlap KG | 1 | 0.0176 | +228% | 0.0144 | +0% | 0.0219 | +74% | 0.0403 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+E+G+K (0.0219) |
| dot LightGCN, typed KG | 1 | 0.0176 | +228% | 0.0092 | -36% | 0.0228 | +81% | 0.0420 | sem=1, ema=0.8, graph=1.6, kg=0.8 | S+G+K (0.0230) |
| dot LightGCN, typed KG with people | 1 | 0.0176 | +228% | 0.0092 | -36% | 0.0228 | +81% | 0.0420 | sem=1, ema=0.8, graph=1.6, kg=0.8 | S+G+K (0.0230) |

### Industrial & Scientific

| Setting | seeds | LightGCN alone | change | KG alone | change | Hybrid S+E+G+K | change | Recall@20 | tuned weights | best combination (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine LightGCN, overlap KG (paper) | 1 | 0.0130 | -- | 0.0210 | -- | 0.0283 | -- | 0.0495 | sem=1, ema=0.4, graph=0.8, kg=0.1 | S+E+G+K (0.0283) |
| dot LightGCN, overlap KG | 1 | 0.0266 | +105% | 0.0210 | +0% | 0.0396 | +40% | 0.0702 | sem=1, ema=0.4, graph=1.6, kg=0.4 | S+E+G+K (0.0396) |
| dot LightGCN, typed KG | 1 | 0.0266 | +105% | 0.0229 | +9% | 0.0402 | +42% | 0.0710 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+G+K (0.0410) |
| dot LightGCN, typed KG with people | 1 | 0.0266 | +105% | 0.0229 | +9% | 0.0402 | +42% | 0.0710 | sem=1, ema=0.8, graph=1.6, kg=0.4 | S+G+K (0.0410) |

## Paired tests across variants

Each variant against the one that differs from it in a single setting, on the same test users: the changed signal alone and the tuned four-signal hybrid. Wilcoxon signed-rank on per-user NDCG@20; *users better / worse* counts users whose NDCG@20 rose or fell (the rest are tied, mostly at zero).

| Domain | Change | Reference | Combination | Reference NDCG@20 | New NDCG@20 | change | users better / worse | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0136 | 0.0210 | +55% | 3,394 / 1,857 | 1.1e-81 |
| Movies & TV | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0227 | 0.0286 | +26% | 2,696 / 1,500 | 3.4e-99 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0045 | 0.0081 | +83% | 875 / 466 | 1.0e-48 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0286 | 0.0285 | -0% | 1,076 / 1,324 | 4.3e-02 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0081 | 0.0123 | +51% | 1,106 / 533 | 4.2e-58 |
| Movies & TV | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0285 | 0.0291 | +2% | 2,360 / 1,750 | 2.5e-08 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0054 | 0.0176 | +228% | 3,000 / 843 | 3.4e-248 |
| Health & Household | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0126 | 0.0219 | +74% | 2,849 / 1,282 | 1.5e-168 |
| Health & Household | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0144 | 0.0092 | -36% | 1,247 / 2,063 | 2.1e-45 |
| Health & Household | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0219 | 0.0228 | +4% | 1,662 / 1,434 | 4.1e-10 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0092 | 0.0092 | -0% | 10 / 7 | 4.3e-01 |
| Health & Household | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0228 | 0.0228 | +0% | 0 / 0 | 1.0e+00 |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | G | 0.0130 | 0.0266 | +105% | 2,718 / 1,026 | 3.1e-160 |
| Industrial & Scientific | LightGCN scoring: dot LightGCN, overlap KG | cosine LightGCN, overlap KG (paper) | S+E+G+K | 0.0283 | 0.0396 | +40% | 2,955 / 1,497 | 1.5e-119 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | K | 0.0210 | 0.0229 | +9% | 1,717 / 1,248 | 6.9e-07 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG | dot LightGCN, overlap KG | S+E+G+K | 0.0396 | 0.0402 | +1% | 1,588 / 1,481 | 1.3e-03 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | K | 0.0229 | 0.0229 | +0% | 12 / 6 | 2.5e-02 |
| Industrial & Scientific | knowledge graph: dot LightGCN, typed KG with people | dot LightGCN, typed KG | S+E+G+K | 0.0402 | 0.0402 | +0% | 0 / 0 | 1.0e+00 |

## All 16 combinations

#### Movies & TV: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people |
|---|---|---|---|---|
| none (popularity) | 0.0097 | 0.0097 | 0.0097 | 0.0097 |
| S | 0.0187 | 0.0187 | 0.0187 | 0.0187 |
| E | 0.0128 | 0.0128 | 0.0128 | 0.0128 |
| G | 0.0136 | 0.0210 | 0.0210 | 0.0210 |
| K | 0.0045 | 0.0045 | 0.0081 | 0.0123 |
| S+E | 0.0188 | 0.0188 | 0.0188 | 0.0188 |
| S+G | 0.0222 | 0.0285 | 0.0285 | 0.0285 |
| S+K | 0.0193 | 0.0193 | 0.0197 | 0.0203 |
| E+G | 0.0174 | 0.0241 | 0.0241 | 0.0241 |
| E+K | 0.0141 | 0.0141 | 0.0144 | 0.0159 |
| G+K | 0.0141 | 0.0217 | 0.0222 | 0.0244 |
| S+E+G | 0.0224 | 0.0284 | 0.0284 | 0.0284 |
| S+E+K | 0.0197 | 0.0197 | 0.0195 | 0.0206 |
| S+G+K | 0.0226 | 0.0287 | 0.0286 | 0.0289 |
| E+G+K | 0.0177 | 0.0244 | 0.0243 | 0.0254 |
| S+E+G+K | 0.0227 | 0.0286 | 0.0285 | 0.0291 |

#### Health & Household: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people |
|---|---|---|---|---|
| none (popularity) | 0.0115 | 0.0115 | 0.0115 | 0.0115 |
| S | 0.0096 | 0.0096 | 0.0096 | 0.0096 |
| E | 0.0052 | 0.0052 | 0.0052 | 0.0052 |
| G | 0.0054 | 0.0176 | 0.0176 | 0.0176 |
| K | 0.0144 | 0.0144 | 0.0092 | 0.0092 |
| S+E | 0.0097 | 0.0097 | 0.0097 | 0.0097 |
| S+G | 0.0120 | 0.0187 | 0.0187 | 0.0187 |
| S+K | 0.0097 | 0.0097 | 0.0106 | 0.0106 |
| E+G | 0.0092 | 0.0201 | 0.0201 | 0.0201 |
| E+K | 0.0072 | 0.0072 | 0.0087 | 0.0087 |
| G+K | 0.0097 | 0.0202 | 0.0216 | 0.0216 |
| S+E+G | 0.0122 | 0.0206 | 0.0206 | 0.0206 |
| S+E+K | 0.0098 | 0.0098 | 0.0106 | 0.0106 |
| S+G+K | 0.0126 | 0.0218 | 0.0230 | 0.0230 |
| E+G+K | 0.0115 | 0.0218 | 0.0220 | 0.0220 |
| S+E+G+K | 0.0126 | 0.0219 | 0.0228 | 0.0228 |

#### Industrial & Scientific: all 16 combinations, NDCG@20

| Combination | cosine LightGCN, overlap KG (paper) | dot LightGCN, overlap KG | dot LightGCN, typed KG | dot LightGCN, typed KG with people |
|---|---|---|---|---|
| none (popularity) | 0.0147 | 0.0147 | 0.0147 | 0.0147 |
| S | 0.0223 | 0.0223 | 0.0223 | 0.0223 |
| E | 0.0135 | 0.0135 | 0.0135 | 0.0135 |
| G | 0.0130 | 0.0266 | 0.0266 | 0.0266 |
| K | 0.0210 | 0.0210 | 0.0229 | 0.0229 |
| S+E | 0.0225 | 0.0225 | 0.0225 | 0.0225 |
| S+G | 0.0267 | 0.0373 | 0.0373 | 0.0373 |
| S+K | 0.0226 | 0.0226 | 0.0240 | 0.0240 |
| E+G | 0.0205 | 0.0323 | 0.0323 | 0.0323 |
| E+K | 0.0162 | 0.0162 | 0.0206 | 0.0206 |
| G+K | 0.0207 | 0.0334 | 0.0367 | 0.0367 |
| S+E+G | 0.0277 | 0.0379 | 0.0379 | 0.0379 |
| S+E+K | 0.0227 | 0.0227 | 0.0249 | 0.0249 |
| S+G+K | 0.0275 | 0.0391 | 0.0410 | 0.0410 |
| E+G+K | 0.0225 | 0.0345 | 0.0369 | 0.0369 |
| S+E+G+K | 0.0283 | 0.0396 | 0.0402 | 0.0402 |

## Consistency checks

- Health & Household: the paper's setting matches the published `reports/benchmarks/health_and_household_ablation.json` to 0.0e+00 NDCG@20 over all 16 combinations.
- Health & Household (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.
- Industrial & Scientific: the paper's setting matches the published `reports/benchmarks/industrial_and_scientific_ablation.json` to 3.2e-07 NDCG@20 over all 16 combinations.
- Industrial & Scientific (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.
- Movies & TV: the paper's setting matches the published `reports/benchmarks/movies_and_tv_ablation.json` to 0.0e+00 NDCG@20 over all 16 combinations.
- Movies & TV (all-MiniLM-L6-v2): 4 runs on one graph (same users/items); combinations without G or K differ by at most 0.0e+00.

## Source reports

- Movies & TV, cosine LightGCN, overlap KG (paper): `movies_and_tv_ablation.json` (seed 42)
- Movies & TV, dot LightGCN, overlap KG: `movies_and_tv_ablation_dot.json` (seed 42)
- Movies & TV, dot LightGCN, typed KG: `movies_and_tv_ablation_dot_kgtyped.json` (seed 42)
- Movies & TV, dot LightGCN, typed KG with people: `movies_and_tv_ablation_dot_kgtyped_people.json` (seed 42)
- Health & Household, cosine LightGCN, overlap KG (paper): `health_and_household_ablation.json` (seed 42)
- Health & Household, dot LightGCN, overlap KG: `health_and_household_ablation_dot.json` (seed 42)
- Health & Household, dot LightGCN, typed KG: `health_and_household_ablation_dot_kgtyped.json` (seed 42)
- Health & Household, dot LightGCN, typed KG with people: `health_and_household_ablation_dot_kgtyped_people.json` (seed 42)
- Industrial & Scientific, cosine LightGCN, overlap KG (paper): `industrial_and_scientific_ablation.json` (seed 42)
- Industrial & Scientific, dot LightGCN, overlap KG: `industrial_and_scientific_ablation_dot.json` (seed 42)
- Industrial & Scientific, dot LightGCN, typed KG: `industrial_and_scientific_ablation_dot_kgtyped.json` (seed 42)
- Industrial & Scientific, dot LightGCN, typed KG with people: `industrial_and_scientific_ablation_dot_kgtyped_people.json` (seed 42)
