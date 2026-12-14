# Iteration 06 — Direct ROC-AUC Optimization for Histogram-Based Gradient Boosting (HGBDT)

## Motivation

Iterations 01–05 studied linear models $s(x) = x^\top w$, where geometric misspecification (unequal class covariances, skewed links, high-leverage subpopulations) creates large gaps between direct ROC-AUC and unweighted log-loss. **Histogram-based gradient boosting (HGBDT)** is already a universal nonlinear approximator. This iteration asks:

1. How can direct ROC-AUC objectives (pairwise squared-hinge, pairwise logistic, smooth sigmoid AUC, and Blondel's $O(n\log n)$ `SoftRank-L2`) be adapted to HGBDT's per-sample gradient/Hessian split-finding engine?
2. Under which conditions do they actually beat standard `logloss` in HGBDT?

## Adapting Direct ROC-AUC Objectives to HGBDT

We implement `CustomObjectiveHGBClassifier` (`src/hgb_auc.py`) directly on top of scikit-learn's internal `_BinMapper` and `TreeGrower`, so every objective shares the **exact same histogram binning, split-finding, and L2 leaf regularization** as `HistGradientBoostingClassifier` (`objective="logloss"` matches `HistGradientBoostingClassifier` bit-for-bit).

| Objective | Complexity / iter | Per-sample Gradient $g_i$ | Diagonal Hessian $h_i$ |
| --- | --- | --- | --- |
| `logloss` | $O(n)$ | $p_i - y_i$ | $p_i(1-p_i)$ |
| `logloss_bal` | $O(n)$ | $w_i(p_i - y_i)$ | $w_i p_i(1-p_i)$ |
| `brier_sig` | $O(n)$ | $2(p_i - y_i)p_i(1-p_i)$ | $2[p_i(1-p_i)]^2$ (Gauss-Newton positive) |
| `pair_sqhinge` | $O(n\log n)$ | Exact prefix-sum gradient | Exact active-pair count $\frac{2n}{n_1 n_0} c_i$ |
| `pair_log` | $O(n_1 n_0)$ | Exact RankNet gradient | Exact $\frac{n}{n_1 n_0}\sum p_{ij}(1-p_{ij})$ |
| `smooth_auc` | $O(n_1 n_0)$ | Exact sigmoid-AUC gradient | Positive upper bound $\frac{\beta^2 n}{n_1 n_0}\sum p_{ij}(1-p_{ij})$ |
| `softrank_l2` | $O(n\log n)$ | Exact PAV VJP ($\varepsilon = 4\,\text{std}(s)$) | Constant $h_i = 2\,\text{mean}(|g|)$ (piecewise-linear) |

All models tune `n_trees` (up to `max_iter=120`, step `5`) on an internal 20% stratified validation split for ROC-AUC early stopping, then refit on the full training fold.

![HGBDT Direct ROC-AUC vs Log-Loss Heatmap](hgb_roc_auc_heatmap.svg)

## Part A: Synthetic Regimes × Tree Capacity (Test ROC-AUC %, 5 Seeds)

| Capacity \| Regime | `logloss` | `logloss_bal` | `brier_sig` | `pair_sqhinge` | `pair_log` | `softrank_l2` | `smooth_auc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stumps ($d=1$) \| `well_spec_imbal` | 78.21 | 77.93 | 77.75 | **78.22** | 77.97 | 69.50 | 74.32 |
| Stumps ($d=1$) \| `het_qda_imbal` | **86.39** | 82.42 | 80.60 | 84.65 | 84.02 | 82.41 | 80.60 |
| Stumps ($d=1$) \| `label_flip_t3_25pct` | 63.91 | 63.91 | **65.01** | 63.94 | 63.89 | 59.69 | 61.33 |
| Stumps ($d=1$) \| `extreme_imbal_quad` | 98.58 | 98.61 | 98.07 | **98.62** | 98.60 | 97.71 | 98.53 |
| Stumps ($d=1$) \| `high_lev_subpop` | 88.73 | 88.67 | **89.23** | 88.78 | 88.72 | 70.39 | 84.53 |
| Trees (31 leaves) \| `well_spec_imbal` | 75.71 | 75.62 | **75.88** | 73.92 | 75.31 | 72.20 | 75.25 |
| Trees (31 leaves) \| `het_qda_imbal` | 89.82 | **90.02** | 87.87 | 87.28 | 89.64 | 85.22 | 89.19 |
| Trees (31 leaves) \| `label_flip_t3_25pct` | 63.59 | 63.53 | **63.62** | 63.05 | 63.42 | 61.07 | 63.27 |
| Trees (31 leaves) \| `extreme_imbal_quad` | 98.01 | 98.42 | 98.45 | 97.41 | 98.32 | 95.94 | **98.58** |
| Trees (31 leaves) \| `high_lev_subpop` | 92.31 | 92.30 | 92.18 | 92.05 | **92.32** | 89.19 | **92.32** |

## Part B: Real-World Tabular Datasets × Tree Capacity (5-Fold Stratified CV ROC-AUC %)

| Capacity \| Dataset | `logloss` | `logloss_bal` | `brier_sig` | `pair_sqhinge` | `pair_log` | `softrank_l2` | `smooth_auc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow (4 leaves) \| `Pima Diabetes` | 83.46 | 83.20 | 83.19 | 83.35 | **83.54** | 77.90 | 83.02 |
| Shallow (4 leaves) \| `Blood Transfusion` | 74.07 | 73.93 | **74.14** | 73.97 | 73.90 | 72.61 | 73.12 |
| Shallow (4 leaves) \| `German Credit` | **77.32** | 76.66 | 76.80 | 76.83 | 76.34 | 71.23 | 75.45 |
| Shallow (4 leaves) \| `PC1` (6.9% pos) | 84.14 | 84.44 | 83.20 | 84.20 | **84.70** | 83.29 | 83.88 |
| Shallow (4 leaves) \| `Phoneme` | 90.91 | 90.80 | **91.37** | 90.89 | — | 80.37 | — |
| Shallow (4 leaves) \| `Mammography` (2.3% pos) | **95.02** | 94.50 | 94.38 | 94.15 | 94.04 | 93.42 | 93.72 |
| Trees (31 leaves) \| `Pima Diabetes` | 81.58 | 81.74 | **82.08** | 81.56 | 81.62 | 80.79 | 81.58 |
| Trees (31 leaves) \| `Blood Transfusion` | 73.77 | 73.55 | 73.81 | 73.21 | 73.36 | 73.19 | **73.96** |
| Trees (31 leaves) \| `German Credit` | 75.94 | 75.68 | **77.39** | 76.03 | 76.80 | 73.70 | 75.62 |
| Trees (31 leaves) \| `PC1` (6.9% pos) | 85.14 | 83.74 | **85.47** | 79.09 | 83.51 | 84.83 | 83.27 |
| Trees (31 leaves) \| `Phoneme` | 95.18 | 94.99 | 95.06 | **95.19** | — | 91.18 | — |
| Trees (31 leaves) \| `Mammography` (2.3% pos) | 94.20 | 93.40 | **95.53** | 92.33 | 93.41 | 91.54 | 94.08 |

## Key Findings

1. **Geometric misspecification largely disappears in HGBDT.** Because 31-leaf trees are universal nonlinear approximators, `logloss` already handles `het_qda_imbal` ($89.82\%$) and `high_lev_subpop` ($92.31\%$), so pairwise AUC losses (`pair_log`, `smooth_auc`) only tie `logloss` within $\pm 0.2$ pp there.
2. **Where direct ROC-AUC beats `logloss` in HGBDT:**
   - **Extreme class imbalance ($\pi = 2\%$) with deep trees (`trees_31 | extreme_imbal_quad`):** `smooth_auc` ($98.58\%$, **$+0.57$ pp**), `brier_sig` ($+0.44$ pp), `logloss_bal` ($+0.41$ pp), and `pair_log` ($+0.31$ pp) all beat standard `logloss` ($98.01\%$).
   - **Moderate-to-high-capacity trees on noisy/imbalanced tabular data:** `pair_log` beats `logloss` by **$+0.56$ pp** on `shallow_4 | PC1` and **$+0.86$ pp** on `trees_31 | German Credit`.
3. **The surprise winner for high-capacity HGBDT is bounded `brier_sig` ($O(n)$).** At `max_leaf_nodes=31`, `brier_sig` (with positive Gauss-Newton diagonal Hessian $2[p_i(1-p_i)]^2$) beats `logloss` on **5 of 6 real datasets** — including **$+1.45$ pp** on `German Credit`, **$+1.33$ pp** on `Mammography`, and **$+0.50$ pp** on `Pima Diabetes` — and beats `logloss` by **$+1.10$ pp** on `stumps_d1 | label_flip_t3_25pct`. Because `brier_sig` is bounded, deep trees cannot waste splits memorizing confident mislabeled points, while still receiving exact per-sample second-order curvature in $O(n)$ time.
4. **Why Blondel's `SoftRank-L2` underperforms in HGBDT (unlike in linear models):** `SoftRank-L2` is piecewise linear in $s$ (zero exact Hessian almost everywhere), so `TreeGrower` loses Newton leaf damping; furthermore, discrete tree leaf plateaus cause discontinuous PAV block merges and zero-gradient singleton blocks. Even after scaling $\varepsilon = 4\,\text{std}(s)$, `softrank_l2` trails `logloss` by $-0.3$ to $-18$ pp across regimes.

## Reproducibility

```bash
pixi run python experiments/exp06_hgb_roc_auc.py
```

Raw outputs: [`results.json`](results.json).
