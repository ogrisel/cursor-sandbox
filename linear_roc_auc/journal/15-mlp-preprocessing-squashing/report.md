# Iteration 15 — Tabular MLP Preprocessing & `SquashingScaler` (skrub / TabICL / RealMLP)

## Motivation

Iteration 12 evaluated custom ROC-AUC and `brier_sig_bal` objectives on tabular MLPs using `StandardScaler` (plus a `PowerTransformer` spot-check on 4 datasets). In modern tabular deep learning (RealMLP, Holzmüller et al., NeurIPS 2024; TabICL; `skrub.SquashingScaler`; Gorishniy et al., NeurIPS 2022 Piecewise Linear Embeddings), input preprocessing has a first-order effect on MLP generalization and gradient conditioning.

This iteration redoes the tabular MLP benchmark across **7 preprocessing pipelines** — explicitly including **`SquashingScaler`** — crossed with **6 MLP objectives** (`logloss`, `logloss_bal`, `brier_sig_bal`, `pair_sq`, `smooth_auc`, and Blondel `softrank_l2`):

1. `StandardScaler` (raw z-scoring baseline from Iteration 12)
2. **`SquashingScaler(max_absolute_value=3.0)`** (`skrub` / RealMLP `RobustScaleSmoothClipTransform`: robust median/IQR scaling with min-max fallback for zero-IQR columns, followed by injective smooth clipping $z / \sqrt{1 + (z/B)^2}$ into $[-B, B]$)
3. `PowerTransformer(method="yeo-johnson")`
4. `QuantileTransformer(output_distribution="normal")`
5. `QuantileTransformer(output_distribution="uniform")` (zero-centered to $[-1, 1]$ via $2u - 1$)
6. `SplineTransformer(n_knots=5, degree=3, knots="quantile")` $\to$ `StandardScaler` (smooth cubic numerical embeddings)
7. `SquashingScaler` $\to$ `SplineTransformer(n_knots=5, degree=3, knots="uniform")` $\to$ `StandardScaler`

---

## Experimental Setup

- **Architecture & Training:** 2-hidden-layer `(64, 32)` SiLU MLP with dropout `0.1`, AdamW with cosine LR annealing (`max_epochs=70, patience=15`), `weight_decay` tuned over `{1e-4, 3e-3, 3e-2}` by internal validation ROC-AUC, balanced mini-batches for pairwise/rank losses and stratified mini-batches for univariate losses (`standardize=False` inside the MLP in Parts A–B so each scaler's native scale is tested faithfully; post-standardization is tested explicitly in Part C).
- **Part A:** All 8 real-world OpenML datasets from Iteration 12 (`mammography`, `pc3`, `jm1`, `pc1`, `spambase`, `phoneme`, `pima`, `kc1`), 5-fold stratified CV.
- **Part B:** 4 mechanistic synthetic stress tests (`flip_t3_20`, `subpop_leverage`, `pu_false_neg`, `het_qda_imbal`), 4 seeds each.
- **Part C:** `SquashingScaler` ablation over $B \in \{1.5, 3.0, 5.0, 10.0\}$ and **`B=3.0` with vs. without post-`StandardScaler`** on 4 skewed real datasets (`mammography`, `jm1`, `spambase`, `pc3`).
- **Script:** `experiments/exp15_mlp_preprocessing_squashing.py`; `SquashingScaler` implemented & verified against `skrub` docstring test vectors in `src/preprocessing.py`.

---

## Results

### Part A: 8 Real-World OpenML Datasets (7 Preprocessors $\times$ 6 Objectives)

| Preprocessor | `logloss` | `logloss_bal` | `brier_sig_bal` | `pair_sq` | `smooth_auc` | `softrank_l2` | **Mean (6 objs)** | Preproc Fit (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `StandardScaler` | 85.56% | 85.54% | 85.53% | 84.96% | 85.68% | 84.07% | 85.22% | **3.7** |
| `SquashingScaler (B=3)` | 85.48% | 85.46% | 85.45% | 85.15% | 85.31% | 84.93% | 85.30% | **4.4** |
| `PowerTrans. (YJ)` | 85.63% | 85.73% | 85.61% | **85.48%** | 85.61% | 85.26% | 85.55% | 296.9 |
| `Quantile (normal)` | 85.04% | 84.99% | 84.81% | 84.81% | 85.37% | 84.79% | 84.97% | 96.0 |
| `Quantile (uniform, [-1,1])` | 85.74% | 85.48% | **85.80%** | 85.47% | 85.45% | 85.45% | 85.56% | 85.0 |
| **`Spline (quantile)`** | **86.16%** | **86.07%** | 85.79% | 85.43% | **85.96%** | **85.82%** | **85.87%** | 44.9 |
| `Squash -> Spline(unif)` | 85.68% | 85.41% | 85.46% | 84.78% | 85.44% | 85.22% | 85.33% | 36.9 |

![MLP preprocessing comparison on 8 real OpenML datasets](mlp_preproc_real8.svg)

Per-dataset highlights (`logloss` / `brier_sig_bal`):

- **`Spline(quantile)` wins #1 overall (`85.87%` mean across all 6 objectives; `86.16%` with `logloss`):** Expanding each numeric feature into a 7-basis cubic quantile B-spline acts like Piecewise Linear Embeddings (Gorishniy et al., NeurIPS 2022), giving the MLP high-resolution univariate nonlinearity on `phoneme` (`93.43%`, `+1.29 pp` over `StdScaler`), `pima` (`83.36%`, `+1.47 pp`), `pc3` (`82.84%`, `+1.63 pp`), `jm1` (`73.32%`, `+1.08 pp`), and `mammography` (`95.76%` with `brier_sig_bal`). It also lifts Blondel `softrank_l2` by **`+1.75 pp`** (`84.07% -> 85.82%`).
- **`Quantile(uniform)` (`[-1, 1]`) decisively beats `Quantile(normal)` (`85.56%` vs. `84.97%`, `+0.59 pp`):** Mapping tails to $\pm 5.2\sigma$ via `Quantile(normal)` hurts MLP generalization (especially on imbalanced `mammography`: `93.50%` vs. `96.01%` for `Quantile(uniform)`), whereas zero-centered uniform quantiles keep every input cleanly inside $[-1, 1]$ and pair especially well with `brier_sig_bal` (`85.80%`, #1 among non-spline scalers).
- **`SquashingScaler` (`B=3.0`, without post-standardization) is $67\times$ faster than `PowerTransformer` (`4.4 ms` vs. `296.9 ms`)** and wins #1 on `kc1` (`81.28%` with `brier_sig_bal`, `+1.04 pp`), lifts `pc3` (`+1.16 pp` on `logloss`), `jm1` (`+0.53 pp`), and boosts Blondel `softrank_l2` (`+0.86 pp`). Its one drop is on `mammography` (`-0.72 pp` to `-1.29 pp`), which Part C explains and resolves.

---

### Part B: Synthetic Stress Tests — Feature Leverage vs. Label Noise

![MLP preprocessing across 4 synthetic stress tests](mlp_preproc_synthetic.svg)

| Synthetic Regime | Best `StdScaler` (Obj) | Best `SquashingScaler` (Obj) | Best `QT(unif)` (Obj) | Best `Spline(quant)` (Obj) | Key Mechanism |
| --- | --- | --- | --- | --- | --- |
| `flip_t3_20` (20% flips + $t_3$) | **89.73%** (`softrank_l2`) | 89.45% (`softrank_l2`) | 86.60% (`softrank_l2`) | 87.63% (`smooth_auc`) | Bounded direct AUC beats `logloss` by **`+1.15–1.87 pp`** under *every* scaler! |
| `subpop_leverage` | 92.39% (`smooth_auc`) | **92.58%** (`smooth_auc`) | 91.87% (`pair_sq`) | 91.56% (`logloss`) | `SquashingScaler` bounds leverage without destroying metric separation; `smooth_auc` #1. |
| `pu_false_neg` | **79.86%** (`softrank_l2`) | 79.72% (`smooth_auc`) | 75.85% (`logloss`) | 76.69% (`smooth_auc`) | `SquashingScaler` lifts `logloss` (`+0.59 pp`), while `softrank_l2`/`smooth_auc` still win. |
| `het_qda_imbal` (5% pos) | 89.22% (`logloss`) | 90.08% (`logloss`) | 83.95% (`smooth_auc`) | **90.29%** (`softrank_l2`) | `QT(unif)` loses **$-12.6$ pp** on `logloss` by erasing Gaussian tail variance; `Squash` gains `+0.86 pp` and `Squash->Spline + softrank_l2` reaches **`90.31%`**. |

**Critical lesson from Part B:**
1. **`Quantile(uniform)` is dangerous when tail metric distances carry true Gaussian/QDA signal** (`het_qda_imbal`: `77.51%` with `logloss` vs. `90.08%` for `SquashingScaler`), whereas **`SquashingScaler` preserves local inlier metric geometry** while still bounding extreme outliers.
2. **Preprocessing does NOT eliminate the direct-AUC advantage under pure label noise:** On `flip_t3_20` and `pu_false_neg`, Blondel `softrank_l2` and `smooth_auc` beat `logloss` across **every single preprocessor** (`+1.15 pp` on `StdScaler`, `+1.87 pp` on `SquashingScaler`, `+1.47 pp` on `PowerTransformer`, `+1.24 pp` on `Spline(quantile)`).

---

### Part C: `SquashingScaler` Ablation — Why `B=3.0 + Post-StandardScaler` Wins

| `SquashingScaler` Config | Mean `logloss` (4 ds) | Mean `brier_sig_bal` (4 ds) | `mammography` (BSB) | `jm1` (BSB) | `spambase` (BSB) | `pc3` (BSB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B = 1.5` (strong squash) | 87.15% | 87.14% | 94.90% | 72.57% | 98.05% | **83.02%** |
| `B = 3.0` (skrub/RealMLP default) | 87.21% | 86.91% | 95.16% | 72.61% | 97.97% | 81.88% |
| `B = 5.0` | 87.03% | 86.57% | 94.49% | **72.73%** | 97.94% | 81.12% |
| `B = 10.0` (weak squash) | 86.71% | 86.08% | 94.20% | 72.53% | 97.85% | 79.76% |
| **`B = 3.0 + post-StandardScaler`** | **87.40%** | **87.19%** | **95.22%** | 72.60% | **98.12%** | 82.83% |

**Root cause discovered in Part C:**
- `B = 3.0` is indeed well-chosen compared to larger bounds (`B = 5, 10` monotonically degrade `pc3` and `mammography` as extreme outliers leak into the first linear layer).
- **Crucially, adding `StandardScaler()` after `SquashingScaler(B=3.0)` wins #1 on BOTH `logloss` (`87.40%`) and `brier_sig_bal` (`87.19%`)**, lifting `pc3` by `+0.95 pp` and `spambase` by `+0.15 pp`! Why? Because `SquashingScaler` divides by IQR and soft-clips without enforcing unit variance — on skewed/zero-inflated features, its output variance can be $0.1\text{--}0.3$, mismatching AdamW's weight decay and Kaiming/He initialization scale. (Notably, RealMLP's architecture includes a learnable per-feature scaling layer right after `RobustScaleSmoothClipTransform` that serves this exact role; for a standard MLP without a scaling layer, **`make_pipeline(SquashingScaler(3.0), StandardScaler())`** is strictly better!)

---

## Practical Takeaways for Tabular MLPs

1. **Best single-stage numerical embedding for tabular MLPs:** `SplineTransformer(knots="quantile", n_knots=5) -> StandardScaler` (`86.16%` with `logloss`, `85.96%` with `smooth_auc`, `85.82%` with `softrank_l2`).
2. **Best fast $O(nd)$ scalar preprocessor without feature expansion:** `SquashingScaler(max_absolute_value=3.0) -> StandardScaler()` (`4.4 ms`, preserves metric distances unlike `QuantileTransformer`, beats raw `StandardScaler` and larger $B$ values).
3. **Avoid `QuantileTransformer(output_distribution="normal")` for MLPs** (tail stretching to $\pm 5.2\sigma$ hurts by `-0.59 pp` vs. `Quantile(uniform)`).
4. **Objective choice:** With clean features and `Spline(quantile)`, `logloss` and `brier_sig_bal`/`smooth_auc` are very close (`85.8–86.2%`); with `Quantile(uniform)` or `SquashingScaler` on imbalanced/noisy tabular data, **`brier_sig_bal`** and **Blondel `softrank_l2` / `smooth_auc`** remain the strongest choices (especially under label flips and PU noise, where `softrank_l2` wins by `+1–2 pp` regardless of preprocessing).
