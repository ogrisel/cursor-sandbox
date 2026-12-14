# Iteration 08 — Influence of `class_weight` on Binary HGBDT Trained with Squared Error (Identity Link vs. Logit Link)

## Motivation & Mathematical Mechanism

When training a binary Histogram-Based Gradient Boosting classifier with **squared error** (Brier score), the choice of **link function** fundamentally changes how `class_weight` interacts with `TreeGrower`'s split gain $\frac{G_L^2}{H_L + \lambda}$:

| Objective | Loss $L(s_i, y_i)$ | Gradient $g_i$ | Diagonal Hessian $h_i$ | Initial score $s_0$ | Effect of `class_weight="balanced"` ($\gamma=1$) |
| --- | --- | --- | --- | --- | --- |
| `logloss` (logit) | $-w_i[y_i\log p_i + (1-y_i)\log(1-p_i)]$ | $w_i(p_i - y_i)$ | $w_i p_i(1-p_i)$ | $\log\frac{\pi_w}{1-\pi_w}$ | Shifts $s_0 \to 0$; increases $h_i$ from $\approx\pi$ to $0.25 w_i$ |
| `brier_id` (identity) | $\frac{1}{2} w_i (s_i - y_i)^2$ | $w_i(s_i - y_i)$ | $w_i$ (constant!) | $\pi_w$ | Stretches Bayes target $s^*(x)=\frac{r p(x)}{r p(x)+1-p(x)}$ from $[0,\pi]$ to $[0,0.5]$; no tail saturation |
| `brier_sig` (logit) | $w_i (\sigma(s_i) - y_i)^2$ | $2 w_i(p_i - y_i)p_i(1-p_i)$ | $2 w_i[p_i(1-p_i)]^2$ (Gauss-Newton) | $\log\frac{\pi_w}{1-\pi_w}$ | Shifts $s_0 \to 0$; **rescues $h_i$ from $\sim 10^{-3}$ to $0.125 w_i$** ($\sim 100\times\text{--}1000\times$ larger!) while staying bounded |

All three objectives are evaluated using the exact same scikit-learn `_BinMapper` + `TreeGrower` engine (`src/hgb_auc.py::CustomObjectiveHGBClassifier`), tuning `(l2_regularization, n_trees)` on an internal 20% stratified validation split for ROC-AUC.

---

## Part A: Synthetic Regimes × Continuous $\gamma$ Sweep (5 Seeds)

![Synthetic HGBDT squared-error class_weight curves](hgb_se_synthetic_curves.svg)

| Capacity \| Regime | `logloss` unw → bal ($\Delta$) | `brier_id` unw → bal ($\Delta$) | `brier_sig` unw → bal ($\Delta$) |
| --- | ---: | ---: | ---: |
| Shallow (4) \| `well_spec_pi05` ($\pi=5\%$) | 77.73 → 77.19 (-0.54) | 75.41 → 76.69 (**+1.27**) | 76.81 → 76.46 (-0.36) |
| Shallow (4) \| `het_qda_pi05` ($\pi=5\%$) | 89.34 → 88.51 (-0.82) | 88.35 → 90.16 (**+1.81**) | 87.82 → 89.11 (**+1.29**) |
| Shallow (4) \| `quad_imbal_pi02` ($\pi=2\%$) | 98.31 → 98.19 (-0.12) | 97.92 → 98.41 (**+0.48**) | 98.56 → 98.24 (-0.31) |
| Shallow (4) \| `label_flip_t3_imbal` ($\pi=10\%$) | 68.08 → 67.93 (-0.16) | 67.78 → 67.79 (+0.01) | 68.32 → 68.17 (-0.15) |
| Deep (31) \| `well_spec_pi05` ($\pi=5\%$) | 75.49 → 74.56 (-0.93) | 71.48 → 70.55 (-0.93) | 72.94 → 73.44 (**+0.50**) |
| Deep (31) \| `het_qda_pi05` ($\pi=5\%$) | 88.32 → 88.78 (+0.46) | 88.62 → 87.59 (-1.02) | 87.55 → 88.51 (**+0.96**) |
| Deep (31) \| `quad_imbal_pi02` ($\pi=2\%$) | 97.97 → 98.14 (+0.17) | 96.57 → 97.71 (**+1.14**) | 98.16 → 98.14 (-0.02) |
| Deep (31) \| `label_flip_t3_imbal` ($\pi=10\%$) | 67.33 → 66.93 (-0.41) | 67.29 → 66.85 (-0.44) | 67.41 → 67.10 (-0.31) |

---

## Part B: Real-World Imbalanced Tabular Datasets (8 OpenML Datasets, 5-Fold CV)

![Real-world HGBDT squared-error class_weight heatmap](hgb_se_real_heatmap.svg)

### Aggregate Summary across 8 Imbalanced OpenML Datasets ($\pi \in [2.3\%, 30.0\%]$)

| Capacity | Objective | Unweighted Mean AUC | $\gamma=0.5$ Mean ($\Delta$, W/L) | `balanced` $\gamma=1.0$ Mean ($\Delta$, W/L) |
| --- | --- | ---: | ---: | ---: |
| **Shallow (4 leaves)** | `logloss` | **87.32%** | 87.40% (+0.09, 5W/3L) | 87.39% (+0.07, 4W/2L) |
| **Shallow (4 leaves)** | `brier_id` (identity) | 86.58% | 87.25% (**+0.68**, 4W/3L) | 87.28% (**+0.70**, 4W/4L) |
| **Shallow (4 leaves)** | `brier_sig` (logit) | 87.05% | 87.04% (-0.00, 3W/4L) | 87.32% (**+0.27**, **4W/1L**) |
| **Deep (31 leaves)** | `logloss` | **87.82%** | 87.74% (-0.07, 3W/4L) | 87.74% (-0.07, 2W/3L) |
| **Deep (31 leaves)** | `brier_id` (identity) | 86.78% | 86.44% (-0.34, 2W/6L) | 86.67% (-0.11, 3W/5L) |
| **Deep (31 leaves)** | `brier_sig` (logit) | 87.71% | 87.63% (-0.09, 3W/4L) | 87.62% (-0.09, 3W/3L) |

---

## Part C: Hessian-Scale Interaction with `l2_regularization`

![HGBDT squared-error L2 regularization ablation](hgb_se_l2_ablation.svg)

| Dataset | Objective | `L2=0.0` unw → bal ($\Delta$) | `L2=0.1` unw → bal ($\Delta$) | `L2=1.0` unw → bal ($\Delta$) | `L2=10.0` unw → bal ($\Delta$) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Mammography` (2.3%) | `logloss` | 94.25 → 92.09 (-2.15) | 94.59 → 92.62 (-1.97) | 94.20 → 93.40 (-0.80) | 95.73 → 94.53 (-1.21) |
| `Mammography` (2.3%) | `brier_id` | 92.85 → 92.90 (+0.05) | 92.97 → 92.92 (-0.06) | 92.01 → 92.75 (+0.74) | 93.40 → 93.48 (+0.08) |
| `Mammography` (2.3%) | `brier_sig` | 94.57 → 93.41 (-1.17) | 95.06 → 94.18 (-0.88) | 95.39 → 94.50 (-0.88) | 94.74 → 94.97 (**+0.23**) |
| `PC1` (6.9%) | `logloss` | 85.28 → 82.93 (-2.35) | 84.38 → 83.10 (-1.29) | 85.14 → 83.74 (-1.41) | 85.66 → 85.83 (+0.17) |
| `PC1` (6.9%) | `brier_id` | 82.98 → 82.17 (-0.81) | 82.69 → 80.55 (-2.15) | 83.64 → 81.25 (-2.39) | 82.45 → 84.68 (**+2.24**) |
| `PC1` (6.9%) | `brier_sig` | 83.68 → 82.03 (-1.65) | 84.07 → 83.45 (-0.62) | 85.45 → 84.10 (-1.35) | 83.74 → 85.35 (**+1.62**) |

## Key Takeaways

1. **Identity-link squared error (`brier_id`) is severely handicapped without `class_weight` on imbalanced data, and `class_weight="balanced"` rescues it for shallow trees — but not deep trees:**
   - Unweighted `brier_id` trails `logloss` by `-0.74 pp` (shallow) and `-1.04 pp` (deep) because predicting raw probabilities compresses rare-class separation into $[0, \pi]$.
   - For **shallow trees (4 leaves)**, `class_weight="balanced"` lifts `brier_id` by **`+0.70 pp`** on average (`+3.16 pp` on `PC1`, `+1.83 pp` on `Mammography`, `+1.81 pp` on `het_qda_pi05`), nearly matching `logloss`.
   - For **deep trees (31 leaves)**, `brier_id` still lags `logloss` by `-1.15 pp` even with `class_weight="balanced"` (`-0.11 pp` mean delta).
2. **Logit-link squared error (`brier_sig`) is already competitive unweighted, and gains cleanly from `class_weight="balanced"` on shallow trees (`4W/1L`, `+0.27 pp`) and under strong L2 regularization:**
   - Because the logit link stretches low probabilities onto $(-\infty, 0)$, unweighted `brier_sig` nearly ties `logloss` (`87.71%` vs `87.82%` deep).
   - For **shallow trees**, `balanced` restores $h_i = 2 w_i[p(1-p)]^2$ in the overlap region, lifting `brier_sig` to `87.32%` (`+0.80 pp` on `Sick`, `+0.88 pp` on `Blood Transfusion`, `+0.61 pp` on `PC1`, `+1.29 pp` on `het_qda_pi05`).
   - For **deep trees**, `balanced` helps when `l2_regularization` is large (`L2=10`: `+0.23 pp` on `Mammography`, `+1.62 pp` on `PC1`) because unweighted `brier_sig` has $\sim 100\text{--}1000\times$ smaller tail Hessians, but hurts at `L2=0` (`-1.17` to `-1.65 pp`) due to positive memorization.
3. **Bottom line:** If you train binary HGBDT with squared error, **prefer the logit link (`brier_sig`) over the identity link (`brier_id`)**. Use `class_weight="balanced"` for **shallow** `brier_id` or `brier_sig` trees on imbalanced data; for **deep** trees, keep `brier_sig` unweighted with modest `l2_regularization` (around `0.1–1.0`) rather than setting `class_weight="balanced"`.

## Reproducibility

```bash
PYTHONWARNINGS=ignore pixi run python experiments/exp08_hgb_squared_error_cw.py
```

Raw outputs: [`results.json`](results.json).
