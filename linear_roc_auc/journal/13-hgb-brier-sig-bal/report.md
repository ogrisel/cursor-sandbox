# Iteration 13 — Does `brier_sig_bal` Also Benefit Histogram-Based Gradient Boosting (HGBDT)?

## Motivation

`brier_sig_bal` ranked **#1 overall** across 16 real-world datasets for raw linear models (Iteration 10) and **#1 overall** across 8 real-world datasets for MLPs (Iteration 12). Iteration 08 already evaluated `brier_sig` with `class_weight` on clean/imbalanced HGBDT; here we test whether `brier_sig_bal` provides a broader advantage in HGBDT under:
- **Part A:** Label-noise, PU false-negative, and MNAR regimes (`het_qda_5pct`, `label_flip_t3`, `pu_false_neg`, `mnar_tail_noise`, `messy_cocktail`),
- **Part B:** 8 real-world OpenML datasets with a **Hessian-matched L2 grid** (`l2_regularization` $\in \{0.1, 1, 5, 20, 50\}$, because balancing `brier_sig` shifts $s_0 \to 0$ and increases its Gauss-Newton Hessian $2 w_i[p(1-p)]^2$ by $100\text{--}1000\times$),
- **Part C:** Late-tree label-noise memorization dynamics (`200` trees, `31` leaves, `L2 = 1.0`, no early stopping).

![HGBDT brier_sig_bal summary](hgb_brier_sig_bal_summary.svg)

---

## Part A: Synthetic Label-Noise / PU / MNAR Regimes (6 Seeds)

| Capacity \| Regime | `logloss` | `logloss_bal` | `brier_sig` | `brier_sig_bal` |
| --- | ---: | ---: | ---: | ---: |
| Shallow `(4)` \| `het_qda_5pct` | `89.44` | `88.88` | **`90.23`** | `89.08` |
| Shallow `(4)` \| `label_flip_t3` | `69.67` | `69.93` | **`70.07`** | `69.96` |
| Shallow `(4)` \| `pu_false_neg` | `75.81` | **`76.09`** | `74.91` | `76.02` |
| Shallow `(4)` \| `mnar_tail_noise` | `71.99` | `72.22` | `71.67` | **`72.37`** |
| Shallow `(4)` \| `messy_cocktail` | `98.08` | `97.96` | `97.59` | **`98.12`** |
| **Mean — Shallow `(4)`** | `81.00` | `81.02` | `80.89` | **`81.11`** |
| Deep `(31)` \| `het_qda_5pct` | `88.60` | **`89.00`** | `88.49` | `87.56` |
| Deep `(31)` \| `label_flip_t3` | `68.04` | `68.03` | `68.17` | **`68.36`** |
| Deep `(31)` \| `pu_false_neg` | **`74.36`** | `73.82` | `74.14` | `73.78` |
| Deep `(31)` \| `mnar_tail_noise` | `69.22` | **`70.05`** | **`70.05`** | `69.56` |
| Deep `(31)` \| `messy_cocktail` | `97.57` | `97.85` | `97.88` | **`98.12`** |
| **Mean — Deep `(31)`** | `79.56` | **`79.75`** | **`79.75`** | `79.47` |

---

## Part B: 8 Real-World OpenML Datasets (5-Fold CV, Hessian-Matched L2 $\in \{0.1, 1, 5, 20, 50\}$)

| Dataset | Shallow `(4)` `logloss` / `brier_sig` / `brier_sig_bal` | Deep `(31)` `logloss` | Deep `(31)` `logloss_bal` | Deep `(31)` `brier_sig` | Deep `(31)` `brier_sig_bal` (med. L2) |
| --- | --- | ---: | ---: | ---: | ---: |
| `mammography` (2.3%) | `94.97` / **`95.05`** / `94.99` | `94.48` | `95.02` | **`95.21`** | `94.47` (`L2=20`) |
| `wilt` (5.4%) | **`99.19`** / `99.13` / `99.16` | `98.73` | **`98.99`** | `98.62` | `98.93` (`L2=5`) |
| `ozone_8hr` (6.3%) | `91.48` / `91.50` / **`91.86`** | `92.06` | `92.42` | `92.06` | **`92.57`** (`L2=1`) |
| `pc1` (6.9%) | **`84.44`** / `82.71` / `83.72` | **`84.21`** | `84.19` | `84.17` | `83.40` (`L2=5`) |
| `pc3` (10.2%) | **`83.03`** / `81.93` / `81.95` | `81.38` | `81.65` | `81.87` | **`81.99`** (`L2=1`) |
| `jm1` (19.3%) | **`73.23`** / `72.95` / `73.21` | **`74.45`** | `74.41` | `73.73` | `74.00` (`L2=50`) |
| `credit_g` (30.0%) | `77.86` / **`78.07`** / `77.54` | `77.88` | **`77.90`** | `76.86` | `76.96` (`L2=1`) |
| `spambase` (39.4%) | `98.53` / **`98.61`** / `98.59` | **`98.81`** | `98.78` | `98.74` | `98.73` (`L2=0.1`) |
| **Mean (8 real datasets)** | **`87.84`** / `87.49` / `87.63` | `87.75` | **`87.92`** (`5W/2L`) | `87.66` | `87.63` (`3W/4L` vs `logloss`, `5W/2L` vs `brier_sig`) |

---

## Part C: Why `brier_sig_bal` Helps Linear & MLP Models Much More Than HGBDT

Three structural differences explain why `brier_sig_bal` wins #1 in raw linear and MLP models yet only ties or slightly trails `logloss` / `logloss_bal` in HGBDT:

1. **Quantile histogram binning (`_BinMapper`) already neutralizes heavy-tailed feature leverage:** A kurtosis-1004 outlier on `jm1` maps to bin `254` just like any upper-tail value, removing the $x_i g_i$ leverage explosion that hurts `logreg` and raw MLPs.
2. **Newton leaf updates undo `brier_sig`'s bounded-gradient advantage on mislabeled leaves:** For `brier_sig`, $g_i = 2 w_i (p_i - y_i) p_i(1-p_i)$ and the Gauss-Newton Hessian is $h_i = 2 w_i [p_i(1-p_i)]^2$. In first-order SGD/AdamW (MLPs), the extra $p_i(1-p_i)$ factor shrinks gradients on confident points. In HGBDT's second-order Newton step $w_{\text{leaf}} = -\frac{\sum g_i}{\sum h_i + \lambda}$, dividing $g_i$ by $h_i$ cancels one $p_i(1-p_i)$ factor and leaves $|g_i / h_i| = \frac{|p_i - y_i|}{p_i(1-p_i)}$, which **grows** on confident mislabeled leaves unless $\lambda$ is large!
   - Part C confirms this directly (200 trees, 31 leaves, `L2 = 1.0`, no early stopping):
     - `label_flip_t3`: `logloss` drops `-1.22 pp` (`68.05%` $\to$ `66.83%`), while `brier_sig` (`-1.61 pp`) and `brier_sig_bal` (`-1.64 pp`) actually memorize slightly **more**.
     - `pu_false_neg`: `logloss` drops `-1.00 pp`, while `brier_sig` (`-2.14 pp`) and `brier_sig_bal` (`-1.73 pp`) drop more.
3. **Hessian-matched L2 rescues `logloss_bal` even more than `brier_sig_bal`:** With `l2_regularization` tuned up to `50.0`, `brier_sig_bal` does beat unweighted `brier_sig` on 5/8 real datasets (`5W/2L`, choosing median `L2 = 20` on `mammography` and `L2 = 50` on `jm1`) and beats `logloss` on `pc3` (`+0.61 pp`), `ozone_8hr` (`+0.51 pp`), `wilt` (`+0.20 pp`), `messy_cocktail` (`+0.55 pp`), and `label_flip_t3` (`+0.32 pp`) — **yet `logloss_bal` (`87.92%`, `5W/2L` vs `logloss`) edges both out on average** without needing a custom non-standard Hessian!

## Bottom Line for HGBDT

**No — unlike in raw linear models and MLPs, `brier_sig_bal` is NOT a general-purpose upgrade over `logloss` / `logloss_bal` for HGBDT.** Because histogram binning already removes feature leverage and Newton leaf steps divide out `brier_sig`'s sigmoid damping, `brier_sig_bal` averages `-0.12` to `-0.22 pp` behind `logloss` across 8 real datasets (even with Hessian-matched L2 up to `50`). It only provides small situational gains for **shallow trees under label noise** (`+0.11 pp` synthetic mean, `+0.27 pp` over unweighted `brier_sig` in Iteration 08) and specific noisy/imbalanced datasets (`pc3`, `ozone_8hr`, `messy_cocktail`). For deep HGBDT on imbalanced tabular data, **standard `logloss` or `logloss_bal` paired with tuned `l2_regularization` (`1–50`) is simpler and stronger**.
