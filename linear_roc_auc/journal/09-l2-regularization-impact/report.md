# Iteration 09 — Impact of $\ell_2$ Regularization on Direct Linear ROC-AUC Optimization

## Motivation

In Iterations 01–04, every linear method was evaluated with $\ell_2$ regularization $\alpha$ selected by inner cross-validation over $[10^{-4}, 10^2]$. This iteration isolates the effect of **$\ell_2$ regularization itself** on the comparison between direct ROC-AUC optimizers (`pair_sq`, `pair_sqhinge`, Blondel `softrank_l2`, `smooth_auc`) and strictly proper scoring rules (`logreg`, `logreg_bal`, `brier_sig_bal`, `brier_lin`):

1. **Untuned vs. fixed vs. CV-tuned $\ell_2$:** How much of the apparent advantage of direct ROC-AUC over `logreg` is an artifact of under-regularized `logreg`, and which gaps survive full $\ell_2$ tuning?
2. **Scale and curvature mismatch:** Why does a single fixed $\alpha$ favor different losses, and what happens to the weight norm $\|w(\alpha)\|_2$ and direction $w(\alpha)/\|w(\alpha)\|_2$ across $\alpha \in [10^{-5}, 10^3]$?
3. **High-dimensional ($d \gtrsim n_1$) & CV-selection noise:** Does tuning $\ell_2$ rescue non-convex direct ROC-AUC in small-$n$/high-$d$ regimes, and how does tuning `logreg` by `auc` compare to tuning by `neg_logloss`?

## Setup

Every method minimizes $\mathcal{L}(X_{\text{std}} w, y) + \frac{\alpha}{2}\|w\|_2^2$ on standardized features using warm-started descending continuation (`fit_regularization_path`).

- **Part A (Synthetic paths):** 6 regimes (`well_spec_imbal`, `high_dim_imbal`, `het_qda_imbal`, `label_flip_t3`, `subpop_leverage`, `nonlinear_quad`) $\times$ 8 methods $\times$ 17 $\alpha$ values in $[10^{-5}, 10^3]$ across 10 seeds (evaluated on $n_{\text{test}} = 20{,}000$).
- **Part B (Real-world tabular):** All 9 datasets from Iteration 04 via $2 \times 5$-fold stratified CV (10 folds) over 13 $\alpha$ values in $[10^{-5}, 10^3]$, comparing weak $\ell_2$ ($\alpha = 10^{-4}$), fixed moderate $\ell_2$ ($\alpha = 10^{-1}$), and 3-fold inner CV-tuned $\ell_2$ (plus `neg_logloss` CV for `logreg`).
- **Part C (High-$d$ sweep):** Well-specified logistic ($n=400, \pi=10\%, n_1 \approx 40$) across $d \in \{5, 15, 30, 60, 100\}$ (8 seeds).

---

## Part A: Synthetic $\ell_2$ Regularization Paths

![Synthetic L2 regularization paths](l2_synthetic_paths.svg)

| Scenario | `logreg` (weak $\to$ CV) | `logreg_bal` (weak $\to$ CV) | `brier_lin` (weak $\to$ CV) | `pair_sq` (weak $\to$ CV) | `pair_sqhinge` (weak $\to$ CV) | `softrank_l2` (weak $\to$ CV) | `smooth_auc` (weak $\to$ CV) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Well-spec imbal (5%, $d=10$) | `82.43` $\to$ `82.41` | `82.25` $\to$ `82.22` | `82.42` $\to$ `82.41` | `82.38` $\to$ `82.35` | `82.29` $\to$ `82.27` | `82.33` $\to$ `82.18` | `82.30` $\to$ `82.28` |
| High-dim ($n=400, d=60$) | `72.54` $\to$ `71.78` | `71.29` $\to$ `69.39` | `73.40` $\to$ **`73.17`** | `72.37` $\to$ `71.57` | `71.82` $\to$ `71.28` | `71.42` $\to$ `68.53` | `70.77` $\to$ `70.75` |
| Het. QDA (10%, $d=10$) | `79.06` $\to$ `79.06` | `81.55` $\to$ **`81.53`** | `76.56` $\to$ `76.51` | `81.52` $\to$ `81.48` | `81.53` $\to$ `81.52` | `81.42` $\to$ `81.45` | `81.41` $\to$ `81.38` |
| 20% flips + $t_3$ ($d=10$) | `73.15` $\to$ `73.15` | `73.15` $\to$ `73.15` | `72.99` $\to$ `72.99` | `72.97` $\to$ `72.98` | `73.03` $\to$ `73.03` | `73.53` $\to$ `73.54` | `73.61` $\to$ **`73.61`** |
| High-leverage minority (12%) | `65.58` $\to$ `65.58` | `65.58` $\to$ `65.57` | `65.60` $\to$ `65.59` | `65.60` $\to$ `65.57` | `65.59` $\to$ `65.56` | `68.17` $\to$ **`67.60`** | `66.56` $\to$ `66.53` |
| Nonlinear quadratic (20%) | `78.35` $\to$ `78.34` | `78.72` $\to$ **`78.69`** | `77.83` $\to$ `77.76` | `78.71` $\to$ `78.63` | `78.72` $\to$ **`78.69`** | `78.55` $\to$ `78.51` | `78.63` $\to$ `78.56` |

### Key Mechanism Findings

1. **Universal centroid limit ($\alpha \to \infty$):** At $\alpha = 10^3$, the cosine similarity between $w(\alpha)$ and the class-mean difference $\mu_1 - \mu_0$ is **`1.000`** for all 8 methods across all 6 regimes. Strong $\ell_2$ regularization erases all differences between losses.
2. **Dual role of $\alpha$ in bounded rank losses:** For `smooth_auc` ($\sigma(s_i - s_j)$) and `softrank_l2` ($\varepsilon = 1$), $\alpha$ simultaneously shrinks the direction and reduces $\|w\|_2$, which acts as an **inverse temperature / smoothing bandwidth**. As a result, a fixed $\alpha = 10^{-1}$ collapses `smooth_auc` on `het_qda_imbal` (`81.41%` $\to$ `71.64%`) and `subpop_leverage` (`66.56%` $\to$ `63.82%`), whereas quadratic losses (`pair_sq`, `pair_sqhinge`, `brier_lin`) have $O(1)$ curvature and prefer $10\text{--}100\times$ larger $\alpha$.
3. **Structural advantages survive $\ell_2$ tuning:** Tuning $\ell_2$ does not close the genuine misspecification gaps: `het_qda_imbal` (`+2.46 pp` for `pair_sqhinge`/`logreg_bal` vs `logreg`), `label_flip_t3` (`+0.46 pp` for `smooth_auc`/`brier_sig_bal`), and `subpop_leverage` (`+2.02 pp` for `softrank_l2`).

![Weight norm and high-d sweep](l2_norm_and_centroid.svg)

---

## Part B: Real-World Tabular Benchmarks (9 Datasets)

![Real-world untuned vs tuned L2](l2_real_untuned_vs_tuned.svg)

### Mean ROC-AUC (%) and $\Delta$ vs. `logreg` across all 9 Real Datasets

| Method | Weak $\ell_2$ ($\alpha=10^{-4}$) | $\Delta$ vs. `logreg` | Fixed $\ell_2$ ($\alpha=10^{-1}$) | $\Delta$ vs. `logreg` | CV-tuned $\ell_2$ | $\Delta$ vs. `logreg` | Gain (CV $-$ Weak) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `logreg` | `85.60` | `+0.00` | `86.04` | `+0.00` | `86.46` | `+0.00` | **`+0.86`** |
| `logreg_bal` | `85.92` | `+0.31` | `86.46` | `+0.42` | **`86.64`** | **`+0.18`** | `+0.73` |
| `brier_sig_bal` | `85.59` | `-0.01` | `86.21` | `+0.17` | `86.54` | `+0.08` | **`+0.95`** |
| `brier_lin` | `85.69` | `+0.09` | `86.10` | `+0.06` | `86.04` | `-0.43` | `+0.34` |
| `pair_sq` | `86.13` | `+0.52` | `86.38` | `+0.34` | `86.33` | `-0.13` | `+0.20` |
| `pair_sqhinge` | `85.80` | `+0.20` | **`86.77`** | **`+0.73`** | `86.60` | `+0.14` | `+0.80` |
| `softrank_l2` | **`86.22`** | **`+0.61`** | `86.56` | `+0.53` | `86.52` | `+0.06` | `+0.30` |
| `smooth_auc` | `86.19` | `+0.59` | `85.99` | `-0.05` | `86.61` | `+0.15` | `+0.42` |

### Key Real-World Takeaways

1. **Tuning $\ell_2$ cuts the mean direct-AUC advantage over `logreg` by $\sim 4\times$:**
   - Under weak $\ell_2$ ($\alpha = 10^{-4}$), `logreg` suffers quasi-separation / MLE norm blow-up on collinear or higher-$d/n$ datasets (`Ionosphere`: `86.36%`, `PC1`: `79.09%`, `Breast Cancer`: `98.94%`, `German Credit`: `77.76%`), making `softrank_l2` (`+0.61 pp`) and `smooth_auc` (`+0.59 pp`) appear dramatically better.
   - Once $\ell_2$ is CV-tuned, `logreg` gains **`+0.86 pp`** on average (`+3.77 pp` on `Ionosphere`, `+2.52 pp` on `PC1`, `+0.77 pp` on `German Credit`, `+0.55 pp` on `Breast Cancer`), shrinking `softrank_l2`'s mean margin from `+0.61 pp` to **`+0.06 pp`** and `smooth_auc`'s from `+0.59 pp` to **`+0.15 pp`**, while `logreg_bal` (`86.64%`) takes #1 overall.
2. **Where direct ROC-AUC still wins after $\ell_2$ tuning:**
   - `Mammography` ($2.3\%$ pos): `pair_sq` (`92.89%`) and `softrank_l2` (`92.69%`) beat CV-tuned `logreg` (`91.62%`) by `+1.07` to `+1.27 pp`.
   - `Spambase` (heavy-tailed): `smooth_auc` (`97.23%`) and `softrank_l2` (`97.19%`) still beat `logreg` (`97.08%`).
   - `Phoneme` (nonlinear): `softrank_l2` and `smooth_auc` (`81.39%`) still beat `logreg` (`81.29%`).
3. **Tuning `logreg` by `auc` vs. `neg_logloss`:** Across the 9 real datasets, `neg_logloss` CV is nearly identical to `auc` CV (e.g. `Ionosphere` `90.66%` vs `90.14%`, `Mammography` `91.99%` vs `91.62%`, `PC1` `81.18%` vs `81.61%`), except in high-$d$ imbalanced settings (`high_dim_imbal`, $d=60, n_1=40$) where `neg_logloss` over-regularizes (`med_a = 0.21` vs `0.021`), dropping ROC-AUC by `-4.41 pp` (`71.78%` $\to$ `67.37%`).
4. **Grid-boundary check:** On 7 of 9 real datasets, `0%` of folds selected $\alpha > 100$, confirming Iteration 04's $[10^{-4}, 10^2]$ grid was unclipped; only `Phoneme` (`pair_sq`, `pair_sqhinge` 80% $>100$) and `Mammography` (`brier_lin` 30% $>100$) benefited from extending to $10^3$.

---

## Part C: High-Dimensional Sweep ($n=400, \pi=10\%, n_1 \approx 40$)

| $d$ | `logreg` (weak $\to$ CV) | `brier_lin` (weak $\to$ CV) | `pair_sq` (weak $\to$ CV) | `pair_sqhinge` (weak $\to$ CV) | `softrank_l2` (weak $\to$ CV) | `smooth_auc` (weak $\to$ CV) |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | `81.75` $\to$ `81.65` | `81.72` $\to$ `81.68` | `81.72` $\to$ `81.68` | `81.68` $\to$ `81.64` | `81.61` $\to$ `81.36` | `81.62` $\to$ `81.53` |
| 15 | `79.40` $\to$ `79.34` | `79.46` $\to$ `79.25` | `79.42` $\to$ `79.32` | `79.04` $\to$ `78.99` | `78.84` $\to$ `79.32` | `79.16` $\to$ `79.23` |
| 30 | `76.85` $\to$ `76.76` | `76.62` $\to$ `76.53` | `76.45` $\to$ `74.66` | `76.63` $\to$ `76.56` | `75.76` $\to$ `74.33` | `75.54` $\to$ `73.92` |
| 60 | `72.99` $\to$ `72.28` | `73.68` $\to$ **`73.37`** | `72.81` $\to$ `72.41` | `72.49` $\to$ `72.22` | `71.90` $\to$ `70.29` | `71.78` $\to$ `71.44` |
| 100 | `64.58` $\to$ `65.56` | `68.73` $\to$ **`67.74`** | `67.11` $\to$ `66.35` | `64.23` $\to$ `65.62` | `64.98` $\to$ `63.61` | `65.11` $\to$ `65.34` |

When $d \gtrsim n_1$, 3-fold CV ROC-AUC has only $\sim 13$ positive examples per validation fold, making $\alpha$ selection noisy — especially for `softrank_l2`, whose PAV step structure causes CV to over-regularize (`-1.37` to `-2.88 pp` vs. weak $\ell_2$). Closed-form quadratic estimators (`brier_lin`, `pair_sq`) remain the most reliable high-$d$ baselines.

## Bottom Line

**Tuning $\ell_2$ regularization is essential for a fair comparison and substantially changes the headline numbers on real data:** `logreg` benefits the most from $\ell_2$ tuning (`+0.86 pp` across 9 real datasets), reducing the mean direct-AUC advantage from `+0.6 pp` (untuned) to `+0.06–0.15 pp` (tuned) and putting `logreg_bal` in #1 overall (`86.64%`). However, $\ell_2$ tuning does **not** eliminate the genuine structural wins of direct ROC-AUC under heteroscedastic imbalance (`Het. QDA`, `Mammography`), heavy-tailed label noise (`label_flip_t3`, `Spambase`), or high-leverage minority misspecification (`subpop_leverage`).
