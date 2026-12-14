# Iteration 10 — Where Does Direct ROC-AUC Still Win After Full $\ell_2$ Tuning?

## Motivation

Iteration 09 showed that tuning $\ell_2$ regularization narrows the average real-world gap between direct ROC-AUC and `logreg` by $\sim 4\times$. This iteration systematically searches for **all settings where direct linear ROC-AUC maximization remains genuinely beneficial even after full $\ell_2$ tuning** — tested not only against CV-tuned `logreg`, but also against **every strong strictly proper baseline**: `logreg_bal`, jointly CV-tuned `(class_weight, alpha)` `logreg_cw_cv`, bounded class-balanced **`brier_sig_bal`**, and `brier_lin`.

We run three complementary investigations:
- **Part A (8 new mechanistic synthetic regimes):** PU / one-sided false negatives (`45%`), one-sided false positives (`15%`), heavy-tailed Student-$t_{1.5}$ latent risk on skewed $X$, dispersed $t_3$ positive anomalies, bimodal positive subtypes (easy vs. hard), multi-modal One-vs-Rest negatives (5 clusters), MNAR tail-concentrated label noise, and a messy tabular cocktail (`3%` pos + skew + heteroscedasticity + `25%` false negatives).
- **Part B (16 diverse real-world OpenML datasets):** Repeated $2 \times 5$-fold nested CV with full $\ell_2$ tuning plus Spearman correlation of post-$\ell_2$ direct-AUC gains against 6 dataset meta-features (`prev`, `d/n1`, `mean_abs_skew`, `p90_kurtosis`, `cov_contrast`, `var_ratio_log`).
- **Part C (Feature-engineering survival check):** Tests whether `PowerTransformer` (Yeo-Johnson) or `SplineTransformer` removes the post-$\ell_2$ direct-AUC wins on both the winning synthetic regimes and the top real-world datasets (`jm1`, `pc3`, `mammography`).

---

## Part A: 8 New Mechanistic Synthetic Regimes (Full CV $\ell_2$)

![New synthetic regimes post-L2 gains](new_synthetic_wins.svg)

| Synthetic Regime | `logreg` | `logreg_bal` | `logreg_cw_cv` | `brier_sig_bal` | `pair_sq` | `pair_sqhinge` | `softrank_l2` | `softrank_kl` | `smooth_auc` | Best Direct vs `logreg` | Best Direct vs Best Proper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. PU / 45% false neg (skewed $X$) | `79.06` | `79.54` | `79.47` | `79.93` | `78.89` | `79.29` | `79.95` | `79.50` | **`80.00`** | **`+0.94`** | `+0.07` |
| 2. 15% false pos (skewed $X$) | `84.56` | `84.34` | **`84.68`** | `84.26` | `83.85` | `84.26` | `83.00` | `83.02` | `83.22` | `-0.30` | `-0.42` |
| 3. Heavy-tail $t_{1.5}$ + 5% tail | **`77.63`** | `76.99` | `77.38` | `77.02` | `76.53` | `76.95` | `76.32` | `76.20` | `76.57` | `-0.68` | `-0.68` |
| 4. Dispersed $t_3$ anomalies (5%) | `69.06` | `69.02` | `68.98` | `68.78` | `68.71` | `68.67` | `68.95` | `68.97` | `68.90` | `-0.09` | `-0.34` (`brier_lin`: `69.31`) |
| 5. Two positive subtypes (easy/hard) | `91.06` | `91.34` | `91.32` | **`91.39`** | `91.35` | `91.35` | `91.30` | `91.37` | `91.37` | **`+0.31`** | `-0.01` |
| 6. Multi-modal OvR negatives | `89.89` | **`90.17`** | `90.10` | `90.01` | `90.06` | `90.08` | `90.10` | `90.13` | `90.15` | **`+0.26`** | `-0.02` |
| 7. MNAR tail label noise | `74.93` | `75.30` | `75.19` | **`75.64`** | `74.53` | `74.91` | `75.29` | `75.35` | `75.36` | **`+0.43`** | `-0.28` |
| 8. Messy cocktail (3%, skew, het, FN) | `81.13` | `85.79` | `85.79` | **`87.68`** | `86.91` | `85.36` | `86.61` | `87.05` | `86.59` | **`+5.92`** | `-0.63` |

### Key Mechanistic Surprise

1. **Direct ROC-AUC beats CV-tuned `logreg` on 5 of 8 new regimes**, with large wins on **`messy_tabular_cocktail` (`+5.92 pp`)**, **`pu_false_neg` (`+0.94 pp`)**, and **`mnar_tail_noise` (`+0.43 pp`)**. Under PU false negatives, $\tilde{p}(x) = (1 - \rho_1)\sigma(w_*^\top x)$ has a ceiling $< 1$, causing unbounded `logreg` to incur large linear-in-$x$ penalties on unlabeled positives in the skewed right tail.
2. **However, bounded class-balanced `brier_sig_bal` captures 90–100% of those gains at $O(n)$ cost** (even beating direct AUC on `messy_tabular_cocktail` by `+0.63 pp` and `mnar_tail_noise` by `+0.28 pp`) because it combines **class-balance invariance** with a **bounded loss** $\in [0, 1]$ and lower univariate variance.

---

## Part B: 16 Diverse Real-World OpenML Datasets & Meta-Feature Analysis

![16 OpenML datasets discovery and meta-features](real16_discovery.svg)

### Aggregate Performance across all 16 Real Datasets (All CV $\ell_2$-Tuned)

| Method | Mean ROC-AUC (%) | Mean $\Delta$ vs. `logreg` (pp) | Win / Loss vs. `logreg` ($|\Delta| > 0.05$ pp) |
| --- | --- | --- | --- |
| `logreg` | `86.72` | `+0.00` | — |
| `logreg_bal` | `86.99` | `+0.27` | `11W / 2L` |
| `logreg_cw_cv` | `86.99` | `+0.27` | `11W / 1L` |
| **`brier_sig_bal`** | **`87.06`** | **`+0.34`** | **`11W / 1L`** |
| `brier_lin` | `86.21` | `-0.51` | `4W / 11L` |
| `pair_sq` | `86.46` | `-0.26` | `5W / 8L` |
| `pair_sqhinge` | `86.96` | `+0.24` | `10W / 4L` |
| `softrank_l2` | `86.99` | `+0.27` | `10W / 4L` |
| `softrank_kl` | `86.91` | `+0.20` | `10W / 5L` |

### Top Real-World Datasets Where Direct ROC-AUC Beats **Every** Proper Rule (After Full $\ell_2$ Tuning)

| Dataset | $n$ | $d$ | $\pi$ | Skew | p90 Kurtosis | `logreg` | Best Proper Rule | Best Direct AUC | $\Delta$ vs `logreg` | $\Delta$ vs Best Proper ($\pm$ SE) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`jm1`** (NASA defects) | 10,885 | 21 | `19.3%` | `15.8` | **`1004.0`** | `71.30` | `brier_sig_bal` (`71.89`) | **`softrank_l2` (`72.45`)** | **`+1.15`** | **`+0.56 ± 0.15`** |
| **`pc3`** (NASA defects) | 1,563 | 37 | `10.2%` | `10.4` | **`521.2`** | `80.72` | `brier_sig_bal` (`82.42`) | **`smooth_auc` (`82.66`)** | **`+1.94`** | `+0.24 ± 0.53` |
| **`mammography`** | 11,183 | 6 | **`2.3%`** | `4.4` | `147.7` | `91.69` | `brier_sig_bal` (`92.66`) | **`pair_sq` (`92.83`)** | **`+1.14`** | **`+0.17 ± 0.13`** |
| **`kc1`** (NASA defects) | 2,109 | 21 | `15.5%` | `4.2` | `89.0` | `79.87` | `logreg_bal` (`80.08`) | **`pair_sq` (`80.20`)** | `+0.33` | `+0.13 ± 0.13` |
| **`ozone_8hr`** | 2,534 | 72 | `6.3%` | `0.7` | `1.9` | `91.33` | `logreg_cw_cv` (`91.43`) | **`softrank_kl` (`91.52`)** | `+0.20` | `+0.10 ± 0.25` |
| **`spambase`** | 4,601 | 57 | `39.4%` | `11.2` | **`611.2`** | `97.09` | `brier_sig_bal` (`97.16`) | **`softrank_l2` (`97.21`)** | `+0.13` | `+0.05 ± 0.06` |
| **`phoneme`** | 5,404 | 5 | `29.3%` | `0.8` | `1.7` | `81.28` | `brier_lin` (`81.34`) | **`softrank_l2` (`81.38`)** | `+0.10` | **`+0.04 ± 0.02`** |
| **`wilt`** | 4,839 | 5 | `5.4%` | `3.7` | `110.0` | `97.76` | `logreg_bal` (`97.99`) | **`softrank_kl` (`98.00`)** | `+0.24` | `+0.02 ± 0.03` |

### What Meta-Features Predict Post-$\ell_2$ Direct-AUC Gains?

Spearman rank correlations across the 16 datasets:
- **Heavy tails (`p90_kurtosis`):** $\rho = +0.444$ (`softrank_l2` vs `logreg`, $p=0.085$), $\rho = +0.356$ (best direct vs `logreg`), $\rho = +0.291$ (best direct vs best proper). When features span 3+ orders of magnitude (`jm1`: kurtosis `1004`, `spambase`: `611`, `pc3`: `521`), even bounded `brier_sig_bal` saturates its single sigmoid transition across most of the tail, whereas Blondel's `softrank_l2` ranks order statistics globally while zeroing out singleton outliers.
- **Feature skewness (`mean_abs_skew`):** $\rho = +0.382$ vs `logreg`, $\rho = +0.218$ vs best proper.
- **Low prevalence (`prev`):** $\rho = -0.315$ vs `logreg`, $\rho = -0.235$ vs best proper.
- **Small $d / n_1$ (large effective positive sample size):** $\rho = -0.282$ vs best proper — direct ROC-AUC beats proper rules on large-$n$ / low-$d/n_1$ datasets (`jm1`, `mammography`, `spambase`, `phoneme`, `wilt`), whereas small-$n$ datasets (`ilpd` $-0.73$ pp, `qsar_biodeg` $-0.20$ pp, `kc2` $-0.16$ pp) favor lower-variance univariate `brier_sig_bal` or `brier_lin`.

---

## Part C: Does Feature Engineering (`PowerTransformer` / `SplineTransformer`) Erase These Wins?

![Feature engineering follow-up on synthetic regimes](fe_followup.svg)

### Real-World Top-3 Follow-Up (5-Fold CV with Full $\ell_2$ Tuning)

| Dataset | Pipeline | `logreg` | `logreg_bal` | `brier_sig_bal` | `pair_sq` | `softrank_l2` | Direct AUC vs Best Proper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`mammography`** | Raw | `91.46` | `92.05` | `92.71` | **`92.77`** | `92.42` | `+0.06` |
| (`2.3%` pos) | `+ PowerTransformer` | `92.07` | `92.33` | `92.32` | `92.21` | **`92.70`** | **`+0.37`** |
| | **`+ SplineTransformer`** | `93.65` | `93.82` | `93.27` | **`94.33`** | `93.36` | **`+0.51` (`+0.68` vs `logreg`)** |
| **`pc3`** | Raw | `80.35` | `81.71` | `82.32` | `82.27` | `82.18` | `-0.05` |
| (`10.2%` pos) | **`+ PowerTransformer`** | `83.45` | `83.71` | `83.48` | **`83.98`** | `83.53` | **`+0.27` (`+0.53` vs `logreg`)** |
| | `+ SplineTransformer` | `83.70` | `83.60` | `83.81` | `83.76` | `83.06` | `-0.05` |
| **`jm1`** | Raw | `71.20` | `71.39` | `71.83` | `70.70` | **`72.38`** | **`+0.55` (`+1.18` vs `logreg`)** |
| (`kurt=1004`) | `+ PowerTransformer` | `72.75` | **`72.77`** | `72.73` | `72.74` | `72.67` | `-0.10` (Yeo-Johnson erases tails!) |
| | `+ SplineTransformer` | `72.15` | `72.06` | `71.90` | `71.88` | **`72.30`** | `+0.15` |

### Synthesis: The Exact Map of Where Direct ROC-AUC Truly Wins After $\ell_2$ Tuning

1. **Extreme class imbalance + persistent covariance / interaction asymmetry — EVEN WITH nonlinear feature engineering:** On `mammography` (`2.3%` pos), adding `SplineTransformer` lifts every model by `+2 pp`, **yet `pair_sq` (`94.33%`) widens its lead over every proper rule** (`+0.51 pp` over `logreg_bal`, `+0.68 pp` over `logreg`, `+1.06 pp` over `brier_sig_bal`). Similarly on `pc3 + PowerTransformer`, `pair_sq` (`83.98%`) beats every proper rule by `+0.27` to `+0.53 pp`.
2. **Large-$n$, low-$d/n_1$, extreme heavy-tailed raw features (when monotonic/interpretable raw linear weights are required):** On `jm1` (`kurt=1004`, $n=10{,}885$), `softrank_l2` beats `logreg` by `+1.15 pp` and `brier_sig_bal` by `+0.56 ± 0.15 pp` on raw features — though if nonlinear preprocessing is allowed, `PowerTransformer` Gaussianizes the tails and lets all losses reach `72.7%`.
3. **True raw-space linear signal under PU false negatives or MNAR tail label noise:** On `pu_false_neg` and `mnar_tail_noise`, `PowerTransformer` and `SplineTransformer` **hurt** ROC-AUC by `-1.5` to `-3.5 pp` because the misspecification is in the label noise ceiling rather than $f(x)$; bounded direct AUC (`smooth_auc`, `softrank_l2`) and `brier_sig_bal` on raw features remain strictly best.
4. **The strongest univariate alternative to beat:** Before reaching for pairwise or SoftRank solvers, **`brier_sig_bal`** (bounded, class-balanced Sigmoid-Brier) is an $O(n)$ univariate proper scoring rule that tops the 16-dataset average (`87.06%`) and captures most of direct ROC-AUC's advantage over unweighted `logreg`. Direct ROC-AUC adds clear value beyond `brier_sig_bal` specifically under **extreme tail kurtosis + large $n$ (`softrank_l2`)** or **extreme imbalance + covariance asymmetry (`pair_sq`)**.
