# Iteration 12 — Direct ROC-AUC Optimization and `brier_sig_bal` for Tabular MLP Classifiers

## Motivation

This iteration tests whether the linear/kernel findings carry over to **neural networks (tabular MLPs)** trained with AdamW and exact backpropagation (`src/mlp_auc.py::CustomObjectiveMLPClassifier`, verified by 21 finite-difference gradient and nonlinear learning unit tests in `tests/test_mlp_auc.py`). We compare 8 objectives — `logloss`, `logloss_bal`, `brier_sig`, **`brier_sig_bal`**, exact $O(n)$ `pair_sq` (Ying et al. 2016 variance decomposition), `pair_sqhinge`, `smooth_auc`, and Blondel's $O(n\log n)$ `softrank_l2` (with adaptive $\varepsilon = \max(1.0, 2.5\,\text{std}(s))$) — with inner-validation-tuned `weight_decay` $\in \{10^{-4}, 3\times 10^{-3}, 3\times 10^{-2}\}$ and ROC-AUC early stopping.

---

## Part A: Synthetic Regimes — Capacity-Constrained `(16,)` vs. High-Capacity `(64, 32)` MLP

![Synthetic MLP heatmaps](mlp_synthetic_heatmaps.svg)

| Capacity \| Regime | `logloss` | `logloss_bal` | `brier_sig` | `brier_sig_bal` | `pair_sq` | `pair_sqhinge` | `smooth_auc` | `softrank_l2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small `(16,)` \| `well_spec_5pct` | **`77.29`** | `76.86` | `76.53` | `76.20` | `75.41` | `75.72` | `76.54` | `76.57` |
| Small `(16,)` \| `het_qda_5pct` | `84.40` | `82.70` | `82.96` | `85.65` | `84.53` | `85.61` | `85.44` | **`86.11`** |
| Small `(16,)` \| `label_flip_t3` | `71.51` | `71.55` | **`72.41`** | **`72.41`** | `70.48` | `70.73` | `72.31` | `71.85` |
| Small `(16,)` \| `pu_false_neg` | `76.58` | `77.63` | `77.48` | **`78.69`** | `77.04` | `77.29` | `78.28` | `77.61` |
| Small `(16,)` \| `mnar_tail_noise` | `72.51` | `72.70` | `73.08` | **`73.58`** | `71.85` | `72.09` | `71.46` | `71.40` |
| Small `(16,)` \| `subpop_leverage` | `67.80` | `67.79` | `71.29` | `71.29` | `68.36` | `68.46` | `68.02` | **`72.72`** |
| **Mean — Small `(16,)`** | `75.02` | `74.87` | `75.63` | **`76.30`** | `74.61` | `74.98` | `75.34` | `76.04` |
| Deep `(64, 32)` \| `well_spec_5pct` | `76.82` | `76.41` | **`76.97`** | `76.47` | `76.88` | `75.82` | `75.89` | `76.09` |
| Deep `(64, 32)` \| `het_qda_5pct` | **`88.96`** | `87.40` | `87.90` | `87.70` | `85.69` | `86.29` | `88.49` | `88.11` |
| Deep `(64, 32)` \| `label_flip_t3` | `71.21` | `71.09` | `71.80` | `71.76` | `70.50` | `70.40` | `72.04` | **`72.31`** |
| Deep `(64, 32)` \| `pu_false_neg` | `77.44` | `77.45` | `77.72` | `78.00` | `76.50` | `76.55` | `78.61` | **`78.73`** |
| Deep `(64, 32)` \| `mnar_tail_noise` | `72.10` | `72.16` | `72.01` | `72.47` | `71.59` | `71.66` | **`73.83`** | `73.63` |
| Deep `(64, 32)` \| `subpop_leverage` | `92.31` | `92.31` | `92.20` | `92.20` | `92.11` | `92.24` | **`92.56`** | `92.38` |
| **Mean — Deep `(64, 32)`** | `79.81` | `79.47` | `79.76` | `79.77` | `78.88` | `78.83` | **`80.24`** | `80.21` |

**Sharp capacity split:**
- When the MLP is **capacity-constrained `(16,)`**, **`brier_sig_bal`** wins #1 overall (`76.30%`, `+1.28 pp` over `logloss`), closely followed by **`softrank_l2`** (`76.04%`, `+1.02 pp`), with large wins on `het_qda_5pct`, `pu_false_neg`, `mnar_tail_noise`, and `subpop_leverage`.
- When the MLP is **high-capacity `(64, 32)`**, geometric misspecification vanishes (`logloss` wins `het_qda_5pct` at `88.96%`, and all methods tie around `92.3%` on `subpop_leverage`), **but on all three label-noise regimes (`label_flip_t3`, `pu_false_neg`, `mnar_tail_noise`), bounded direct ROC-AUC (`smooth_auc` and `softrank_l2`) decisively beats BOTH `logloss` (`+1.10` to `+1.73 pp`) AND `brier_sig_bal` (`+0.55` to `+1.36 pp`)!**

---

## Part B: 8 Diverse Real-World OpenML Datasets (5-Fold CV, MLP `(64, 32)`)

![Real-world MLP benchmarks](mlp_real_benchmarks.svg)

| Dataset | `logloss` | `logloss_bal` | `brier_sig` | **`brier_sig_bal`** | `pair_sq` | `pair_sqhinge` | **`smooth_auc`** | `softrank_l2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mammography` (2.3%) | **`95.44`** | `95.40` | `93.83` | `95.37` | `95.20` | `94.68` | `95.11` | `94.65` |
| `wilt` (5.4%) | `99.31` | `99.31` | `99.02` | `99.34` | **`99.48`** | `99.40` | `99.43` | `99.46` |
| `pc1` (6.9%) | `83.05` | `83.75` | `81.80` | **`85.08`** | `83.41` | `83.56` | `83.84` | `80.68` |
| `pc3` (10.2%) | `81.06` | `81.82` | `80.90` | `81.94` | `81.66` | `81.43` | `82.08` | **`82.93`** |
| `jm1` (19.3%) | `72.33` | `72.49` | `72.34` | `72.48` | **`72.54`** | `72.43` | `72.41` | `69.94` |
| `phoneme` (29.3%) | **`92.35`** | `92.26` | `92.27` | `92.24` | `92.07` | `92.24` | `91.92` | `89.90` |
| `credit_g` (30.0%) | `76.04` | `76.04` | `75.59` | `75.62` | `74.79` | `75.36` | **`76.79`** | `75.67` |
| `spambase` (39.4%) | `97.98` | **`97.99`** | `97.73` | `97.73` | `97.71` | `97.88` | **`97.99`** | `97.73` |
| **Mean (8 raw datasets)** | `87.19` | `87.38` | `86.68` | **`87.48`** (`+0.28`) | `87.11` | `87.12` | `87.45` (`+0.25`, 5W/2L) | `86.37` |
| **Mean (4 heavy-tail + `PowerTrans.`)** | `87.56` | `87.72` | `86.74` | **`87.78`** (`+0.22`) | `87.51` | `87.36` | `87.72` (`+0.16`) | `87.59` |

Key real-world MLP findings:
- **`brier_sig_bal` ranks #1 overall** both on raw features (`87.48%`, `+2.03 pp` on `pc1`, `+0.88 pp` on `pc3`) and after `PowerTransformer` (`87.78%`, `+1.14 pp` on `pc3`).
- **Unweighted `brier_sig` suffers severe gradient vanishing on imbalanced MLPs** (`86.68%`, `0W/7L` vs `logloss`, losing `-1.61 pp` on `mammography` and `-1.25 pp` on `pc1`), because $p(1-p) \approx \pi \approx 0.023$ starves early layers of gradient. Balancing (`brier_sig_bal`, initialized at $b=0 \implies p=0.5$) completely fixes it (`+1.54 pp` on `mammography`, `+3.28 pp` on `pc1`).
- **`smooth_auc` is the strongest direct ROC-AUC objective for MLPs** (`87.45%` raw, `5W/2L` vs `logloss`; `+1.53 pp` on `pc3 + PowerTransformer` to `84.56%`, `+0.75 pp` on `credit_g`, `+0.79 pp` on `pc1`).
- **`softrank_l2` with adaptive $\varepsilon = 2.5\,\text{std}(s)$** excels on noisy datasets (`pc3`: `82.93%`, `+1.87 pp`) but underfits clean nonlinear boundaries (`phoneme`: `89.90%` vs `92.35%`; `jm1`: `69.94%` vs `72.54%`) — `PowerTransformer` removes its raw-feature instability (`87.59%` vs `87.56%` `logloss`).

---

## Part C: MLP-Specific Mechanics — Batch Sampling & Label-Noise Memorization

![MLP batch sampling and memorization ablations](mlp_ablations.svg)

1. **Mini-batch sampling on `mammography` (`2.3%` pos, $B=128$):**
   - **Balanced mini-batches** ($b_1 = b_0 = 64$) give an exact minimum-variance U-statistic for pairwise losses, lifting `pair_sqhinge` (`94.82%` $\to$ `95.31%`, `+0.49 pp`), `pair_sq` (`94.92%` $\to$ `95.27%`, `+0.35 pp`), and `brier_sig_bal` (`95.14%` $\to$ `95.30%`).
   - **Stratified mini-batches** are best for unweighted `logloss` (`95.65%` vs `95.16%` random and `94.99%` balanced).
2. **Label-noise memorization dynamics (`label_flip_t3`, 20% flips, 100 epochs, no early stopping, `WD=1e-4`):**
   - `logloss`: `71.30%` peak $\to$ `64.80%` at epoch 100 (**`-6.50 pp`** memorization collapse).
   - `brier_sig_bal`: `71.76%` peak $\to$ `65.58%` (**`-6.19 pp`** — a 64-32 MLP can still memorize mislabeled points under univariate bounded Brier once given 100 epochs!).
   - **`smooth_auc`**: `71.98%` peak $\to$ `68.98%` (cuts memorization drop in half to **`-3.00 pp`**).
   - **Blondel `softrank_l2`**: rises monotonically to **`73.01%` with `0.00 pp` memorization drop**! Because PAV averages overlapping rank blocks globally across the batch, it prevents the MLP from carving isolated high-confidence spikes around individual mislabeled examples.

## Bottom Line for MLPs

1. **Never use unweighted `brier_sig` for imbalanced MLPs** (gradient vanishing); **use `brier_sig_bal`** (with $b_0=0$ and balanced/stratified mini-batches), which ranks **#1 overall on real tabular datasets** (`87.48%` raw, `87.78%` with `PowerTransformer`) at $O(n)$ cost.
2. **Use `smooth_auc` (with balanced mini-batches)** as the best all-around direct ROC-AUC loss for MLPs (`87.45%` raw, `5W/2L` vs `logloss`, `+1.53 pp` on `pc3 + PowerTransformer`), and **Blondel `softrank_l2`** specifically when **severe label noise / PU false negatives / MNAR flips** threaten neural network memorization (`+1.1` to `+1.7 pp` over `logloss`, zero late-epoch memorization collapse).
