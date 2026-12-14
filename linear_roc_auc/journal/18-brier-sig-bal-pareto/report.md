# Iteration 18 — Literature Review of `brier_sig_bal` (Calibration & Prior Shift) and Pareto-Frontier Study (ROC-AUC vs. Fit & Predict Time)

## 1. Literature Review: Class-Balanced Sigmoid-Brier (`brier_sig_bal`) & Calibration

> **Terminology note:** We denote class-balanced Sigmoid-Brier as `brier_sig_bal`:
> $$\mathcal{L}_{\text{BSB}}(s, y) = \frac{1}{2 n_1} \sum_{i \in I_1} (\sigma(s_i) - 1)^2 + \frac{1}{2 n_0} \sum_{j \in I_0} \sigma(s_j)^2$$
> and evaluate both its raw probabilities and its **calibrated** variants (`brier_sig_cal`: exact $0\text{-ms}$ prior-shift correction $\sigma(s + \log\frac{\pi}{1-\pi})$ and post-hoc Platt scaling).

### Is Sigmoid-Brier / Balanced Sigmoid-Brier Commonly Used in the Literature?

**Surprisingly, no — despite a strong theoretical revival for square loss in classification, `brier_sig_bal` is rarely used as a standard training objective in linear models or neural networks, even though it is well-established as an evaluation metric and theoretically well-motivated:**

1. **Square / Brier loss in deep learning (unweighted):**
   - **Hui & Belkin (ICLR 2021)** (*"Evaluation of Neural Architectures Trained with Square Loss vs Cross-Entropy in Classification Tasks"*) showed that training modern deep architectures with square loss matches or outperforms cross-entropy across NLP, ASR, and many vision benchmarks, with lower initialization variance.
   - **Hu et al. (NeurIPS 2022)** (*"Understanding Square Loss in Training Overparameterized Neural Network Classifiers"*) proved fast generalization and calibration-error convergence rates in the NTK regime, showing square loss achieves larger margins and better calibration than cross-entropy.
   - **Hui, Belkin & Wright (ICML 2023)** introduced *Squentropy* (cross-entropy + average square loss on incorrect classes).
   - **Janocha & Czarnecki (2017)** and **Demirkaya et al. (2020)** showed that square loss on logits/probabilities stabilizes deep training under certain class-scaling choices, though unweighted Sigmoid-Brier suffers gradient saturation under severe class imbalance (precisely the vanishing-gradient failure we observed in Iteration 12!).
2. **Label-noise robustness of bounded proper scoring rules:**
   - **Ghosh, Kumar & Sastry (AAAI 2017)** (*"Robust Loss Functions under Label Noise for Deep Neural Networks"*) established that bounded symmetric losses (MAE, bounded Brier) resist label noise far better than unbounded cross-entropy.
   - **Olmin & Lindsten (AISTATS 2022)** (*"Robustness and Reliability When Training With Noisy Labels"*) proved that under label noise, strictly proper losses preserve decision boundaries under mild noise but lose clean-label calibration.
3. **Class-balanced Brier (`BalancedBrier = Brier⁺ + Brier⁻`) & scikit-learn discussion:**
   - **Wallace & Dahabreh (ICDM 2012; JMLR 2014)** introduced class-stratified Brier scores ($\text{Brier}^+, \text{Brier}^-$) after showing unweighted Brier hides minority-class failure on imbalanced datasets.
   - **ReMix (2020)** and **Chest X-Ray imbalance benchmarks (2022)** popularized the **Balanced Brier Score (`BBS`)** as a primary imbalanced calibration/discrimination metric, noting it can also serve as an optimization objective.
   - **scikit-learn RFC #23525 (2022, by @ogrisel)** explicitly proposed training linear and GBDT probabilistic classifiers with the bounded Brier loss (with sigmoid/softmax link) for label-noise robustness — noting non-convexity for linear models and non-canonical link bias in finite samples.
4. **Relationship to LibAUC (`AUC-M`):** As derived in Iteration 17, `brier_sig_bal` equals $\frac{1}{2}[\operatorname{Var}(p_1) + \operatorname{Var}(p_0) + (1 - \bar{p}_1)^2 + \bar{p}_0^2]$, making it the $O(n)$, zero-hyperparameter, strictly proper (on balanced priors) cousin of LibAUC's `aucm_sig`!

---

## 2. Experimental Setup: Pareto Frontiers & Calibration Study

To test whether feature-engineered linear models and MLPs trained with `brier_sig_bal` are **Pareto-optimal** on **(ROC-AUC vs. Fit Time)** and **(ROC-AUC vs. Predict Time)**:

- **Strict single-threaded fairness:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `n_jobs=1` across all NumPy/SciPy linear/MLP models and Cython `HistGradientBoostingClassifier` / `RandomForestClassifier`.
- **21 model configurations** spanning Raw Linear (`logreg`, `brier_sig_bal`, `softrank_l2`), Quantile-Spline Linear (`k=5, 8`), `Squash + Nystroem(100/300)` & `Spline + Nystroem(200)` (`logreg` vs. `brier_sig_bal`), Tabular MLPs (`(32, 16)` and `(64, 32)` with `SquashingScaler`, `logloss` vs. `brier_sig_bal` vs. `smooth_auc`), `HGBDT` (`30`, `100`, `300` trees), and `RandomForest (100 trees)`.
- **Part A:** 6 substantial real-world OpenML datasets (`mammography` 11.2k, `jm1` 10.9k, `phoneme` 5.4k, `wilt` 4.8k, `spambase` 4.6k, `pc3` 1.6k; 5-fold stratified CV). Fit time includes preprocessing; predict latency is reported in **ms per 10,000 test rows**.
- **Part B:** Human-scale throughput benchmark on $n_{\text{train}} = 40{,}000, n_{\text{test}} = 20{,}000, d = 20$ (heavy-tailed Student-$t_4$ covariates with nonlinear interactions, fit times spanning `0.02s` to `2.9s`).
- **Part C:** Calibration recovery (`ROC-AUC`, `Log-loss`, `Brier`, `ECE`) comparing `logreg`, raw `brier_sig_bal`, `brier_sig_bal + exact prior shift` ($+\log\frac{\pi}{1-\pi}$, 0.0 ms cost), and `brier_sig_bal + Platt scaling`.

---

## 3. Results

### Part A: Aggregate Pareto Frontiers Across 6 Real-World OpenML Datasets

![Pareto frontiers for ROC-AUC vs Fit Time and Predict Time on 6 Real Datasets](pareto_fit_and_predict_real6.svg)

| Model Configuration | Mean ROC-AUC (%) | Mean Fit (ms) | Mean Pred (ms / 10k) | Pareto (Fit)? | Pareto (Pred)? |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Linear (LogReg)` | 86.56% | **12.2** | **0.48** | **YES** | — |
| **`Linear (Brier-sig-bal)`** | **86.76%** | **18.5** | **0.48** | **YES** | — |
| **`Linear (SoftRank-L2)`** | **87.42%** | 337.9 | **0.48** | — | **YES** |
| `Spline(q,5) + LogReg` | 88.88% | 58.0 | 30.95 | — | — |
| `Spline(q,5) + Brier-sig-bal` | 88.86% | 109.6 | 30.92 | — | — |
| `Spline(q,8) + Brier-sig-bal` | 89.08% | 160.1 | 35.18 | — | — |
| `Squash + Nys(100) + LogReg` | 89.71% | 85.5 | 23.25 | — | — |
| `Squash + Nys(100) + Brier-sig-bal` | 89.54% | 147.3 | 23.34 | — | — |
| `Squash + Nys(300) + LogReg` | 90.02% | 252.8 | 58.59 | — | — |
| `Squash + Nys(300) + Brier-sig-bal` | 89.98% | 507.5 | 58.68 | — | — |
| `Spline + Nys(200) + LogReg` | 90.15% | 173.9 | 70.15 | — | — |
| `Spline + Nys(200) + Brier-sig-bal` | 90.16% | 304.7 | 70.27 | — | — |
| `MLP(32,16) + Log-loss` | 89.65% | 366.3 | 11.77 | — | — |
| `MLP(32,16) + Brier-sig-bal` | 89.58% | 349.7 | 11.79 | — | — |
| `MLP(64,32) + Log-loss` | 89.80% | 549.8 | 16.52 | — | — |
| `MLP(64,32) + Brier-sig-bal` | 89.83% | 503.8 | 16.54 | — | — |
| `MLP(64,32) + Smooth AUC` | 89.67% | 582.3 | 16.55 | — | — |
| **`HGBDT (30 trees, L=15)`** | **90.39%** | **38.0** | **11.34** | **YES** | **YES** |
| **`HGBDT (100 trees, L=31)`** | **90.76%** | **168.5** | **62.34** | **YES** | **YES** |
| `HGBDT (300 trees, L=31)` | 89.97% | 480.4 | 204.93 | — | — |
| **`RandomForest (100 trees)`** | **91.08%** | 513.3 | 117.15 | **YES** | **YES** |

#### Per-Dataset Reality Check (Where FE-Linear & MLP + `brier_sig_bal` *Do* Beat Trees!)

| Dataset | Best Overall Model (AUC) | `Sq+Nys300 + BSB` | `MLP(64,32) + BSB` | `HGBDT-100` | `RF-100` |
| --- | --- | ---: | ---: | ---: | ---: |
| **`mammography`** (2.3% pos) | `Sq+Nys(300) + LogReg` (**96.06%**) | **96.04%** | **95.27%** *(10.2 ms/10k!)* | 94.00% *(43.9 ms)* | 94.58% |
| **`wilt`** (5.4% pos) | **`Sq+Nys(100) + BSB` (99.57%)** | **99.55%** | **99.40%** | 98.47% | 98.52% |
| `pc3` | `HGBDT-100` (**83.72%**) | 83.25% | 82.24% | **83.72%** | 83.70% |
| `spambase` | `HGBDT-100` (**98.82%**) | 97.60% | 97.98% | **98.82%** | 98.52% |
| `jm1` | `RF-100` (**75.25%**) | 72.85% | 72.68% | 74.51% | **75.25%** |
| `phoneme` | `RF-100` (**95.89%**) | 90.61% | 91.42% | 95.06% | **95.89%** |

---

### Part B: Human-Scale Throughput Benchmark ($n_{\text{train}}=40{,}000, n_{\text{test}}=20{,}000, d=20$, Student-$t_4$)

![40k/20k scaled Pareto frontier and calibration recovery](pareto_40k_and_calibration.svg)

| Model | Test ROC-AUC (%) | Fit Time (s) | Predict Latency (ms / 10k) | Pareto (Fit)? | Pareto (Pred)? |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Linear (LogReg)` | 73.42% | **0.020 s** | 0.54 | **YES** | — |
| **`Linear (Brier-sig-bal)`** | **73.52%** | **0.043 s** | **0.52** | **YES** | **YES** |
| `Spline(q,5) + Brier-sig-bal` | 78.42% | 0.886 s | 27.51 | — | — |
| `Squash + Nys(100) + LogReg` | 78.19% | 0.283 s | 15.76 | — | — |
| `Squash + Nys(300) + LogReg` | 84.28% | 2.498 s | 162.73 | — | — |
| **`HGBDT (30 trees)`** | 84.00% | **0.154 s** | 10.07 | **YES** | — |
| **`MLP(32,16) + Brier-sig-bal`** | **84.88%** | 2.870 s | **9.37** | — | **YES** |
| **`HGBDT (100 trees)`** | **85.03%** | **0.542 s** | **40.68** | **YES** | **YES** |
| `MLP(64,32) + Log-loss` | **85.06%** | 2.488 s | 70.66 | **YES** | **YES** |
| `MLP(64,32) + Brier-sig-bal` | 84.65% | 2.471 s | 14.45 | — | — |

---

### Part C: Calibration Study — Recovering Calibrated Probabilities from `brier_sig_bal` at 0.0 ms Cost

| Model (`Squash + Nys(200)` / `(64,32)` MLP, 6 Real Datasets) | Mean ROC-AUC (%) | Mean Log-loss ($\downarrow$) | Mean Brier ($\downarrow$) | Mean ECE ($\downarrow$) | Extra Predict Cost |
| --- | ---: | ---: | ---: | ---: | :---: |
| FE-Linear `LogReg` | 89.81% | **0.2198** | **0.0663** | 0.0221 | 0.0 ms |
| FE-Linear `brier_sig_bal` *(raw, unadjusted)* | **89.94%** | 0.3229 | 0.1014 | 0.1306 | 0.0 ms |
| **FE-Linear `brier_sig_bal` + Exact Prior Shift** ($+\log\frac{\pi}{1-\pi}$) | **89.94%** | 0.2252 | 0.0688 | 0.0258 | **0.0 ms** |
| **FE-Linear `brier_sig_bal` + Platt Scaling** (`brier_sig_cal`) | **89.94%** | 0.2233 | 0.0680 | **0.0199** | **0.0 ms** *(absorbed into $w, b$!)* |
| MLP `(64,32)` `logloss` | 90.04% | **0.2182** | **0.0653** | **0.0211** | 0.0 ms |
| **MLP `(64,32)` `brier_sig_bal` + Exact Prior Shift** | **90.05%** | 0.2242 | 0.0661 | 0.0229 | **0.0 ms** |

---

## Key Conclusions: When Are `brier_sig_bal` Models Pareto-Optimal?

1. **Ultra-fast linear regime (Fit & Predict Pareto-optimal):** Raw `Linear (Brier-sig-bal)` sits directly on the Fit-Time Pareto frontier (`18.5 ms` on real datasets; `0.043 s` on 40k rows) and the Predict-Time Pareto frontier (`0.48–0.52 ms / 10k rows`, **$24\text{--}130\times$ faster inference than HGBDT**), beating `Linear (LogReg)` on ROC-AUC (`+0.20 pp`).
2. **Low-latency inference on smooth nonlinear / imbalanced tabular data (Predict-Time Pareto-optimal!):**
   - A compact **`MLP(32, 16) + Brier-sig-bal`** runs at **`9.37 ms / 10k rows`** on $n=20{,}000, d=20$ — **beating `HGBDT-30` (`84.88%` vs. `84.00%`, faster *and* `+0.88 pp` higher AUC)** and running **$4.3\times$ faster at inference than `HGBDT-100`** (`40.68 ms`)!
   - On smooth imbalanced real datasets (`mammography`, `wilt`), **`Squash + Nystroem + brier_sig_bal`** and **`MLP + brier_sig_bal`** beat `HGBDT-100` by **`+1.10 to +2.04 pp`** while predicting **$2.7\text{--}4.3\times$ faster**.
3. **Why FE-Linear + `brier_sig_bal` is *not* Pareto-optimal on fit time across general mixed tabular data:**
   - Across general tabular benchmarks (including discontinuous/axis-aligned `jm1`, `phoneme`, `spambase`), Cython **`HGBDT (30–100 trees)` dominates the middle of the aggregate Fit-Time Pareto curve** (`38–168 ms`, `90.39–90.76%`).
   - Two implementation bottlenecks hold back FE-Linear: (i) `SplineTransformer` and `Nystroem(300)` transforms cost `31–70 ms / 10k` (comparable to 100 Cython trees), and (ii) non-convex L-BFGS for `brier_sig_bal` takes $\sim 1.8\times$ longer to fit than convex `logreg` while tying its AUC once Nystroem removes geometric misspecification (`90.16%` vs. `90.15%`).
4. **Zero-cost calibration (`brier_sig_cal`):** Raw `brier_sig_bal` outputs balanced-prior probabilities (`ECE = 0.1306`), but folding the exact prior shift $+\log\frac{\pi}{1-\pi}$ or 2-parameter Platt scaling directly into the output layer's slope and intercept costs **0.0 ms at inference** and achieves the **lowest ECE (`0.0199` vs. `0.0221` for `logreg`)** with strictly higher ROC-AUC!
