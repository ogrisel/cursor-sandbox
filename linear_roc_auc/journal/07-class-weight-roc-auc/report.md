# Iteration 07 — Using `class_weight` to Improve ROC-AUC across Linear, Feature-Engineered, and HGBDT Models

## Motivation

`class_weight="balanced"` is one of the most widely recommended heuristics for imbalanced binary classification, yet ROC-AUC is invariant to strictly monotone score shifts. In theory:

- For a **correctly specified** probabilistic model, reweighting positives by $\omega$ shifts the population Bayes log-odds by a constant $\log\omega$, leaving population ROC-AUC unchanged while **increasing finite-sample variance** (shrinking effective sample size $n_{\text{eff}} = (\sum w_i)^2 / \sum w_i^2$).
- For a **misspecified** model, reweighting changes *which* linear hyperplane or tree splits minimize the weighted surrogate loss — most explicitly for `RidgeClassifier`, where `class_weight="balanced"` converts unweighted $(\pi\Sigma_1 + (1-\pi)\Sigma_0)^{-1}(\mu_1-\mu_0)$ into the exact Gaussian linear ROC-AUC maximizer $(\Sigma_1 + \Sigma_0)^{-1}(\mu_1-\mu_0)$.

This iteration systematically tests when `class_weight` helps or hurts ROC-AUC across **7 model families** (`LogisticRegression` and `RidgeClassifier`, raw and with `SplineTransformer` or `Nystroem` RBF features, plus shallow and deep `HistGradientBoostingClassifier`), across **6 synthetic regimes**, a **prevalence sweep ($50\% \to 2\%$)**, **10 real-world imbalanced OpenML datasets**, and an **HGBDT mechanism ablation**.

## Experimental Protocol

To compare class weights continuously across datasets with different prevalences $\pi$, we parameterize positive-class weight via exponent $\gamma$:
$$\frac{w_1}{w_0} = \left(\frac{1-\pi}{\pi}\right)^\gamma, \qquad (1-\pi)w_0 + \pi w_1 = 1.$$

- $\gamma = 0.0$: unweighted (`class_weight=None`).
- $\gamma = 0.5$: square-root balanced ($w_1 / w_0 = \sqrt{(1-\pi)/\pi}$).
- $\gamma = 1.0$: exact `class_weight="balanced"`.
- **CV-tuned $\gamma$**: selects $\gamma \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ jointly with regularization on inner 3-fold stratified CV for ROC-AUC.

Crucially, regularization (`alpha` for `LogisticRegression` and `RidgeClassifier`, `(alpha, gamma)` for `Nystroem`, and `l2_regularization` + ROC-AUC early stopping for `HistGradientBoostingClassifier`) is tuned separately by inner CV for **every $\gamma$** so weighting effects are not confounded by an uncalibrated regularization shift.

---

## Part A: Synthetic Regimes × Continuous $\gamma$ Sweep (5 Seeds)

![Synthetic class_weight gamma sweep](class_weight_synthetic_sweeps.svg)

### Test ROC-AUC Change vs. Unweighted ($\Delta = \text{AUC}(\gamma) - \text{AUC}(0)$, in pp)

| Synthetic Regime | `LogReg (raw)` bal / √ | `Ridge (raw)` bal / √ | `LogReg+Spline` bal / √ | `Ridge+Spline` bal / √ | `LogReg+Nystroem` bal / √ | `HGB (4 leaves)` bal / √ | `HGB (31 leaves)` bal / √ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `well_spec_pi05` ($\pi=5\%$) | -0.30 / -0.04 | -0.13 / +0.02 | -1.25 / -0.10 | -1.11 / -0.04 | -0.28 / +0.06 | +0.32 / +0.90 | -0.72 / -0.24 |
| `well_spec_small_n` ($n=400, d=20$) | **-1.64** / -0.61 | **-3.78** / -1.50 | -0.64 / -0.37 | -0.72 / +0.12 | -1.76 / -0.97 | -2.72 / -1.38 | -0.75 / +0.28 |
| `het_qda_pi05` ($\Sigma_1 \neq \Sigma_0$) | **+3.56** / +2.30 | **+6.81** / +4.01 | **-0.84** / -0.36 | **+1.37** / +1.24 | -0.34 / +0.05 | -0.31 / -0.18 | **-0.97** / -0.39 |
| `skewed_link_pi10` ($\pi\approx 10\%$) | -0.26 / -0.05 | +0.08 / +0.18 | -0.78 / -0.04 | -0.77 / +0.19 | -0.33 / -0.16 | -1.23 / -0.76 | -0.20 / -0.09 |
| `quad_imbal_pi03` ($\pi=3\%$) | +0.00 / -0.00 | -0.02 / -0.01 | -0.12 / -0.01 | -0.04 / +0.06 | -0.04 / -0.01 | -0.20 / -0.11 | -0.41 / -0.42 |
| `asym_noise_t3` ($\pi\approx 10\%$) | +0.01 / +0.10 | -0.02 / +0.07 | -0.24 / +0.08 | -0.08 / +0.28 | -0.50 / -0.07 | +0.12 / +0.16 | -0.36 / +0.11 |

**Key takeaway from Part A:** `class_weight="balanced"` behaves strictly as a **misspecification-correction device**. On `het_qda_pi05`, it boosts raw `Ridge` by **$+6.81$ pp** and raw `LogReg` by **$+3.56$ pp**, and still boosts `Ridge + Spline` by $+1.37$ pp (because MSE on $\{0,1\}$ targets remains imbalance-distorted even in spline space). Yet once `LogReg + Spline` (`95.00%` unweighted), `LogReg + Nystroem`, or `HGB` removes the geometric misspecification, `balanced` **flips negative** (`-0.31` to `-0.97 pp`). Under small-$n$/high-$d$ well-specified data (`well_spec_small_n`, ~20 positives), `balanced` degrades every single model by `-0.64` to `-3.78 pp`.

---

## Part B: Prevalence Sweep ($\pi: 50\% \to 2\%$)

![Prevalence sweep of class_weight balanced minus unweighted](class_weight_prevalence_sweep.svg)

On `het_qda`, the `balanced − unweighted` gap widens monotonically as prevalence drops from $50\% \to 5\%$ (`ridge_raw`: $0 \to +2.17 \to +5.07 \to +7.25$ pp; `logreg_raw`: $0 \to +0.88 \to +2.60 \to +4.09$ pp), then slightly tapers at $\pi = 2\%$ (`+5.79` / `+3.68` pp) as tiny positive counts ($n_1 = 30$) raise variance. Meanwhile, `hgb_shallow` and `hgb_deep` degrade monotonically down to **`-2.50 pp` and `-2.47 pp` at $\pi = 2\%$**! On `quad_nl`, raw linear models peak at $\pi = 10\%$ (`ridge_raw +1.10 pp`, `logreg_raw +0.60 pp`) while flexible models (`logreg_nystroem`, `hgb_deep`) are flat to negative across all prevalences.

---

## Part C: Real-World Imbalanced Tabular Datasets (10 OpenML Datasets, 5-Fold CV)

![Real-world imbalanced tabular class_weight heatmap](class_weight_real_heatmap.svg)

### Summary Across All 10 OpenML Datasets ($\pi \in [2.3\%, 34.9\%]$, Mean $\Delta$ vs. Unweighted in pp & Win/Loss Counts at $|\Delta| > 0.05$ pp)

| Weighting Strategy | `LogReg (raw)` | `Ridge (raw)` | `LogReg+Spline` | `Ridge+Spline` | `LogReg+Nystroem` | `HGB (4 leaves)` | `HGB (31 leaves)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exact `balanced` ($\gamma=1.0$)** | +0.13 (5W/2L) | **+0.47 (8W/1L)** | -0.12 (3W/5L) | **+0.59 (9W/1L)** | -0.19 (2W/7L) | +0.24 (5W/3L) | -0.11 (1W/8L) |
| **$\sqrt{\text{balanced}}$ ($\gamma=0.5$)** | +0.01 (4W/2L) | **+0.26 (7W/0L)** | +0.04 (4W/3L) | **+0.51 (9W/0L)** | -0.13 (1W/6L) | **+0.31 (8W/0L)** | +0.03 (4W/5L) |
| **CV-tuned $\gamma$** | **+0.19 (6W/1L)** | **+0.52 (7W/0L)** | +0.13 (4W/2L) | **+0.52 (9W/1L)** | -0.06 (2W/4L) | **+0.32 (6W/2L)** | +0.08 (2W/4L) |

### Notable Per-Dataset Highlights (Exact `balanced` vs. Unweighted, pp)

| Dataset ($\pi$) | `LogReg (raw)` | `Ridge (raw)` | `LogReg+Spline` | `Ridge+Spline` | `LogReg+Nystroem` | `HGB (4 leaves)` | `HGB (31 leaves)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mammography` (2.3%) | +0.30 | **+1.96** | -0.04 | **+0.84** | -0.41 | -0.21 | -0.33 |
| `Wilt` (5.4%) | +0.21 | +0.15 | -0.03 | +0.35 | -0.03 | **+0.88** | -0.23 |
| `Sick` (6.1%) | +0.36 | +0.12 | **+0.90** | **+1.48** | +0.12 | -0.08 | -0.26 |
| `Ozone-8hr` (6.3%, $d=72$) | -0.03 | **+0.50** | -0.51 | -0.13 | -0.43 | **+0.78** | -0.14 |
| `PC1` (6.9%) | **+0.51** | **+1.17** | -1.58 | **+1.73** | -0.47 | -0.32 | **+1.28** |
| `KC1` (15.5%) | +0.17 | +0.26 | -0.08 | +0.42 | -0.11 | +0.20 | -0.71 |
| `Blood Transfusion` (23.8%) | -0.00 | +0.35 | +0.17 | **+0.72** | -0.46 | **+0.90** | -0.48 |
| `Phoneme` (29.3%) | -0.07 | -0.09 | -0.06 | +0.38 | -0.05 | +0.04 | +0.01 |
| `German Credit` (30.0%) | -0.04 | +0.22 | -0.06 | +0.09 | +0.07 | +0.21 | -0.10 |
| `Pima Diabetes` (34.9%) | -0.06 | +0.01 | +0.07 | +0.06 | -0.09 | +0.02 | -0.15 |

**Key patterns on real-world data:**
1. **`RidgeClassifier` (raw AND spline) is the clearest beneficiary of `class_weight="balanced"`:** `ridge_raw` wins 8/10 (`+0.47 pp` mean, `+1.96 pp` on `Mammography`, `+1.17 pp` on `PC1`) and `ridge_spline` wins 9/10 (`+0.59 pp` mean, `+1.73 pp` on `PC1`, `+1.48 pp` on `Sick`). Even with spline features, least-squares MSE on binary targets still suffers imbalance covariance skew.
2. **Raw `LogisticRegression` gains modestly on strongly imbalanced datasets ($\pi \le 15.5\%$):** wins on 5 of the 6 most imbalanced datasets (`+0.17` to `+0.51 pp`), but is flat/slightly negative once $\pi \ge 24\%$. Once nonlinear features are added (`LogReg + Spline` or `LogReg + Nystroem`), exact `balanced` becomes net negative (`-0.12` and `-0.19 pp`).
3. **Sharp shallow-vs-deep split for `HistGradientBoostingClassifier`:**
   - **Deep HGB (31 leaves):** Exact `balanced` loses on **8 of 10 datasets** (`-0.11 pp` mean, up to `-0.71 pp` on `KC1`).
   - **Shallow HGB (4 leaves, `max_depth=2`):** Because shallow trees are capacity-constrained, **square-root balancing ($\gamma=0.5$)** wins **8 of 10 datasets with 0 losses** (`+0.31 pp` mean, up to `+0.82 pp` on `PC1` and `+0.76 pp` on `Wilt`)!
4. **Square-root balancing ($\gamma=0.5$) and CV-tuned $\gamma$ eliminate almost all downside:** Across all 10 datasets, $\gamma=0.5$ yields **zero losses** on `ridge_raw` (7W/0L), `ridge_spline` (9W/0L), and `hgb_shallow` (8W/0L), while CV-tuned $\gamma$ improves mean ROC-AUC on **6 of 7 model families**.

---

## Part D: HGBDT Mechanism Ablation — Out-of-the-Box Trap & L2 Interaction

![HGBDT class_weight mechanism ablation](class_weight_hgb_ablation.svg)

| Dataset ($\pi$) | Default (`L2=0`, 100 trees) unw → bal ($\Delta$) | `ES(loss), L2=0` unw → bal ($\Delta$) | `ES(AUC), L2=0` unw → bal ($\Delta$) | `ES(AUC), L2=10` unw → bal ($\Delta$) |
| --- | ---: | ---: | ---: | ---: |
| `Mammography` (2.3%) | 93.73 → 90.89 (**-2.85**) | 94.63 → 92.68 (**-1.95**) | 94.35 → 92.83 (**-1.52**) | 94.87 → 94.28 (-0.59) |
| `Wilt` (5.4%) | 98.56 → 98.51 (-0.05) | 98.81 → 98.79 (-0.02) | 98.50 → 98.26 (-0.24) | 99.00 → 98.69 (-0.30) |
| `Sick` (6.1%) | 99.83 → 99.82 (-0.01) | 99.71 → 99.64 (-0.07) | 99.63 → 99.40 (-0.22) | 99.35 → 99.47 (+0.13) |
| `Ozone-8hr` (6.3%) | 92.45 → 92.04 (-0.42) | 91.34 → 90.20 (-1.14) | 91.63 → 91.07 (-0.56) | 92.11 → 91.55 (-0.55) |
| `PC1` (6.9%) | 85.12 → 83.37 (**-1.74**) | 82.71 → 83.34 (+0.63) | 83.38 → 83.10 (-0.28) | 81.47 → 84.66 (**+3.19**) |
| `KC1` (15.5%) | 77.97 → 76.49 (**-1.47**) | 79.95 → 78.51 (-1.45) | 79.91 → 78.53 (-1.37) | 80.67 → 79.66 (-1.02) |

**Why default `HistGradientBoostingClassifier(class_weight="balanced")` fails so badly:**
1. **Unregularized positive memorization:** With default `l2_regularization=0.0` and `max_iter=100`, upweighting rare positives by $\approx 1/(2\pi)$ (~21× on `Mammography`) amplifies positive leaf Hessians and causes deep 31-leaf trees to rapidly memorize the tiny positive set, dropping ROC-AUC on **all 6 imbalanced datasets** (`-2.85 pp` on `Mammography`, `-1.74 pp` on `PC1`, `-1.47 pp` on `KC1`).
2. **Hidden `l2_regularization` scale interaction:** Because unweighted log-loss has leaf Hessian $H_L \approx n_L \pi(1-\pi)$ whereas balanced log-loss has $H_L \approx 0.25\,n_L$, a fixed large `l2_regularization=10.0` heavily over-shrinks unweighted HGBDT on small imbalanced datasets (e.g., `PC1` drops from `85.12%` to `81.47%` unweighted, creating an apparent `+3.19 pp` balanced gain that is mostly reversing unweighted over-shrinkage!). Even with `L2=10` and ROC-AUC early stopping, unweighted HGBDT still wins 4 of 6 datasets (`Mammography`, `Wilt`, `Ozone-8hr`, `KC1`).

## Practical Recommendations for `class_weight` & ROC-AUC

| Model Family | Default Recommendation for ROC-AUC |
| --- | --- |
| `RidgeClassifier` (raw or `+ SplineTransformer`) | **Use `class_weight="balanced"`** (or $\gamma=0.5$ when $n_1 < 50$): mathematically fixes MSE covariance skew and wins 8–9/10 real datasets (`+0.5` to `+2.0 pp`). |
| `LogisticRegression` (raw) | Use **`class_weight="balanced"` or CV-tuned $\gamma$** when $\pi \lesssim 15\%$ and $n_1 \ge 50$; keep unweighted when well-specified or $n_1$ is very small. |
| `LogisticRegression + Spline` / `+ Nystroem` | **Keep unweighted (`class_weight=None`)** by default; nonlinear feature maps remove the misspecification that `class_weight` compensates for. |
| `HistGradientBoostingClassifier` (shallow / GAM-like, $\le 4$ leaves) | Try **square-root balanced ($\gamma = 0.5$)** or CV-tuned $\gamma$ (`8W/0L`, `+0.31 pp` mean). |
| `HistGradientBoostingClassifier` (standard, 31 leaves) | **Do NOT blindly set `class_weight="balanced"`** — it hurts 8/10 real datasets and drops up to `-2.85 pp` with default `l2_regularization=0.0`. Keep unweighted, tune `l2_regularization` + ROC-AUC early stopping, and consider bounded `brier_sig` (Iteration 06) instead. |

## Reproducibility

```bash
PYTHONWARNINGS=ignore pixi run python experiments/exp07_class_weight_roc_auc.py
```

Raw outputs: [`results.json`](results.json).
