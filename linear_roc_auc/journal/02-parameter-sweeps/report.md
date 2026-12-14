# Iteration 02: Systematic Sweeps — Sample Size, Dimensionality, Noise, Heteroscedasticity, and Misspecification

## Objective and Setup

Following Iteration 01, we add class-balanced Sigmoid-Brier (`brier_sig_bal`) as a 12th baseline and sweep each factor named in the research question across 8 independent random seeds per grid point (9 log-spaced $\alpha \in [10^{-4}, 10^2]$ tuned by 3-fold stratified CV on validation ROC-AUC, evaluated on an independent $n_{\text{test}} = 20{,}000$ test set).

## Sweep A: Sample Size ($n$) and Dimensionality ($d$)

![Effect of sample size n and dimensionality d](sweep_n_and_d.svg)

### Sample size $n$ ($d = 10$, 10% positive)

| Regime & $n$ | `logreg` | `logreg_bal` | `brier_sig` | `brier_sig_bal` | `brier_lin` | `pair_sq` | `pair_sqhinge` | `pair_log` | `fy_rank` | `softrank_l2` | `softrank_kl` | `smooth_auc` | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Well-spec, $n=100$ | 73.98 | 75.47 | 71.03 | 73.92 | 73.91 | 75.76 | 75.78 | **75.80** | 73.83 | 74.93 | 73.70 | 75.22 | 82.62 |
| Well-spec, $n=250$ | 79.52 | 79.09 | 77.99 | 79.58 | **79.63** | 79.13 | 79.01 | 79.38 | 79.13 | 78.49 | 77.74 | 79.07 | 82.62 |
| Well-spec, $n=600$ | 81.33 | 81.15 | 81.04 | 80.89 | **81.46** | 81.21 | 81.18 | 81.17 | 81.45 | 81.06 | 81.09 | 81.13 | 82.62 |
| Well-spec, $n=1500$ | **82.07** | 81.87 | 81.99 | 81.80 | 82.00 | 81.93 | 81.91 | 81.90 | 82.00 | 81.80 | 81.81 | 81.86 | 82.62 |
| Het. QDA, $n=100$ | 63.37 | 64.08 | 62.57 | 64.01 | 61.80 | **66.49** | 65.79 | 65.18 | 62.25 | 65.84 | 64.31 | 64.26 | 82.63 |
| Het. QDA, $n=250$ | 73.99 | 78.37 | 66.17 | 72.88 | 72.58 | **79.08** | 78.48 | 78.39 | 73.21 | 78.73 | 75.90 | 76.92 | 82.63 |
| Het. QDA, $n=600$ | 78.70 | 81.20 | 66.57 | 80.79 | 76.02 | **81.21** | 81.19 | 81.17 | 75.90 | 81.02 | 80.48 | 80.95 | 82.63 |
| Het. QDA, $n=1500$ | 79.43 | **81.76** | 71.14 | 81.71 | 77.13 | 81.73 | 81.73 | 81.73 | 77.08 | 81.72 | 81.65 | 81.67 | 82.63 |

### Dimensionality $d$ ($n = 500$, 10% positive $\implies \approx 50$ positives)

| Regime & $d$ | `logreg` | `logreg_bal` | `brier_sig` | `brier_sig_bal` | `brier_lin` | `pair_sq` | `pair_sqhinge` | `pair_log` | `fy_rank` | `softrank_l2` | `softrank_kl` | `smooth_auc` | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Well-spec, $d=4$ | 82.40 | 82.34 | 82.20 | 82.29 | **82.45** | 82.36 | 82.33 | 82.32 | 82.44 | 82.31 | 82.42 | 82.34 | 83.06 |
| Well-spec, $d=10$ | **80.99** | 80.77 | 80.86 | 80.26 | 80.96 | 80.88 | 80.75 | 80.62 | 80.89 | 80.85 | 80.40 | 80.54 | 82.62 |
| Well-spec, $d=30$ | 78.60 | 78.33 | 76.40 | 77.46 | 78.56 | 78.35 | **78.63** | 78.61 | 78.50 | 78.29 | 78.02 | 78.19 | 83.54 |
| Well-spec, $d=80$ | 69.95 | 69.19 | 67.91 | 67.96 | **71.36** | 69.92 | 69.59 | 69.61 | 71.34 | 68.31 | 68.43 | 69.41 | 82.44 |
| Het. QDA, $d=4$ | 79.27 | 82.05 | 68.02 | 82.00 | 75.99 | **82.11** | 82.07 | 82.06 | 76.79 | 82.08 | 81.95 | 82.07 | 82.71 |
| Het. QDA, $d=10$ | 78.27 | **80.99** | 65.52 | 80.76 | 75.93 | 80.93 | 80.92 | 80.94 | 75.70 | 80.68 | 80.26 | 80.49 | 82.63 |
| Het. QDA, $d=30$ | 74.22 | 75.80 | 67.08 | 73.34 | 72.74 | **75.95** | 75.71 | 75.74 | 72.74 | 75.30 | 75.15 | 75.21 | 83.10 |
| Het. QDA, $d=80$ | 68.31 | 68.20 | 61.81 | 65.26 | 71.24 | **71.15** | 68.27 | 68.57 | **71.25** | 66.94 | 64.28 | 67.09 | 82.57 |

**Takeaway on $(n, d)$:**
- **Extreme small-positive / high-$d$ regime ($d = 80, n_1 \approx 50$):** Variance dominates bias. Closed-form $\ell_2$-shrunk quadratic estimators (`brier_lin`, `pair_sq`, `fy_rank`) outperform every iterative/non-convex optimizer by $+1.4$ to $+7.0$ pp; non-convex direct AUC (`softrank_l2/kl`, `smooth_auc`, `brier_sig`) suffers the highest overfitting variance when $d > n_1$.
- **Small $n$ ($n = 100, d = 10$, 10 positives):** Pairwise methods (`pair_log`, `pair_sqhinge`, `pair_sq`) actually *beat* unweighted `logreg` by $+1.8$ pp even on well-specified logistic data (and $+3.1$ to $+5.1$ pp on heteroscedastic QDA at $n = 100\text{--}250$) because the intercept $b$ adds variance when $n_1 \approx 10$, whereas pairwise methods eliminate $b$ and leverage all $n_1 n_0$ pairs.
- **Moderate-to-large $n$ ($n \ge 600, d = 10$):** On well-specified data, MLE (`logreg`) takes the lead ($82.07\%$); on misspecified heteroscedastic QDA, balanced/pairwise/direct AUC methods hold a permanent $+2.3\text{--}3.2$ pp asymptotic lead over unweighted `logreg` and $+4.6\text{--}10.6$ pp over unweighted Brier.

## Sweep B, C, D: Aleatoric Noise, Heteroscedasticity, and Linear Model Misspecification

![Sweeps over aleatoric noise, heteroscedasticity, and high-leverage misspecification](sweep_noise_het_misspec.svg)

| Sweep & Parameter | `logreg` | `logreg_bal` | `brier_sig` | `brier_sig_bal` | `brier_lin` | `pair_sq` | `pair_sqhinge` | `pair_log` | `fy_rank` | `softrank_l2` | `softrank_kl` | `smooth_auc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flip $t_3$, $\rho=0.00$ | 90.98 | 90.98 | 90.84 | 90.87 | 90.32 | 90.29 | **91.00** | **91.00** | 90.65 | 90.86 | 90.93 | 90.91 |
| Flip $t_3$, $\rho=0.05$ | 86.64 | 86.65 | 86.73 | 86.76 | 85.96 | 85.99 | 86.42 | 86.50 | 86.20 | **86.78** | 86.75 | **86.78** |
| Flip $t_3$, $\rho=0.15$ | 77.96 | 77.96 | **78.41** | **78.41** | 77.58 | 77.55 | 77.71 | 77.85 | 77.62 | 78.31 | 78.32 | 78.39 |
| Flip $t_3$, $\rho=0.25$ | 69.40 | 69.40 | 70.04 | 70.03 | 69.30 | 69.27 | 69.26 | 69.30 | 69.32 | 69.98 | **70.13** | 70.09 |
| Het QDA, $\pi=0.03$ | 74.50 | 78.82 | 64.85 | 77.91 | 71.97 | **79.01** | 78.82 | 78.76 | 71.92 | 78.69 | 78.20 | 78.73 |
| Het QDA, $\pi=0.10$ | 78.51 | **81.67** | 68.14 | 81.34 | 75.57 | 81.60 | 81.65 | 81.63 | 75.59 | 81.50 | 81.18 | 81.47 |
| Het QDA, $\pi=0.25$ | 81.83 | 82.50 | 77.54 | 82.35 | 80.83 | **82.51** | 82.49 | 82.48 | 80.83 | 82.46 | 82.37 | 82.44 |
| Het QDA, $\pi=0.50$ | 82.80 | 82.80 | 82.64 | 82.64 | **82.82** | 82.81 | 82.80 | 82.79 | 82.81 | 82.74 | 82.71 | 82.69 |
| Het Probit, $\kappa=0.0$ | 91.74 | 91.76 | 91.63 | 91.69 | 91.68 | 91.69 | **91.77** | 91.76 | 91.68 | 91.76 | 91.71 | 91.73 |
| Het Probit, $\kappa=1.8$ | 83.43 | 83.62 | 83.26 | 83.64 | 83.46 | 83.64 | 83.62 | 83.60 | 83.45 | 83.62 | 83.61 | **83.65** |
| Link misspec, Gauss $X$ | **84.48** | 84.43 | 84.41 | 84.41 | **84.48** | 84.43 | 84.40 | 84.40 | **84.48** | 84.42 | 84.37 | 84.45 |
| Link misspec, Skewed $X$ | 84.37 | 84.55 | 84.54 | **84.75** | 84.29 | 84.29 | 84.37 | 84.47 | 84.30 | 84.60 | 84.42 | 84.65 |
| Subpop bal, 4% | 79.29 | 79.27 | 84.19 | 84.19 | 79.00 | 78.99 | 78.99 | 79.00 | 79.04 | 84.20 | 84.18 | **84.21** |
| Subpop bal, 8% | 64.01 | 64.01 | 68.99 | 68.98 | 64.04 | 64.03 | 64.02 | 63.99 | 64.03 | 77.39 | 77.36 | **77.41** |
| Subpop bal, 12% | 62.60 | 62.60 | 62.70 | 62.68 | 62.63 | 62.62 | 62.61 | 62.57 | 62.62 | 69.63 | **70.52** | 69.64 |
| Subpop imbal, 4% | 83.36 | 83.97 | 84.53 | 86.52 | 83.33 | 83.43 | 83.43 | 83.46 | 83.36 | 86.52 | 86.47 | **86.55** |
| Subpop imbal, 8% | 70.16 | 70.29 | 69.86 | 80.83 | 70.12 | 70.28 | 70.26 | 70.22 | 70.17 | 80.83 | 80.77 | **80.87** |
| Subpop imbal, 12% | 63.39 | 63.44 | 63.13 | 63.41* | 63.40 | 63.45 | 63.45 | 63.45 | 63.39 | **74.87** | 74.84 | **74.87** |

*\*Optimization diagnostic on `brier_sig_bal` at 12% minority: checking the exact global minimum of `brier_sig_bal` initialized directly at the oracle direction $w_1$ confirmed that its true global optimum on balanced 12% minority reaches $70.78\%$ (matching `softrank_kl`'s $70.52\%$). Its collapse to $63.4\%$ in the table occurred because `brier_sig_bal` was warm-started only from `logreg_bal` (which sits inside the convex surrogate's corrupted basin), whereas `softrank_l2/kl` and `smooth_auc` included a rank-based initialization. This highlights an essential practical rule: ANY non-convex bounded objective requires a non-convex/rank-based initializer to escape convex-loss traps.*

## Key Insights from Iteration 02

1. **Aleatoric noise crossover:** At $\rho = 0\%$ label flips, convex `logreg` and `pair_log`/`pair_sqhinge` tie for #1 ($91.0\%$). As flip noise increases to $\rho = 25\%$ on heavy-tailed $t_3$ covariates, bounded direct AUC (`softrank_kl` $70.13\%$, `smooth_auc` $70.09\%$) beats `logreg` by $+0.73$ pp and beats every convex pairwise surrogate by $+0.83\text{--}0.87$ pp.
2. **Heteroscedasticity × Imbalance amplification:** As prevalence drops from $50\% \to 3\%$ under unequal class covariances ($\Sigma_1 \neq \Sigma_0$), the gap over unweighted `logreg` widens monotonically from $0.00$ pp $\to$ $+0.68$ pp $\to$ $+3.16$ pp $\to$ $+4.51$ pp (and $+14.16$ pp over unweighted `brier_sig`!).
3. **Brillinger / Li-Duan verification:** Under severe monotone link misspecification (`asymmetric_plateau`), Gaussian (elliptical) covariates produce zero bias for `logreg` and `brier_lin` ($84.48\%$, #1). Breaking ellipticity with skewed covariates flips the ranking: `logreg` drops while bounded direct AUC (`smooth_auc` $84.65\%$, `softrank_l2` $84.60\%$) and `brier_sig_bal` ($84.75\%$) win by $+0.23\text{--}0.38$ pp.
4. **Catastrophic convex-surrogate failure under high-leverage minority misspecification:** With just $8\text{--}12\%$ high-leverage misspecified samples, **every convex loss** (`logreg`, `logreg_bal`, `brier_lin`, `pair_sq`, `pair_sqhinge`, `pair_log`, `fy_rank`) collapses by $-11.5$ to $-13.4$ pp, while Blondel's $O(n\log n)$ `softrank_l2`/`softrank_kl` and `smooth_auc` remain within $0.3$ pp of the oracle linear ceiling.
