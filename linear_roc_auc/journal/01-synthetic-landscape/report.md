# Iteration 01: Synthetic Landscape — Direct Linear ROC-AUC vs. Strictly Proper Scoring Rules

## Objective and Setup

We compare **11 linear binary classification methods** grouped into four mathematical families across **10 synthetic regimes** ($d = 10$, 12 independent random seeds per scenario, evaluated on a fixed $n_{\text{test}} = 20{,}000$ independent test set). Every method standardizes features strictly on the training fold and selects its $\ell_2$ penalty $\alpha \in [10^{-4}, 10^{2}]$ (13 log-spaced values) via 3-fold stratified cross-validation maximizing validation ROC-AUC. Non-convex direct AUC methods use descending-$\alpha$ homotopy continuation warm-started from convex and rank-based reference directions.

| Family | Method | Objective (standardized $s_i = x_i^\top w$) | Complexity / step | Convex? |
| --- | --- | --- | --- | --- |
| Strictly proper (univariate) | `logreg` | Unweighted log-loss $-\frac{1}{n}\sum [y_i \log\sigma(s_i+b) + (1-y_i)\log(1-\sigma(s_i+b))]$ | $O(nd)$ | Yes |
| Strictly proper (univariate) | `logreg_bal` | Class-balanced log-loss (inverse class frequency weights; Kotlowski et al. 2011) | $O(nd)$ | Yes |
| Strictly proper (univariate) | `brier_sig` | Unweighted Sigmoid-Brier $\frac{1}{n}\sum (y_i - \sigma(s_i+b))^2$ | $O(nd)$ | No (bounded) |
| Strictly proper (univariate) | `brier_lin` | Unweighted Linear Brier / Ridge $\frac{1}{n}\sum (y_i - s_i - b)^2$ | Closed form $O(nd^2)$ | Yes |
| Convex pairwise AUC | `pair_sq` | Pairwise squared AUC $\frac{1}{n_1 n_0}\sum (1-(s_i-s_j))^2$ (Ying et al. 2016) | Closed form $O(nd^2)$ | Yes |
| Convex pairwise AUC | `pair_sqhinge` | Pairwise squared-hinge $\frac{1}{n_1 n_0}\sum \max(0, 1-(s_i-s_j))^2$ (L2-RankSVM) | Exact $O(n\log n + nd)$ | Yes |
| Convex pairwise AUC | `pair_log` | Pairwise logistic $\frac{1}{n_1 n_0}\sum \log(1 + e^{-(s_i-s_j)})$ (RankNet / cAUROC) | Exact $O(n_1 n_0 + nd)$ | Yes |
| Blondel permutahedron | `fy_rank` | Convex Fenchel-Young loss on rank permutahedron $\mathcal{P}(\tilde{\rho})$ (Blondel 2019/2020) | Exact $O(n\log n + nd)$ | Yes |
| Blondel permutahedron | `softrank_l2` | Direct SoftRank-AUC via $\ell_2$ PAV projection onto $\mathcal{P}(\tilde{\rho})$ (Blondel et al. 2020) | Exact $O(n\log n + nd)$ | No (bounded) |
| Blondel permutahedron | `softrank_kl` | Direct SoftRank-AUC via KL PAV projection onto $\mathcal{P}(\tilde{\rho})$ (Blondel et al. 2020) | Exact $O(n\log n + nd)$ | No (bounded) |
| Direct smooth pairwise | `smooth_auc` | Direct Sigmoid-smoothed AUC $1 - \frac{1}{n_1 n_0}\sum \sigma(s_i - s_j)$ (Ma & Huang 2005) | Exact $O(n_1 n_0 + nd)$ | No (bounded) |

## Main Results

![Delta heatmap of test ROC-AUC vs Logistic Regression](delta_heatmap.svg)

Mean test ROC-AUC (%) across 12 seeds (parentheses show oracle linear ceiling when known analytically):

| Scenario | `logreg` | `logreg_bal` | `brier_sig` | `brier_lin` | `pair_sq` | `pair_sqhinge` | `pair_log` | `fy_rank` | `softrank_l2` | `softrank_kl` | `smooth_auc` | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Well-specified (bal) | 79.73 | **79.75** | 79.73 | 79.73 | 79.73 | 79.74 | 79.72 | 79.74 | 79.73 | 79.66 | 79.69 | 80.56 |
| 2. Well-specified (5% pos) | **82.37** | 82.12 | 81.54 | 82.34 | 82.21 | 82.15 | 82.13 | 82.34 | 82.11 | 81.89 | 82.19 | 83.60 |
| 3. 20% label flips (Gauss $X$) | 71.78 | 71.78 | **71.91** | 71.79 | 71.78 | 71.78 | 71.76 | 71.79 | 71.84 | 71.88 | 71.87 | 73.08 |
| 4. 15% label flips ($t_3$ $X$) | 77.88 | 77.86 | **78.31** | 77.44 | 77.40 | 77.62 | 77.73 | 77.55 | 78.27 | 78.16 | 78.29 | 79.22 |
| 5. Het. QDA (bal) | **82.60** | **82.60** | 82.49 | **82.60** | 82.59 | **82.60** | **82.60** | 82.59 | 82.47 | 82.35 | 82.43 | 83.15 |
| 6. Het. QDA (10% pos) | 79.01 | **81.70** | 68.32 | 76.19 | 81.66 | 81.69 | 81.68 | 76.17 | 81.56 | 81.45 | 81.46 | 82.63 |
| 7. Het. probit ($\sigma(X)$, imbal) | 85.56 | 85.68 | 85.39 | 85.56 | 85.66 | 85.67 | 85.66 | 85.57 | 85.71 | 85.62 | **85.72** | — |
| 8. Link misspec (skewed $X$) | 84.45 | 84.54 | **84.63** | 84.27 | 84.20 | 84.38 | 84.41 | 84.29 | 84.51 | 84.46 | 84.56 | 85.40 |
| 9. Nonlinear quadratic (20% pos) | 78.69 | 79.08 | 77.89 | 78.16 | 78.99 | **79.13** | 79.08 | 78.16 | 78.85 | 78.72 | 78.91 | — |
| 10. High-leverage minority (15%)* | 67.09 | 67.10 | **67.15** | 67.06 | 67.07 | 67.07 | 67.08 | 67.07 | 67.14 | 66.98 | 67.14 | — |

*\*Diagnostic note on Scenario 10: the 15% minority subpopulation had a clean orthogonal direction allowing all methods to partially separate it; when the minority subpopulation is smaller (8%) with leverage $5.0$ and weaker orthogonal separation, all convex losses collapse by $-13.7$ pp (to $64.1\%$) while bounded non-convex direct AUC (`softrank_kl`, `softrank_l2`, `smooth_auc`) hits the $77.8\%$ oracle ceiling. We sweep this systematically in Iteration 02.*

## Key Findings

1. **Well-specified logistic models favor MLE (`logreg`).** On balanced well-specified data all 11 methods tie within $0.07$ pp. Under 5% class imbalance (`well_spec_imbal`), unweighted `logreg` is #1 ($82.37\%$), beating balanced log-loss ($-0.25$ pp), pairwise surrogates ($-0.16$ to $-0.24$ pp), and Blondel SoftRank ($-0.27$ to $-0.48$ pp) because MLE achieves the Cramér-Rao variance lower bound when the model is correctly specified.
2. **Class-conditional heteroscedasticity + imbalance (`het_qda_imbal`) produces a massive $+2.69$ pp gain over unweighted `logreg` and $+13.38$ pp over unweighted `brier_sig`.** Because the exact linear ROC-AUC optimum for two Gaussians is $w^* \propto (\Sigma_1 + \Sigma_0)^{-1}(\mu_1 - \mu_0)$, unweighted OLS/Brier uses $(\pi \Sigma_1 + (1-\pi)\Sigma_0)^{-1}(\mu_1 - \mu_0)$ and ignores $\Sigma_1$ ($76.19\%$, $-2.82$ pp), while unweighted Sigmoid-Brier collapses to $68.32\%$ ($-10.69$ pp). Every balanced/pairwise method (`logreg_bal`, `pair_sq`, `pair_sqhinge`, `pair_log`, `softrank_l2/kl`, `smooth_auc`) recovers $81.45\text{--}81.70\%$.
3. **Hidden failure mode of convex Blondel Fenchel-Young (`fy_rank`) under class imbalance.** Across every imbalanced scenario, `fy_rank` tracks unweighted `brier_lin` to within $0.02$ pp ($76.17\%$ vs $76.19\%$ on `het_qda_imbal`; $78.16\%$ vs $78.16\%$ on `nonlinear_quad`). Algebraically, its target $\bar{r}(y)$ is an affine function of $y$ weighted by raw sample counts $n_1, n_0$, so its within-class Gini spread penalty scales as $n_0^2$ vs $n_1^2$.
4. **Heavy-tailed features + aleatoric label flips (`label_flip_t3`) expose EVERY convex surrogate — including convex pairwise AUC!** All convex methods (`logreg` $77.88\%$, `pair_log` $77.73\%$, `pair_sqhinge` $77.62\%$, `pair_sq` $77.40\%$) are degraded by unbounded loss on flipped high-leverage points, while **bounded non-convex losses** (`brier_sig` $78.31\%$, `smooth_auc` $78.29\%$, Blondel `softrank_l2` $78.27\%$) gain $+0.40\text{--}0.43$ pp over `logreg` and up to $+0.91$ pp over `pair_sq`.
5. **Next hypothesis (Iteration 02):** Pilot diagnostics revealed that adding class-balancing to Sigmoid-Brier (`brier_sig_bal`) fixes its $-10.7$ pp imbalance collapse while keeping its boundedness, yet 2D geometry checks showed `brier_sig_bal` still suffers single-threshold rotation bias under asymmetric heteroscedasticity. In Iteration 02 we add `brier_sig_bal` as a 12th baseline and run targeted sweeps over sample size $n$, dimensionality $d$, flip rate $\rho$, heteroscedasticity, link misspecification (elliptical vs skewed $X$), and high-leverage misspecified subpopulations.
