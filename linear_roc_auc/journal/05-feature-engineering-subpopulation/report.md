# Iteration 05 — Feature Engineering vs. Bounded Direct ROC-AUC under Subpopulation Misspecification

## Motivation

Iterations 01–03 showed that a high-leverage minority subpopulation with reversed labels can severely degrade convex linear losses. A natural practical question is whether **standard scikit-learn feature-engineering pipelines** (`PowerTransformer`, `SplineTransformer`, `Nystroem`, `PolynomialFeatures`) resolve this misspecification directly — and whether the choice of loss (`logreg` vs. Blondel `softrank_l2`) still matters once the feature map is flexible enough.

## Experimental Setup

We evaluate 4 scenarios ($d = 10$, 5 seeds, $40{,}000$-row test set, 3-fold stratified CV for regularization/kernel hyperparameters):

1. **High-leverage minority (`lev=5`, `n=2000`):** Mirrors `src/dgp.py::make_nonlinear_subpopulation`: 85% majority drawn from $\mathcal{N}(0, I_d)$ with $P(y=1\mid x)=\sigma(3 w^\top x)$, plus 15% minority clusters at $\pm 5 w \mp 2.5 e_\perp$ ($\sigma=0.4$) with reversed deterministic labels.
2. **High-leverage minority (`lev=5`, `n=500`):** Same DGP at smaller sample size.
3. **Weak-offset minority (`lev=1`, `n=2000`):** Minority clusters at $\pm 1 w \mp 0.5 e_\perp$, partially overlapping the majority.
4. **Fully overlapping minority (`n=2000`, unidentifiable control):** 15% reversed-label minority drawn from the exact same $\mathcal{N}(0, I_d)$ covariate distribution as the majority, so subpopulation membership is not identifiable from $x$.

Each scenario includes the **closed-form Bayes-optimal scorer** of the generating mixture and the **oracle linear direction** $w$.

![Feature engineering vs. bounded direct ROC-AUC under subpopulation misspecification](fe_subpop_comparison.svg)

## Results (Test ROC-AUC %, Mean $\pm$ Std across 5 Seeds)

| Method | `lev=5, n=2000` (All / Main / Min.) | `lev=5, n=500` (All) | `lev=1, n=2000` (All) | Fully overlapping (All) |
| --- | --- | --- | --- | --- |
| `logreg (raw)` | 67.92 ± 0.19 (60.05 / 99.98) | 66.43 ± 1.28 | 75.34 ± 0.22 | 79.24 ± 0.10 |
| `Blondel softrank_l2 (raw)` | 67.99 ± 0.16 (61.08 / 99.91) | 65.87 ± 1.63 | 75.38 ± 0.17 | 79.23 ± 0.11 |
| `logreg + PowerTransformer` | 67.92 ± 0.19 (60.06 / 99.98) | 66.43 ± 1.28 | 75.33 ± 0.22 | 79.24 ± 0.11 |
| `logreg + PolynomialFeatures(2)` | 66.05 ± 0.30 (58.55 / 99.69) | 61.29 ± 2.19 | 74.00 ± 0.32 | 78.01 ± 0.19 |
| `logreg + SplineTransformer` | 90.58 ± 0.12 (87.81 / 99.69) | 88.66 ± 0.42 | 79.13 ± 0.25 | 78.34 ± 0.16 |
| `Blondel softrank_l2 + Spline` | 90.69 ± 0.18 (88.04 / 99.48) | 87.79 ± 0.65 | 78.77 ± 0.42 | 78.58 ± 0.09 |
| `logreg + Nystroem RBF` | **93.04 ± 0.18** (90.54 / 99.99) | **90.89 ± 0.14** | **88.68 ± 0.22** | 79.14 ± 0.19 |
| `HistGradientBoosting` | 92.15 ± 0.21 (89.24 / 100.00) | 90.23 ± 0.43 | 87.41 ± 0.31 | 75.05 ± 0.24 |
| `Oracle linear w` | 66.37 ± 0.09 (91.86 / 0.00) | 66.37 ± 0.09 | 75.02 ± 0.14 | 79.39 ± 0.07 |
| `Bayes-optimal` | 94.12 ± 0.09 (91.86 / 100.00) | 94.12 ± 0.09 | 92.35 ± 0.09 | 79.39 ± 0.07 |

## Key Findings

1. **Identifiable subpopulation misspecification is solved by feature engineering, not by changing the loss.** When the minority sits in a distinct region of feature space (`lev=5` or `lev=1`), `logreg + Nystroem RBF` reaches $93.04\%$ (within $1.1$ pp of the $94.12\%$ Bayes ceiling) and `logreg + SplineTransformer` (with `extrapolation="linear"`) reaches $90.58\%$. Once splines are added, `logreg` ($90.58\%$) and Blondel `softrank_l2` ($90.69\%$) effectively tie.
2. **Not all feature transforms help.** `PowerTransformer` (per-feature monotone Yeo-Johnson) cannot undo a sign reversal in a joint linear projection ($67.92\%$), and degree-2 `PolynomialFeatures` slightly hurts ($66.05\%$) because quadratic terms do not express a tail reversal.
3. **When the minority is unidentifiable from $x$, flexibility hurts.** On the fully overlapping reversed-label control, the Bayes-optimal ranking is monotone in $w^\top x$ ($79.39\%$). Raw `logreg` ($79.24\%$) and raw `softrank_l2` ($79.23\%$) match Bayes, while splines, polynomials, and `HistGradientBoosting` lose $0.9\text{--}4.2$ pp to variance.
4. **Geometry dependence of the bounded-loss advantage.** Unlike the Iteration 02 sweep (where raw `softrank_l2` beat `logreg` by $+7.9\text{--}13.4$ pp), raw `softrank_l2` ties `logreg` here ($67.99\%$ vs. $67.92\%$) because the 15% minority has a clean orthogonal separation along $e_\perp$.

## Reproducibility

```bash
pixi run python experiments/exp05_feature_engineering_subpop.py
```

Raw outputs: [`results.json`](results.json).
