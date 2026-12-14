# Iteration 19 — Interactive Tutorial: Root Cause 2C (MNAR Upper-Tail Label Noise)

This iteration provides a self-contained, executable Python tutorial illustrating **Root Cause 2C: MNAR Upper-Tail Label Noise (Intervention & Audit Confounding)** from [Iteration 16](../16-setting2-root-causes/report.md).

## Rendered Tutorial & Executable Notebook

- **Rendered HTML Tutorial (open directly in browser):** [mnar_upper_tail_tutorial.html](mnar_upper_tail_tutorial.html)
- **Executable Jupyter Notebook:** [mnar_upper_tail_tutorial.ipynb](mnar_upper_tail_tutorial.ipynb)
- **Generator script:** `linear_roc_auc/experiments/build_exp19_mnar_tutorial.py`

## What the Tutorial Covers

The notebook uses only standard scientific Python (`numpy`, `scipy`, `matplotlib`, `scikit-learn`) and walks step by step through:

1. **The Intervention Paradox (MNAR Upper-Tail DGP):** When an operational policy intervenes on the highest-risk cases ($z > q_{85}$), it prevents adverse outcomes and flips $Y = 1 \to 0$ with probability $\rho_{\text{tail}}$ exclusively in the upper tail, producing a non-monotone dip in observed positive probability $\tilde{\eta}(z)$.
2. **Gradient Torque Mechanism:** Plots $|g(z)|$ on a corrupted upper-tail negative ($y_{\text{obs}} = 0$), contrasting log-loss's saturated full-strength backward pull ($|g(z)| = \sigma(z) \to 1$) against exponential cutoff in `brier_sig_bal`, pairwise damping in `smooth_auc`, and exact zero-gradient PAV singleton blocks in Blondel's `softrank_l2`.
3. **2D Geometric Visualization:** Fits all five linear objectives (`logreg`, `logreg_bal`, `brier_sig_bal`, `smooth_auc`, `softrank_l2`) on a 2D dataset at $\rho_{\text{tail}} = 0.60$ and plots the physical rotation of $\hat{w}$ away from $w^*$.
4. **Multi-Seed Quantitative Sweep ($d = 10$, 5 seeds) & Nonlinear Overfitting Trap:** Evaluates clean test ROC-AUC and hyperplane alignment $\cos(\hat{w}, w^*)$ across $\rho_{\text{tail}} \in \{0.0, 0.15, 0.30, 0.45, 0.60\}$, including `HistGradientBoostingClassifier`:

| $\rho_{\text{tail}}$ | `logreg` | `logreg_bal` | `brier_sig_bal` | `smooth_auc` | `softrank_l2` | `hgbdt` (nonlinear) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | **86.44%** | 86.42% | 86.40% | 86.41% | 86.40% | 83.41% |
| 0.15 | 86.26% | 86.32% | 86.32% | **86.34%** | 86.32% | 82.05% |
| 0.30 | 86.11% | 86.22% | 86.26% | **86.28%** | 86.26% | 80.99% |
| 0.45 | 85.86% | 86.09% | 86.20% | 86.22% | **86.27%** | 79.43% |
| 0.60 | 85.31% | 85.73% | 85.94% | 85.99% | **86.11%** | 77.13% |

At $\rho_{\text{tail}} = 0.60$, Blondel `softrank_l2` drops only `-0.29 pp` (`86.11%`, `+0.80 pp` over `logreg`), while `HistGradientBoostingClassifier` faithfully memorizes the non-monotone upper-tail dip and drops `-6.28 pp` (`77.13%`).
