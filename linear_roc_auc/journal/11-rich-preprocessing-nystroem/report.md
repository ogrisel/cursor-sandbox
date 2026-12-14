# Iteration 11 — Explaining Iteration 10 & Testing Richer Preprocessing (`Nystroem`, `Power + Nystroem`, `Spline + Nystroem`)

## Motivation

Iteration 10 found three settings where direct linear ROC-AUC beat every strictly proper rule after full $\ell_2$ tuning (extreme heavy tails on raw features like `jm1`; severe imbalance + residual covariance asymmetry on `mammography + SplineTransformer`; and raw-space linear signals under PU / MNAR label noise). Here we answer two follow-up questions:

1. **Why did those exact results happen?** We measure knot density, tail saturation, and class-conditional covariance dispersion $\operatorname{tr}(\Sigma_1)/\operatorname{tr}(\Sigma_0)$ across feature spaces.
2. **How much still holds with richer nonlinear preprocessing?** We test 6 pipelines — `raw`, `PowerTransformer`, `SplineTransformer(knots="quantile")`, tuned `Nystroem(kernel="rbf")`, `PowerTransformer + Nystroem`, and `SplineTransformer(quantile) + Nystroem` — jointly tuning RBF bandwidth $\gamma \in \{0.15, 0.5, 2.0\}/d$ and $\ell_2$ regularization $\alpha$ by inner CV across 6 linear heads (`logreg`, `logreg_bal`, `brier_sig_bal`, `pair_sq`, `pair_sqhinge`, `softrank_l2`) plus a tuned `HistGradientBoostingClassifier` (`HGBDT`) reference.

---

## Part 1: Why Iteration 10 Behaved the Way It Did

1. **Why `brier_sig_bal` absorbed 70–100% of direct ROC-AUC's advantage over `logreg`:**
   - Unweighted `logreg` fails under two distinct mechanisms: (a) **class imbalance + heteroscedasticity** (where the unweighted logistic gradient is dominated by the majority covariance $\Sigma_0$), and (b) **unbounded linear-in-$x$ gradient pull** under heavy tails, high-leverage outliers, or PU false-negative ceilings ($\tilde{p}(x) \le 1-\rho_1 < 1$, where $-\log(1 - \sigma(s)) \approx s$ grows linearly as $s \to +\infty$).
   - `brier_sig_bal` fixes **both** mechanisms simultaneously at $O(n)$ cost: inverse-frequency weights remove the imbalance bias, and the squared sigmoid loss $(\sigma(s) - y)^2 \in [0, 1]$ has gradient $2(\sigma(s)-y)\sigma(s)(1-\sigma(s)) \to 0$ as $|s| \to \infty$, making it bounded and outlier-resistant with lower variance than pairwise/rank losses.
2. **Why `softrank_l2` beat `brier_sig_bal` on raw `jm1` (`kurt=1004`), and why `PowerTransformer` / quantile splines erased it:**
   - On raw `jm1`, `brier_sig_bal` applies one fixed sigmoid transition around $w^\top x + b = 0$; when raw code-complexity counts span 3+ orders of magnitude, a small set of extreme points sits far in the tail while 99% of points are compressed near $0$. Blondel's `softrank_l2` compares **order statistics across the full score spectrum** while PAV singleton blocks give exact zero gradient to extreme outliers.
   - In Iteration 10, `SplineTransformer` used default `knots="uniform"`: diagnostic measurement shows **`99.2%` of all `jm1` observations fall inside the leftmost 25% of the uniform feature range**, leaving 3 of 4 interior knots in empty outlier space. Switching to **`PowerTransformer`** (`72.75%`) or **`SplineTransformer(knots="quantile")`** (`72.64%`) Gaussianizes or spreads the knots across the actual density and immediately closes the raw-feature gap.
3. **Why `pair_sq` beat every proper rule on `mammography + Spline` — and why `Nystroem` flips it:**
   - Diagnostic covariance measurements on `mammography` (`2.3%` pos):
     - `raw` ($d=6$): `cov_contrast = 0.856`, **`tr(Σ1)/tr(Σ0) = 3.10`** (positives have $3.1\times$ the dispersion of negatives).
     - `spline_q` ($d=26$): `cov_contrast = 0.911`, **`tr(Σ1)/tr(Σ0) = 2.76`** — additive 1D splines cannot model multi-feature interactions, so massive class-covariance asymmetry persists in spline space, favoring `pair_sq`'s exact $(\Sigma_1 + \Sigma_0)^{-1}(\mu_1 - \mu_0)$ objective.
     - `nystroem` ($d=150$): `tr(Σ1)/tr(Σ0)` drops from `3.10` $\to$ **`1.22`**.
     - `spline_nystroem` ($d=150$): `tr(Σ1)/tr(Σ0)` drops to **`1.12`**.
   - Once the RBF kernel maps $x$ into a bounded Hilbert space ($\|\phi(x)\| \approx 1$) capable of expressing multi-feature interactions, the linear-in-$\phi(x)$ log-odds model becomes **well-specified** and class variances equalize — allowing **unweighted `logreg`** to reclaim Cramér-Rao MLE efficiency.
4. **Why `PowerTransformer` and `SplineTransformer` *hurt* on `pu_false_neg` and `mnar_tail_noise`:**
   - In those regimes, the true ranking function $w_*^\top x$ is already **strictly linear in raw $x$**; the misspecification lies in the **noisy label ceiling** $\tilde{p}(x) = (1 - \rho_1)\sigma(w_*^\top x)$ or MNAR tail flips, not in covariate geometry. Nonlinear feature expansions distort the true linear signal and give the classifier extra degrees of freedom to overfit label noise.

---

## Part 2: Rich Preprocessing Results on 6 Standout Real-World Datasets

![Real-world rich preprocessing comparison](real_rich_preprocessing.svg)

### Mean 5-Fold Test ROC-AUC (%) Across All 6 Real Datasets (`mammography`, `pc3`, `jm1`, `pc1`, `spambase`, `phoneme`)

| Preprocessing Pipeline | `logreg` | `logreg_bal` | `brier_sig_bal` | `pair_sq` | `pair_sqhinge` | `softrank_l2` | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `raw` | `84.05` | `84.30` | `84.75` | `84.03` | `84.28` | **`85.07`** | Direct AUC (`+1.02` vs `logreg`) |
| `PowerTransformer` | `84.35` | **`84.61`** | `84.49` | `84.58` | `84.47` | `84.59` | Tie (`logreg_bal` / `softrank_l2`) |
| `SplineTransformer(quantile)` | `86.11` | `86.32` | **`86.39`** | `86.09` | `86.17` | `86.29` | Proper (`brier_sig_bal`) |
| `Nystroem(rbf)` (tuned $\gamma$) | `87.08` | **`87.11`** | `87.00` | `86.99` | `87.08` | `86.43` | Proper (`logreg_bal`) |
| **`Power + Nystroem`** (tuned $\gamma$) | **`88.01`** | `87.68` | `87.80` | `87.69` | `87.73` | `87.65` | **Unweighted `logreg` (#1 overall!)** |
| `Spline(q) + Nystroem` (tuned $\gamma$) | `87.58` | **`87.86`** | `87.71` | `87.66` | `87.63` | `87.11` | Proper (`logreg_bal`) |

### Per-Dataset Best Kernel Pipeline vs. `HGBDT`

| Dataset | `HGBDT` ref. | Best Proper (`Power+Nys` / `Spl+Nys`) | Best Direct AUC (`Power+Nys` / `Spl+Nys`) | $\Delta$ Direct vs Proper |
| --- | --- | --- | --- | --- |
| **`mammography`** (2.3%) | `95.21` | **`logreg` + `Power+Nys`: `96.08`** | `pair_sq` + `Spl+Nys`: `95.92` | `-0.16` (proper beats HGBDT by `+0.87 pp`!) |
| **`pc3`** (10.2%) | `83.83` | **`logreg` + `Power+Nys`: `84.05`** | `pair_sq` + `Spl+Nys`: `82.98` | **`-1.07`** |
| **`jm1`** (19.3%) | `73.84` | `logreg_bal` + `Spl+Nys`: `73.35` | `pair_sq` + `Spl+Nys`: `73.38` | `+0.03` (virtual tie) |
| **`pc1`** (6.9%) | `82.47` | **`logreg_bal` + `Spl+Nys`: `84.66`** | `softrank_l2` + `Power+Nys`: `84.61` | `-0.05` (both beat HGBDT by `+2.1 pp`!) |
| **`spambase`** (39.4%) | `98.65` | **`logreg_bal` + `Power+Nys`: `98.33`** | `pair_sqhinge` + `Power+Nys`: `98.27` | `-0.06` |
| **`phoneme`** (29.3%) | `95.21` | `logreg` + `Spl+Nys`: `92.86` | `pair_sqhinge` + `Spl+Nys`: `92.87` | `+0.01` (virtual tie) |

**Headline conclusion on real data:** Adding tuned **`PowerTransformer + Nystroem(rbf)`** or **`SplineTransformer(quantile) + Nystroem(rbf)`** lifts mean ROC-AUC across these 6 datasets by **`+3.0` to `+4.0 pp`** (even beating `HGBDT` on `mammography`, `pc3`, and `pc1`!) — and **completely eliminates the advantage of direct ROC-AUC over strictly proper scoring rules!** In fact, **`Power + Nystroem` + unweighted `logreg` (`88.01%`)** wins #1 overall, and `softrank_l2` drops to last place (`87.11%`) in the $d=150$ `Spline + Nystroem` feature space due to higher finite-sample variance in 150 dimensions.

---

## Part 3: Synthetic Regimes — Geometric vs. Label-Noise Misspecification

![Synthetic rich preprocessing comparison](synth_rich_preprocessing.svg)

| Synthetic Regime | Misspecification Type | Best Raw Pipeline | Best Rich Pipeline (`Spline` / `Nystroem` / `Spl+Nys`) | `HGBDT` | What Wins? |
| --- | --- | --- | --- | --- | --- |
| `het_qda_5pct` | Geometric (quadratic) | `logreg_bal` (`80.33`) / `pair_sqhinge` (`80.20`) | **`logreg` + `Spline(q)`: `93.50`** (`Spl+Nys`: `92.52`) | `87.19` | Rich FE + unweighted `logreg` (`+13.2 pp`!) |
| `subpop_leverage` | Geometric (minority cluster) | `brier_sig_bal` (`67.54`) | **`logreg` + `Power+Nys`: `91.79`** | `91.32` | Rich FE + unweighted `logreg` (`+24.3 pp`!) |
| `messy_cocktail` | Mixed (3%, skew, het, 25% FN) | `softrank_l2` (`86.99`) | **`logreg` + `Spl+Nys`: `98.66`** | `98.07` | Rich FE + unweighted `logreg` (`+11.7 pp`!) |
| **`pu_false_neg`** | **Pure label ceiling (linear $X$)** | **`brier_sig_bal` (`80.67`) / `softrank_l2` (`80.39`)** | `brier_sig_bal` + `Nystroem` (`79.38`); `Spl+Nys` (`76.35`) | `74.01` | **Raw bounded loss beats all rich FE & HGBDT (`+4.3` to `+6.7 pp`)!** |
| **`mnar_tail_noise`** | **Pure MNAR label flips (linear $X$)** | **`brier_sig_bal` (`75.94`) / `softrank_l2` (`75.56`)** | `logreg_bal` + `Nystroem` (`74.93`); `Spl+Nys` (`72.04`) | `70.19` | **Raw bounded loss beats all rich FE & HGBDT (`+3.9` to `+5.8 pp`)!** |

## Bottom Line

**With tuned rich preprocessing (`PowerTransformer + Nystroem` or `SplineTransformer(quantile) + Nystroem`), almost all geometric and heavy-tail advantages of direct ROC-AUC vanish — and unweighted `logreg` becomes the #1 head (`88.01%` mean across the 6 standout datasets, beating HGBDT on 3 of 6)!** Direct ROC-AUC (and bounded `brier_sig_bal`) remains genuinely advantageous only when:
1. **The model must stay linear on raw features** (interpretability / regulatory constraints / extreme scale), or
2. **The true ranking function is already simple/linear while the misspecification is purely in the labels** (PU false negatives, MNAR tail flips), where rich nonlinear preprocessing and HGBDT both overfit the noisy labels.
