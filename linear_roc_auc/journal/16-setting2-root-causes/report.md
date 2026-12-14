# Iteration 16 — Educational Deep Dive into Setting 2: Root Causes of Direct ROC-AUC Gains

## Why This Deep Dive Matters

Across Iterations 01–12, **Setting 2** — heavy-tailed covariates, Positive-Unlabeled (PU) false negatives, and Missing-Not-At-Random (MNAR) tail label noise — emerged as the regime where bounded direct ROC-AUC objectives (`softrank_l2`, `smooth_auc`) and bounded class-balanced Brier (`brier_sig_bal`) most reliably beat unweighted and class-weighted log-loss (`logreg`, `logreg_bal`) **even after full $\ell_2$ tuning** (and, for pure label noise, even after rich nonlinear preprocessing!).

This iteration provides a self-contained, pedagogical presentation of the **three distinct mathematical root causes** behind Setting 2, backed by controlled diagnostic sweeps that measure not only test ROC-AUC, but also **hyperplane alignment $\cos(\hat{w}, w^*)$** and **top-1% tail gradient torque share**.

---

## Unifying Intuition: Gradient Torque vs. Score-Difference Invariance

For any linear model $s_i = w^\top x_i + b$, the gradient of an empirical risk $\mathcal{L}(s, y)$ with respect to $w$ is a sum of per-sample **gradient torques**:

$$\nabla_w \mathcal{L} = \sum_{i=1}^n \underbrace{g_i(s, y)}_{\text{score sensitivity}} \cdot \underbrace{x_i}_{\text{covariate lever arm}}$$

Three properties of $g_i(s, y)$ completely determine whether a loss survives Setting 2:

| Property | Convex Univariate (`logreg`, `logreg_bal`) | Convex Pairwise (`pair_sq`, `pair_sqhinge`) | Bounded Univariate (`brier_sig_bal`) | Bounded Direct AUC (`smooth_auc`, Blondel `softrank_l2`) |
| --- | --- | --- | --- | --- |
| **Tail gradient $\|g_i\|$ as $\|s_i\| \to \infty$** | $O(1)$ on misclassified points | $O(\|s_i\|)$ (unbounded!) | $O(e^{-\|s_i\|}) \to 0$ | $O(e^{-\|s_i - s_j\|}) \to 0$ / **exact $0$** (PAV singletons) |
| **Fixed absolute threshold $b$?** | Yes ($\sigma(0)=0.5$) | No (shift-invariant) | Yes ($\sigma(0)=0.5$) | **No** (purely pairwise / rank-based) |
| **Invariant to monotone link distortion $\tilde{\eta} = g(\eta)$?** | **No** (requires $\operatorname{logit}(\tilde{\eta})$ linear) | Partially (mean/var shift) | Partially (bounded) | **Yes** ($\operatorname{AUC}(s, \tilde{Y})$ affine in $\operatorname{AUC}(s, Y)$) |

---

## Root Cause 2A: Extreme Kurtosis & Heavy-Tailed Covariates

### Mechanism

1. **Diverging gradient torque in convex losses:** On a heavy-tailed feature distribution (Student-$t_\nu$ with $\nu \le 3$, or skewed log-normal / Pareto software metrics like `jm1` with 90th-percentile excess kurtosis $>1000$), the top 1% of samples have covariate norms $\|x_i\|$ that are $10\text{--}100\times$ larger than typical bulk samples.
   - For **`pair_sq`**, $|g_i| \propto |s_i - \bar{s}| \propto \|x_i\|$, so tail torque $\|g_i x_i\|$ scales as **$\|x_i\|^2$** — a single extreme point can dominate hundreds of bulk points.
   - For **`logreg`**, $|g_i| = |\sigma(s_i) - y_i|$ stays near $1.0$ whenever a heavy-tailed sample is mislabeled or follows a sub-linear true log-odds (e.g., true risk grows as $\log x$ while the raw linear score grows as $x$). Thus tail torque grows **linearly in $\|x_i\|$**.
2. **Why Blondel `softrank_l2` beats even `brier_sig_bal` on extreme right-skewed kurtosis (`jm1`):**
   - `brier_sig_bal` attenuates tail gradients via $\sigma(s_i)(1-\sigma(s_i))$, cutting tail torque dramatically — **but** it still anchors all scores to a single global intercept $b$ ($\sigma(0) = 0.5$). On severely skewed features, forcing an affine score $w^\top x + b$ to push bulk negatives below $0$ while keeping skewed positives calibrated near $1$ leaves residual tail leverage on extreme points (`1.8%` on `jm1`) and compresses the dense bulk.
   - **Blondel `softrank_l2`** solves isotonic Pool-Adjacent-Violators (PAV) projection on $s / \varepsilon$. Any extreme tail point separated by more than $\varepsilon$ from its neighbors becomes a **singleton PAV block**, whose gradient is **identically zero (`0.0%` on `jm1`)** — dedicating 100% of optimization capacity to ordering the dense overlapping bulk.

### Experimental Evidence

![Root Cause 2A: Extreme Kurtosis and Top-1% Tail Gradient Torque](root_cause_2a_kurtosis.svg)

| Regime | Excess Kurtosis ($p_{90}$) | `logreg` AUC (Top-1% Torque) | `pair_sq` AUC (Top-1% Torque) | `brier_sig_bal` AUC (Top-1% Torque) | `softrank_l2` AUC (Top-1% Torque) |
| --- | ---: | :---: | :---: | :---: | :---: |
| Student-$t$ ($\nu = \infty$, Gaussian) | 0.1 | 81.84% (1.5%) | 81.87% (1.5%) | 81.90% (1.3%) | **81.91%** (1.3%) |
| Student-$t$ ($\nu = 2.2$, +15% flips) | 387.5 | 71.16% (4.2%) | 70.95% (4.9%) | **71.52%** (3.2%) | 71.37% (**2.7%**) |
| Skewed LogNormal ($\sigma = 0.2$) | 0.9 | 81.82% (1.7%) | 81.83% (1.7%) | 81.84% (1.4%) | **81.84%** (1.2%) |
| Skewed LogNormal ($\sigma = 1.4$) | 332.0 | 76.97% (4.9%) | 76.19% (6.2%) | 77.90% (4.0%) | **77.91%** (**3.3%**) |
| Skewed LogNormal ($\sigma = 1.8$) | 624.9 | 75.16% (6.8%) | 73.92% (8.9%) | 76.84% (5.3%) | **77.05%** (**5.3%**) |
| **Real-World `jm1` (OpenML 1053)** | **1,004+** | 75.16% (10.0%) | 74.43% (**13.6%**) | 75.75% (1.8%) | **75.83%** (**0.0%**) |

**Takeaway on `jm1`:** Across the 5 methods on real `jm1`, top-1% tail gradient torque share ranks in the **exact inverse monotonic order** of test ROC-AUC: `pair_sq` (`13.6%` torque $\to$ `74.43%`), `logreg` (`10.0%` $\to$ `75.16%`), `logreg_bal` (`6.5%` $\to$ `75.37%`), `brier_sig_bal` (`1.8%` $\to$ `75.75%`), and **`softrank_l2` (`0.0%` torque $\to$ `75.83%`)**.

---

## Root Cause 2B: Positive-Unlabeled (PU) One-Sided False Negatives

### Mechanism: The Concave Log-Odds Ceiling vs. Monotonicity Invariance

Suppose the clean labels follow a **perfectly well-specified linear logistic model**:

$$\eta(x) = P(Y = 1 \mid x) = \sigma(w^{*\top} x + b^*)$$

In Positive-Unlabeled (PU) learning under the Selected Completely At Random (SCAR) assumption (Elkan & Noto, 2008), only a fraction $c \in (0, 1)$ of true positives are labeled ($S = 1$), while the remaining $(1 - c)$ positives remain unlabeled and are treated as negatives ($S = 0$). The observed conditional probability is scaled by $c$:

$$\tilde{\eta}(x) = P(S = 1 \mid x) = c \cdot \eta(x) = \frac{c}{1 + e^{-(w^{*\top} x + b^*)}}$$

Now compute the **true log-odds of the observed PU label $S$**:

$$\operatorname{logit}(\tilde{\eta}(x)) = \log\frac{c\,\eta(x)}{1 - c\,\eta(x)} = \underbrace{\log c + w^{*\top} x + b^*}_{\text{linear}} - \underbrace{\log\!\bigl(1 + (1 - c) e^{w^{*\top} x + b^*}\bigr)}_{\text{strongly CONCAVE ceiling!}}$$

As $z = w^{*\top} x + b^* \to +\infty$, $\operatorname{logit}(\tilde{\eta}(x))$ hits a **hard horizontal asymptote at $\log\!\frac{c}{1-c}$** (e.g., at $c = 0.5$, the observed log-odds can *never* exceed $0$; at $c = 0.2$, it can never exceed $-1.39$!).

- **Why `logreg` breaks:** A linear logistic model can only represent an *unbounded linear* log-odds $w^\top x + b$. Minimizing KL divergence against a concave ceiling forces `logreg` to severely flatten its slope in the high-score region — because every hidden positive ($S=0$) at large $z$ incurs a large, unbounded cross-entropy penalty $\log(1 + e^z)$.
  - By **Brillinger's Theorem (1982)**, when $X$ is strictly elliptical (Gaussian), the population minimizer of any link-misspecified convex loss still points along $w^*$ (up to finite-sample variance).
  - As soon as $X$ is **non-elliptical / skewed** (the norm in real tabular data), Brillinger's symmetry breaks and the concave ceiling **systematically rotates $\hat{w}_{\text{logreg}}$ away from $w^*$**!
- **Why direct ROC-AUC is mathematically immune:** Because $\tilde{\eta}(x) = c \cdot \eta(x)$ is a **strictly increasing** function of $\eta(x)$, the population PU ROC-AUC satisfies the exact affine identity (Sakai et al., 2018; Xie et al., TPAMI 2024):
  $$\operatorname{AUC}_{\text{PU}}(s) = (1 - \pi_{\text{unlab}}^+) \cdot \operatorname{AUC}_{\text{clean}}(s) + \frac{\pi_{\text{unlab}}^+}{2}$$
  Every ranking score $s(x)$ that maximizes empirical PU ROC-AUC **identically maximizes clean ROC-AUC**, without ever needing to model the nonlinear ceiling $\log(c / (1 - c))$. Bounded losses (`smooth_auc`, `softrank_l2`, `brier_sig_bal`) further suppress the variance from hidden positives sitting deep inside the high-score region.

### Experimental Evidence

![Root Cause 2B: PU Concave Log-Odds Ceiling and Brillinger Breakdown](root_cause_2b_pu_false_neg.svg)

| Covariate Geometry | Propensity $c$ | `logreg` AUC ($\cos$) | `brier_sig_bal` AUC ($\cos$) | `smooth_auc` AUC ($\cos$) | `softrank_l2` AUC ($\cos$) | Best Bounded Gain |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Elliptical Gaussian | 1.00 (clean) | **86.45%** (0.997) | 86.44% (0.996) | 86.45% (0.996) | 86.45% (0.996) | $+0.00$ pp |
| Elliptical Gaussian | 0.50 | 85.62% (0.986) | **85.76%** (0.989) | 85.74% (0.989) | 85.72% (0.989) | $+0.14$ pp |
| Elliptical Gaussian | 0.20 | 84.02% (0.949) | **84.55%** (0.962) | 84.46% (0.959) | 84.50% (0.959) | **$+0.53$ pp** |
| Skewed Non-Elliptical | 1.00 (clean) | **88.04%** (0.996) | 87.98% (0.995) | 87.99% (0.995) | 87.99% (0.995) | $-0.05$ pp |
| Skewed Non-Elliptical | 0.35 | 87.07% (0.964) | 87.41% (0.974) | 87.43% (0.975) | **87.44%** (**0.977**) | **$+0.37$ pp** |
| Skewed Non-Elliptical | 0.20 | 86.24% (0.943) | **86.55%** (**0.954**) | 86.35% (0.949) | 86.31% (0.949) | **$+0.31$ pp** |

---

## Root Cause 2C: MNAR Upper-Tail Label Noise (Intervention & Audit Confounding)

### Mechanism: Selective Tail Torque vs. Asymptotic Gradient Cutoff

In operational risk scoring (fraud prevention, clinical triage, predictive maintenance), label corruption is rarely uniform across $X$. Instead, it is **Missing/Mislabeled Not At Random (MNAR)** — most commonly **intervention/confounding bias**: the highest-risk cases ($z > q_{85}$) trigger human intervention or treatment, preventing the adverse outcome and flipping $Y=1 \to 0$ with probability $\rho_{\text{tail}}$ exclusively in the upper score tail.

Look at what happens to a single corrupted upper-tail negative ($y_{\text{obs}} = 0$) sitting at model score $z = +4$ with large covariate norm along $+w^*$:

- **Log-loss (`logreg`):** Incurs cross-entropy loss $\log(1 + e^{+4}) \approx 4.02$ and exerts a **saturated full-strength backward gradient** $|g(z)| = \sigma(+4) = 0.982$ multiplied by $+x_i$. As $\rho_{\text{tail}}$ grows from $0 \to 0.60$, these backward-pulling tail gradients physically **rotate $\hat{w}_{\text{logreg}}$ away from $w^*$** (cosine drops from `0.995` to `0.962`, a $15.8^\circ$ rotation!).
- **Bounded univariate (`brier_sig_bal`):** Because $|g(z)| = 2 w_0 \sigma(z)^2 (1 - \sigma(z))$ decays exponentially for large $z$, it resists the corrupted tail much better (`cos = 0.987`). However, because `brier_sig_bal` still tries to calibrate probabilities to the observed non-monotone dip $\tilde{\eta}(z) \approx 0.4$ in the upper tail, moderate-tail points ($z \in [1, 2.5]$) still pull $\hat{w}$ slightly off-axis.
- **Bounded Direct ROC-AUC (`smooth_auc`, Blondel `softrank_l2`):** A corrupted negative deep in the upper tail only forms inverted pairs with the small subset of positives *even higher* than it (and forms zero-gradient singleton blocks in `softrank_l2`). Meanwhile, the bulk ordering across $85\%$ of the distribution remains untouched — keeping **$\cos(\hat{w}, w^*) = 0.993$ even when 60% of upper-tail positives are flipped to negatives!**

### Experimental Evidence

![Root Cause 2C: MNAR Tail Label Noise Gradient Profile and Hyperplane Alignment](root_cause_2c_mnar_tail.svg)

| Upper-Tail Flip Rate $\rho_{\text{tail}}$ | `logreg` AUC ($\cos$) | `logreg_bal` AUC ($\cos$) | `brier_sig_bal` AUC ($\cos$) | `smooth_auc` AUC ($\cos$) | `softrank_l2` AUC ($\cos$) | Direct AUC Gain vs. `logreg` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 (clean) | **84.82%** (0.995) | 84.78% (0.994) | 84.81% (0.995) | 84.79% (0.994) | 84.80% (0.994) | $-0.02$ pp |
| 0.15 | 84.09% (0.990) | 84.01% (0.989) | 84.23% (0.994) | **84.26%** (**0.995**) | 84.24% (0.994) | $+0.17$ pp |
| 0.30 | 83.96% (0.986) | 83.85% (0.984) | 84.23% (0.994) | **84.26%** (**0.994**) | 84.23% (0.993) | $+0.30$ pp |
| 0.45 | 83.71% (0.978) | 83.52% (0.974) | 84.16% (0.992) | **84.24%** (**0.994**) | 84.20% (0.993) | $+0.53$ pp |
| 0.60 | 83.20% (0.962) | 82.93% (0.955) | 83.99% (0.987) | **84.22%** (**0.993**) | 84.21% (**0.993**) | **`+1.02 pp`** (`+0.23 pp` vs. BSB) |

*(Notice also a subtle lesson: `logreg_bal` actually performs **worse** than unweighted `logreg` under MNAR tail flips — `82.93%` vs. `83.20%` — because up-weighting the smaller positive class while still using an unbounded log-loss amplifies sensitivity to the corrupted tail!)*

---

## Summary Diagnostic Cheat Sheet for Setting 2

| Observed Pathology | Primary Mathematical Mechanism | Can Preprocessing Fix It? | Best Loss Without Preprocessing | Best Loss With Preprocessing |
| --- | --- | --- | --- | --- |
| **Extreme kurtosis / heavy tails** (`jm1`, Student-$t_3$) | Unbounded tail gradient torque $\|g_i x_i\|$; single-threshold compression | **Yes** (`QuantileTransformer`, `PowerTransformer`, `SquashingScaler`) | Blondel `softrank_l2` (`0.0%` tail torque) or `brier_sig_bal` | `logreg` / `brier_sig_bal` (tie after marginal transform) |
| **PU false negatives** (SCAR $c < 1$) | Concave log-odds ceiling $\le \log\frac{c}{1-c}$ + non-elliptical Brillinger breakdown | **No** (label shift persists in any feature space!) | `brier_sig_bal` / `smooth_auc` / `softrank_l2` | `brier_sig_bal` / `smooth_auc` / `softrank_l2` (still win!) |
| **MNAR upper-tail label noise** | Full-strength backward torque $\sigma(z)\approx 1$ on corrupted high-risk tail | **No** (non-monotone label corruption in feature space!) | `smooth_auc` / `softrank_l2` (`cos=0.993` at $\rho=0.60$) | `smooth_auc` / `softrank_l2` (still win!) |
