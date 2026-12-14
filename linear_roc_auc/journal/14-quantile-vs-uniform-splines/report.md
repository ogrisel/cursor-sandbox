# Iteration 14 — Quantile Splines vs. Uniform Splines in scikit-learn Pipelines

## Motivation

Iteration 11 uncovered a striking failure mode of scikit-learn's default `SplineTransformer(knots="uniform")` on heavy-tailed tabular features (`jm1`, kurtosis $>1000$): because uniform knots span $[\min(x), \max(x)]$, a handful of extreme values push 99%+ of the training data into a single leftmost interval, starving the B-spline basis of resolution in the dense bulk.

This iteration systematically studies:

1. **`SplineTransformer(knots="quantile")` vs. `SplineTransformer(knots="uniform")`** across 12 real-world OpenML datasets and 3 downstream pipelines:
   - Additive `LogisticRegression` ($\ell_2$-tuned), measuring both **ROC-AUC** and **Log-loss**.
   - Additive `brier_sig_bal` ($\ell_2$-tuned).
   - Kernel interaction pipeline `Preproc -> Nystroem(RBF, gamma-tuned) -> LogisticRegression`.
2. **Two-stage marginal-normalization alternatives before uniform splines:**
   - `PowerTransformer(yeo-johnson) -> Spline(uniform)`
   - `QuantileTransformer(output_distribution="normal") -> Spline(uniform)`
   - `QuantileTransformer(output_distribution="uniform") -> Spline(uniform)`
   - `SquashingScaler(max_absolute_value=3.0) -> Spline(uniform)` (skrub / RealMLP / TabICL)
3. **Whether `knots="quantile"` would be a better default for `SplineTransformer` in scikit-learn**, audited across 6 targeted synthetic stress tests (periodic uniform, Gaussian nonlinear, heavy-tailed log-normal, single $60\sigma$ outlier, 75% zero-inflated, and low-cardinality discrete), plus knot-utilization, duplicate-knot, condition-number, extrapolation, and timing diagnostics.

---

## Experimental Setup

- **12 real-world OpenML datasets** (5-fold stratified CV, 3-fold inner CV for $\ell_2$ $\alpha \in [10^{-4}, 10^2]$ and kernel $\gamma \in \{0.15, 0.5, 2.0\} / d_{\text{in}}$): `mammography`, `jm1`, `spambase`, `pc1`, `pc3`, `kc1`, `phoneme`, `pima`, `blood`, `ionosphere`, `wilt`, `qsar_biodeg`.
- **Nystroem RBF subset** ($N = 150$ components): `mammography`, `jm1`, `spambase`, `pc3`, `phoneme`, `ionosphere`.
- **Default spline configuration:** `n_knots=5, degree=3, include_bias=False, extrapolation="constant"`, plus an ablation over `n_knots in {5, 8}` and `extrapolation in {"constant", "linear"}` on 4 key datasets.
- **Script:** `experiments/exp14_quantile_vs_uniform_splines.py`; data saved in `results.json`.

---

## Results

### Part A: 12 Real-World OpenML Datasets

| Preprocessor | LogReg AUC (%) | LogReg Log-loss | Brier-sig-bal AUC (%) | Nystroem (6 ds) AUC (%) | W / T / L vs. Unif (LogReg) | Mean Fit (ms) | Max-Interval Mass (%) | Duplicate Knots (%) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `Raw (StdScaler)` | 85.20 | 0.3291 | 85.62 | 89.74 | 3W / 0T / 9L | 2.67 | — | — |
| `PowerTrans.` | 85.37 | 0.3172 | 85.24 | **90.18** | 4W / 1T / 7L | 259.63 | — | — |
| `Quantile(norm)` | 84.18 | 0.3254 | 84.29 | 89.73 | 3W / 1T / 8L | 68.48 | — | — |
| `Spline(uniform)` *(default)* | 87.03 | 0.2928 | 87.02 | 89.84 | — | 10.89 | 82.6 | 0.0 |
| **`Spline(quantile)`** | **87.14** | **0.2853** | **87.19** | **89.96** | **7W / 0T / 5L** | **8.60** | 43.5 | **17.5** |
| **`Power -> Spline(unif)`** | **87.22** | 0.2882 | 86.99 | **90.09** | 6W / 0T / 6L | 265.80 | 55.8 | 0.0 |
| `QT(norm) -> Spline(unif)` | 87.10 | 0.2943 | 86.98 | 89.68 | 6W / 1T / 5L | 80.89 | 55.1 | 0.0 |
| `QT(unif) -> Spline(unif)` | 87.06 | 0.2888 | 86.80 | 89.90 | 6W / 2T / 4L | 71.94 | **38.3** | 0.0 |
| `Squash -> Spline(unif)` | 87.05 | 0.2879 | 86.94 | 89.68 | 6W / 1T / 5L | 10.33 | 63.7 | 0.0 |

![Real-world 12-dataset spline comparison](real12_spline_comparison.svg)

Key observations across the 12 real-world datasets:

1. **`Spline(quantile)` outperforms `Spline(uniform)` across every aggregate metric:**
   - **Additive `LogReg` ROC-AUC:** `+0.11 pp` (`87.14%` vs. `87.03%`, `7W / 5L`), with largest gains on heavy-tailed datasets (`kc1`: `+0.98 pp`, `jm1`: `+0.61 pp`, `pc1`: `+0.32 pp`, `phoneme`: `+0.31 pp`, `spambase`: `+0.22 pp`).
   - **Additive `LogReg` Log-loss:** **`0.2853` vs. `0.2928` (`-0.0075`)** — the best calibrated log-loss of all 9 preprocessors!
   - **Additive `brier_sig_bal` ROC-AUC:** **`87.19%` vs. `87.02%` (`+0.17 pp`)**, #1 overall among all additive pipelines.
   - **`Preproc + Nystroem RBF` (6 datasets):** `89.96%` vs. `89.84%` (`jm1`: `73.44%` vs. `72.81%`, `spambase`: `98.01%` vs. `97.68%`, `mammography`: `95.52%` vs. `95.34%`).
   - **Fit speed:** `8.60 ms` vs. `10.89 ms` — vectorized `np.nanpercentile` is actually slightly *faster* than scikit-learn's per-feature `for`-loop min/max computation in `_get_base_knot_positions`.
2. **Two-stage pipelines (`Power -> Spline(unif)`, `QT(unif) -> Spline(unif)`, `Squash -> Spline(unif)`):**
   - **`Power -> Spline(unif)`** achieves the highest additive `LogReg` ROC-AUC (`87.22%`) and highest spline+Nystroem ROC-AUC (`90.09%`), with zero duplicate knots, at the cost of a **$30\times$ slower fit** (`265.8 ms` vs. `8.6 ms` due to Yeo-Johnson MLE per feature).
   - **`QT(unif) -> Spline(unif)`** achieves the most balanced knot spacing (**`38.3%`** mean max-interval mass vs. **`82.6%`** for raw uniform splines, ideal 4-interval uniform = `25%`), and dominates heavily skewed/nonlinear datasets (`spambase`: `98.38%`, `phoneme`: `89.11%`, `mammography`: `94.35%`, `qsar_biodeg`: `92.79%`).
   - **`Squash -> Spline(unif)`** is almost as fast as `SplineTransformer` alone (`10.33 ms`), has `0.0%` duplicate knots, and ties or beats raw `Spline(uniform)` on Log-loss (`0.2879`) and heavy-tailed datasets (`mammography`: `94.39%`, `spambase`: `98.13%`, `jm1`: `72.67%`).

---

### Part B: Synthetic Default-Audit Stress Tests

| Synthetic Regime | `Spline(unif)` | `Spline(quant)` | `Power -> Sp(U)` | `QT(norm) -> Sp(U)` | `QT(unif) -> Sp(U)` | `Squash -> Sp(U)` | `cond(unif)` / `cond(quant)` | `dup_knots(quant)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Uniform Periodic ($\sin/\cos$) | 82.80% | 82.72% | 82.59% | **70.88%** | 82.64% | **82.92%** | 76 / 76 | 0.0% |
| Gaussian Nonlinear | **84.38%** | 84.37% | 84.37% | 84.12% | 84.05% | 84.30% | 178 / 217 | 0.0% |
| Heavy-Tailed LogNormal | 74.61% | 83.31% | **83.52%** | 83.06% | 83.49% | 81.79% | 1,279 / 921 | 0.0% |
| Gaussian + 1 Outlier ($60\sigma$) | 82.60% | 82.77% | 83.24% | 82.70% | 83.03% | **83.37%** | 141 / **5,365,732** | 0.0% |
| Zero-Inflated (75% zeros) | 65.01% | **63.51%** | 65.96% | 66.83% | **67.06%** | 65.84% | 5,037 / 492 | **64.6%** |
| Low-Card. Discrete + Cont. | **75.95%** | 75.85% | 75.81% | 75.69% | 75.78% | **75.95%** | 311 / 306 | 26.4% |

![Synthetic default-audit stress tests and knot utilization diagnostics](synth_and_knot_diagnostics.svg)

This stress test reveals **three crucial mathematical mechanisms**:

1. **Why `QT(normal) -> Spline(uniform)` fails catastrophically on bounded uniform distributions (`-11.92 pp` on Uniform Periodic!):**
   `QuantileTransformer(output_distribution="normal")` maps the $0.001$ and $0.999$ quantiles out to $\pm 5.2\sigma$. When `SplineTransformer(knots="uniform")` then places 5 equally spaced knots between $-5.2$ and $+5.2$, the knots land at $\{-5.2, -2.6, 0, +2.6, +5.2\}$ — meaning **99.1% of the data** (between $-2.6$ and $+2.6$) falls into just the two central intervals, recreating the exact knot-collapse problem that uniform splines have on heavy-tailed data! By contrast, **`QT(uniform) -> Spline(uniform)`** maps $x \mapsto \hat{F}(x) \in [0, 1]$, placing uniform knots at exact quantiles in rank coordinates with **unit spacing $h = 1/(K-1)$** — avoiding both tail stretching *and* asymmetric raw-$x$ interval widths.
2. **Duplicate-knot collapse of `Spline(quantile)` on zero-inflated features (`-1.50 pp` vs. uniform, `-3.55 pp` vs. `QT(unif) -> Spline(unif)`):**
   When 75% of values are exact zeros, `np.percentile(x, [0, 25, 50, 75, 100])` produces `[0, 0, 0, 0, x_max]`. Three of the four spline intervals have **zero width** (`dup_knots = 64.6%`), reducing the cubic spline to a single raw-scale interval on the nonzero tail. Across the 12 real OpenML datasets, **`17.5%` of all quantile-spline intervals are zero-width duplicates** (driven by zero-inflated columns in `spambase`, `pc3`, `kc1`, `qsar_biodeg`). Meanwhile, `QT(unif) -> Spline(unif)` smoothly maps the positive tail across $[0.75, 1.0]$ with non-degenerate spacing and beats `Spline(quantile)` by `+3.55 pp` (`67.06%` vs. `63.51%`).
3. **Boundary-knot conditioning blow-up of `Spline(quantile)` under a single extreme outlier (`cond = 5.37e6`):**
   Even with `knots="quantile"`, scikit-learn places the outer boundary knots at the **0th and 100th percentiles** ($\min$ and $\max$). With a single $60\sigma$ training outlier, the interior knots sit near $[-0.67, 0, +0.67]$ while the rightmost knot jumps to $+60$, creating a $90:1$ interval-width ratio and a nearly singular boundary B-spline column (`cond = 5.37e6`, versus `141` for uniform and well-conditioned bases for `Squash -> Spline(unif)`).

---

### Part C: `n_knots` (5 vs. 8) and `extrapolation` (`constant` vs. `linear`)

| Dataset | `Unif (k=5, const)` | `Unif (k=5, lin)` | `Unif (k=8, const)` | `Quant (k=5, const)` | `Quant (k=5, lin)` | `Quant (k=8, const)` | `QT(U)+Sp (k=5, const)` | `QT(U)+Sp (k=8, const)` | `Squash+Sp (k=8, const)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jm1` | 72.03% | 71.99% (`max|Z|=3.0`) | 72.39% | 72.60% | 72.57% | 72.68% | 72.72% | 72.57% | **72.78%** |
| `spambase` | 97.69% | 97.60% (`max|Z|=6.9`) | 97.60% | 97.94% | 97.92% | 98.38% | 98.38% | **98.39%** | 98.02% |
| `mammography` | 93.71% | 93.32% (`max|Z|=1.6`) | 94.17% | 94.00% | 94.00% | **94.67%** | 93.80% | 94.05% | 94.36% |
| `phoneme` | 88.00% | 88.00% | 88.57% | 88.31% | 88.31% | 89.54% | 89.11% | **89.55%** | 88.97% |

- Increasing `n_knots` from 5 to 8 **helps `Spline(quantile)` substantially** (`spambase`: `97.94% -> 98.38%`, `mammography`: `94.00% -> 94.67%`, `phoneme`: `88.31% -> 89.54%`), whereas `Spline(uniform)` barely moves or even degrades on `spambase` (`97.69% -> 97.60%`) because the extra knots still land in empty tail space.
- `extrapolation="constant"` (scikit-learn's default) is **strictly safer** than `"linear"` on heavy-tailed features (`unif` linear extrapolation produces `max|Z_te| = 6.90` on `spambase` and `-0.39 pp` on `mammography`). Both `QT(unif) -> Spline(unif)` and `Squash -> Spline(unif)` automatically bound test inputs, keeping `max|Z_te| <= 1.13` even under linear extrapolation.

---

## Verdict: Would `knots="quantile"` Be a Better Default in scikit-learn?

**Yes — with two targeted caveats that scikit-learn should address if changing the default:**

1. **Strong case for changing the default to `knots="quantile"`:**
   - **No meaningful downside on clean data:** On uniform periodic and clean Gaussian nonlinear signals, `knots="quantile"` matches `knots="uniform"` within `0.01–0.08 pp`.
   - **Substantial upside on real-world and skewed tabular data:** Beats `knots="uniform"` on 12 OpenML datasets in ROC-AUC (`+0.11 pp` additive LogReg, `+0.17 pp` `brier_sig_bal`, `+0.12 pp` Nystroem), improves Log-loss (`-0.0075`), wins by `+8.70 pp` on heavy-tailed log-normal features, scales far better to `n_knots=8`, and fits slightly faster (`8.6 ms` vs. `10.9 ms`).
   - Note that `extrapolation="periodic"` (cyclical time features like hour-of-day or day-of-year) inherently requires uniform spacing and should keep uniform knots (or explicitly warn/error if paired with `knots="quantile"`).
2. **Two edge cases to harden in `SplineTransformer(knots="quantile")`:**
   - **Duplicate knots on zero-inflated / low-cardinality columns (`17.5%` of intervals across real datasets, `-1.50 pp` on 75%-zero data):** Deduplicating interior knots (or computing quantiles over *unique* values / falling back to uniform knots across the nonzero range when repeated quantiles collapse intervals) would recover the lost resolution without breaking `BSpline`.
   - **0th/100th percentile boundary sensitivity (`cond > 5e6` on a single outlier):** Placing outer knots at `min`/`max` leaves the boundary spline interval vulnerable to single outliers. Either soft-clipping inputs first (`SquashingScaler -> Spline(uniform)`), transforming to rank space (`QuantileTransformer(output_distribution="uniform") -> Spline(uniform)`), or offering robust outer-quantile bounds (e.g. `1%–99%` with `extrapolation="constant"`) eliminates this conditioning spike.

### Practical Pipeline Recommendations

- **Fast, single-transformer default:** `SplineTransformer(n_knots=5..8, knots="quantile", extrapolation="constant")` (best Log-loss, fast `8.6 ms`, strong with both `LogReg` and `brier_sig_bal`).
- **Best overall accuracy with zero knot collapse on skewed/zero-inflated data:**
  - `make_pipeline(QuantileTransformer(output_distribution="uniform"), SplineTransformer(knots="uniform"))` (best interval balance, strictly bounded, immune to zero-inflation knot collapse and outliers), or
  - `make_pipeline(PowerTransformer(), SplineTransformer(knots="uniform"))` (highest additive LogReg and Nystroem ROC-AUC when `~260 ms` fit cost is acceptable), or
  - `make_pipeline(SquashingScaler(), SplineTransformer(knots="uniform"))` (fast `10 ms`, preserves inlier metric spacing, #1 under single-outlier spikes and uniform periodic signals).
- **Avoid:** `QuantileTransformer(output_distribution="normal") -> SplineTransformer(knots="uniform")`, which stretches tails to $\pm 5.2\sigma$ and collapses uniform knots on bounded/uniform features (`-11.9 pp`).
