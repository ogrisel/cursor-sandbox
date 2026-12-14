"""Iteration 02: Targeted sweeps across n, d, aleatoric noise, heteroscedasticity, and misspecification.

Includes all 12 methods (adding brier_sig_bal) and parallelizes across seeds via joblib.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dgp import (
    make_heteroscedastic_probit,
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_link_misspec_single_index,
    make_well_specified_logistic,
)
from src.eval_harness import select_alpha_cv
from src.models import CORE_METHODS
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "02-parameter-sweeps"

# Use 9 log-spaced alphas for fast, clean sweeps across many grid points
SWEEP_ALPHAS = np.logspace(-4, 2, 9)

# Representative subset for clean line plots (all 12 computed & saved in JSON)
PLOT_METHODS = [
    ("logreg", "Log-loss (unw.)", "#1f77b4", "-", "o"),
    ("logreg_bal", "Log-loss (bal.)", "#1f77b4", "--", "s"),
    ("brier_sig", "Sigmoid-Brier (unw.)", "#ff7f0e", "-", "^"),
    ("brier_sig_bal", "Sigmoid-Brier (bal.)", "#ff7f0e", "--", "v"),
    ("pair_sqhinge", "Pairwise Sq-Hinge", "#2ca02c", "-", "D"),
    ("softrank_l2", "Blondel SoftRank-L2", "#d62728", "-", "P"),
    ("softrank_kl", "Blondel SoftRank-KL", "#9467bd", "--", "X"),
    ("smooth_auc", "Smooth Sigmoid AUC", "#8c564b", ":", "*"),
]


def _make_subpop_clean(
    n: int, d: int = 10, outlier_frac: float = 0.08, leverage: float = 5.0, prevalence: float = 0.5, seed: int = 0
):
    """Majority clean logistic subpopulation + high-leverage oppositely-oriented minority."""
    r = np.random.default_rng(seed)
    w1 = np.zeros(d)
    w1[0] = 1.0
    w2 = np.zeros(d)
    w2[1] = 1.0
    n_out = int(round(outlier_frac * n))
    n_main = n - n_out
    Xm = r.standard_normal((n_main, d))
    b_shift = 0.0 if abs(prevalence - 0.5) < 1e-6 else -3.0
    ym = (r.random(n_main) < expit(3.0 * (Xm @ w1) + b_shift)).astype(np.float64)
    if n_out == 0:
        return Xm, ym, {"w_oracle": w1}
    n1 = max(1, int(round(prevalence * n_out)))
    n0 = max(1, n_out - n1)
    n_out = n1 + n0
    Xo1 = r.standard_normal((n1, d)) * 0.5 - leverage * w1 + 2.0 * w2
    Xo0 = r.standard_normal((n0, d)) * 0.5 + leverage * w1 - 2.0 * w2
    X = np.vstack([Xm, Xo1, Xo0])
    y = np.concatenate([ym, np.ones(n1), np.zeros(n0)])
    perm = r.permutation(len(y))
    return X[perm], y[perm], {"w_oracle": w1}


def _eval_one_dataset(seed, X_tr, y_tr, X_te, y_te, methods, alphas):
    out = {}
    for m in methods:
        fit, _, _ = select_alpha_cv(X_tr, y_tr, method=m, alphas=alphas, n_splits=3, seed=seed)
        out[m] = float(exact_auc_from_scores(fit.decision_function(X_te), y_te))
    return out


def eval_grid_point(dgp_tr_fn, dgp_te_fn, methods=CORE_METHODS, n_seeds=8):
    X_te, y_te, meta = dgp_te_fn(100_000)
    datasets = [(s, *dgp_tr_fn(s)[:2]) for s in range(n_seeds)]
    seed_rows = Parallel(n_jobs=4)(
        delayed(_eval_one_dataset)(s, X_tr, y_tr, X_te, y_te, methods, SWEEP_ALPHAS)
        for s, X_tr, y_tr in datasets
    )
    res = {}
    for m in methods:
        vals = np.array([r[m] for r in seed_rows], dtype=np.float64)
        res[m] = {
            "mean": float(np.mean(vals)),
            "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
        }
    if "w_oracle" in meta:
        res["_oracle"] = float(exact_auc_from_scores(X_te @ meta["w_oracle"], y_te))
    return res


def plot_sweep_panel(axes_data, out_path: Path, title: str):
    n_panels = len(axes_data)
    ncols = 2
    nrows = (n_panels + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.2, 4.3 * nrows), squeeze=False)
    for idx, (ax_title, xlabel, xvals, xlabels, results_list, logx) in enumerate(axes_data):
        ax = axes[idx // ncols][idx % ncols]
        xs = np.arange(len(xvals)) if xlabels is not None else np.array(xvals, dtype=float)
        for m, label, color, ls, marker in PLOT_METHODS:
            ys = [100.0 * r[m]["mean"] for r in results_list]
            ses = [100.0 * r[m]["se"] for r in results_list]
            ax.errorbar(
                xs, ys, yerr=ses, label=label, color=color, linestyle=ls,
                marker=marker, markersize=5.5, linewidth=1.6, capsize=2.5, alpha=0.92
            )
        if all("_oracle" in r for r in results_list):
            ax.plot(xs, [100.0 * r["_oracle"] for r in results_list], color="#333333",
                    linestyle=":", linewidth=1.2, label="Oracle linear")
        if xlabels is not None:
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels)
        elif logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Test ROC-AUC (%)", fontsize=9.5)
        ax.set_title(ax_title, fontsize=10.5)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    all_sweeps = {}

    # --- Sweep 1: Sample size n (well-specified imbalanced vs heteroscedastic QDA imbalanced) ---
    print("=== Sweep 1: Sample size n ===", flush=True)
    n_vals = [100, 250, 600, 1500]
    all_sweeps["n_well_spec_imbal"] = {}
    all_sweeps["n_het_qda_imbal"] = {}
    for n in n_vals:
        t0 = time.perf_counter()
        all_sweeps["n_well_spec_imbal"][str(n)] = eval_grid_point(
            lambda s, n=n: make_well_specified_logistic(n=n, d=10, snr=1.5, prevalence=0.10, seed=s),
            lambda s: make_well_specified_logistic(n=20000, d=10, snr=1.5, prevalence=0.10, seed=s),
        )
        all_sweeps["n_het_qda_imbal"][str(n)] = eval_grid_point(
            lambda s, n=n: make_heteroscedastic_qda(n=n, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
            lambda s: make_heteroscedastic_qda(n=20000, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
        )
        print(f"  n={n:4d} done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Sweep 2: Dimensionality d (well-specified vs heteroscedastic QDA, fixed n=500) ---
    print("=== Sweep 2: Dimensionality d ===", flush=True)
    d_vals = [4, 10, 30, 80]
    all_sweeps["d_well_spec"] = {}
    all_sweeps["d_het_qda_imbal"] = {}
    for d in d_vals:
        t0 = time.perf_counter()
        all_sweeps["d_well_spec"][str(d)] = eval_grid_point(
            lambda s, d=d: make_well_specified_logistic(n=500, d=d, snr=1.5, prevalence=0.10, seed=s),
            lambda s, d=d: make_well_specified_logistic(n=20000, d=d, snr=1.5, prevalence=0.10, seed=s),
        )
        all_sweeps["d_het_qda_imbal"][str(d)] = eval_grid_point(
            lambda s, d=d: make_heteroscedastic_qda(n=500, d=d, prevalence=0.10, cov_contrast=6.0, seed=s),
            lambda s, d=d: make_heteroscedastic_qda(n=20000, d=d, prevalence=0.10, cov_contrast=6.0, seed=s),
        )
        print(f"  d={d:3d} done in {time.perf_counter()-t0:.1f}s", flush=True)

    plot_sweep_panel(
        [
            ("A. Well-specified logistic (10% pos, d=10): vs n", "Sample size n", n_vals, None,
             [all_sweeps["n_well_spec_imbal"][str(n)] for n in n_vals], True),
            ("B. Heteroscedastic QDA (10% pos, d=10): vs n", "Sample size n", n_vals, None,
             [all_sweeps["n_het_qda_imbal"][str(n)] for n in n_vals], True),
            ("C. Well-specified logistic (10% pos, n=500): vs d", "Dimensionality d", d_vals, None,
             [all_sweeps["d_well_spec"][str(d)] for d in d_vals], True),
            ("D. Heteroscedastic QDA (10% pos, n=500): vs d", "Dimensionality d", d_vals, None,
             [all_sweeps["d_het_qda_imbal"][str(d)] for d in d_vals], True),
        ],
        OUT_DIR / "sweep_n_and_d.svg",
        "Effect of Sample Size (n) and Dimensionality (d) on Linear ROC-AUC",
    )

    # --- Sweep 3: Aleatoric noise (flip rate on t3 X) & Heteroscedasticity (QDA prevalence & Probit het) ---
    print("=== Sweep 3: Aleatoric noise & Heteroscedasticity ===", flush=True)
    flip_vals = [0.0, 0.05, 0.15, 0.25]
    all_sweeps["aleatoric_flip_t3"] = {}
    for fp in flip_vals:
        t0 = time.perf_counter()
        all_sweeps["aleatoric_flip_t3"][str(fp)] = eval_grid_point(
            lambda s, fp=fp: make_label_flip_noise(n=600, d=10, flip_prob=fp, heavy_tail_df=3.0, snr=2.5, seed=s),
            lambda s, fp=fp: make_label_flip_noise(n=20000, d=10, flip_prob=fp, heavy_tail_df=3.0, snr=2.5, seed=s),
        )
        print(f"  flip={fp:.2f} done in {time.perf_counter()-t0:.1f}s", flush=True)

    prev_vals = [0.03, 0.10, 0.25, 0.50]
    all_sweeps["het_qda_prev"] = {}
    for pv in prev_vals:
        t0 = time.perf_counter()
        all_sweeps["het_qda_prev"][str(pv)] = eval_grid_point(
            lambda s, pv=pv: make_heteroscedastic_qda(n=1000, d=10, prevalence=pv, cov_contrast=6.0, seed=s),
            lambda s, pv=pv: make_heteroscedastic_qda(n=20000, d=10, prevalence=pv, cov_contrast=6.0, seed=s),
        )
        print(f"  qda_prev={pv:.2f} done in {time.perf_counter()-t0:.1f}s", flush=True)

    het_vals = [0.0, 0.6, 1.2, 1.8]
    all_sweeps["het_probit_kappa"] = {}
    for kv in het_vals:
        t0 = time.perf_counter()
        all_sweeps["het_probit_kappa"][str(kv)] = eval_grid_point(
            lambda s, kv=kv: make_heteroscedastic_probit(n=800, d=10, het_strength=kv, intercept=-1.5, seed=s),
            lambda s, kv=kv: make_heteroscedastic_probit(n=20000, d=10, het_strength=kv, intercept=-1.5, seed=s),
        )
        print(f"  het_kappa={kv:.1f} done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Sweep 4: Model misspecification (high-leverage minority fraction: balanced & imbalanced + elliptical vs skewed link) ---
    print("=== Sweep 4: Linear Model Misspecification ===", flush=True)
    frac_vals = [0.0, 0.04, 0.08, 0.12]
    all_sweeps["subpop_frac_bal"] = {}
    all_sweeps["subpop_frac_imbal"] = {}
    for fr in frac_vals:
        t0 = time.perf_counter()
        all_sweeps["subpop_frac_bal"][str(fr)] = eval_grid_point(
            lambda s, fr=fr: _make_subpop_clean(n=600, d=10, outlier_frac=fr, leverage=5.0, prevalence=0.5, seed=s),
            lambda s, fr=fr: _make_subpop_clean(n=20000, d=10, outlier_frac=fr, leverage=5.0, prevalence=0.5, seed=s),
        )
        all_sweeps["subpop_frac_imbal"][str(fr)] = eval_grid_point(
            lambda s, fr=fr: _make_subpop_clean(n=1000, d=10, outlier_frac=fr, leverage=5.0, prevalence=0.10, seed=s),
            lambda s, fr=fr: _make_subpop_clean(n=20000, d=10, outlier_frac=fr, leverage=5.0, prevalence=0.10, seed=s),
        )
        print(f"  subpop_frac={fr:.2f} done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Link misspecification: Elliptical Gaussian X vs Non-elliptical skewed X (Brillinger / Li-Duan test)
    all_sweeps["link_elliptical_vs_skew"] = {}
    for key, non_ell in [("gaussian_X", False), ("skewed_X", True)]:
        all_sweeps["link_elliptical_vs_skew"][key] = eval_grid_point(
            lambda s, ne=non_ell: make_link_misspec_single_index(n=800, d=10, non_elliptical=ne, seed=s),
            lambda s, ne=non_ell: make_link_misspec_single_index(n=20000, d=10, non_elliptical=ne, seed=s),
        )

    plot_sweep_panel(
        [
            ("A. Aleatoric label flips on heavy-tailed t3 X (n=600)", "Label flip probability", flip_vals, None,
             [all_sweeps["aleatoric_flip_t3"][str(fp)] for fp in flip_vals], False),
            ("B. Heteroscedastic QDA (Sigma1!=Sigma0, n=1000): vs prevalence", "Positive prevalence pi", prev_vals, None,
             [all_sweeps["het_qda_prev"][str(pv)] for pv in prev_vals], True),
            ("C. Latent heteroscedastic probit (n=800): vs sigma(X) strength", "Heteroscedasticity kappa", het_vals, None,
             [all_sweeps["het_probit_kappa"][str(kv)] for kv in het_vals], False),
            ("D. High-leverage misspecified minority (10% pos, n=1000)", "Minority subpopulation fraction", frac_vals, None,
             [all_sweeps["subpop_frac_imbal"][str(fr)] for fr in frac_vals], False),
        ],
        OUT_DIR / "sweep_noise_het_misspec.svg",
        "Aleatoric Noise, Heteroscedasticity, and High-Leverage Linear Misspecification Sweeps",
    )

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(all_sweeps, f, indent=2)

    print(f"\nDone Iteration 02 in {time.perf_counter() - t_all:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
