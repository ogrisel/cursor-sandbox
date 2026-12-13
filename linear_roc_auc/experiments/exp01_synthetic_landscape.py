"""Iteration 01: Comprehensive synthetic landscape comparing 11 linear methods across 9 scenarios."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dgp import (
    make_heteroscedastic_probit,
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_link_misspec_single_index,
    make_nonlinear_quadratic,
    make_nonlinear_subpopulation,
    make_well_specified_logistic,
)
from src.eval_harness import evaluate_dgp_across_seeds
from src.models import CORE_METHODS

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "01-synthetic-landscape"

SCENARIOS = [
    (
        "well_spec_bal",
        "1. Well-specified logistic (balanced)",
        lambda s: make_well_specified_logistic(n=600, d=10, snr=1.5, prevalence=0.5, seed=s),
        lambda s: make_well_specified_logistic(n=20000, d=10, snr=1.5, prevalence=0.5, seed=s),
    ),
    (
        "well_spec_imbal",
        "2. Well-specified logistic (5% positive)",
        lambda s: make_well_specified_logistic(n=1000, d=10, snr=1.5, prevalence=0.05, seed=s),
        lambda s: make_well_specified_logistic(n=20000, d=10, snr=1.5, prevalence=0.05, seed=s),
    ),
    (
        "label_flip_gauss",
        "3. Aleatoric 20% label flips (Gaussian X)",
        lambda s: make_label_flip_noise(n=600, d=10, flip_prob=0.20, heavy_tail_df=None, snr=2.5, seed=s),
        lambda s: make_label_flip_noise(n=20000, d=10, flip_prob=0.20, heavy_tail_df=None, snr=2.5, seed=s),
    ),
    (
        "label_flip_t3",
        "4. Aleatoric 15% label flips (heavy-tailed t3 X)",
        lambda s: make_label_flip_noise(n=600, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=s),
        lambda s: make_label_flip_noise(n=20000, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=s),
    ),
    (
        "het_qda_bal",
        "5. Heteroscedastic QDA (Sigma1!=Sigma0, balanced)",
        lambda s: make_heteroscedastic_qda(n=600, d=10, prevalence=0.5, cov_contrast=6.0, seed=s),
        lambda s: make_heteroscedastic_qda(n=20000, d=10, prevalence=0.5, cov_contrast=6.0, seed=s),
    ),
    (
        "het_qda_imbal",
        "6. Heteroscedastic QDA (Sigma1!=Sigma0, 10% pos)",
        lambda s: make_heteroscedastic_qda(n=1000, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
        lambda s: make_heteroscedastic_qda(n=20000, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
    ),
    (
        "het_probit",
        "7. Latent heteroscedastic probit (sigma(X), imbal)",
        lambda s: make_heteroscedastic_probit(n=800, d=10, het_strength=1.2, intercept=-1.2, seed=s),
        lambda s: make_heteroscedastic_probit(n=20000, d=10, het_strength=1.2, intercept=-1.2, seed=s),
    ),
    (
        "link_misspec_skew",
        "8. Link misspecification (single-index, skewed X)",
        lambda s: make_link_misspec_single_index(n=800, d=10, non_elliptical=True, seed=s),
        lambda s: make_link_misspec_single_index(n=20000, d=10, non_elliptical=True, seed=s),
    ),
    (
        "nonlinear_quad",
        "9. Nonlinear quadratic + interaction (skewed X)",
        lambda s: make_nonlinear_quadratic(n=800, d=10, quad_strength=1.5, prevalence=0.20, seed=s),
        lambda s: make_nonlinear_quadratic(n=20000, d=10, quad_strength=1.5, prevalence=0.20, seed=s),
    ),
    (
        "subpop_leverage",
        "10. High-leverage misspecified minority (15%)",
        lambda s: make_nonlinear_subpopulation(n=600, d=10, outlier_frac=0.15, leverage=5.0, seed=s),
        lambda s: make_nonlinear_subpopulation(n=20000, d=10, outlier_frac=0.15, leverage=5.0, seed=s),
    ),
]

METHOD_LABELS = {
    "logreg": "Log-loss (unw.)",
    "logreg_bal": "Log-loss (bal.)",
    "brier_sig": "Sigmoid-Brier",
    "brier_lin": "Linear Brier (Ridge)",
    "pair_sq": "Pairwise Sq. AUC",
    "pair_sqhinge": "Pairwise Sq-Hinge",
    "pair_log": "Pairwise Logistic",
    "fy_rank": "Blondel FY-Rank",
    "softrank_l2": "Blondel SoftRank-L2",
    "softrank_kl": "Blondel SoftRank-KL",
    "smooth_auc": "Smooth Sigmoid AUC",
}


def plot_heatmap(all_res: dict, out_path: Path) -> None:
    scen_keys = [s[0] for s in SCENARIOS]
    scen_labels = [s[1] for s in SCENARIOS]
    methods = [m for m in METHOD_LABELS if m in all_res[scen_keys[0]]]

    delta_mat = np.zeros((len(scen_keys), len(methods)))
    for i, sk in enumerate(scen_keys):
        for j, m in enumerate(methods):
            delta_mat[i, j] = 100.0 * all_res[sk][m]["delta_vs_logreg"]

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    vmax = max(2.5, float(np.percentile(np.abs(delta_mat), 96)))
    im = ax.imshow(delta_mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=32, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(scen_keys)))
    ax.set_yticklabels(scen_labels, fontsize=9.5)

    for i in range(len(scen_keys)):
        best_j = int(np.argmax(delta_mat[i]))
        for j in range(len(methods)):
            val = delta_mat[i, j]
            txt = f"{val:+.2f}" if j != 0 else f"{100*all_res[scen_keys[i]]['logreg']['mean_auc']:.1f}*"
            color = "white" if abs(val) > 0.55 * vmax else "#1c1915"
            weight = "bold" if j == best_j else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight=weight)

    # Family separators
    for x in (3.5, 6.5, 9.5):
        ax.axvline(x, color="#1c1915", linewidth=1.2, linestyle="--", alpha=0.6)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Test ROC-AUC delta vs Log-loss (percentage points)", fontsize=9.5)
    ax.set_title(
        "Test ROC-AUC gain/loss relative to standard Logistic Regression (pp, bold = best per scenario)\n"
        "*Column 1 shows baseline Log-loss test ROC-AUC (%)",
        fontsize=11,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    all_res: dict = {}

    for key, label, fn_tr, fn_te in SCENARIOS:
        t0 = time.perf_counter()
        res = evaluate_dgp_across_seeds(fn_tr, fn_te, methods=CORE_METHODS, n_seeds=12, n_cv_splits=3)
        all_res[key] = res
        dt = time.perf_counter() - t0
        best_m = max(CORE_METHODS, key=lambda m: res[m]["mean_auc"])
        lr_auc = res["logreg"]["mean_auc"]
        best_auc = res[best_m]["mean_auc"]
        print(
            f"[{dt:5.1f}s] {label:<48} | logreg={lr_auc:.4f} | best={best_m:<12} ({best_auc:.4f}, {(best_auc-lr_auc)*100:+.2f} pp)",
            flush=True,
        )

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(all_res, f, indent=2)

    plot_heatmap(all_res, OUT_DIR / "delta_heatmap.svg")
    print(f"\nDone in {time.perf_counter() - t_all:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
