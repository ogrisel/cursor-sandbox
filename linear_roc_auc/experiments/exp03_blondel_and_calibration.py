"""Iteration 03: Blondel differentiable ranking deep-dive, O(n log n) vs O(n^2) scaling, and calibration tradeoff."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dgp import (
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_well_specified_logistic,
)
from src.eval_harness import select_alpha_cv
from src.models import (
    _pairwise_logistic_loss_and_grad,
    _pairwise_probit_auc_loss_and_grad,
    _pairwise_sigmoid_auc_loss_and_grad,
    _pairwise_sqhinge_loss_and_grad,
    fit_linear_method,
    fit_perturbed_rank_sgd,
)
from src.soft_rank import (
    exact_auc_from_scores,
    fy_permutahedron_loss_and_grad,
    perturbed_rank_auc_grad_mc,
    softrank_auc_loss_and_grad,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "03-blondel-scaling-calibration"


def run_scaling_benchmark() -> dict:
    """Measure per-evaluation loss+gradient time and full fit time across n = 200 .. 25000."""
    n_grid = [200, 500, 1000, 2500, 5000, 10000, 25000]
    d = 20
    # Warm up Numba kernels
    X_w, y_w, _ = make_well_specified_logistic(n=100, d=d, seed=0)
    s_w = X_w[:, 0]
    softrank_auc_loss_and_grad(s_w, y_w, eps=1.0, regularization="l2")
    softrank_auc_loss_and_grad(s_w, y_w, eps=1.0, regularization="kl")
    fy_permutahedron_loss_and_grad(s_w, y_w, eps=1.0)
    _pairwise_sqhinge_loss_and_grad(s_w, y_w)
    _pairwise_logistic_loss_and_grad(s_w, y_w)
    _pairwise_sigmoid_auc_loss_and_grad(s_w, y_w)

    eval_timings: dict[str, dict[str, float | None]] = {
        k: {}
        for k in [
            "pair_sqhinge_O_nlogn",
            "fy_rank_O_nlogn",
            "softrank_l2_O_nlogn",
            "softrank_kl_O_nlogn",
            "perturbed_M32_O_Mnlogn",
            "pair_log_O_n2",
            "smooth_auc_O_n2",
        ]
    }
    fit_timings: dict[str, dict[str, float | None]] = {
        k: {}
        for k in [
            "logreg",
            "brier_sig_bal",
            "pair_sq",
            "pair_sqhinge",
            "fy_rank",
            "softrank_l2",
            "softrank_kl",
            "pair_log",
            "smooth_auc",
        ]
    }

    for n in n_grid:
        X, y, _ = make_well_specified_logistic(n=n, d=d, seed=42)
        s = X[:, 0] + 0.5 * X[:, 1]
        n_rep = 10 if n <= 5000 else 5

        def _time_fn(fn, reps=n_rep):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            return (time.perf_counter() - t0) / reps * 1000.0  # ms

        eval_timings["pair_sqhinge_O_nlogn"][str(n)] = _time_fn(lambda: _pairwise_sqhinge_loss_and_grad(s, y))
        eval_timings["fy_rank_O_nlogn"][str(n)] = _time_fn(lambda: fy_permutahedron_loss_and_grad(s, y, eps=1.0))
        eval_timings["softrank_l2_O_nlogn"][str(n)] = _time_fn(
            lambda: softrank_auc_loss_and_grad(s, y, eps=1.0, regularization="l2")
        )
        eval_timings["softrank_kl_O_nlogn"][str(n)] = _time_fn(
            lambda: softrank_auc_loss_and_grad(s, y, eps=1.0, regularization="kl")
        )
        eval_timings["perturbed_M32_O_Mnlogn"][str(n)] = _time_fn(
            lambda: perturbed_rank_auc_grad_mc(s, y, sigma=1.0, n_samples=32, rng=np.random.default_rng(0)),
            reps=3,
        )
        if n <= 10000:
            reps_q = 5 if n <= 2500 else 2
            eval_timings["pair_log_O_n2"][str(n)] = _time_fn(
                lambda: _pairwise_logistic_loss_and_grad(s, y), reps=reps_q
            )
            eval_timings["smooth_auc_O_n2"][str(n)] = _time_fn(
                lambda: _pairwise_sigmoid_auc_loss_and_grad(s, y), reps=reps_q
            )
        else:
            eval_timings["pair_log_O_n2"][str(n)] = None
            eval_timings["smooth_auc_O_n2"][str(n)] = None

        # Full single-alpha fit times (alpha=1e-2)
        for m in fit_timings:
            if m in ("pair_log", "smooth_auc") and n > 5000:
                fit_timings[m][str(n)] = None
                continue
            t0 = time.perf_counter()
            fit_linear_method(X, y, method=m, alpha=1e-2, maxiter=100)
            fit_timings[m][str(n)] = (time.perf_counter() - t0) * 1000.0

        print(
            f"  scaling n={n:5d}: sqhinge={eval_timings['pair_sqhinge_O_nlogn'][str(n)]:6.2f}ms, "
            f"softrank_l2={eval_timings['softrank_l2_O_nlogn'][str(n)]:6.2f}ms, "
            f"smooth_auc={eval_timings['smooth_auc_O_n2'][str(n)]}",
            flush=True,
        )

    return {"n_grid": n_grid, "eval_ms": eval_timings, "fit_ms": fit_timings}


def run_perturbed_vs_deterministic_study() -> dict:
    """Compare Berthet-Blondel Perturbed-Rank AUC (M=16, 64, 256) vs deterministic Probit/Sigmoid/SoftRank."""
    X_tr, y_tr, _ = make_label_flip_noise(n=600, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=0)
    X_te, y_te, _ = make_label_flip_noise(n=20000, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=99)

    # 1. Gradient cosine similarity & variance vs exact Probit-AUC at fixed w
    rng = np.random.default_rng(0)
    w_test = rng.standard_normal(10) * 0.3
    s = X_tr @ w_test
    _, g_exact = _pairwise_probit_auc_loss_and_grad(s, y_tr, sigma=1.0)
    gw_exact = X_tr.T @ g_exact

    grad_stats = {}
    for M in [8, 32, 128, 512]:
        cos_list = []
        rel_err_list = []
        for rep in range(15):
            _, g_mc = perturbed_rank_auc_grad_mc(s, y_tr, sigma=1.0, n_samples=M, rng=np.random.default_rng(rep))
            gw_mc = X_tr.T @ g_mc
            cos = float(np.dot(gw_mc, gw_exact) / (np.linalg.norm(gw_mc) * np.linalg.norm(gw_exact)))
            rel = float(np.linalg.norm(gw_mc - gw_exact) / np.linalg.norm(gw_exact))
            cos_list.append(cos)
            rel_err_list.append(rel)
        grad_stats[str(M)] = {
            "mean_cos": float(np.mean(cos_list)),
            "mean_rel_err": float(np.mean(rel_err_list)),
        }

    # 2. End-to-end test AUC and runtime across 8 seeds
    e2e = {k: {"aucs": [], "times_ms": []} for k in ["perturbed_M32", "perturbed_M128", "probit_auc", "smooth_auc", "softrank_l2", "softrank_kl", "logreg"]}
    for seed in range(8):
        Xtr, ytr, _ = make_label_flip_noise(n=600, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=seed)
        for M, key in [(32, "perturbed_M32"), (128, "perturbed_M128")]:
            t0 = time.perf_counter()
            fit = fit_perturbed_rank_sgd(Xtr, ytr, alpha=1e-2, sigma=0.7, n_samples=M, n_steps=150, lr=0.08, seed=seed)
            e2e[key]["times_ms"].append((time.perf_counter() - t0) * 1000.0)
            e2e[key]["aucs"].append(float(exact_auc_from_scores(fit.decision_function(X_te), y_te)))
        for m in ["probit_auc", "smooth_auc", "softrank_l2", "softrank_kl", "logreg"]:
            t0 = time.perf_counter()
            fit = fit_linear_method(Xtr, ytr, method=m, alpha=1e-2)
            e2e[m]["times_ms"].append((time.perf_counter() - t0) * 1000.0)
            e2e[m]["aucs"].append(float(exact_auc_from_scores(fit.decision_function(X_te), y_te)))

    e2e_summary = {
        k: {
            "mean_auc": float(np.mean(v["aucs"])),
            "se_auc": float(np.std(v["aucs"], ddof=1) / np.sqrt(len(v["aucs"]))),
            "mean_ms": float(np.mean(v["times_ms"])),
        }
        for k, v in e2e.items()
    }
    return {"grad_accuracy_vs_M": grad_stats, "e2e_t3_flip": e2e_summary}


def _make_imbal_subpop(n: int, seed: int):
    r = np.random.default_rng(seed)
    d = 10
    w1 = np.zeros(d); w1[0] = 1.0
    w2 = np.zeros(d); w2[1] = 1.0
    n_out = int(round(0.08 * n)); n_main = n - n_out
    Xm = r.standard_normal((n_main, d))
    ym = (r.random(n_main) < expit(3.0 * (Xm @ w1) - 3.0)).astype(np.float64)
    n1 = max(2, int(round(0.10 * n_out))); n0 = n_out - n1
    Xo1 = r.standard_normal((n1, d)) * 0.5 - 5.0 * w1 + 2.0 * w2
    Xo0 = r.standard_normal((n0, d)) * 0.5 + 5.0 * w1 - 2.0 * w2
    X = np.vstack([Xm, Xo1, Xo0])
    y = np.concatenate([ym, np.ones(n1), np.zeros(n0)])
    p = r.permutation(len(y))
    return X[p], y[p], {}


def run_calibration_study() -> dict:
    """Test Menon et al. (2012): direct ROC-AUC + post-hoc Platt / Isotonic calibration vs end-to-end log-loss & Brier."""
    regimes = [
        ("well_spec_imbal", lambda n, s: make_well_specified_logistic(n=n, d=10, snr=1.5, prevalence=0.10, seed=s)),
        ("het_qda_imbal", lambda n, s: make_heteroscedastic_qda(n=n, d=10, prevalence=0.10, cov_contrast=6.0, seed=s)),
        ("label_flip_t3", lambda n, s: make_label_flip_noise(n=n, d=10, flip_prob=0.15, heavy_tail_df=3.0, snr=2.5, seed=s)),
        ("imbal_subpop", _make_imbal_subpop),
    ]
    methods = ["logreg", "logreg_bal", "brier_sig", "brier_sig_bal", "pair_sqhinge", "softrank_l2", "softrank_kl", "smooth_auc"]
    alphas = np.logspace(-4, 2, 9)
    n_seeds = 8
    out = {}

    for rname, fn in regimes:
        X_te, y_te, _ = fn(20000, 100_000)
        res = {
            m: {"auc": [], "raw_ll": [], "platt_ll": [], "iso_ll": [], "raw_bs": [], "platt_bs": [], "iso_bs": [], "iso_auc": []}
            for m in methods
        }
        for s in range(n_seeds):
            # 1200 samples total: 800 train + 400 calibration (also compare uncalibrated logreg trained on 1200? Keep fair 800+400 for ALL!)
            X_all, y_all, _ = fn(1200, s)
            X_tr, y_tr = X_all[:800], y_all[:800]
            X_cal, y_cal = X_all[800:], y_all[800:]

            for m in methods:
                fit, _, _ = select_alpha_cv(X_tr, y_tr, method=m, alphas=alphas, n_splits=3, seed=s)
                s_cal = fit.decision_function(X_cal)
                s_te = fit.decision_function(X_te)

                res[m]["auc"].append(float(exact_auc_from_scores(s_te, y_te)))

                # Raw probabilities (meaningful for logreg/brier_sig; sigmoid(s) for others)
                p_raw = np.clip(expit(s_te), 1e-6, 1.0 - 1e-6)
                res[m]["raw_ll"].append(float(log_loss(y_te, p_raw)))
                res[m]["raw_bs"].append(float(brier_score_loss(y_te, p_raw)))

                # Platt scaling on calibration split
                platt = LogisticRegression(C=1e4)
                platt.fit(s_cal.reshape(-1, 1), y_cal)
                p_platt = np.clip(platt.predict_proba(s_te.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
                res[m]["platt_ll"].append(float(log_loss(y_te, p_platt)))
                res[m]["platt_bs"].append(float(brier_score_loss(y_te, p_platt)))

                # Isotonic regression on calibration split
                iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
                iso.fit(s_cal, y_cal)
                p_iso = np.clip(iso.predict(s_te), 1e-6, 1.0 - 1e-6)
                res[m]["iso_ll"].append(float(log_loss(y_te, p_iso)))
                res[m]["iso_bs"].append(float(brier_score_loss(y_te, p_iso)))
                res[m]["iso_auc"].append(float(exact_auc_from_scores(p_iso, y_te)))

        out[rname] = {
            m: {k: float(np.mean(v)) for k, v in metrics.items()}
            for m, metrics in res.items()
        }
        print(f"  calibration regime {rname} done", flush=True)
    return out


def plot_scaling(scaling: dict, out_path: Path):
    n_grid = np.array(scaling["n_grid"], dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    eval_styles = [
        ("pair_sqhinge_O_nlogn", "Pairwise Sq-Hinge O(n log n)", "#2ca02c", "-", "D"),
        ("fy_rank_O_nlogn", "Blondel FY-Rank O(n log n)", "#17becf", "--", "s"),
        ("softrank_l2_O_nlogn", "Blondel SoftRank-L2 O(n log n)", "#d62728", "-", "P"),
        ("softrank_kl_O_nlogn", "Blondel SoftRank-KL O(n log n)", "#9467bd", "--", "X"),
        ("perturbed_M32_O_Mnlogn", "Berthet-Blondel Perturbed (M=32)", "#e377c2", ":", "^"),
        ("pair_log_O_n2", "Pairwise Logistic O(n1*n0)", "#1f77b4", "-", "o"),
        ("smooth_auc_O_n2", "Smooth Sigmoid AUC O(n1*n0)", "#8c564b", "--", "*"),
    ]
    for key, label, color, ls, mk in eval_styles:
        xs, ys = [], []
        for n in scaling["n_grid"]:
            v = scaling["eval_ms"][key][str(n)]
            if v is not None:
                xs.append(n)
                ys.append(v)
        ax1.loglog(xs, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=1.7, markersize=6)

    ax1.set_xlabel("Sample size n", fontsize=9.5)
    ax1.set_ylabel("Single loss+grad evaluation (ms)", fontsize=9.5)
    ax1.set_title("A. Per-Evaluation Latency: O(n log n) vs O(n²)", fontsize=10.5)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper left")

    fit_styles = [
        ("logreg", "Log-loss O(nd)", "#1f77b4", "-", "o"),
        ("pair_sq", "Pairwise Sq. closed-form O(nd²)", "#7f7f7f", ":", "v"),
        ("pair_sqhinge", "Pairwise Sq-Hinge O(n log n)", "#2ca02c", "-", "D"),
        ("fy_rank", "Blondel FY-Rank O(n log n)", "#17becf", "--", "s"),
        ("softrank_l2", "Blondel SoftRank-L2 O(n log n)", "#d62728", "-", "P"),
        ("softrank_kl", "Blondel SoftRank-KL O(n log n)", "#9467bd", "--", "X"),
        ("pair_log", "Pairwise Logistic O(n²)", "#ff7f0e", "-", "^"),
        ("smooth_auc", "Smooth Sigmoid AUC O(n²)", "#8c564b", "--", "*"),
    ]
    for key, label, color, ls, mk in fit_styles:
        xs, ys = [], []
        for n in scaling["n_grid"]:
            v = scaling["fit_ms"][key][str(n)]
            if v is not None:
                xs.append(n)
                ys.append(v)
        ax2.loglog(xs, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=1.7, markersize=6)

    ax2.set_xlabel("Sample size n (d = 20)", fontsize=9.5)
    ax2.set_ylabel("Full L-BFGS fit time at fixed alpha (ms)", fontsize=9.5)
    ax2.set_title("B. End-to-End Fit Time Scaling", fontsize=10.5)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_calibration_tradeoff(cal: dict, out_path: Path):
    regimes = list(cal.keys())
    titles = {
        "well_spec_imbal": "Well-specified (10% pos)",
        "het_qda_imbal": "Heteroscedastic QDA (10% pos)",
        "label_flip_t3": "15% Label Flips (t3 X)",
        "imbal_subpop": "Imbal. High-Leverage Minority",
    }
    methods = ["logreg", "logreg_bal", "brier_sig", "brier_sig_bal", "pair_sqhinge", "softrank_l2", "smooth_auc"]
    labels = ["Log-loss", "Log-bal", "Brier-sig", "Brier-bal", "Sq-Hinge", "SoftRank-L2", "SmoothAUC"]
    colors = ["#1f77b4", "#6baed6", "#ff7f0e", "#fdbe85", "#2ca02c", "#d62728", "#8c564b"]

    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.2))
    x = np.arange(len(methods))
    for col, r in enumerate(regimes):
        # Row 0: Test ROC-AUC
        ax_top = axes[0, col]
        aucs = [100.0 * cal[r][m]["auc"] for m in methods]
        ax_top.bar(x, aucs, color=colors, edgecolor="#333333", linewidth=0.6)
        ax_top.set_ylim(min(aucs) - 2.0, max(aucs) + 1.2)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax_top.set_title(titles[r], fontsize=10)
        if col == 0:
            ax_top.set_ylabel("Test ROC-AUC (%)", fontsize=9.5)
        ax_top.grid(True, axis="y", alpha=0.25)

        # Row 1: Calibrated Test Brier Score (Platt vs Isotonic)
        ax_bot = axes[1, col]
        w = 0.36
        platt_bs = [cal[r][m]["platt_bs"] for m in methods]
        iso_bs = [cal[r][m]["iso_bs"] for m in methods]
        ax_bot.bar(x - w / 2, platt_bs, width=w, label="Platt-cal Brier", color="#4c72b0")
        ax_bot.bar(x + w / 2, iso_bs, width=w, label="Isotonic-cal Brier", color="#dd8452")
        ax_bot.set_ylim(min(min(platt_bs), min(iso_bs)) * 0.96, max(max(platt_bs), max(iso_bs)) * 1.03)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        if col == 0:
            ax_bot.set_ylabel("Calibrated Test Brier (lower=better)", fontsize=9.0)
        if col == 3:
            ax_bot.legend(fontsize=8, loc="upper right")
        ax_bot.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Ranking (ROC-AUC) vs Post-Hoc Calibrated Probability Quality (Menon et al. 2012)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== 1. Scaling benchmark ===", flush=True)
    scaling = run_scaling_benchmark()

    print("=== 2. Perturbed-Rank vs Deterministic Blondel ===", flush=True)
    perturbed = run_perturbed_vs_deterministic_study()

    print("=== 3. Calibration vs Ranking Tradeoff ===", flush=True)
    calibration = run_calibration_study()

    all_out = {"scaling": scaling, "perturbed_vs_det": perturbed, "calibration": calibration}
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(all_out, f, indent=2)

    plot_scaling(scaling, OUT_DIR / "scaling_curves.svg")
    plot_calibration_tradeoff(calibration, OUT_DIR / "calibration_tradeoff.svg")
    print(f"\nDone Iteration 03 in {time.perf_counter() - t_all:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
