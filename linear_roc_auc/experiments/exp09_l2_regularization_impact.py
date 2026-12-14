"""Iteration 09: Impact of L2 regularization on direct linear ROC-AUC optimization
vs. strictly proper scoring rules.

Part A: Full L2 regularization paths (alpha in [1e-5, 1e3]) across 6 synthetic regimes
        (recording test ROC-AUC, weight norm ||w||, cosine similarity to centroid mu1-mu0,
         plus untuned weak L2, fixed moderate L2, CV-tuned L2, and oracle L2).
Part B: 9 real-world tabular datasets (2x5-fold CV) comparing untuned (alpha=1e-4),
        fixed (alpha=1e-1), CV-tuned (by AUC), and for logreg also CV-tuned by neg_logloss.
Part C: High-dimensional sweep (d in {5, 15, 30, 60, 100} at n=400, prev=10%)
        comparing weak L2 vs CV-tuned L2.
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
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dgp import (
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_nonlinear_quadratic,
    make_nonlinear_subpopulation,
    make_well_specified_logistic,
)
from src.models import fit_regularization_path
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "09-l2-regularization-impact"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = (
    "logreg",
    "logreg_bal",
    "brier_sig_bal",
    "brier_lin",
    "pair_sq",
    "pair_sqhinge",
    "softrank_l2",
    "smooth_auc",
)

METHOD_LABELS = {
    "logreg": "Log-loss",
    "logreg_bal": "Log-loss (bal.)",
    "brier_sig_bal": "Brier-sig (bal.)",
    "brier_lin": "Ridge / OLS",
    "pair_sq": "Pairwise Sq.",
    "pair_sqhinge": "Pair-SqHinge",
    "softrank_l2": "Blondel SoftRank-L2",
    "smooth_auc": "Smooth Sigmoid AUC",
}

METHOD_COLORS = {
    "logreg": "#1f77b4",
    "logreg_bal": "#17becf",
    "brier_sig_bal": "#9467bd",
    "brier_lin": "#7f7f7f",
    "pair_sq": "#8c564b",
    "pair_sqhinge": "#2ca02c",
    "softrank_l2": "#d62728",
    "smooth_auc": "#ff7f0e",
}

ALPHAS_SYNTH = np.logspace(-5, 3, 17)  # 1e-5, 3.16e-5, ..., 1e3 (step 0.5 in log10)
ALPHAS_REAL = np.logspace(-5, 3, 13)   # 1e-5 .. 1e3


def _centroid_direction_std(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Xs = (X - mean) / std
    y_b = y > 0.5
    diff = np.mean(Xs[y_b], axis=0) - np.mean(Xs[~y_b], axis=0)
    nrm = float(np.linalg.norm(diff))
    return diff / nrm if nrm > 1e-12 else diff


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _eval_path_and_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    method: str,
    alphas: np.ndarray,
    seed: int,
    n_splits: int = 3,
    also_logloss_cv: bool = False,
) -> dict:
    """Fit full regularization path on train, evaluate on test, and select alpha via K-fold CV."""
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    full_fits = fit_regularization_path(X_tr, y_tr, method=method, alphas=alphas_desc)

    c_dir = _centroid_direction_std(X_tr, y_tr)
    test_aucs_desc = np.empty(len(alphas_desc), dtype=np.float64)
    w_norms_desc = np.empty(len(alphas_desc), dtype=np.float64)
    cos_cent_desc = np.empty(len(alphas_desc), dtype=np.float64)

    for idx, fit in enumerate(full_fits):
        test_aucs_desc[idx] = exact_auc_from_scores(fit.decision_function(X_te), y_te)
        w_norms_desc[idx] = float(np.linalg.norm(fit.w))
        cos_cent_desc[idx] = _cosine_sim(fit.w, c_dir)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_auc = np.zeros((n_splits, len(alphas_desc)), dtype=np.float64)
    cv_nll = np.zeros((n_splits, len(alphas_desc)), dtype=np.float64) if also_logloss_cv else None

    for f_idx, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
        fits_f = fit_regularization_path(X_tr[tr], y_tr[tr], method=method, alphas=alphas_desc)
        y_va = y_tr[va]
        for a_idx, fit in enumerate(fits_f):
            sc = fit.decision_function(X_tr[va])
            cv_auc[f_idx, a_idx] = exact_auc_from_scores(sc, y_va)
            if cv_nll is not None:
                p = np.clip(fit.predict_proba_sigmoid(X_tr[va]), 1e-12, 1.0 - 1e-12)
                cv_nll[f_idx, a_idx] = -log_loss(y_va, p)

    best_cv_idx = int(np.argmax(np.mean(cv_auc, axis=0)))
    best_oracle_idx = int(np.argmax(test_aucs_desc))

    # Reverse to ascending alpha order for clean reporting
    alphas_asc = alphas_desc[::-1]
    test_aucs_asc = test_aucs_desc[::-1]
    w_norms_asc = w_norms_desc[::-1]
    cos_cent_asc = cos_cent_desc[::-1]

    out = {
        "alphas": [float(a) for a in alphas_asc],
        "test_aucs": [float(v) for v in test_aucs_asc],
        "w_norms": [float(v) for v in w_norms_asc],
        "cos_centroid": [float(v) for v in cos_cent_asc],
        "cv_auc": float(test_aucs_desc[best_cv_idx]),
        "cv_alpha": float(alphas_desc[best_cv_idx]),
        "oracle_auc": float(test_aucs_desc[best_oracle_idx]),
        "oracle_alpha": float(alphas_desc[best_oracle_idx]),
    }
    if cv_nll is not None:
        best_nll_idx = int(np.argmax(np.mean(cv_nll, axis=0)))
        out["cv_nll_auc"] = float(test_aucs_desc[best_nll_idx])
        out["cv_nll_alpha"] = float(alphas_desc[best_nll_idx])
    return out


# ---------------------------------------------------------------------------
# Part A: Synthetic L2 Regularization Paths
# ---------------------------------------------------------------------------
SYNTH_SCENARIOS = [
    (
        "well_spec_imbal",
        "Well-specified logistic (5% pos, d=10)",
        lambda s: make_well_specified_logistic(n=1000, d=10, snr=1.5, prevalence=0.05, seed=s),
        lambda s: make_well_specified_logistic(n=20000, d=10, snr=1.5, prevalence=0.05, seed=s),
    ),
    (
        "high_dim_imbal",
        "High-dim logistic (n=400, d=60, 10% pos)",
        lambda s: make_well_specified_logistic(n=400, d=60, snr=1.5, prevalence=0.10, seed=s),
        lambda s: make_well_specified_logistic(n=20000, d=60, snr=1.5, prevalence=0.10, seed=s),
    ),
    (
        "het_qda_imbal",
        "Heteroscedastic QDA (10% pos, d=10)",
        lambda s: make_heteroscedastic_qda(n=1000, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
        lambda s: make_heteroscedastic_qda(n=20000, d=10, prevalence=0.10, cov_contrast=6.0, seed=s),
    ),
    (
        "label_flip_t3",
        "20% label flips + heavy-tail t3 (d=10)",
        lambda s: make_label_flip_noise(n=600, d=10, flip_prob=0.20, heavy_tail_df=3.0, snr=2.5, seed=s),
        lambda s: make_label_flip_noise(n=20000, d=10, flip_prob=0.20, heavy_tail_df=3.0, snr=2.5, seed=s),
    ),
    (
        "subpop_leverage",
        "High-leverage minority (12%, d=10)",
        lambda s: make_nonlinear_subpopulation(n=600, d=10, outlier_frac=0.12, leverage=5.0, seed=s),
        lambda s: make_nonlinear_subpopulation(n=20000, d=10, outlier_frac=0.12, leverage=5.0, seed=s),
    ),
    (
        "nonlinear_quad",
        "Nonlinear quadratic (20% pos, d=10)",
        lambda s: make_nonlinear_quadratic(n=800, d=10, quad_strength=1.5, prevalence=0.20, seed=s),
        lambda s: make_nonlinear_quadratic(n=20000, d=10, quad_strength=1.5, prevalence=0.20, seed=s),
    ),
]


def _run_synth_seed(scen_idx: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    _, _, dgp_tr, _ = SYNTH_SCENARIOS[scen_idx]
    X_tr, y_tr, _ = dgp_tr(seed)
    res = {}
    for m in METHODS:
        res[m] = _eval_path_and_cv(
            X_tr, y_tr, X_te, y_te, method=m, alphas=ALPHAS_SYNTH, seed=seed, n_splits=3,
            also_logloss_cv=(m == "logreg"),
        )
    return res


def run_part_a(n_seeds: int = 10) -> dict:
    print("=== Part A: Synthetic L2 Regularization Paths ===", flush=True)
    part_a = {}
    for s_idx, (key, label, _, dgp_te) in enumerate(SYNTH_SCENARIOS):
        t0 = time.perf_counter()
        X_te, y_te, _ = dgp_te(100_000 + s_idx)
        seed_runs = Parallel(n_jobs=-1)(
            delayed(_run_synth_seed)(s_idx, seed, X_te, y_te) for seed in range(n_seeds)
        )
        agg = {"label": label, "alphas": [float(a) for a in ALPHAS_SYNTH], "methods": {}}
        idx_weak = int(np.argmin(np.abs(ALPHAS_SYNTH - 1e-4)))
        idx_mod = int(np.argmin(np.abs(ALPHAS_SYNTH - 1e-1)))

        for m in METHODS:
            aucs_mat = np.array([r[m]["test_aucs"] for r in seed_runs])
            norms_mat = np.array([r[m]["w_norms"] for r in seed_runs])
            cos_mat = np.array([r[m]["cos_centroid"] for r in seed_runs])
            cv_aucs = np.array([r[m]["cv_auc"] for r in seed_runs])
            cv_alphas = np.array([r[m]["cv_alpha"] for r in seed_runs])
            oracle_aucs = np.array([r[m]["oracle_auc"] for r in seed_runs])
            oracle_alphas = np.array([r[m]["oracle_alpha"] for r in seed_runs])

            entry = {
                "mean_aucs": [float(v) for v in np.mean(aucs_mat, axis=0)],
                "se_aucs": [float(v) for v in np.std(aucs_mat, axis=0, ddof=1) / np.sqrt(n_seeds)],
                "mean_norms": [float(v) for v in np.mean(norms_mat, axis=0)],
                "mean_cos_centroid": [float(v) for v in np.mean(cos_mat, axis=0)],
                "weak_auc": float(np.mean(aucs_mat[:, idx_weak])),
                "mod_auc": float(np.mean(aucs_mat[:, idx_mod])),
                "cv_auc": float(np.mean(cv_aucs)),
                "cv_se": float(np.std(cv_aucs, ddof=1) / np.sqrt(n_seeds)),
                "cv_median_alpha": float(np.median(cv_alphas)),
                "oracle_auc": float(np.mean(oracle_aucs)),
                "oracle_median_alpha": float(np.median(oracle_alphas)),
                "gain_cv_vs_weak": float(np.mean(cv_aucs - aucs_mat[:, idx_weak])),
            }
            if m == "logreg":
                nll_aucs = np.array([r[m]["cv_nll_auc"] for r in seed_runs])
                entry["cv_nll_auc"] = float(np.mean(nll_aucs))
                entry["cv_nll_median_alpha"] = float(np.median([r[m]["cv_nll_alpha"] for r in seed_runs]))
            agg["methods"][m] = entry

        part_a[key] = agg
        dt = time.perf_counter() - t0
        lr_w = 100 * agg["methods"]["logreg"]["weak_auc"]
        lr_c = 100 * agg["methods"]["logreg"]["cv_auc"]
        sr_w = 100 * agg["methods"]["softrank_l2"]["weak_auc"]
        sr_c = 100 * agg["methods"]["softrank_l2"]["cv_auc"]
        print(
            f"  {key:18s} ({dt:5.1f}s) | logreg weak={lr_w:.2f} -> cv={lr_c:.2f} | "
            f"softrank_l2 weak={sr_w:.2f} -> cv={sr_c:.2f}",
            flush=True,
        )
    return part_a


# ---------------------------------------------------------------------------
# Part B: 9 Real-World Tabular Datasets
# ---------------------------------------------------------------------------
def _load_openml_binary(data_id: int, pos_label) -> tuple[np.ndarray, np.ndarray]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = ds.data.copy()
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].astype(str).fillna("MISSING")
    df_enc = pd.get_dummies(df, drop_first=True, dtype=float)
    X = df_enc.to_numpy(dtype=np.float64, copy=True)
    keep = np.std(X, axis=0) > 1e-12
    X = X[:, keep]
    y = (ds.target.astype(str) == str(pos_label)).to_numpy(dtype=np.float64)
    return X, y


def load_real_datasets() -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    bc = load_breast_cancer()
    X_bc = bc.data.astype(np.float64)
    y_bc = (bc.target == 0).astype(np.float64)
    return [
        ("breast_cancer", "Breast Cancer", X_bc, y_bc),
        ("ionosphere", "Ionosphere", *_load_openml_binary(59, "b")),
        ("diabetes", "Pima Diabetes", *_load_openml_binary(37, "tested_positive")),
        ("blood", "Blood Transfusion", *_load_openml_binary(1464, "2")),
        ("credit_g", "German Credit", *_load_openml_binary(31, "bad")),
        ("pc1", "PC1 Defects", *_load_openml_binary(1068, "True")),
        ("spambase", "Spambase", *_load_openml_binary(44, "1")),
        ("phoneme", "Phoneme", *_load_openml_binary(1489, "2")),
        ("mammography", "Mammography", *_load_openml_binary(310, "1")),
    ]


def _run_real_fold(fold_idx: int, tr_idx: np.ndarray, te_idx: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    out = {}
    for m in METHODS:
        out[m] = _eval_path_and_cv(
            X_tr, y_tr, X_te, y_te, method=m, alphas=ALPHAS_REAL, seed=fold_idx, n_splits=3,
            also_logloss_cv=(m == "logreg"),
        )
    return out


def run_part_b() -> dict:
    print("=== Part B: 9 Real-World Tabular Datasets (2x5-fold CV) ===", flush=True)
    datasets = load_real_datasets()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    idx_weak = int(np.argmin(np.abs(ALPHAS_REAL - 1e-4)))
    idx_mod = int(np.argmin(np.abs(ALPHAS_REAL - 1e-1)))

    part_b = {"alphas": [float(a) for a in ALPHAS_REAL], "datasets": {}}
    for key, label, X, y in datasets:
        t0 = time.perf_counter()
        splits = list(rskf.split(X, y))
        fold_runs = Parallel(n_jobs=-1)(
            delayed(_run_real_fold)(fi, tr, te, X, y) for fi, (tr, te) in enumerate(splits)
        )
        n_folds = len(fold_runs)
        ds_entry = {
            "label": label,
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "prev": float(np.mean(y)),
            "methods": {},
        }
        for m in METHODS:
            aucs_mat = np.array([r[m]["test_aucs"] for r in fold_runs])
            cv_aucs = np.array([r[m]["cv_auc"] for r in fold_runs])
            cv_alphas = np.array([r[m]["cv_alpha"] for r in fold_runs])
            oracle_aucs = np.array([r[m]["oracle_auc"] for r in fold_runs])
            entry = {
                "mean_aucs": [float(v) for v in np.mean(aucs_mat, axis=0)],
                "weak_auc": float(np.mean(aucs_mat[:, idx_weak])),
                "mod_auc": float(np.mean(aucs_mat[:, idx_mod])),
                "cv_auc": float(np.mean(cv_aucs)),
                "cv_se": float(np.std(cv_aucs, ddof=1) / np.sqrt(n_folds)),
                "cv_median_alpha": float(np.median(cv_alphas)),
                "frac_alpha_gt_100": float(np.mean(cv_alphas > 100.0)),
                "oracle_auc": float(np.mean(oracle_aucs)),
                "gain_cv_vs_weak": float(np.mean(cv_aucs - aucs_mat[:, idx_weak])),
            }
            if m == "logreg":
                nll_aucs = np.array([r[m]["cv_nll_auc"] for r in fold_runs])
                entry["cv_nll_auc"] = float(np.mean(nll_aucs))
                entry["cv_nll_median_alpha"] = float(np.median([r[m]["cv_nll_alpha"] for r in fold_runs]))
            ds_entry["methods"][m] = entry

        part_b["datasets"][key] = ds_entry
        dt = time.perf_counter() - t0
        lr_w = 100 * ds_entry["methods"]["logreg"]["weak_auc"]
        lr_c = 100 * ds_entry["methods"]["logreg"]["cv_auc"]
        best_m = max(METHODS, key=lambda mm: ds_entry["methods"][mm]["cv_auc"])
        best_v = 100 * ds_entry["methods"][best_m]["cv_auc"]
        print(
            f"  {key:14s} (n={X.shape[0]:4d}, d={X.shape[1]:2d}, {dt:5.1f}s) | "
            f"logreg {lr_w:.2f}->{lr_c:.2f} | best={best_m} ({best_v:.2f})",
            flush=True,
        )
    return part_b


# ---------------------------------------------------------------------------
# Part C: High-Dimensional Sweep (d in {5, 15, 30, 60, 100}, n=400, prev=10%)
# ---------------------------------------------------------------------------
D_VALUES = [5, 15, 30, 60, 100]


def _run_highd_seed(d: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    X_tr, y_tr, _ = make_well_specified_logistic(n=400, d=d, snr=1.5, prevalence=0.10, seed=seed)
    out = {}
    for m in METHODS:
        out[m] = _eval_path_and_cv(
            X_tr, y_tr, X_te, y_te, method=m, alphas=ALPHAS_REAL, seed=seed, n_splits=3
        )
    return out


def run_part_c(n_seeds: int = 8) -> dict:
    print("=== Part C: High-Dimensional Sweep (n=400, prev=10%) ===", flush=True)
    idx_weak = int(np.argmin(np.abs(ALPHAS_REAL - 1e-4)))
    part_c = {"d_values": D_VALUES, "by_d": {}}
    for d in D_VALUES:
        t0 = time.perf_counter()
        X_te, y_te, _ = make_well_specified_logistic(n=20000, d=d, snr=1.5, prevalence=0.10, seed=200_000 + d)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_highd_seed)(d, seed, X_te, y_te) for seed in range(n_seeds)
        )
        d_res = {}
        for m in METHODS:
            aucs_mat = np.array([r[m]["test_aucs"] for r in runs])
            cv_aucs = np.array([r[m]["cv_auc"] for r in runs])
            cv_alphas = np.array([r[m]["cv_alpha"] for r in runs])
            d_res[m] = {
                "weak_auc": float(np.mean(aucs_mat[:, idx_weak])),
                "cv_auc": float(np.mean(cv_aucs)),
                "cv_se": float(np.std(cv_aucs, ddof=1) / np.sqrt(n_seeds)),
                "cv_median_alpha": float(np.median(cv_alphas)),
                "gain_cv_vs_weak": float(np.mean(cv_aucs - aucs_mat[:, idx_weak])),
            }
        part_c["by_d"][str(d)] = d_res
        dt = time.perf_counter() - t0
        print(
            f"  d={d:3d} ({dt:5.1f}s) | logreg {100*d_res['logreg']['weak_auc']:.2f}->{100*d_res['logreg']['cv_auc']:.2f} | "
            f"pair_sq {100*d_res['pair_sq']['weak_auc']:.2f}->{100*d_res['pair_sq']['cv_auc']:.2f} | "
            f"softrank_l2 {100*d_res['softrank_l2']['weak_auc']:.2f}->{100*d_res['softrank_l2']['cv_auc']:.2f}",
            flush=True,
        )
    return part_c


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_synthetic_paths(part_a: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=True)
    log_a = np.log10(ALPHAS_SYNTH)
    for ax, (key, label, _, _) in zip(axes.flat, SYNTH_SCENARIOS):
        entry = part_a[key]["methods"]
        for m in METHODS:
            y_vals = 100.0 * np.array(entry[m]["mean_aucs"])
            ax.plot(log_a, y_vals, label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.8)
            med_a = entry[m]["cv_median_alpha"]
            cv_y = 100.0 * entry[m]["cv_auc"]
            ax.scatter([np.log10(med_a)], [cv_y], color=METHOD_COLORS[m], s=32, zorder=5, edgecolors="k", linewidths=0.5)
        ax.set_title(label, fontsize=10.2, fontweight="bold")
        ax.grid(True, alpha=0.28)
        ax.set_xlabel(r"$\log_{10}(\alpha)$", fontsize=9.5)
        ax.set_ylabel("Test ROC-AUC (%)", fontsize=9.5)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "L2 Regularization Paths across Synthetic Regimes (markers = CV-tuned alpha)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_norm_and_highd(part_a: dict, part_c: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    log_a = np.log10(ALPHAS_SYNTH)

    # Left: weight norm ||w(alpha)|| on subpop_leverage
    entry = part_a["subpop_leverage"]["methods"]
    for m in ("logreg", "logreg_bal", "pair_sq", "pair_sqhinge", "softrank_l2", "smooth_auc"):
        ax1.semilogy(log_a, np.maximum(entry[m]["mean_norms"], 1e-4), label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=2.0)
    ax1.set_title(r"Weight Norm $\|w(\alpha)\|_2$ (High-Leverage Minority)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel(r"$\log_{10}(\alpha)$", fontsize=10)
    ax1.set_ylabel(r"$\|w(\alpha)\|_2$ (log scale)", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.8, loc="upper right")

    # Right: High-d sweep (weak L2 dashed vs CV-tuned solid)
    ds = part_c["d_values"]
    for m in ("logreg", "pair_sq", "pair_sqhinge", "softrank_l2", "smooth_auc"):
        weak_v = [100.0 * part_c["by_d"][str(d)][m]["weak_auc"] for d in ds]
        cv_v = [100.0 * part_c["by_d"][str(d)][m]["cv_auc"] for d in ds]
        ax2.plot(ds, cv_v, "-o", color=METHOD_COLORS[m], lw=2.0, label=f"{METHOD_LABELS[m]} (CV L2)")
        ax2.plot(ds, weak_v, "--", color=METHOD_COLORS[m], lw=1.2, alpha=0.65)
    ax2.set_title(r"High-$d$ Sweep ($n=400, \pi=10\%$, solid=CV L2, dashed=$\alpha=10^{-4}$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Dimensionality d", fontsize=10)
    ax2.set_ylabel("Test ROC-AUC (%)", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_real_untuned_vs_tuned(part_b: dict, out_path: Path) -> None:
    ds_keys = list(part_b["datasets"].keys())
    ds_labels = [part_b["datasets"][k]["label"] for k in ds_keys]

    gain_mat = np.zeros((len(ds_keys), len(METHODS)))
    for i, k in enumerate(ds_keys):
        for j, m in enumerate(METHODS):
            gain_mat[i, j] = 100.0 * part_b["datasets"][k]["methods"][m]["gain_cv_vs_weak"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    vmax = max(2.0, float(np.percentile(np.abs(gain_mat), 96)))
    im = ax1.imshow(gain_mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(METHODS)))
    ax1.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=30, ha="right", fontsize=8.8)
    ax1.set_yticks(np.arange(len(ds_keys)))
    ax1.set_yticklabels(ds_labels, fontsize=9.0)
    for i in range(len(ds_keys)):
        for j in range(len(METHODS)):
            v = gain_mat[i, j]
            col = "white" if abs(v) > 0.55 * vmax else "black"
            ax1.text(j, i, f"{v:+.2f}", ha="center", va="center", color=col, fontsize=7.8)
    ax1.set_title(r"Gain from CV L2 Tuning vs. Weak L2 ($\alpha=10^{-4}$) [pp]", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)

    # Right: mean delta vs logreg under weak, fixed 0.1, and CV-tuned
    x = np.arange(len(METHODS))
    w = 0.26
    d_weak, d_mod, d_cv = [], [], []
    for m in METHODS:
        d_weak.append(100.0 * np.mean([part_b["datasets"][k]["methods"][m]["weak_auc"] - part_b["datasets"][k]["methods"]["logreg"]["weak_auc"] for k in ds_keys]))
        d_mod.append(100.0 * np.mean([part_b["datasets"][k]["methods"][m]["mod_auc"] - part_b["datasets"][k]["methods"]["logreg"]["mod_auc"] for k in ds_keys]))
        d_cv.append(100.0 * np.mean([part_b["datasets"][k]["methods"][m]["cv_auc"] - part_b["datasets"][k]["methods"]["logreg"]["cv_auc"] for k in ds_keys]))

    ax2.bar(x - w, d_weak, width=w, label=r"Weak L2 ($\alpha=10^{-4}$)", color="#d62728", alpha=0.8)
    ax2.bar(x, d_mod, width=w, label=r"Fixed L2 ($\alpha=10^{-1}$)", color="#ff7f0e", alpha=0.85)
    ax2.bar(x + w, d_cv, width=w, label="CV-tuned L2", color="#1f77b4", alpha=0.9)
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=30, ha="right", fontsize=8.8)
    ax2.set_ylabel("Mean Δ ROC-AUC vs. Log-loss (pp)", fontsize=9.5)
    ax2.set_title("Mean Δ vs. Log-loss across 9 Real Datasets", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a(n_seeds=10)
    part_b = run_part_b()
    part_c = run_part_c(n_seeds=8)

    results = {
        "part_a_synthetic_paths": part_a,
        "part_b_real_datasets": part_b,
        "part_c_high_dim_sweep": part_c,
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_synthetic_paths(part_a, OUT_DIR / "l2_synthetic_paths.svg")
    plot_norm_and_highd(part_a, part_c, OUT_DIR / "l2_norm_and_centroid.svg")
    plot_real_untuned_vs_tuned(part_b, OUT_DIR / "l2_real_untuned_vs_tuned.svg")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
