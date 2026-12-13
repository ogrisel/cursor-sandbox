"""Iteration 04: Real-world tabular binary classification benchmarks (9 datasets, nested CV)."""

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
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval_harness import select_alpha_cv
from src.models import CORE_METHODS
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "04-real-tabular-benchmarks"
ALPHAS = np.logspace(-4, 2, 9)


def _load_openml_binary(data_id: int, pos_label) -> tuple[np.ndarray, np.ndarray]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = ds.data.copy()
    # One-hot encode categorical / object columns cleanly, median-impute any NaNs
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].astype(str).fillna("MISSING")
    df_enc = pd.get_dummies(df, drop_first=True, dtype=float)
    X = df_enc.to_numpy(dtype=np.float64)
    # Drop constant columns
    keep = np.std(X, axis=0) > 1e-12
    X = X[:, keep]
    y_raw = ds.target
    y = (y_raw.astype(str) == str(pos_label)).to_numpy(dtype=np.float64)
    return X, y


def load_datasets() -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    bc = load_breast_cancer()
    X_bc = bc.data.astype(np.float64)
    y_bc = (bc.target == 0).astype(np.float64)  # malignant = positive (37%)

    specs = [
        ("breast_cancer", "Breast Cancer (WDBC)", X_bc, y_bc),
        ("ionosphere", "Ionosphere", *_load_openml_binary(59, "b")),
        ("diabetes", "Pima Diabetes", *_load_openml_binary(37, "tested_positive")),
        ("blood", "Blood Transfusion", *_load_openml_binary(1464, "2")),
        ("credit_g", "German Credit", *_load_openml_binary(31, "bad")),
        ("pc1", "PC1 Software Defects", *_load_openml_binary(1068, "True")),
        ("spambase", "Spambase", *_load_openml_binary(44, "1")),
        ("phoneme", "Phoneme", *_load_openml_binary(1489, "2")),
        ("mammography", "Mammography (2.3% pos)", *_load_openml_binary(310, "1")),
    ]
    return specs


def _run_one_fold(fold_idx, tr_idx, te_idx, X, y, methods, alphas):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    aucs = {}
    times = {}
    for m in methods:
        fit, _, dt = select_alpha_cv(X_tr, y_tr, method=m, alphas=alphas, n_splits=3, seed=fold_idx)
        aucs[m] = float(exact_auc_from_scores(fit.decision_function(X_te), y_te))
        times[m] = float(dt)
    return aucs, times


def plot_real_heatmap(all_res: dict, datasets_meta: list[dict], out_path: Path):
    ds_keys = [m["key"] for m in datasets_meta]
    ds_labels = [
        f"{m['label']} (n={m['n']}, d={m['d']}, {100*m['prev']:.1f}%)"
        for m in datasets_meta
    ]
    methods = list(CORE_METHODS)
    mlab = {
        "logreg": "Log-loss",
        "logreg_bal": "Log-bal",
        "brier_sig": "Brier-sig",
        "brier_sig_bal": "Brier-bal",
        "brier_lin": "Ridge/OLS",
        "pair_sq": "Pair-Sq",
        "pair_sqhinge": "Pair-SqHinge",
        "pair_log": "Pair-Log",
        "fy_rank": "Blondel FY",
        "softrank_l2": "SoftRank-L2",
        "softrank_kl": "SoftRank-KL",
        "smooth_auc": "Smooth-AUC",
    }

    mat = np.zeros((len(ds_keys), len(methods)))
    for i, k in enumerate(ds_keys):
        for j, m in enumerate(methods):
            mat[i, j] = 100.0 * all_res[k][m]["delta_vs_logreg"]

    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    vmax = max(1.5, float(np.percentile(np.abs(mat), 96)))
    im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([mlab[m] for m in methods], rotation=32, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(ds_keys)))
    ax.set_yticklabels(ds_labels, fontsize=9.2)

    for i in range(len(ds_keys)):
        best_j = int(np.argmax(mat[i]))
        for j in range(len(methods)):
            v = mat[i, j]
            txt = f"{v:+.2f}" if j != 0 else f"{100*all_res[ds_keys[i]]['logreg']['mean_auc']:.2f}*"
            color = "white" if abs(v) > 0.55 * vmax else "#1c1915"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.3,
                    fontweight="bold" if j == best_j else "normal")

    for x in (4.5, 7.5, 10.5):
        ax.axvline(x, color="#1c1915", linewidth=1.2, linestyle="--", alpha=0.6)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("CV Test ROC-AUC delta vs Log-loss (percentage points)", fontsize=9.5)
    ax.set_title(
        "Real-World Tabular Benchmarks (Repeated Stratified 5-Fold CV): Delta vs Logistic Regression (pp)\n"
        "*Column 1 shows baseline Log-loss test ROC-AUC (%)",
        fontsize=11,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    datasets = load_datasets()
    all_res = {}
    meta_list = []

    for key, label, X, y in datasets:
        n, d = X.shape
        prev = float(np.mean(y))
        meta_list.append({"key": key, "label": label, "n": n, "d": d, "prev": prev})
        # 3 repeats x 5 folds = 15 folds for n <= 1500; 2 repeats x 5 folds = 10 folds for n > 1500
        n_repeats = 3 if n <= 1500 else 2
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=42)
        splits = list(rskf.split(X, y))

        # Skip quadratic O(n1*n0) methods ONLY if n1*n0 > 3e6? Actually on mammography n1*n0=2.8e6, spambase=5.0e6
        # With Numba even 5e6 takes ~25ms/eval -> 10 folds across 4 cores takes ~45s! Run ALL 12 methods on ALL 9 datasets!
        t0 = time.perf_counter()
        fold_out = Parallel(n_jobs=4)(
            delayed(_run_one_fold)(idx, tr, te, X, y, CORE_METHODS, ALPHAS)
            for idx, (tr, te) in enumerate(splits)
        )
        dt = time.perf_counter() - t0

        logreg_arr = np.array([fo[0]["logreg"] for fo in fold_out], dtype=np.float64)
        ds_res = {}
        for m in CORE_METHODS:
            arr = np.array([fo[0][m] for fo in fold_out], dtype=np.float64)
            diff = arr - logreg_arr
            ds_res[m] = {
                "mean_auc": float(np.mean(arr)),
                "std_auc": float(np.std(arr, ddof=1)),
                "se_auc": float(np.std(arr, ddof=1) / np.sqrt(len(arr))),
                "delta_vs_logreg": float(np.mean(diff)),
                "se_delta_vs_logreg": float(np.std(diff, ddof=1) / np.sqrt(len(diff))),
                "win_rate_vs_logreg": float(np.mean(diff > 1e-6)),
                "mean_fold_time_s": float(np.mean([fo[1][m] for fo in fold_out])),
            }
        ds_res["_meta"] = {"label": label, "n": n, "d": d, "prev": prev, "n_folds": len(splits)}
        all_res[key] = ds_res

        best_m = max(CORE_METHODS, key=lambda m: ds_res[m]["mean_auc"])
        lr_a = ds_res["logreg"]["mean_auc"]
        bm_a = ds_res[best_m]["mean_auc"]
        print(
            f"[{dt:5.1f}s] {label:<24} (n={n:5d}, d={d:2d}, {100*prev:4.1f}%) | "
            f"logreg={100*lr_a:.2f}% | best={best_m:<12} ({100*bm_a:.2f}%, {100*(bm_a-lr_a):+.2f} pp)",
            flush=True,
        )

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(all_res, f, indent=2)

    plot_real_heatmap(all_res, meta_list, OUT_DIR / "real_delta_heatmap.svg")
    print(f"\nDone Iteration 04 in {time.perf_counter() - t_all:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
