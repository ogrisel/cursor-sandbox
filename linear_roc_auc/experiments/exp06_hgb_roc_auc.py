"""Iteration 06: Direct ROC-AUC optimization for Histogram-Based Gradient Boosting (HGBDT).

Compares standard log-loss, class-balanced log-loss, Sigmoid-Brier, O(n log n) pairwise
squared-hinge, pairwise logistic, Blondel O(n log n) SoftRank-L2, and smooth sigmoid AUC
using the exact same scikit-learn `_BinMapper` + `TreeGrower` engine.

Part A: Synthetic regimes x tree capacity (stumps max_depth=1 vs standard max_leaf_nodes=31).
Part B: Real-world tabular datasets x tree capacity (shallow max_leaf_nodes=4 vs standard 31).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dgp import (  # noqa: E402
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_nonlinear_quadratic,
    make_nonlinear_subpopulation,
    make_well_specified_logistic,
)
from src.hgb_auc import CustomObjectiveHGBClassifier  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "06-hgbdt-direct-roc-auc"
OBJECTIVES = [
    "logloss",
    "logloss_bal",
    "brier_sig",
    "pair_sqhinge",
    "pair_log",
    "softrank_l2",
    "smooth_auc",
]
OBJ_LABELS = {
    "logloss": "Log-loss",
    "logloss_bal": "Log-loss (bal.)",
    "brier_sig": "Sigmoid-Brier",
    "pair_sqhinge": "Pairwise Sq-Hinge",
    "pair_log": "Pairwise Logistic",
    "softrank_l2": "Blondel SoftRank-L2",
    "smooth_auc": "Smooth Sigmoid AUC",
}


def fit_with_early_stopping(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    max_depth: int | None,
    max_leaf_nodes: int,
    max_iter: int = 120,
    seed: int = 0,
) -> float:
    """Tune n_trees on an internal 20% stratified validation split, then evaluate on X_te."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed
    )
    clf = CustomObjectiveHGBClassifier(
        objective=objective,
        max_iter=max_iter,
        learning_rate=0.08,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=20,
        l2_regularization=1.0,
        softrank_eps=4.0,
        smooth_beta=1.0,
        random_state=seed,
    ).fit(X_fit, y_fit)

    best_auc = -1.0
    best_n = max_iter
    for n_t, val_scores in clf.staged_decision_function(X_val, step=5):
        auc = float(roc_auc_score(y_val, val_scores))
        if auc > best_auc:
            best_auc = auc
            best_n = n_t

    clf_full = CustomObjectiveHGBClassifier(
        objective=objective,
        max_iter=best_n,
        learning_rate=0.08,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=20,
        l2_regularization=1.0,
        softrank_eps=4.0,
        smooth_beta=1.0,
        random_state=seed,
    ).fit(X_tr, y_tr)
    return float(roc_auc_score(y_te, clf_full.decision_function(X_te)))


def run_part_a() -> dict:
    """Synthetic regimes x tree capacity."""
    regimes = {
        "well_spec_imbal": lambda n, s: make_well_specified_logistic(n, d=10, prevalence=0.1, seed=s),
        "het_qda_imbal": lambda n, s: make_heteroscedastic_qda(n, d=10, prevalence=0.05, seed=s),
        "label_flip_t3_25pct": lambda n, s: make_label_flip_noise(
            n, d=10, flip_prob=0.25, heavy_tail_df=3.0, prevalence=0.5, seed=s
        ),
        "extreme_imbal_quad": lambda n, s: make_nonlinear_quadratic(n, d=10, prevalence=0.02, seed=s),
        "high_lev_subpop": lambda n, s: make_nonlinear_subpopulation(
            n, d=10, outlier_frac=0.15, leverage=5.0, seed=s
        ),
    }
    capacities = {
        "stumps_d1": dict(max_depth=1, max_leaf_nodes=2),
        "trees_31": dict(max_depth=None, max_leaf_nodes=31),
    }
    n_seeds = 5
    out = {}

    for cap_name, cap_kw in capacities.items():
        out[cap_name] = {}
        for reg_name, fn in regimes.items():
            t0 = time.perf_counter()
            X_te, y_te, _ = fn(15000, 9999)
            scores = {obj: [] for obj in OBJECTIVES}
            for seed in range(n_seeds):
                X_tr, y_tr, _ = fn(1500, seed)
                for obj in OBJECTIVES:
                    auc = fit_with_early_stopping(
                        X_tr, y_tr, X_te, y_te, obj, seed=seed, **cap_kw
                    )
                    scores[obj].append(auc)
            out[cap_name][reg_name] = scores
            best_obj = max(OBJECTIVES, key=lambda o: float(np.mean(scores[o])))
            delta = 100.0 * (float(np.mean(scores[best_obj])) - float(np.mean(scores["logloss"])))
            print(
                f"[Part A | {cap_name:9s} | {reg_name:20s}] "
                f"logloss={100*np.mean(scores['logloss']):.2f}%, "
                f"best={best_obj} ({100*np.mean(scores[best_obj]):.2f}%, {delta:+.2f} pp) "
                f"in {time.perf_counter()-t0:.1f}s"
            )
    return out


def _load_real_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    specs = {
        "Pima Diabetes": (37, "tested_positive"),
        "Blood Transfusion": (1464, "2"),
        "German Credit": (31, "bad"),
        "PC1": (1068, "true"),
        "Phoneme": (1489, "2"),
        "Mammography": (310, "1"),
    }
    data_id, pos_label = specs[name]
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X_df = ds.data
    y_raw = ds.target
    # Numeric encoding for categorical columns if any
    X_enc = np.column_stack(
        [
            X_df[c].astype("category").cat.codes.to_numpy(dtype=np.float64)
            if str(X_df[c].dtype) in ("category", "object", "string")
            else X_df[c].to_numpy(dtype=np.float64)
            for c in X_df.columns
        ]
    )
    # Impute any NaNs with column median
    for j in range(X_enc.shape[1]):
        mask = np.isnan(X_enc[:, j])
        if np.any(mask):
            X_enc[mask, j] = float(np.nanmedian(X_enc[:, j]))
    y = (y_raw.astype(str).str.lower() == pos_label.lower()).to_numpy(dtype=np.float64)
    return X_enc, y


def run_part_b() -> dict:
    """Real-world tabular datasets x tree capacity (5-fold stratified CV)."""
    datasets = [
        "Pima Diabetes",
        "Blood Transfusion",
        "German Credit",
        "PC1",
        "Phoneme",
        "Mammography",
    ]
    capacities = {
        "shallow_4": dict(max_depth=2, max_leaf_nodes=4),
        "trees_31": dict(max_depth=None, max_leaf_nodes=31),
    }
    out = {}
    for cap_name, cap_kw in capacities.items():
        out[cap_name] = {}
        for ds_name in datasets:
            t0 = time.perf_counter()
            X, y = _load_real_dataset(ds_name)
            n1 = int(np.sum(y > 0.5))
            n0 = len(y) - n1
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            # Skip O(n1*n0) pairwise kernels when n1*n0 > 3e6 to keep runtime short
            skip_quad = (0.8 * n1) * (0.8 * n0) > 3.0e6
            scores = {obj: [] for obj in OBJECTIVES}
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                for obj in OBJECTIVES:
                    if skip_quad and obj in ("pair_log", "smooth_auc"):
                        continue
                    auc = fit_with_early_stopping(
                        X[tr], y[tr], X[te], y[te], obj, seed=fold, **cap_kw
                    )
                    scores[obj].append(auc)
            out[cap_name][ds_name] = {
                "n": len(y),
                "pos_rate": float(np.mean(y)),
                "scores": scores,
            }
            avail = [o for o in OBJECTIVES if len(scores[o]) > 0]
            best_obj = max(avail, key=lambda o: float(np.mean(scores[o])))
            delta = 100.0 * (float(np.mean(scores[best_obj])) - float(np.mean(scores["logloss"])))
            print(
                f"[Part B | {cap_name:9s} | {ds_name:18s}] "
                f"logloss={100*np.mean(scores['logloss']):.2f}%, "
                f"best={best_obj} ({100*np.mean(scores[best_obj]):.2f}%, {delta:+.2f} pp) "
                f"in {time.perf_counter()-t0:.1f}s"
            )
    return out


def plot_hgb_results(part_a: dict, part_b: dict) -> None:
    """Two-panel delta-vs-logloss heatmap: Part A (synthetic) and Part B (real tabular)."""
    comp_objs = ["logloss_bal", "brier_sig", "pair_sqhinge", "pair_log", "softrank_l2", "smooth_auc"]
    col_labels = [OBJ_LABELS[o] for o in comp_objs]

    # Build Part A matrix (rows = capacity x regime)
    a_rows = []
    a_labels = []
    for cap_name, cap_lbl in [("stumps_d1", "Stumps (d=1)"), ("trees_31", "Trees (31 leaves)")]:
        for reg_name in part_a[cap_name]:
            base = 100.0 * float(np.mean(part_a[cap_name][reg_name]["logloss"]))
            row = [
                100.0 * float(np.mean(part_a[cap_name][reg_name][o])) - base
                for o in comp_objs
            ]
            a_rows.append(row)
            a_labels.append(f"{cap_lbl} | {reg_name}")

    # Build Part B matrix
    b_rows = []
    b_labels = []
    for cap_name, cap_lbl in [("shallow_4", "Shallow (4 leaves)"), ("trees_31", "Trees (31 leaves)")]:
        for ds_name in part_b[cap_name]:
            sc = part_b[cap_name][ds_name]["scores"]
            base = 100.0 * float(np.mean(sc["logloss"]))
            row = [
                (100.0 * float(np.mean(sc[o])) - base) if len(sc[o]) > 0 else np.nan
                for o in comp_objs
            ]
            b_rows.append(row)
            b_labels.append(f"{cap_lbl} | {ds_name}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, mat, rlabels, title in [
        (ax1, np.array(a_rows), a_labels, "Part A: Synthetic Regimes (Δ ROC-AUC vs. Log-loss, pp)"),
        (ax2, np.array(b_rows), b_labels, "Part B: Real Tabular Datasets (Δ ROC-AUC vs. Log-loss, pp)"),
    ]:
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-2.0, vmax=2.0, aspect="auto")
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(rlabels)))
        ax.set_yticklabels(rlabels, fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = "—" if np.isnan(val) else f"{val:+.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="#111111")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Δ ROC-AUC (pp)")

    fig.suptitle(
        "Histogram-Based Gradient Boosting: Direct ROC-AUC Objectives vs. Standard Log-Loss",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "hgb_roc_auc_heatmap.svg", bbox_inches="tight")
    art = Path("/opt/cursor/artifacts")
    if art.exists():
        fig.savefig(art / "06_hgb_roc_auc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a()
    part_b = run_part_b()
    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump({"part_a": part_a, "part_b": part_b}, fh, indent=2)
    plot_hgb_results(part_a, part_b)
    print(f"Saved Iteration 06 results and figure to {OUT_DIR}")


if __name__ == "__main__":
    main()
