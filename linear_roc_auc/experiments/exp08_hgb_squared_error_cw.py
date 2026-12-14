"""Iteration 08: Influence of `class_weight` on binary HGBDT trained with squared error
(both identity link `brier_id` and logit link `brier_sig`), compared against `logloss`.

All three objectives share the exact same scikit-learn `_BinMapper` + `TreeGrower` engine
via `src/hgb_auc.py::CustomObjectiveHGBClassifier`.

Parts:
  A. Synthetic regimes (4 imbalanced regimes) x continuous gamma sweep x {shallow 4, deep 31}
  B. Real-world imbalanced OpenML datasets (8 datasets, 5-fold CV) x {0.0, 0.5, 1.0} x {shallow, deep}
  C. L2-regularization scale interaction ablation (l2 in {0, 0.1, 1, 10}) on Mammography & PC1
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
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dgp import (  # noqa: E402
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_nonlinear_quadratic,
    make_well_specified_logistic,
)
from src.hgb_auc import CustomObjectiveHGBClassifier  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "08-hgb-squared-error-class-weight"
ART_DIR = Path("/opt/cursor/artifacts")

OBJECTIVES = ["logloss", "brier_id", "brier_sig"]
OBJ_LABELS = {
    "logloss": "Log-loss (logit link)",
    "brier_id": "Squared error (identity link)",
    "brier_sig": "Squared error (logit link)",
}
GAMMAS_SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]
GAMMAS_REAL = [0.0, 0.5, 1.0]


def make_sample_weight(y: np.ndarray, gamma: float) -> np.ndarray:
    pi = float(np.clip(np.mean(y > 0.5), 1e-6, 1.0 - 1e-6))
    if abs(gamma) < 1e-12:
        return np.ones(len(y), dtype=np.float64)
    ratio = ((1.0 - pi) / pi) ** gamma
    denom = (1.0 - pi) + pi * ratio
    w0 = 1.0 / denom
    w1 = ratio / denom
    return np.where(y > 0.5, w1, w0).astype(np.float64)


def fit_eval_hgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    gamma: float,
    max_depth: int | None,
    max_leaf_nodes: int,
    l2_grid: tuple[float, ...] = (0.0, 1.0, 10.0),
    max_iter: int = 120,
    seed: int = 0,
) -> float:
    """Tune (l2_regularization, n_trees) on internal 20% stratified validation split for ROC-AUC."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed
    )
    sw_fit = make_sample_weight(y_fit, gamma)
    best_auc = -1.0
    best_cfg = (l2_grid[0], max_iter)

    for l2 in l2_grid:
        clf = CustomObjectiveHGBClassifier(
            objective=objective,
            max_iter=max_iter,
            learning_rate=0.08,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=20,
            l2_regularization=l2,
            random_state=seed,
        ).fit(X_fit, y_fit, sample_weight=sw_fit)
        for n_t, val_s in clf.staged_decision_function(X_val, step=5):
            auc = float(roc_auc_score(y_val, val_s))
            if auc > best_auc:
                best_auc = auc
                best_cfg = (l2, n_t)

    sw_full = make_sample_weight(y_tr, gamma)
    clf_full = CustomObjectiveHGBClassifier(
        objective=objective,
        max_iter=best_cfg[1],
        learning_rate=0.08,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=20,
        l2_regularization=best_cfg[0],
        random_state=seed,
    ).fit(X_tr, y_tr, sample_weight=sw_full)
    return float(roc_auc_score(y_te, clf_full.decision_function(X_te)))


def _run_seed_grid(X_tr, y_tr, X_te, y_te, gammas, max_depth, max_leaf_nodes, seed):
    out = {}
    for obj in OBJECTIVES:
        out[obj] = {
            str(g): fit_eval_hgb(
                X_tr, y_tr, X_te, y_te, obj, g, max_depth, max_leaf_nodes, seed=seed
            )
            for g in gammas
        }
    return out


def run_part_a() -> dict:
    """Part A: 4 synthetic imbalanced regimes x continuous gamma sweep x shallow/deep."""
    regimes = {
        "well_spec_pi05": (
            lambda s: make_well_specified_logistic(1500, d=10, prevalence=0.05, seed=s),
            lambda: make_well_specified_logistic(15000, d=10, prevalence=0.05, seed=9301),
        ),
        "het_qda_pi05": (
            lambda s: make_heteroscedastic_qda(1500, d=10, prevalence=0.05, seed=s),
            lambda: make_heteroscedastic_qda(15000, d=10, prevalence=0.05, seed=9302),
        ),
        "quad_imbal_pi02": (
            lambda s: make_nonlinear_quadratic(2000, d=10, prevalence=0.02, seed=s),
            lambda: make_nonlinear_quadratic(15000, d=10, prevalence=0.02, seed=9303),
        ),
        "label_flip_t3_imbal": (
            lambda s: make_label_flip_noise(
                1500, d=10, flip_prob=0.20, heavy_tail_df=3.0, prevalence=0.10, seed=s
            ),
            lambda: make_label_flip_noise(
                15000, d=10, flip_prob=0.20, heavy_tail_df=3.0, prevalence=0.10, seed=9304
            ),
        ),
    }
    caps = {
        "shallow_4": (2, 4),
        "deep_31": (None, 31),
    }
    n_seeds = 5
    out = {}
    for cap_name, (md, mln) in caps.items():
        out[cap_name] = {}
        for reg_name, (tr_fn, te_fn) in regimes.items():
            t0 = time.perf_counter()
            X_te, y_te, _ = te_fn()
            datasets = [(s, *tr_fn(s)[:2]) for s in range(n_seeds)]
            rows = Parallel(n_jobs=4)(
                delayed(_run_seed_grid)(X_tr, y_tr, X_te, y_te, GAMMAS_SWEEP, md, mln, s)
                for s, X_tr, y_tr in datasets
            )
            agg = {}
            for obj in OBJECTIVES:
                agg[obj] = {
                    str(g): {
                        "mean": float(np.mean([r[obj][str(g)] for r in rows])),
                        "std": float(np.std([r[obj][str(g)] for r in rows])),
                    }
                    for g in GAMMAS_SWEEP
                }
            out[cap_name][reg_name] = agg
            msg = " | ".join(
                f"{o}: {100*agg[o]['0.0']['mean']:.2f}→{100*agg[o]['1.0']['mean']:.2f} "
                f"({100*(agg[o]['1.0']['mean']-agg[o]['0.0']['mean']):+.2f})"
                for o in OBJECTIVES
            )
            print(f"[Part A | {cap_name:9s} | {reg_name:19s}] {msg} ({time.perf_counter()-t0:.1f}s)")
    return out


def _load_numeric_openml(data_id: int, pos_label: str) -> tuple[np.ndarray, np.ndarray]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X_df = ds.data
    cols = []
    for c in X_df.columns:
        if str(X_df[c].dtype) in ("category", "object", "string", "bool"):
            arr = X_df[c].astype("category").cat.codes.to_numpy(dtype=np.float64, copy=True)
        else:
            arr = pd.to_numeric(X_df[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        mask = np.isnan(arr)
        if np.any(mask):
            arr[mask] = float(np.nanmedian(arr))
        cols.append(arr)
    X = np.column_stack(cols)
    y = (ds.target.astype(str).str.lower() == pos_label.lower()).to_numpy(dtype=np.float64)
    return X, y


def run_part_b() -> dict:
    """Part B: 8 imbalanced OpenML datasets (5-fold stratified CV) x shallow/deep."""
    specs = [
        ("Mammography", 310, "1"),
        ("Wilt", 40983, "2"),
        ("Sick", 38, "sick"),
        ("Ozone-8hr", 1487, "2"),
        ("PC1", 1068, "true"),
        ("KC1", 1067, "true"),
        ("Blood Transfusion", 1464, "2"),
        ("German Credit", 31, "bad"),
    ]
    caps = {"shallow_4": (2, 4), "deep_31": (None, 31)}
    out = {}
    for cap_name, (md, mln) in caps.items():
        out[cap_name] = {}
        for name, did, pos_label in specs:
            t0 = time.perf_counter()
            X, y = _load_numeric_openml(did, pos_label)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            folds = list(skf.split(X, y))
            rows = Parallel(n_jobs=4)(
                delayed(_run_seed_grid)(X[tr], y[tr], X[te], y[te], GAMMAS_REAL, md, mln, f_idx)
                for f_idx, (tr, te) in enumerate(folds)
            )
            agg = {"n": int(len(y)), "pos_rate": float(np.mean(y)), "objectives": {}}
            for obj in OBJECTIVES:
                agg["objectives"][obj] = {
                    str(g): {
                        "mean": float(np.mean([r[obj][str(g)] for r in rows])),
                        "std": float(np.std([r[obj][str(g)] for r in rows])),
                    }
                    for g in GAMMAS_REAL
                }
            out[cap_name][name] = agg
            msg = " | ".join(
                f"{o}: {100*agg['objectives'][o]['0.0']['mean']:.2f}→{100*agg['objectives'][o]['1.0']['mean']:.2f} "
                f"({100*(agg['objectives'][o]['1.0']['mean']-agg['objectives'][o]['0.0']['mean']):+.2f})"
                for o in OBJECTIVES
            )
            print(f"[Part B | {cap_name:9s} | {name:17s}] {msg} ({time.perf_counter()-t0:.1f}s)")
    return out


def run_part_c() -> dict:
    """Part C: L2-regularization scale interaction on Mammography (2.3%) and PC1 (6.9%)."""
    specs = [("Mammography", 310, "1"), ("PC1", 1068, "true")]
    l2_vals = [0.0, 0.1, 1.0, 10.0]
    out = {}
    for name, did, pos_label in specs:
        X, y = _load_numeric_openml(did, pos_label)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(X, y))
        out[name] = {}
        for obj in OBJECTIVES:
            out[name][obj] = {}
            for l2 in l2_vals:
                res_l2 = {}
                for g in (0.0, 0.5, 1.0):
                    aucs = Parallel(n_jobs=4)(
                        delayed(fit_eval_hgb)(
                            X[tr], y[tr], X[te], y[te], obj, g, None, 31, (l2,), 120, f_idx
                        )
                        for f_idx, (tr, te) in enumerate(folds)
                    )
                    res_l2[str(g)] = {"mean": float(np.mean(aucs)), "std": float(np.std(aucs))}
                out[name][obj][str(l2)] = res_l2
        print(
            f"[Part C | {name:12s}] L2=10 Δ(bal-unw): "
            + " | ".join(
                f"{o}:{100*(out[name][o]['10.0']['1.0']['mean']-out[name][o]['10.0']['0.0']['mean']):+.2f}"
                for o in OBJECTIVES
            )
        )
    return out


def plot_results(part_a: dict, part_b: dict, part_c: dict) -> None:
    colors = {"logloss": "#1f77b4", "brier_id": "#ff7f0e", "brier_sig": "#2ca02c"}

    # Figure 1: Part A synthetic gamma curves (2 rows: shallow vs deep, 4 cols: regimes)
    regimes = ["well_spec_pi05", "het_qda_pi05", "quad_imbal_pi02", "label_flip_t3_imbal"]
    reg_titles = {
        "well_spec_pi05": "Well-spec Logistic (π=5%)",
        "het_qda_pi05": "Het. QDA (π=5%)",
        "quad_imbal_pi02": "Quadratic (π=2%)",
        "label_flip_t3_imbal": "20% Label Flip + t₃ (π=10%)",
    }
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8), sharex=True)
    for r_idx, (cap_key, cap_lbl) in enumerate([("shallow_4", "Shallow (4 leaves)"), ("deep_31", "Deep (31 leaves)")]):
        for c_idx, reg in enumerate(regimes):
            ax = axes[r_idx, c_idx]
            for obj in OBJECTIVES:
                ys = [100.0 * part_a[cap_key][reg][obj][str(g)]["mean"] for g in GAMMAS_SWEEP]
                ax.plot(GAMMAS_SWEEP, ys, marker="o", linewidth=1.8, color=colors[obj], label=OBJ_LABELS[obj])
            if r_idx == 0:
                ax.set_title(reg_titles[reg], fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(f"{cap_lbl}\nTest ROC-AUC (%)")
            if r_idx == 1:
                ax.set_xlabel("Class-weight exponent γ")
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("HGBDT Squared Error (Identity vs. Logit Link) vs. Log-Loss across Class-Weight Exponent γ", fontsize=12, y=1.08)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hgb_se_synthetic_curves.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "08_hgb_se_synthetic_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Part B real-world heatmap (Δ bal - unw for shallow & deep)
    ds_names = list(part_b["deep_31"].keys())
    rlabels = [f"{nm} ({100*part_b['deep_31'][nm]['pos_rate']:.1f}%)" for nm in ds_names]
    clabels = [OBJ_LABELS[o] for o in OBJECTIVES]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, (cap_key, title) in zip(
        (ax1, ax2),
        [("shallow_4", "Shallow HGB (4 leaves): Δ(balanced − unweighted, pp)"),
         ("deep_31", "Deep HGB (31 leaves): Δ(balanced − unweighted, pp)")],
    ):
        mat = np.array([
            [100.0 * (part_b[cap_key][nm]["objectives"][o]["1.0"]["mean"] - part_b[cap_key][nm]["objectives"][o]["0.0"]["mean"])
             for o in OBJECTIVES]
            for nm in ds_names
        ])
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_xticks(np.arange(len(clabels)))
        ax.set_xticklabels(clabels, rotation=18, ha="right", fontsize=9)
        ax.set_yticks(np.arange(len(rlabels)))
        ax.set_yticklabels(rlabels, fontsize=9)
        ax.set_title(title, fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8.8, color="#111111")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Δ ROC-AUC (pp)")
    fig.suptitle("Real-World Imbalanced Datasets (8 OpenML, 5-Fold CV): `class_weight='balanced'` on Squared-Error HGBDT", fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hgb_se_real_heatmap.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "08_hgb_se_real_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Part C L2 scale interaction
    l2_vals = [0.0, 0.1, 1.0, 10.0]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    for ax, ds in zip(axes, ["Mammography", "PC1"]):
        for obj in OBJECTIVES:
            unw = [100.0 * part_c[ds][obj][str(l2)]["0.0"]["mean"] for l2 in l2_vals]
            bal = [100.0 * part_c[ds][obj][str(l2)]["1.0"]["mean"] for l2 in l2_vals]
            ax.plot(range(len(l2_vals)), unw, marker="o", linestyle="-", color=colors[obj], label=f"{OBJ_LABELS[obj]} (unw)")
            ax.plot(range(len(l2_vals)), bal, marker="s", linestyle="--", color=colors[obj], label=f"{OBJ_LABELS[obj]} (bal)")
        ax.set_xticks(range(len(l2_vals)))
        ax.set_xticklabels([str(x) for x in l2_vals])
        ax.set_xlabel("l2_regularization")
        ax.set_ylabel("5-Fold CV ROC-AUC (%)")
        ax.set_title(f"{ds}: Hessian-Scale Interaction with L2 Regularization")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.8, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hgb_se_l2_ablation.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "08_hgb_se_l2_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump({"part_a": part_a, "part_b": part_b, "part_c": part_c}, fh, indent=2)
    plot_results(part_a, part_b, part_c)
    print(f"Completed Iteration 08 in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
