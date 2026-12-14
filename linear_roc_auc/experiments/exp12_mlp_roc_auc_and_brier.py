"""Iteration 12: Direct ROC-AUC Optimization and Bounded Class-Balanced Brier (`brier_sig_bal`)
for Training Tabular MLP Classifiers.

Part A: 6 synthetic regimes x 8 objectives (logloss, logloss_bal, brier_sig, brier_sig_bal,
        pair_sq, pair_sqhinge, smooth_auc, softrank_l2) at two capacities:
        small MLP (16,) vs. deeper/wider MLP (64, 32), with inner-CV tuned weight_decay.
Part B: 8 diverse real-world OpenML datasets (5-fold CV, tuned weight_decay) on raw
        standardized features, plus PowerTransformer preprocessing check on the 4
        heavy-tailed datasets (mammography, pc3, jm1, spambase).
Part C: MLP-specific mechanics ablations:
        (1) Mini-batch sampling (random vs stratified vs balanced, batch_size=128) on
            severely imbalanced mammography (2.3% pos).
        (2) Clean test ROC-AUC vs epoch (1..100, no early stopping) under 20% label flips
            + t3 covariates to measure memorization resistance of bounded vs unbounded losses.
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
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp10_when_direct_auc_wins_after_l2 import (
    dgp_mnar_tail_noise,
    dgp_pu_false_neg,
)
from src.dgp import (
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_nonlinear_subpopulation,
    make_well_specified_logistic,
)
from src.mlp_auc import CustomObjectiveMLPClassifier
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "12-mlp-direct-roc-auc-and-brier"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OBJECTIVES = (
    "logloss",
    "logloss_bal",
    "brier_sig",
    "brier_sig_bal",
    "pair_sq",
    "pair_sqhinge",
    "smooth_auc",
    "softrank_l2",
)

OBJ_LABELS = {
    "logloss": "Log-loss",
    "logloss_bal": "Log-loss (bal.)",
    "brier_sig": "Brier-sig",
    "brier_sig_bal": "Brier-sig (bal.)",
    "pair_sq": "Pairwise Sq.",
    "pair_sqhinge": "Pair-SqHinge",
    "smooth_auc": "Smooth AUC",
    "softrank_l2": "Blondel SoftRank-L2",
}

OBJ_COLORS = {
    "logloss": "#1f77b4",
    "logloss_bal": "#17becf",
    "brier_sig": "#bcbd22",
    "brier_sig_bal": "#9467bd",
    "pair_sq": "#8c564b",
    "pair_sqhinge": "#2ca02c",
    "smooth_auc": "#ff7f0e",
    "softrank_l2": "#d62728",
}

WD_GRID = (1e-4, 3e-3, 3e-2)
PAIRWISE_OBJS = ("pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2")


def _default_sampling(obj: str) -> str:
    return "balanced" if obj in PAIRWISE_OBJS else "stratified"


def _fit_tuned_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    hidden: tuple[int, ...],
    seed: int,
    max_epochs: int = 90,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Select weight_decay by internal validation ROC-AUC (2-seed/split) and evaluate on test."""
    best_val = -1.0
    best_model = None
    best_wd = WD_GRID[0]
    sampling = _default_sampling(objective)
    lr = 4e-3 if objective in ("brier_sig", "brier_sig_bal", "smooth_auc", "softrank_l2") else 3e-3

    for wd in WD_GRID:
        clf = CustomObjectiveMLPClassifier(
            objective=objective,
            hidden_layer_sizes=hidden,
            lr=lr,
            weight_decay=wd,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=18,
            validation_fraction=0.18,
            batch_sampling=sampling,
            softrank_eps=1.0,
            adaptive_eps=(objective == "softrank_l2"),
            dropout=0.1 if len(hidden) >= 2 else 0.0,
            random_state=seed,
        ).fit(X_tr, y_tr)
        if clf.best_val_auc_ > best_val:
            best_val = clf.best_val_auc_
            best_model = clf
            best_wd = wd

    test_auc = float(exact_auc_from_scores(best_model.decision_function(X_te), y_te))
    return test_auc, float(best_wd)


# ---------------------------------------------------------------------------
# Part A: 6 Synthetic Regimes (Small (16,) vs Deep (64, 32) MLP)
# ---------------------------------------------------------------------------
def _dgp_well_spec(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_well_specified_logistic(n=n, d=10, snr=1.5, prevalence=0.05, seed=seed)
    return X, y


def _dgp_het_qda(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_heteroscedastic_qda(n=n, d=10, prevalence=0.05, cov_contrast=6.0, seed=seed)
    return X, y


def _dgp_flip_t3(n: int, seed: int, clean_y: bool = False):
    X, y, meta = make_label_flip_noise(n=n, d=10, flip_prob=0.20, heavy_tail_df=3.0, snr=2.5, seed=seed)
    if clean_y:
        y_clean = (np.random.default_rng(seed + 999).random(n) < meta["p_true"]).astype(np.float64)
        return X, y_clean
    return X, y


def _dgp_subpop(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_nonlinear_subpopulation(n=n, d=10, outlier_frac=0.15, leverage=5.0, seed=seed)
    return X, y


SYNTH_REGIMES = [
    ("well_spec_5pct", "Well-spec logistic (5% pos)", _dgp_well_spec, 1200),
    ("het_qda_5pct", "Het. QDA (5% pos, nonlinear)", _dgp_het_qda, 1200),
    ("label_flip_t3", "20% label flips + t3 X", _dgp_flip_t3, 1000),
    ("pu_false_neg", "PU / 45% false neg (skewed X)", dgp_pu_false_neg, 1200),
    ("mnar_tail_noise", "MNAR tail label noise", dgp_mnar_tail_noise, 1200),
    ("subpop_leverage", "High-leverage minority (15%)", _dgp_subpop, 1000),
]


def _run_synth_seed(r_idx: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    _, _, fn, n_tr = SYNTH_REGIMES[r_idx]
    X_tr, y_tr = fn(n=n_tr, seed=seed, clean_y=False)
    out = {}
    for cap_name, hidden in (("small_16", (16,)), ("deep_64_32", (64, 32))):
        out[cap_name] = {}
        for obj in OBJECTIVES:
            auc, wd = _fit_tuned_mlp(X_tr, y_tr, X_te, y_te, obj, hidden=hidden, seed=seed, max_epochs=85)
            out[cap_name][obj] = {"auc": auc, "wd": wd}
    return out


def run_part_a(n_seeds: int = 6) -> dict:
    print("=== Part A: 6 Synthetic Regimes (Small (16,) vs Deep (64, 32) MLP) ===", flush=True)
    part_a = {}
    for idx, (key, label, fn, _) in enumerate(SYNTH_REGIMES):
        t0 = time.perf_counter()
        X_te, y_te = fn(n=15000, seed=900_000 + idx, clean_y=True)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_synth_seed)(idx, s, X_te, y_te) for s in range(n_seeds)
        )
        agg = {"label": label}
        for cap_name in ("small_16", "deep_64_32"):
            cap_res = {}
            for obj in OBJECTIVES:
                aucs = np.array([r[cap_name][obj]["auc"] for r in runs])
                cap_res[obj] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(n_seeds)),
                }
            agg[cap_name] = cap_res
        part_a[key] = agg
        dt = time.perf_counter() - t0
        d64 = agg["deep_64_32"]
        print(
            f"  {key:18s} ({dt:5.1f}s) | Deep(64,32): log={100*d64['logloss']['mean_auc']:.2f} "
            f"bal={100*d64['logloss_bal']['mean_auc']:.2f} br_bal={100*d64['brier_sig_bal']['mean_auc']:.2f} "
            f"psq={100*d64['pair_sq']['mean_auc']:.2f} sm={100*d64['smooth_auc']['mean_auc']:.2f} "
            f"sr2={100*d64['softrank_l2']['mean_auc']:.2f}",
            flush=True,
        )
    return part_a


# ---------------------------------------------------------------------------
# Part B: 8 Diverse Real-World OpenML Datasets (Raw + PowerTransformer on 4 heavy-tailed)
# ---------------------------------------------------------------------------
REAL_DATASETS = [
    ("mammography", "Mammography (2.3%)", 310, "1", True),
    ("wilt", "Wilt (5.4%)", 40983, "2", False),
    ("pc1", "PC1 Defects (6.9%)", 1068, "True", False),
    ("pc3", "PC3 Defects (10.2%)", 1050, "True", True),
    ("jm1", "JM1 Defects (19.3%)", 1053, "True", True),
    ("phoneme", "Phoneme (29.3%)", 1489, "2", False),
    ("credit_g", "German Credit (30.0%)", 31, "bad", False),
    ("spambase", "Spambase (39.4%)", 44, "1", True),
]


def _load_openml(data_id: int, pos_label: str) -> tuple[np.ndarray, np.ndarray]:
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


def _run_real_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray, do_power: bool) -> dict:
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    out = {"raw": {}}
    for obj in OBJECTIVES:
        auc, wd = _fit_tuned_mlp(X_tr, y_tr, X_te, y_te, obj, hidden=(64, 32), seed=fi, max_epochs=85)
        out["raw"][obj] = {"auc": auc, "wd": wd}
    if do_power:
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        Z_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
        Z_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        out["power"] = {}
        for obj in OBJECTIVES:
            auc, wd = _fit_tuned_mlp(Z_tr, y_tr, Z_te, y_te, obj, hidden=(64, 32), seed=fi, max_epochs=85)
            out["power"][obj] = {"auc": auc, "wd": wd}
    return out


def run_part_b() -> dict:
    print("=== Part B: 8 Real-World OpenML Datasets (MLP (64, 32), 5-fold CV) ===", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    part_b = {}
    for key, label, did, plab, do_power in REAL_DATASETS:
        t0 = time.perf_counter()
        X, y = _load_openml(did, plab)
        splits = list(skf.split(X, y))
        runs = Parallel(n_jobs=-1)(
            delayed(_run_real_fold)(fi, tr, te, X, y, do_power) for fi, (tr, te) in enumerate(splits)
        )
        entry = {"label": label, "n": int(X.shape[0]), "d": int(X.shape[1]), "prev": float(np.mean(y)), "raw": {}}
        for obj in OBJECTIVES:
            aucs = np.array([r["raw"][obj]["auc"] for r in runs])
            entry["raw"][obj] = {
                "mean_auc": float(np.mean(aucs)),
                "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
            }
        if do_power:
            entry["power"] = {}
            for obj in OBJECTIVES:
                aucs = np.array([r["power"][obj]["auc"] for r in runs])
                entry["power"][obj] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
                }
        part_b[key] = entry
        dt = time.perf_counter() - t0
        rw = entry["raw"]
        best_o = max(OBJECTIVES, key=lambda o: rw[o]["mean_auc"])
        pw_str = ""
        if do_power:
            pw = entry["power"]
            pw_best = max(OBJECTIVES, key=lambda o: pw[o]["mean_auc"])
            pw_str = f" | Pow: log={100*pw['logloss']['mean_auc']:.2f} br_bal={100*pw['brier_sig_bal']['mean_auc']:.2f} best={pw_best}({100*pw[pw_best]['mean_auc']:.2f})"
        print(
            f"  {key:12s} ({dt:5.1f}s) | Raw: log={100*rw['logloss']['mean_auc']:.2f} "
            f"br_bal={100*rw['brier_sig_bal']['mean_auc']:.2f} best={best_o}({100*rw[best_o]['mean_auc']:.2f}){pw_str}",
            flush=True,
        )
    return part_b


# ---------------------------------------------------------------------------
# Part C: MLP-Specific Ablations (Batch Sampling + Memorization Dynamics)
# ---------------------------------------------------------------------------
def _run_batch_ablation_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    out = {}
    for samp in ("random", "stratified", "balanced"):
        out[samp] = {}
        for obj in ("logloss", "brier_sig_bal", "pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2"):
            clf = CustomObjectiveMLPClassifier(
                objective=obj,
                hidden_layer_sizes=(64, 32),
                lr=3e-3,
                weight_decay=3e-3,
                batch_size=128,
                max_epochs=70,
                patience=18,
                validation_fraction=0.18,
                batch_sampling=samp,
                adaptive_eps=(obj == "softrank_l2"),
                dropout=0.1,
                random_state=fi,
            ).fit(X_tr, y_tr)
            out[samp][obj] = float(exact_auc_from_scores(clf.decision_function(X_te), y_te))
    return out


def run_part_c() -> dict:
    print("=== Part C: MLP Batch-Sampling & Label-Noise Memorization Ablations ===", flush=True)
    # 1. Batch sampling on Mammography (2.3% pos, batch_size=128)
    t0 = time.perf_counter()
    X_mam, y_mam = _load_openml(310, "1")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    b_runs = Parallel(n_jobs=-1)(
        delayed(_run_batch_ablation_fold)(fi, tr, te, X_mam, y_mam) for fi, (tr, te) in enumerate(skf.split(X_mam, y_mam))
    )
    batch_res = {}
    ab_objs = ("logloss", "brier_sig_bal", "pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2")
    for samp in ("random", "stratified", "balanced"):
        batch_res[samp] = {o: float(np.mean([r[samp][o] for r in b_runs])) for o in ab_objs}
    print(f"  Batch sampling on Mammography ({time.perf_counter()-t0:.1f}s):", flush=True)
    for samp in ("random", "stratified", "balanced"):
        print(f"    {samp:10s}: " + " | ".join(f"{o}={100*batch_res[samp][o]:.2f}" for o in ab_objs), flush=True)

    # 2. Memorization dynamics under 20% label flips + t3 X (no early stopping, 100 epochs, 5 seeds)
    t1 = time.perf_counter()
    X_te, y_te = _dgp_flip_t3(15000, seed=999_000, clean_y=True)
    mem_objs = ("logloss", "logloss_bal", "brier_sig_bal", "pair_sqhinge", "smooth_auc", "softrank_l2")
    epochs_chk = [1, 5, 10, 20, 35, 50, 75, 100]

    def _run_mem_seed(seed: int) -> dict:
        X_tr, y_tr = _dgp_flip_t3(800, seed=seed, clean_y=False)
        res = {}
        for obj in mem_objs:
            # Train progressively and record clean test AUC at checkpoints (no early stopping, weak WD=1e-4)
            clf = CustomObjectiveMLPClassifier(
                objective=obj,
                hidden_layer_sizes=(64, 32),
                lr=4e-3,
                weight_decay=1e-4,
                batch_size=128,
                max_epochs=100,
                patience=200,
                validation_fraction=0.0,
                batch_sampling=_default_sampling(obj),
                adaptive_eps=(obj == "softrank_l2"),
                dropout=0.0,
                random_state=seed,
            )
            # Run custom epoch loop to log exact clean test AUC at every checkpoint
            rng = np.random.default_rng(seed)
            clf.mean_ = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0)
            clf.std_ = np.where(sd > 1e-12, sd, 1.0)
            Xs = (X_tr - clf.mean_) / clf.std_
            Xte_s = (X_te - clf.mean_) / clf.std_
            clf._init_params(Xs.shape[1], y_tr, rng)
            mW = [np.zeros_like(W) for W in clf.weights_]
            vW = [np.zeros_like(W) for W in clf.weights_]
            mb = [np.zeros_like(b) for b in clf.biases_]
            vb = [np.zeros_like(b) for b in clf.biases_]
            step = 0
            curve = []
            for ep in range(1, 101):
                lr_t = clf.lr * (0.1 + 0.45 * (1.0 + np.cos(np.pi * (ep - 1) / 100.0)))
                for bidx in clf._iter_batches(y_tr, rng):
                    sc, cache = clf._forward(Xs[bidx], training=False)
                    from src.mlp_auc import mlp_score_loss_and_grad
                    _, gs = mlp_score_loss_and_grad(sc, y_tr[bidx], obj, adaptive_eps=(obj == "softrank_l2"))
                    gW, gb = clf._backward(gs, cache)
                    step += 1
                    bc1 = 1.0 - 0.9**step
                    bc2 = 1.0 - 0.999**step
                    for i in range(len(clf.weights_)):
                        gn = float(np.linalg.norm(gW[i]))
                        if gn > 10.0:
                            gW[i] *= 10.0 / gn
                        mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
                        vW[i] = 0.999 * vW[i] + 0.001 * (gW[i] ** 2)
                        mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
                        vb[i] = 0.999 * vb[i] + 0.001 * (gb[i] ** 2)
                        clf.weights_[i] *= 1.0 - lr_t * 1e-4
                        clf.weights_[i] -= lr_t * (mW[i] / bc1) / (np.sqrt(vW[i] / bc2) + 1e-8)
                        clf.biases_[i] -= lr_t * (mb[i] / bc1) / (np.sqrt(vb[i] / bc2) + 1e-8)
                if ep in epochs_chk:
                    sc_te, _ = clf._forward(Xte_s, training=False)
                    curve.append(float(exact_auc_from_scores(sc_te, y_te)))
            res[obj] = curve
        return res

    m_runs = Parallel(n_jobs=-1)(delayed(_run_mem_seed)(s) for s in range(5))
    mem_res = {
        "epochs": epochs_chk,
        "curves": {o: [float(v) for v in np.mean([r[o] for r in m_runs], axis=0)] for o in mem_objs},
    }
    print(f"  Memorization dynamics ({time.perf_counter()-t1:.1f}s):", flush=True)
    for o in mem_objs:
        c = mem_res["curves"][o]
        print(f"    {o:14s}: peak={100*max(c):.2f} -> ep100={100*c[-1]:.2f} (drop={100*(c[-1]-max(c)):+.2f} pp)", flush=True)

    return {"batch_sampling_mammography": batch_res, "memorization_flip_t3": mem_res}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_synthetic_mlp(part_a: dict, out_path: Path) -> None:
    keys = [r[0] for r in SYNTH_REGIMES]
    labels = [r[1] for r in SYNTH_REGIMES]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), sharey=True)
    for ax, cap, title in (
        (ax1, "small_16", "Capacity-Constrained MLP (16,) — Δ vs. Log-loss [pp]"),
        (ax2, "deep_64_32", "High-Capacity MLP (64, 32) — Δ vs. Log-loss [pp]"),
    ):
        mat = np.zeros((len(keys), len(OBJECTIVES)))
        for i, k in enumerate(keys):
            base = part_a[k][cap]["logloss"]["mean_auc"]
            for j, o in enumerate(OBJECTIVES):
                mat[i, j] = 100.0 * (part_a[k][cap][o]["mean_auc"] - base)
        vmax = max(2.5, float(np.percentile(np.abs(mat), 96)))
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(OBJECTIVES)))
        ax.set_xticklabels([OBJ_LABELS[o] for o in OBJECTIVES], rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(keys)))
        ax.set_yticklabels(labels, fontsize=9.0)
        for i in range(len(keys)):
            best_j = int(np.argmax(mat[i]))
            for j in range(len(OBJECTIVES)):
                v = mat[i, j]
                txt = f"{100*part_a[keys[i]][cap]['logloss']['mean_auc']:.1f}*" if j == 0 else f"{v:+.2f}"
                col = "white" if abs(v) > 0.55 * vmax else "black"
                ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=8.0, fontweight="bold" if j == best_j else "normal")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_real_mlp(part_b: dict, out_path: Path) -> None:
    keys = [r[0] for r in REAL_DATASETS]
    labels = [part_b[k]["label"] for k in keys]
    mat = np.zeros((len(keys), len(OBJECTIVES)))
    for i, k in enumerate(keys):
        base = part_b[k]["raw"]["logloss"]["mean_auc"]
        for j, o in enumerate(OBJECTIVES):
            mat[i, j] = 100.0 * (part_b[k]["raw"][o]["mean_auc"] - base)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    vmax = max(1.5, float(np.percentile(np.abs(mat), 96)))
    im = ax1.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(OBJECTIVES)))
    ax1.set_xticklabels([OBJ_LABELS[o] for o in OBJECTIVES], rotation=30, ha="right", fontsize=8.5)
    ax1.set_yticks(np.arange(len(keys)))
    ax1.set_yticklabels(labels, fontsize=9.0)
    for i in range(len(keys)):
        best_j = int(np.argmax(mat[i]))
        for j in range(len(OBJECTIVES)):
            v = mat[i, j]
            txt = f"{100*part_b[keys[i]]['raw']['logloss']['mean_auc']:.1f}*" if j == 0 else f"{v:+.2f}"
            col = "white" if abs(v) > 0.55 * vmax else "black"
            ax1.text(j, i, txt, ha="center", va="center", color=col, fontsize=8.0, fontweight="bold" if j == best_j else "normal")
    ax1.set_title("8 OpenML Datasets: MLP (64, 32) Raw Features — Δ vs. Log-loss [pp]", fontsize=10.2, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)

    # Right: Raw vs PowerTransformer mean across the 4 heavy-tailed datasets
    ht_keys = [r[0] for r in REAL_DATASETS if r[4]]
    x = np.arange(len(OBJECTIVES))
    w = 0.35
    d_raw = [100.0 * np.mean([part_b[k]["raw"][o]["mean_auc"] - part_b[k]["raw"]["logloss"]["mean_auc"] for k in ht_keys]) for o in OBJECTIVES]
    d_pow = [100.0 * np.mean([part_b[k]["power"][o]["mean_auc"] - part_b[k]["power"]["logloss"]["mean_auc"] for k in ht_keys]) for o in OBJECTIVES]
    ax2.bar(x - w / 2, d_raw, width=w, label="Raw standardized", color="#d62728", alpha=0.85)
    ax2.bar(x + w / 2, d_pow, width=w, label="+ PowerTransformer", color="#1f77b4", alpha=0.85)
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([OBJ_LABELS[o] for o in OBJECTIVES], rotation=30, ha="right", fontsize=8.4)
    ax2.set_ylabel("Mean Δ vs. Log-loss (pp)", fontsize=9.2)
    ax2.set_title("4 Heavy-Tailed Datasets: Raw vs. PowerTransformer", fontsize=10.2, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_mlp_ablations(part_c: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Left: Batch sampling on Mammography
    bs = part_c["batch_sampling_mammography"]
    ab_objs = ("logloss", "brier_sig_bal", "pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2")
    x = np.arange(len(ab_objs))
    w = 0.26
    for si, (samp, col) in enumerate((("random", "#d62728"), ("stratified", "#ff7f0e"), ("balanced", "#2ca02c"))):
        vals = [100.0 * bs[samp][o] for o in ab_objs]
        ax1.bar(x + (si - 1) * w, vals, width=w, label=f"{samp} batches", color=col, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels([OBJ_LABELS[o] for o in ab_objs], rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Test ROC-AUC (%)", fontsize=9.5)
    ax1.set_ylim(88.0, 96.5)
    ax1.set_title("Mini-Batch Sampling on Mammography (2.3% pos, B=128)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right: Memorization dynamics under 20% label flips + t3 X
    mem = part_c["memorization_flip_t3"]
    eps = mem["epochs"]
    for o, curve in mem["curves"].items():
        ax2.plot(eps, [100.0 * v for v in curve], "-o", lw=2.0, ms=4.5, color=OBJ_COLORS[o], label=OBJ_LABELS[o])
    ax2.set_xlabel("Training Epoch (no early stopping, WD=1e-4)", fontsize=9.5)
    ax2.set_ylabel("Clean Test ROC-AUC (%)", fontsize=9.5)
    ax2.set_title("Label-Noise Memorization Dynamics (20% flips + t3 X)", fontsize=10.3, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.3, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a(n_seeds=6)
    part_b = run_part_b()
    part_c = run_part_c()

    results = {
        "part_a_synthetic_mlp": part_a,
        "part_b_real_mlp": part_b,
        "part_c_ablations": part_c,
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_synthetic_mlp(part_a, OUT_DIR / "mlp_synthetic_heatmaps.svg")
    plot_real_mlp(part_b, OUT_DIR / "mlp_real_benchmarks.svg")
    plot_mlp_ablations(part_c, OUT_DIR / "mlp_ablations.svg")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
