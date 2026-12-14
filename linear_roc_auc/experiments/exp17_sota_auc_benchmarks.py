"""Iteration 17: Literature Review & Empirical Benchmark of Missing SOTA Direct ROC-AUC
Methods (LibAUC AUC-M, TPAMI-2024 WSAUC/rpAUC, One-Way pAUC, Smooth TopPush, Focal Loss)
against our best previous methods (logloss, brier_sig_bal, smooth_auc, Blondel softrank_l2).

Part A: 5 Literature-Motivated Synthetic Regimes (Linear, CV-tuned L2) measuring BOTH
        Full ROC-AUC and Low-FPR Partial AUC (FPR <= 0.10):
          1. low_fpr_decoy_neg : Hard-negative decoy cluster (TopPush / pAUC setting)
          2. pu_contaminated   : Positive-Unlabeled SCAR c=0.4 on skewed X (WSAUC/rpAUC)
          3. label_noise_t3    : 20% symmetric label flips + Student-t3 covariates
          4. mnar_tail_noise   : MNAR 35% flips in top-15% risk tail
          5. het_qda_imbal     : Heteroscedastic QDA at 3% prevalence
Part B: 8 Real-World OpenML Datasets (Linear, 5-fold CV, tuned L2) measuring BOTH
        Full ROC-AUC and Partial AUC (FPR <= 0.10).
Part C: Tabular MLP (64, 32) Benchmark of SOTA objectives on 4 real datasets
        (mammography, pc3, spambase, pc1) + 2 noisy synthetic regimes (pu_contaminated,
        label_noise_t3), plus 100-epoch memorization check under 20% label flips.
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
from scipy import special
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dgp import make_heteroscedastic_qda, make_label_flip_noise
from src.mlp_auc import CustomObjectiveMLPClassifier
from src.models import fit_regularization_path
from src.preprocessing import SquashingScaler, load_openml_binary
from src.soft_rank import exact_auc_from_scores
from src.sota_auc_losses import SOTA_OBJECTIVES, fit_sota_linear_path, partial_auc_fpr

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "17-sota-auc-literature-benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_METHODS = (
    "logreg",
    "brier_sig_bal",
    "smooth_auc",
    "softrank_l2",
    "aucm_sig",
    "aucm_lin",
    "rpauc",
    "pauc_top",
    "top_push",
    "focal_bal",
)

METHOD_LABELS = {
    "logreg": "Log-loss",
    "logloss": "Log-loss",
    "brier_sig_bal": "Brier-sig (bal.)",
    "smooth_auc": "Smooth AUC (sym.)",
    "softrank_l2": "Blondel SoftRank-L2",
    "aucm_sig": "LibAUC AUC-M (sig)",
    "aucm_lin": "AUC-M (linear)",
    "rpauc": "WSAUC rpAUC (2024)",
    "pauc_top": "One-way pAUC (top20%)",
    "top_push": "Smooth TopPush",
    "focal_bal": "Focal Loss (bal.)",
}

ALPHAS = np.logspace(-4, 2, 8)
PAIRWISE_ALL = ("smooth_auc", "softrank_l2", "aucm_sig", "aucm_lin", "rpauc", "pauc_top", "top_push")


def _fit_cv_linear(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    method: str,
    seed: int,
    select_metric: str = "auc",
):
    alphas_desc = np.sort(ALPHAS)[::-1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = np.zeros((3, len(alphas_desc)), dtype=np.float64)
    for fi, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
        if method in SOTA_OBJECTIVES:
            fits = fit_sota_linear_path(X_tr[tr], y_tr[tr], method, alphas_desc)
        else:
            fits = fit_regularization_path(X_tr[tr], y_tr[tr], method=method, alphas=alphas_desc)
        for ai, f in enumerate(fits):
            s_va = f.decision_function(X_tr[va])
            scores[fi, ai] = (
                partial_auc_fpr(s_va, y_tr[va], max_fpr=0.10)
                if select_metric == "pauc"
                else exact_auc_from_scores(s_va, y_tr[va])
            )
    bi = int(np.argmax(np.mean(scores, axis=0)))
    if method in SOTA_OBJECTIVES:
        full_fits = fit_sota_linear_path(X_tr, y_tr, method, alphas_desc[: bi + 1])
    else:
        full_fits = fit_regularization_path(X_tr, y_tr, method=method, alphas=alphas_desc[: bi + 1])
    return full_fits[-1]


# ---------------------------------------------------------------------------
# Part A: 5 Literature-Motivated Synthetic Regimes
# ---------------------------------------------------------------------------
def _make_lit_synth(regime: str, seed: int):
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 1600, 3000, 10

    if regime == "low_fpr_decoy_neg":
        # Classic pAUC / TopPush regime:
        # 85% easy negatives far along -e0, 15% hard "decoy" negatives overlapping positives along +e0
        # but separable along +e1! Full AUC prioritizes e0; low-FPR pAUC must tilt toward e1!
        def _samp(n: int):
            n1 = int(0.15 * n)
            n0 = n - n1
            n0_hard = int(0.15 * n0)
            n0_easy = n0 - n0_hard
            X1 = rng.normal(0.0, 1.0, size=(n1, d))
            X1[:, 0] += 1.6
            X1[:, 1] += 1.3
            X0_easy = rng.normal(0.0, 1.0, size=(n0_easy, d))
            X0_easy[:, 0] -= 1.8
            X0_easy[:, 1] += 0.3  # slight opposite tilt on easy bulk
            X0_hard = rng.normal(0.0, 0.9, size=(n0_hard, d))
            X0_hard[:, 0] += 2.2  # overlaps/exceeds positives on e0!
            X0_hard[:, 1] -= 1.6  # cleanly separated on e1!
            X = np.vstack([X1, X0_easy, X0_hard])
            y = np.concatenate([np.ones(n1), np.zeros(n0)])
            perm = rng.permutation(n)
            return X[perm], y[perm]

        X_tr, y_tr = _samp(n_tr)
        X_te, y_te = _samp(n_te)
        return X_tr, y_tr, X_te, y_te

    if regime == "pu_contaminated":
        w = np.zeros(d)
        w[:4] = np.array([1.2, -1.0, 0.9, -0.7])
        w /= np.linalg.norm(w)

        def _samp(n: int, pu: bool):
            G1 = rng.gamma(1.5, 1.0, size=(n, d // 2)) - 1.5
            G2 = rng.standard_t(4.0, size=(n, d - d // 2)) / np.sqrt(2.0)
            X = np.hstack([G1, G2])
            p = special.expit(2.0 * (X @ w) - 0.5)
            yc = rng.binomial(1, p).astype(np.float64)
            yo = np.where((yc > 0.5) & (rng.random(n) < 0.40), 1.0, 0.0) if pu else yc
            return X, yo, yc

        X_tr, y_tr, _ = _samp(n_tr, True)
        X_te, _, y_te = _samp(n_te, False)
        return X_tr, y_tr, X_te, y_te

    if regime == "label_noise_t3":
        X_tr, y_tr, _ = make_label_flip_noise(n=n_tr, d=d, flip_prob=0.20, heavy_tail_df=3.0, seed=seed)
        X_te, y_te, _ = make_label_flip_noise(n=n_te, d=d, flip_prob=0.0, heavy_tail_df=3.0, seed=seed + 1000)
        return X_tr, y_tr, X_te, y_te

    if regime == "mnar_tail_noise":
        w = np.zeros(d)
        w[:4] = np.array([1.2, -1.0, 0.8, -0.6])
        w /= np.linalg.norm(w)

        def _samp(n: int, corrupt: bool):
            X = rng.normal(0.0, 1.0, size=(n, d))
            z = 1.8 * (X @ w) - 0.6
            X[:, 0] += 0.35 * np.maximum(z, 0.0) ** 1.5
            yc = rng.binomial(1, special.expit(z)).astype(np.float64)
            yo = yc.copy()
            if corrupt:
                thr = np.quantile(z, 0.85)
                flips = (z > thr) & (yc > 0.5) & (rng.random(n) < 0.40)
                yo[flips] = 0.0
            return X, yo, yc

        X_tr, y_tr, _ = _samp(n_tr, True)
        X_te, _, y_te = _samp(n_te, False)
        return X_tr, y_tr, X_te, y_te

    if regime == "het_qda_imbal":
        X_tr, y_tr, _ = make_heteroscedastic_qda(n=n_tr, d=d, prevalence=0.03, cov_contrast=6.0, seed=seed)
        X_te, y_te, _ = make_heteroscedastic_qda(n=n_te, d=d, prevalence=0.03, cov_contrast=6.0, seed=seed + 1000)
        return X_tr, y_tr, X_te, y_te

    raise ValueError(regime)


SYNTH_SPECS = [
    ("low_fpr_decoy_neg", "Low-FPR Hard-Negative Decoy (pAUC)"),
    ("pu_contaminated", "PU Contaminated (c=0.40, Skewed X)"),
    ("label_noise_t3", "20% Label Flips + Student-t3"),
    ("mnar_tail_noise", "MNAR Upper-Tail Noise (ρ=0.40)"),
    ("het_qda_imbal", "Heteroscedastic QDA (3% pos)"),
]


def _run_synth_seed(regime: str, seed: int) -> dict:
    X_tr, y_tr, X_te, y_te = _make_lit_synth(regime, seed)
    out = {}
    for m in ALL_METHODS:
        sel_m = "pauc" if m in ("pauc_top", "top_push") else "auc"
        fit = _fit_cv_linear(X_tr, y_tr, m, seed=seed + 10, select_metric=sel_m)
        s_te = fit.decision_function(X_te)
        out[m] = {
            "auc": float(exact_auc_from_scores(s_te, y_te)),
            "pauc": float(partial_auc_fpr(s_te, y_te, max_fpr=0.10)),
        }
    return out


def run_part_a() -> dict:
    print("=== Part A: 5 Literature Settings (Linear, Full AUC + pAUC@0.10) ===", flush=True)
    res = {}
    for key, label in SYNTH_SPECS:
        t0 = time.perf_counter()
        seeds = Parallel(n_jobs=4)(delayed(_run_synth_seed)(key, s) for s in range(6))
        res[key] = {
            "label": label,
            "methods": {
                m: {
                    "auc": float(np.mean([r[m]["auc"] for r in seeds])),
                    "pauc": float(np.mean([r[m]["pauc"] for r in seeds])),
                }
                for m in ALL_METHODS
            },
        }
        d = res[key]["methods"]
        print(
            f"  {key:18s} ({time.perf_counter()-t0:4.1f}s): "
            f"AUC[LL={d['logreg']['auc']*100:.2f} BSB={d['brier_sig_bal']['auc']*100:.2f} SR={d['softrank_l2']['auc']*100:.2f} "
            f"AUCM={d['aucm_sig']['auc']*100:.2f} rpAUC={d['rpauc']['auc']*100:.2f} Foc={d['focal_bal']['auc']*100:.2f}] | "
            f"pAUC[LL={d['logreg']['pauc']*100:.2f} pAUC={d['pauc_top']['pauc']*100:.2f} TopP={d['top_push']['pauc']*100:.2f}]",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Part B: 8 Real-World OpenML Datasets (Linear, Full AUC + pAUC@0.10)
# ---------------------------------------------------------------------------
REAL_DATASETS = [
    ("mammography", "Mammography", 310, "1"),
    ("pc3", "PC3 Defects", 1050, "True"),
    ("jm1", "JM1 Defects", 1053, "True"),
    ("pc1", "PC1 Defects", 1068, "True"),
    ("spambase", "Spambase", 44, "1"),
    ("phoneme", "Phoneme", 1489, "2"),
    ("kc1", "KC1 Defects", 1067, "True"),
    ("pima", "Pima Diabetes", 37, "tested_positive"),
]


def _run_real_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray, methods: tuple[str, ...]) -> dict:
    X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
    out = {}
    for m in methods:
        sel_m = "pauc" if m in ("pauc_top", "top_push") else "auc"
        fit = _fit_cv_linear(X_tr, y_tr, m, seed=fi + 50, select_metric=sel_m)
        s_te = fit.decision_function(X_te)
        out[m] = {
            "auc": float(exact_auc_from_scores(s_te, y_te)),
            "pauc": float(partial_auc_fpr(s_te, y_te, max_fpr=0.10)),
        }
    return out


def run_part_b() -> dict:
    print("=== Part B: 8 Real-World OpenML Datasets (Linear, Full AUC + pAUC@0.10) ===", flush=True)
    res = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for key, label, did, plab in REAL_DATASETS:
        t0 = time.perf_counter()
        X, y = load_openml_binary(did, plab)
        n1 = int(np.sum(y > 0.5))
        n0 = len(y) - n1
        # Keep O(n1*n0) methods (smooth_auc, rpauc, pauc_top) on datasets where pairs <= 4.5M
        # (for jm1, n1*n0 = 1.8e7, so use O(n) / O(n log n) methods + pauc_top which only uses 0.2*n0 = 3.6M!)
        fast_only = (n1 * n0) > 4_500_000
        methods = tuple(m for m in ALL_METHODS if not (fast_only and m in ("smooth_auc", "rpauc", "pauc_top")))
        splits = list(skf.split(X, y))
        folds = Parallel(n_jobs=4)(
            delayed(_run_real_fold)(fi, tr, te, X, y, methods) for fi, (tr, te) in enumerate(splits)
        )
        res[key] = {
            "label": label,
            "methods": {
                m: {
                    "auc": float(np.mean([f[m]["auc"] for f in folds])),
                    "pauc": float(np.mean([f[m]["pauc"] for f in folds])),
                }
                for m in methods
            },
        }
        d = res[key]["methods"]
        print(
            f"  {key:12s} ({time.perf_counter()-t0:4.1f}s): "
            f"LL={d['logreg']['auc']*100:.2f} BSB={d['brier_sig_bal']['auc']*100:.2f} "
            f"SR={d['softrank_l2']['auc']*100:.2f} AUCM={d['aucm_sig']['auc']*100:.2f} "
            f"TopP(pAUC)={d['top_push']['pauc']*100:.2f} vs LL(pAUC)={d['logreg']['pauc']*100:.2f}",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Part C: Tabular MLP (64, 32) Benchmark of SOTA Objectives + Memorization
# ---------------------------------------------------------------------------
MLP_SOTA_OBJS = (
    "logloss",
    "brier_sig_bal",
    "smooth_auc",
    "softrank_l2",
    "aucm_sig",
    "rpauc",
    "pauc_top",
    "top_push",
    "focal_bal",
)


def _fit_mlp_sota(X_tr, y_tr, X_te, y_te, obj: str, seed: int, use_squash: bool = True) -> dict:
    if use_squash:
        sq = SquashingScaler(max_absolute_value=3.0)
        Z_tr, Z_te = sq.fit_transform(X_tr), sq.transform(X_te)
        std_flag = False
    else:
        Z_tr, Z_te = X_tr, X_te
        std_flag = True

    sampling = "balanced" if obj in PAIRWISE_ALL else "stratified"
    lr = 4e-3 if obj in ("brier_sig_bal", "smooth_auc", "softrank_l2", "aucm_sig") else 3e-3
    best_val, best_clf = -1.0, None
    for wd in (3e-4, 1e-2):
        clf = CustomObjectiveMLPClassifier(
            objective=obj,
            hidden_layer_sizes=(64, 32),
            lr=lr,
            weight_decay=wd,
            batch_size=256,
            max_epochs=65,
            patience=14,
            validation_fraction=0.18,
            batch_sampling=sampling,
            softrank_eps=1.0,
            adaptive_eps=(obj == "softrank_l2"),
            dropout=0.1,
            standardize=std_flag,
            random_state=seed,
        ).fit(Z_tr, y_tr)
        if clf.best_val_auc_ > best_val:
            best_val, best_clf = clf.best_val_auc_, clf
    s = best_clf.decision_function(Z_te)
    return {
        "auc": float(exact_auc_from_scores(s, y_te)),
        "pauc": float(partial_auc_fpr(s, y_te, max_fpr=0.10)),
    }


def run_part_c() -> dict:
    print("=== Part C: Tabular MLP SOTA Objective Benchmark (4 Real + 2 Noisy Synth) ===", flush=True)
    out = {"real": {}, "synth": {}, "memorization": {}}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for key, label, did, plab in [
        ("pc3", "PC3 Defects", 1050, "True"),
        ("pc1", "PC1 Defects", 1068, "True"),
        ("spambase", "Spambase", 44, "1"),
        ("mammography", "Mammography", 310, "1"),
    ]:
        t0 = time.perf_counter()
        X, y = load_openml_binary(did, plab)
        splits = list(skf.split(X, y))

        def _fold(fi, tr, te):
            return {o: _fit_mlp_sota(X[tr], y[tr], X[te], y[te], o, seed=300 + fi, use_squash=(key != "mammography")) for o in MLP_SOTA_OBJS}

        folds = Parallel(n_jobs=4)(delayed(_fold)(fi, tr, te) for fi, (tr, te) in enumerate(splits))
        out["real"][key] = {
            "label": label,
            "methods": {
                o: {
                    "auc": float(np.mean([f[o]["auc"] for f in folds])),
                    "pauc": float(np.mean([f[o]["pauc"] for f in folds])),
                }
                for o in MLP_SOTA_OBJS
            },
        }
        d = out["real"][key]["methods"]
        print(
            f"  MLP {key:11s} ({time.perf_counter()-t0:4.1f}s): "
            f"LL={d['logloss']['auc']*100:.2f} BSB={d['brier_sig_bal']['auc']*100:.2f} "
            f"AUCM={d['aucm_sig']['auc']*100:.2f} rpAUC={d['rpauc']['auc']*100:.2f} "
            f"Foc={d['focal_bal']['auc']*100:.2f} | pAUC: TopP={d['top_push']['pauc']*100:.2f} pAUC={d['pauc_top']['pauc']*100:.2f} LL={d['logreg']['pauc']*100 if 'logreg' in d else d['logloss']['pauc']*100:.2f}",
            flush=True,
        )

    # 2 noisy synthetic regimes on MLP
    for rkey in ("pu_contaminated", "label_noise_t3", "low_fpr_decoy_neg"):
        t0 = time.perf_counter()

        def _srun(s):
            X_tr, y_tr, X_te, y_te = _make_lit_synth(rkey, s)
            return {o: _fit_mlp_sota(X_tr, y_tr, X_te, y_te, o, seed=400 + s, use_squash=True) for o in MLP_SOTA_OBJS}

        runs = Parallel(n_jobs=4)(delayed(_srun)(s) for s in range(4))
        out["synth"][rkey] = {
            o: {
                "auc": float(np.mean([r[o]["auc"] for r in runs])),
                "pauc": float(np.mean([r[o]["pauc"] for r in runs])),
            }
            for o in MLP_SOTA_OBJS
        }
        d = out["synth"][rkey]
        print(
            f"  MLP {rkey:17s} ({time.perf_counter()-t0:4.1f}s): "
            f"LL={d['logloss']['auc']*100:.2f} BSB={d['brier_sig_bal']['auc']*100:.2f} "
            f"SR={d['softrank_l2']['auc']*100:.2f} AUCM={d['aucm_sig']['auc']*100:.2f} "
            f"rpAUC={d['rpauc']['auc']*100:.2f} Foc={d['focal_bal']['auc']*100:.2f}",
            flush=True,
        )

    # 100-epoch memorization curves under 20% label flips (no early stopping)
    mem_objs = ("logloss", "focal_bal", "brier_sig_bal", "aucm_sig", "rpauc", "softrank_l2")
    X_tr, y_tr, X_te, y_te = _make_lit_synth("label_noise_t3", seed=77)
    sq = SquashingScaler(3.0)
    Z_tr, Z_te = sq.fit_transform(X_tr), sq.transform(X_te)
    epochs_check = [5, 10, 20, 40, 60, 80, 100]
    for o in mem_objs:
        curve = []
        sampling = "balanced" if o in PAIRWISE_ALL else "stratified"
        lr = 4e-3 if o in ("brier_sig_bal", "aucm_sig", "softrank_l2") else 3e-3
        for ep in epochs_check:
            clf = CustomObjectiveMLPClassifier(
                objective=o,
                hidden_layer_sizes=(64, 32),
                lr=lr,
                weight_decay=1e-3,
                batch_size=256,
                max_epochs=ep,
                patience=ep + 10,
                validation_fraction=0.0,
                batch_sampling=sampling,
                softrank_eps=1.0,
                adaptive_eps=(o == "softrank_l2"),
                dropout=0.0,
                standardize=False,
                random_state=77,
            ).fit(Z_tr, y_tr)
            curve.append(float(exact_auc_from_scores(clf.decision_function(Z_te), y_te)))
        out["memorization"][o] = {"epochs": epochs_check, "clean_auc": curve}
    print(
        "  100-ep memorization (peak -> ep100): "
        + " | ".join(
            f"{o}: {max(out['memorization'][o]['clean_auc'])*100:.2f}->{out['memorization'][o]['clean_auc'][-1]*100:.2f}"
            for o in mem_objs
        ),
        flush=True,
    )
    return out


def make_plots(part_a: dict, part_b: dict, part_c: dict) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Synthetic Literature Settings (Full AUC + pAUC@0.10)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    rkeys = [k for k, _ in SYNTH_SPECS]
    rlabels = [part_a[k]["label"] for k in rkeys]

    for ax, metric, title in [
        (axes[0], "auc", "Delta Full ROC-AUC (pp) vs. Log-loss"),
        (axes[1], "pauc", "Delta Partial ROC-AUC @ FPR≤0.10 (pp) vs. Log-loss"),
    ]:
        cols = [m for m in ALL_METHODS if m != "logreg"]
        mat = np.zeros((len(rkeys), len(cols)))
        for i, rk in enumerate(rkeys):
            base = part_a[rk]["methods"]["logreg"][metric]
            for j, m in enumerate(cols):
                mat[i, j] = (part_a[rk]["methods"][m][metric] - base) * 100.0
        im = ax.imshow(mat, cmap="RdBu", vmin=-5.0, vmax=5.0, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([METHOD_LABELS[m] for m in cols], rotation=32, ha="right", fontsize=8)
        ax.set_yticks(range(len(rkeys)))
        ax.set_yticklabels(rlabels if ax is axes[0] else [""] * len(rkeys), fontsize=8.5)
        for i in range(len(rkeys)):
            for j in range(len(cols)):
                v = mat[i, j]
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 3.0 else "black")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Delta (pp)")
    fig.suptitle("Iteration 17: SOTA Direct AUC / pAUC / WSAUC Methods Across 5 Literature Regimes (Linear)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sota_literature_synthetic.svg", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Real-world Linear (Full AUC & pAUC) + MLP Memorization Curves
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    ds_common = [k for k in part_b if "rpauc" in part_b[k]["methods"]]  # 7 datasets with all 10 methods
    # Panel 1: Mean Real Linear Full AUC across 7 common datasets
    ax = axes[0]
    y_pos = np.arange(len(ALL_METHODS))
    vals_auc = [np.mean([part_b[k]["methods"][m]["auc"] for k in ds_common]) * 100 for m in ALL_METHODS]
    colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#d62728", "#2ca02c", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]
    ax.barh(y_pos, vals_auc, color=colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_LABELS[m] for m in ALL_METHODS], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(min(vals_auc) - 1.5, max(vals_auc) + 0.6)
    for i, v in enumerate(vals_auc):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("Mean Full ROC-AUC (%)")
    ax.set_title("Real OpenML (7 ds, Linear): Full ROC-AUC")

    # Panel 2: Mean Real Linear Partial AUC @ FPR <= 0.10
    ax = axes[1]
    vals_pauc = [np.mean([part_b[k]["methods"][m]["pauc"] for k in ds_common]) * 100 for m in ALL_METHODS]
    ax.barh(y_pos, vals_pauc, color=colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(ALL_METHODS))
    ax.invert_yaxis()
    ax.set_xlim(min(vals_pauc) - 1.5, max(vals_pauc) + 0.8)
    for i, v in enumerate(vals_pauc):
        ax.text(v + 0.06, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("Mean Partial ROC-AUC @ FPR≤0.10 (%)")
    ax.set_title("Real OpenML (7 ds, Linear): Low-FPR pAUC")

    # Panel 3: 100-epoch MLP Label-Noise Memorization
    ax = axes[2]
    mem_cols = {
        "logloss": "#1f77b4",
        "focal_bal": "#7f7f7f",
        "brier_sig_bal": "#9467bd",
        "aucm_sig": "#2ca02c",
        "rpauc": "#e377c2",
        "softrank_l2": "#d62728",
    }
    for o, col in mem_cols.items():
        d = part_c["memorization"][o]
        ax.plot(d["epochs"], [v * 100 for v in d["clean_auc"]], marker="o", linewidth=2, color=col, label=METHOD_LABELS[o])
    ax.set_xlabel("Training Epoch (No Early Stopping)")
    ax.set_ylabel("Clean Test ROC-AUC (%)")
    ax.set_title("MLP Memorization Under 20% Label Flips + t₃\n(SquashingScaler + 64-32 SiLU MLP)")
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sota_real_and_mlp.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    payload = {"part_a": part_a, "part_b": part_b, "part_c": part_c, "runtime_s": time.perf_counter() - t0}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    make_plots(part_a, part_b, part_c)
    print(f"Iteration 17 completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
