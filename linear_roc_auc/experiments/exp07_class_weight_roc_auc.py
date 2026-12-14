"""Iteration 07: Studying `class_weight` for ROC-AUC optimization across linear models
(LogisticRegression, RidgeClassifier) with and without feature engineering
(SplineTransformer, Nystroem RBF) and Histogram-Based Gradient Boosting (HGBDT).

Parameterizes positive-class weight continuously via exponent gamma:
    w_1 / w_0 = ((1 - pi) / pi) ** gamma,   normalized so (1 - pi) * w_0 + pi * w_1 = 1.
    gamma = 0.0 -> unweighted (class_weight=None)
    gamma = 0.5 -> square-root balanced
    gamma = 1.0 -> exact class_weight="balanced"

Parts:
  A. Synthetic regimes (6 imbalanced regimes) x continuous gamma sweep x 7 model families
  B. Prevalence sweep (pi: 50% -> 2%) on Heteroscedastic QDA & Quadratic Imbalanced
  C. Real-world imbalanced tabular datasets (10 OpenML datasets, 5-fold stratified CV)
     comparing gamma in {0.0 (unw), 0.5 (sqrt), 1.0 (balanced), CV-tuned gamma}
  D. HGBDT mechanism ablation: out-of-the-box defaults vs L2/early-stopping tuned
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
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dgp import (  # noqa: E402
    _ar1_cov_cholesky,
    _calibrate_intercept,
    make_heteroscedastic_qda,
    make_link_misspec_single_index,
    make_nonlinear_quadratic,
    make_well_specified_logistic,
)

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "07-class-weight-roc-auc"
ART_DIR = Path("/opt/cursor/artifacts")

MODEL_FAMILIES = [
    "logreg_raw",
    "ridge_raw",
    "logreg_spline",
    "ridge_spline",
    "logreg_nystroem",
    "hgb_shallow",
    "hgb_deep",
]

MODEL_LABELS = {
    "logreg_raw": "LogReg (raw)",
    "ridge_raw": "Ridge (raw)",
    "logreg_spline": "LogReg + Spline",
    "ridge_spline": "Ridge + Spline",
    "logreg_nystroem": "LogReg + Nystroem",
    "hgb_shallow": "HGB (shallow, 4 leaves)",
    "hgb_deep": "HGB (31 leaves)",
}

GAMMA_GRID_SWEEP = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
GAMMA_GRID_TUNE = [0.0, 0.25, 0.5, 0.75, 1.0]


def make_class_weight_dict(y: np.ndarray, gamma: float) -> dict[int, float]:
    """Compute mean-1 normalized {0: w0, 1: w1} with w1/w0 = ((1-pi)/pi)^gamma."""
    pi = float(np.clip(np.mean(y > 0.5), 1e-6, 1.0 - 1e-6))
    if abs(gamma) < 1e-12:
        return {0: 1.0, 1: 1.0}
    ratio = ((1.0 - pi) / pi) ** gamma
    denom = (1.0 - pi) + pi * ratio
    w0 = 1.0 / denom
    w1 = ratio / denom
    return {0: float(w0), 1: float(w1)}


def make_asymmetric_noise_t3(
    n: int,
    d: int = 10,
    prevalence: float = 0.10,
    fn_flip: float = 0.20,
    fp_flip: float = 0.02,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Imbalanced logistic with heavy-tailed t_3 covariates and asymmetric label noise."""
    rng = np.random.default_rng(seed)
    L = _ar1_cov_cholesky(d, rho=0.5)
    Z = rng.standard_normal((n, d)) @ L.T
    chi2 = rng.chisquare(df=3.0, size=(n, 1))
    X = Z * np.sqrt(3.0 / chi2)

    w = np.zeros(d)
    w[:5] = np.linspace(1.0, 0.3, 5) * np.array([1, -1, 1, -1, 1])
    cov = L @ L.T
    w = w * (2.0 / np.sqrt(float(w @ cov @ w)))

    rng_ref = np.random.default_rng(88811)
    X_ref = rng_ref.standard_normal((15000, d)) @ L.T
    b = _calibrate_intercept(X_ref @ w, prevalence, link=expit)
    p_clean = expit(X @ w + b)
    y_clean = (rng.random(n) < p_clean).astype(np.float64)
    flips = rng.random(n)
    y = y_clean.copy()
    y[(y_clean == 1) & (flips < fn_flip)] = 0.0
    y[(y_clean == 0) & (flips < fp_flip)] = 1.0
    return X, y, {"w_oracle": w}


def make_skewed_link_imbal(n: int, d: int = 10, seed: int = 0):
    """Asymmetric plateau single-index model on skewed non-elliptical X with ~10% prevalence."""
    rng = np.random.default_rng(seed)
    L = _ar1_cov_cholesky(d, rho=0.6)
    Z = rng.standard_normal((n, d)) @ L.T
    X = np.empty_like(Z)
    half = d // 2
    X[:, :half] = np.exp(0.75 * np.clip(Z[:, :half], -3.0, 3.0)) - np.exp(0.5 * 0.75**2)
    mix = rng.choice([-1.5, 2.5], size=(n, d - half), p=[0.75, 0.25])
    X[:, half:] = mix + 0.5 * Z[:, half:]
    X = X / np.maximum(np.std(X, axis=0), 1e-6)

    w = np.zeros(d)
    w[:6] = np.array([1.0, -0.8, 0.7, -0.6, 0.5, -0.4])
    w /= np.linalg.norm(w)
    eta = X @ w
    # Shifted plateau: ~0.015 baseline, jumps at eta > 1.3, saturates at 0.78 (~10% overall prevalence)
    p = 0.015 + 0.765 * expit(5.0 * (eta - 1.3))
    y = (rng.random(n) < p).astype(np.float64)
    return X, y, {"w_oracle": w}


def _preprocess_linear(X_tr, X_te, feat_mode: str, num_cols: list[int], cat_cols: list[int], seed: int):
    """Build dense transformed feature matrices for linear models (no leakage)."""
    transformers = []
    if num_cols:
        if feat_mode == "spline":
            num_pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear"),
            )
        else:
            num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    ct = ColumnTransformer(transformers)
    Z_tr = ct.fit_transform(X_tr)
    Z_te = ct.transform(X_te)
    return Z_tr, Z_te


def _fit_and_score_family(
    X_tr,
    y_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    family: str,
    gamma: float,
    num_cols: list[int],
    cat_cols: list[int],
    seed: int = 0,
    return_val_auc: bool = False,
) -> float | tuple[float, float]:
    """Tune regularization by inner 3-fold stratified CV (ROC-AUC), refit, and score on X_te."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cw_full = make_class_weight_dict(y_tr, gamma)

    if family in ("logreg_raw", "ridge_raw", "logreg_spline", "ridge_spline"):
        feat_mode = "spline" if "spline" in family else "raw"
        is_ridge = family.startswith("ridge")
        grid = np.logspace(-2, 5, 9) if is_ridge else np.logspace(-3, 3, 9)

        # Precompute fold transforms once across the whole regularization grid
        fold_data = []
        for tr_idx, va_idx in skf.split(X_tr, y_tr):
            X_f_tr = X_tr.iloc[tr_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[tr_idx]
            X_f_va = X_tr.iloc[va_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[va_idx]
            Z_f_tr, Z_f_va = _preprocess_linear(X_f_tr, X_f_va, feat_mode, num_cols, cat_cols, seed)
            cw_f = make_class_weight_dict(y_tr[tr_idx], gamma)
            fold_data.append((Z_f_tr, y_tr[tr_idx], Z_f_va, y_tr[va_idx], cw_f))

        best_val = -1.0
        best_hp = grid[0]
        for hp in grid:
            aucs = []
            for Z_f_tr, y_f_tr, Z_f_va, y_f_va, cw_f in fold_data:
                if is_ridge:
                    est = RidgeClassifier(alpha=float(hp), class_weight=cw_f)
                else:
                    est = LogisticRegression(alpha=float(1.0 / hp), class_weight=cw_f, max_iter=2000)
                est.fit(Z_f_tr, y_f_tr)
                aucs.append(roc_auc_score(y_f_va, est.decision_function(Z_f_va)))
            m_auc = float(np.mean(aucs))
            if m_auc > best_val:
                best_val = m_auc
                best_hp = hp

        Z_tr, Z_te = _preprocess_linear(X_tr, X_te, feat_mode, num_cols, cat_cols, seed)
        if is_ridge:
            est = RidgeClassifier(alpha=float(best_hp), class_weight=cw_full).fit(Z_tr, y_tr)
        else:
            est = LogisticRegression(alpha=float(1.0 / best_hp), class_weight=cw_full, max_iter=2000).fit(Z_tr, y_tr)
        te_auc = float(roc_auc_score(y_te, est.decision_function(Z_te)))
        return (te_auc, best_val) if return_val_auc else te_auc

    if family == "logreg_nystroem":
        C_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
        g_mults = [0.1, 0.3, 1.0, 3.0]

        fold_base = []
        for tr_idx, va_idx in skf.split(X_tr, y_tr):
            X_f_tr = X_tr.iloc[tr_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[tr_idx]
            X_f_va = X_tr.iloc[va_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[va_idx]
            Z_f_tr, Z_f_va = _preprocess_linear(X_f_tr, X_f_va, "raw", num_cols, cat_cols, seed)
            cw_f = make_class_weight_dict(y_tr[tr_idx], gamma)
            fold_base.append((Z_f_tr, y_tr[tr_idx], Z_f_va, y_tr[va_idx], cw_f))

        d_eff = max(1, fold_base[0][0].shape[1])
        best_val = -1.0
        best_pair = (1.0, 1.0 / d_eff)
        for gm in g_mults:
            rbf_g = gm / d_eff
            ny_folds = []
            for Z_f_tr, y_f_tr, Z_f_va, y_f_va, cw_f in fold_base:
                n_comp = min(200, Z_f_tr.shape[0])
                ny = Nystroem(kernel="rbf", gamma=rbf_g, n_components=n_comp, random_state=seed)
                ny_folds.append((ny.fit_transform(Z_f_tr), y_f_tr, ny.transform(Z_f_va), y_f_va, cw_f))
            for c_val in C_grid:
                aucs = []
                for K_tr, y_f_tr, K_va, y_f_va, cw_f in ny_folds:
                    est = LogisticRegression(alpha=1.0 / c_val, class_weight=cw_f, max_iter=2000).fit(K_tr, y_f_tr)
                    aucs.append(roc_auc_score(y_f_va, est.decision_function(K_va)))
                m_auc = float(np.mean(aucs))
                if m_auc > best_val:
                    best_val = m_auc
                    best_pair = (c_val, rbf_g)

        Z_tr, Z_te = _preprocess_linear(X_tr, X_te, "raw", num_cols, cat_cols, seed)
        ny = Nystroem(
            kernel="rbf",
            gamma=best_pair[1],
            n_components=min(200, Z_tr.shape[0]),
            random_state=seed,
        )
        K_tr = ny.fit_transform(Z_tr)
        K_te = ny.transform(Z_te)
        est = LogisticRegression(alpha=1.0 / best_pair[0], class_weight=cw_full, max_iter=2000).fit(K_tr, y_tr)
        te_auc = float(roc_auc_score(y_te, est.decision_function(K_te)))
        return (te_auc, best_val) if return_val_auc else te_auc

    if family in ("hgb_shallow", "hgb_deep"):
        is_shallow = family == "hgb_shallow"
        l2_grid = [0.0, 1.0, 10.0]
        hgb_kw = dict(
            max_depth=2 if is_shallow else None,
            max_leaf_nodes=4 if is_shallow else 31,
            learning_rate=0.08,
            max_iter=150,
            min_samples_leaf=20,
            early_stopping=True,
            scoring="roc_auc",
            validation_fraction=0.15,
            n_iter_no_change=15,
            categorical_features="from_dtype",
            random_state=seed,
        )
        best_val = -1.0
        best_l2 = 1.0
        for l2 in l2_grid:
            aucs = []
            for tr_idx, va_idx in skf.split(X_tr, y_tr):
                X_f_tr = X_tr.iloc[tr_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[tr_idx]
                X_f_va = X_tr.iloc[va_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[va_idx]
                cw_f = make_class_weight_dict(y_tr[tr_idx], gamma)
                est = HistGradientBoostingClassifier(
                    l2_regularization=l2, class_weight=cw_f, **hgb_kw
                ).fit(X_f_tr, y_tr[tr_idx])
                aucs.append(roc_auc_score(y_tr[va_idx], est.decision_function(X_f_va)))
            m_auc = float(np.mean(aucs))
            if m_auc > best_val:
                best_val = m_auc
                best_l2 = l2

        est = HistGradientBoostingClassifier(
            l2_regularization=best_l2, class_weight=cw_full, **hgb_kw
        ).fit(X_tr, y_tr)
        te_auc = float(roc_auc_score(y_te, est.decision_function(X_te)))
        return (te_auc, best_val) if return_val_auc else te_auc

    raise ValueError(f"Unknown family: {family}")


def _eval_gamma_curve_seed(X_tr, y_tr, X_te, y_te, gammas, families, num_cols, cat_cols, seed):
    out = {}
    for fam in families:
        fam_res = {}
        for g in gammas:
            te_auc, val_auc = _fit_and_score_family(
                X_tr, y_tr, X_te, y_te, fam, g, num_cols, cat_cols, seed=seed, return_val_auc=True
            )
            fam_res[str(g)] = {"test_auc": te_auc, "val_auc": val_auc}
        # CV-tuned gamma over available GAMMA_GRID_TUNE candidates
        tune_cands = [g for g in GAMMA_GRID_TUNE if str(g) in fam_res]
        best_g = max(tune_cands, key=lambda g: fam_res[str(g)]["val_auc"])
        fam_res["cv_tuned"] = {
            "test_auc": fam_res[str(best_g)]["test_auc"],
            "selected_gamma": best_g,
        }
        out[fam] = fam_res
    return out


def run_part_a() -> dict:
    """Part A: 6 synthetic imbalanced regimes x continuous gamma sweep x 7 model families."""
    regimes = {
        "well_spec_pi05": (
            lambda s: make_well_specified_logistic(1500, d=10, prevalence=0.05, seed=s),
            lambda: make_well_specified_logistic(15000, d=10, prevalence=0.05, seed=9001),
        ),
        "well_spec_small_n": (
            lambda s: make_well_specified_logistic(400, d=20, prevalence=0.05, seed=s),
            lambda: make_well_specified_logistic(15000, d=20, prevalence=0.05, seed=9002),
        ),
        "het_qda_pi05": (
            lambda s: make_heteroscedastic_qda(1500, d=10, prevalence=0.05, seed=s),
            lambda: make_heteroscedastic_qda(15000, d=10, prevalence=0.05, seed=9003),
        ),
        "skewed_link_pi10": (
            lambda s: make_skewed_link_imbal(1500, d=10, seed=s),
            lambda: make_skewed_link_imbal(15000, d=10, seed=9004),
        ),
        "quad_imbal_pi03": (
            lambda s: make_nonlinear_quadratic(2000, d=10, prevalence=0.03, seed=s),
            lambda: make_nonlinear_quadratic(15000, d=10, prevalence=0.03, seed=9005),
        ),
        "asym_noise_t3": (
            lambda s: make_asymmetric_noise_t3(1500, d=10, prevalence=0.10, seed=s),
            lambda: make_asymmetric_noise_t3(15000, d=10, prevalence=0.10, seed=9006),
        ),
    }
    n_seeds = 5
    out = {}
    for reg_name, (tr_fn, te_fn) in regimes.items():
        t0 = time.perf_counter()
        X_te, y_te, _ = te_fn()
        d = X_te.shape[1]
        num_cols = list(range(d))
        datasets = [(s, *tr_fn(s)[:2]) for s in range(n_seeds)]
        seed_rows = Parallel(n_jobs=4)(
            delayed(_eval_gamma_curve_seed)(
                X_tr, y_tr, X_te, y_te, GAMMA_GRID_SWEEP, MODEL_FAMILIES, num_cols, [], s
            )
            for s, X_tr, y_tr in datasets
        )
        agg = {}
        for fam in MODEL_FAMILIES:
            agg[fam] = {}
            for key in [str(g) for g in GAMMA_GRID_SWEEP] + ["cv_tuned"]:
                vals = [row[fam][key]["test_auc"] for row in seed_rows]
                entry = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "seeds": vals}
                if key == "cv_tuned":
                    entry["selected_gammas"] = [row[fam][key]["selected_gamma"] for row in seed_rows]
                agg[fam][key] = entry
        out[reg_name] = agg
        # Print concise summary for delta (gamma=1.0 - gamma=0.0)
        deltas = " | ".join(
            f"{fam}:{100*(agg[fam]['1.0']['mean']-agg[fam]['0.0']['mean']):+.2f}"
            for fam in MODEL_FAMILIES
        )
        print(f"[Part A | {reg_name:18s}] Δ(bal-unw) pp: {deltas} ({time.perf_counter()-t0:.1f}s)")
    return out


def run_part_b() -> dict:
    """Part B: Prevalence sweep (50% -> 2%) on Heteroscedastic QDA and Quadratic Nonlinear."""
    prevalences = [0.50, 0.20, 0.10, 0.05, 0.02]
    gammas = [0.0, 0.5, 1.0]
    n_seeds = 5
    out = {}

    for dgp_key in ("het_qda", "quad_nl"):
        out[dgp_key] = {}
        for pi in prevalences:
            t0 = time.perf_counter()
            if dgp_key == "het_qda":
                X_te, y_te, _ = make_heteroscedastic_qda(15000, d=10, prevalence=pi, seed=9100)
                datasets = [(s, *make_heteroscedastic_qda(1500, d=10, prevalence=pi, seed=s)[:2]) for s in range(n_seeds)]
            else:
                X_te, y_te, _ = make_nonlinear_quadratic(15000, d=10, prevalence=pi, seed=9200)
                datasets = [(s, *make_nonlinear_quadratic(1500, d=10, prevalence=pi, seed=s)[:2]) for s in range(n_seeds)]

            num_cols = list(range(10))
            seed_rows = Parallel(n_jobs=4)(
                delayed(_eval_gamma_curve_seed)(
                    X_tr, y_tr, X_te, y_te, gammas, MODEL_FAMILIES, num_cols, [], s
                )
                for s, X_tr, y_tr in datasets
            )
            pi_agg = {}
            for fam in MODEL_FAMILIES:
                pi_agg[fam] = {
                    str(g): {
                        "mean": float(np.mean([r[fam][str(g)]["test_auc"] for r in seed_rows])),
                        "std": float(np.std([r[fam][str(g)]["test_auc"] for r in seed_rows])),
                    }
                    for g in gammas
                }
            out[dgp_key][str(pi)] = pi_agg
            print(
                f"[Part B | {dgp_key:7s} | pi={pi:.2f}] "
                f"ridge_raw:{100*(pi_agg['ridge_raw']['1.0']['mean']-pi_agg['ridge_raw']['0.0']['mean']):+.2f}, "
                f"logreg_raw:{100*(pi_agg['logreg_raw']['1.0']['mean']-pi_agg['logreg_raw']['0.0']['mean']):+.2f}, "
                f"hgb_deep:{100*(pi_agg['hgb_deep']['1.0']['mean']-pi_agg['hgb_deep']['0.0']['mean']):+.2f} "
                f"({time.perf_counter()-t0:.1f}s)"
            )
    return out


def _load_openml_df(data_id: int, pos_label: str) -> tuple[pd.DataFrame, np.ndarray, list[int], list[int]]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X_df = ds.data.copy()
    num_cols = []
    cat_cols = []
    for idx, col in enumerate(X_df.columns):
        if str(X_df[col].dtype) in ("category", "object", "string", "bool"):
            X_df[col] = X_df[col].astype("category")
            cat_cols.append(idx)
        else:
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce").astype(np.float64)
            num_cols.append(idx)
    y = (ds.target.astype(str).str.lower() == pos_label.lower()).to_numpy(dtype=np.float64)
    return X_df, y, num_cols, cat_cols


def run_part_c() -> dict:
    """Part C: 10 real-world imbalanced OpenML datasets (5-fold stratified CV)."""
    specs = [
        ("Mammography", 310, "1"),
        ("Wilt", 40983, "2"),
        ("Sick", 38, "sick"),
        ("Ozone-8hr", 1487, "2"),
        ("PC1", 1068, "true"),
        ("KC1", 1067, "true"),
        ("Blood Transfusion", 1464, "2"),
        ("Phoneme", 1489, "2"),
        ("German Credit", 31, "bad"),
        ("Pima Diabetes", 37, "tested_positive"),
    ]
    out = {}
    for name, did, pos_label in specs:
        t0 = time.perf_counter()
        X_df, y, num_cols, cat_cols = _load_openml_df(did, pos_label)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(X_df, y))
        fold_rows = Parallel(n_jobs=4)(
            delayed(_eval_gamma_curve_seed)(
                X_df.iloc[tr],
                y[tr],
                X_df.iloc[te],
                y[te],
                GAMMA_GRID_TUNE,
                MODEL_FAMILIES,
                num_cols,
                cat_cols,
                fold_idx,
            )
            for fold_idx, (tr, te) in enumerate(folds)
        )
        agg = {
            "n": int(len(y)),
            "d": int(X_df.shape[1]),
            "pos_rate": float(np.mean(y)),
            "families": {},
        }
        for fam in MODEL_FAMILIES:
            agg["families"][fam] = {}
            for key in [str(g) for g in GAMMA_GRID_TUNE] + ["cv_tuned"]:
                vals = [row[fam][key]["test_auc"] for row in fold_rows]
                entry = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "folds": vals}
                if key == "cv_tuned":
                    entry["selected_gammas"] = [row[fam][key]["selected_gamma"] for row in fold_rows]
                agg["families"][fam][key] = entry
        out[name] = agg
        deltas = " | ".join(
            f"{fam}:{100*(agg['families'][fam]['1.0']['mean']-agg['families'][fam]['0.0']['mean']):+.2f}"
            for fam in ("logreg_raw", "ridge_raw", "logreg_spline", "hgb_shallow", "hgb_deep")
        )
        print(
            f"[Part C | {name:18s} pi={100*agg['pos_rate']:4.1f}%] "
            f"Δ(bal-unw): {deltas} ({time.perf_counter()-t0:.1f}s)"
        )
    return out


def run_part_d() -> dict:
    """Part D: HGBDT mechanism ablation — default out-of-the-box vs L2/ROC-AUC-ES tuned."""
    datasets = [
        ("Mammography", 310, "1"),
        ("Wilt", 40983, "2"),
        ("Sick", 38, "sick"),
        ("Ozone-8hr", 1487, "2"),
        ("PC1", 1068, "true"),
        ("KC1", 1067, "true"),
    ]
    configs = {
        "default_l2_0": dict(
            max_iter=100, learning_rate=0.1, l2_regularization=0.0, early_stopping=False
        ),
        "default_es_loss": dict(
            max_iter=150, learning_rate=0.08, l2_regularization=0.0, early_stopping=True,
            scoring="loss", validation_fraction=0.15, n_iter_no_change=15,
        ),
        "es_auc_l2_0": dict(
            max_iter=150, learning_rate=0.08, l2_regularization=0.0, early_stopping=True,
            scoring="roc_auc", validation_fraction=0.15, n_iter_no_change=15,
        ),
        "es_auc_l2_10": dict(
            max_iter=150, learning_rate=0.08, l2_regularization=10.0, early_stopping=True,
            scoring="roc_auc", validation_fraction=0.15, n_iter_no_change=15,
        ),
    }
    out = {}
    for name, did, pos_label in datasets:
        X_df, y, _, _ = _load_openml_df(did, pos_label)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        out[name] = {}
        for cfg_name, kw in configs.items():
            res = {}
            for g in (0.0, 0.5, 1.0):
                aucs = []
                iters = []
                for f_idx, (tr, te) in enumerate(skf.split(X_df, y)):
                    cw = make_class_weight_dict(y[tr], g)
                    est = HistGradientBoostingClassifier(
                        class_weight=cw,
                        categorical_features="from_dtype",
                        random_state=f_idx,
                        **kw,
                    ).fit(X_df.iloc[tr], y[tr])
                    aucs.append(float(roc_auc_score(y[te], est.decision_function(X_df.iloc[te]))))
                    iters.append(int(est.n_iter_))
                res[str(g)] = {
                    "mean": float(np.mean(aucs)),
                    "std": float(np.std(aucs)),
                    "mean_iter": float(np.mean(iters)),
                }
            out[name][cfg_name] = res
        print(
            f"[Part D | {name:12s}] Δ(bal-unw): "
            + " | ".join(
                f"{c}:{100*(out[name][c]['1.0']['mean']-out[name][c]['0.0']['mean']):+.2f}"
                for c in configs
            )
        )
    return out


def plot_part_a(part_a: dict) -> None:
    """2x3 grid of gamma sweep curves across synthetic regimes."""
    reg_titles = {
        "well_spec_pi05": "Well-specified Logistic (π=5%, n=1500)",
        "well_spec_small_n": "Well-specified Small-n High-d (π=5%, n=400, d=20)",
        "het_qda_pi05": "Heteroscedastic QDA (π=5%, Σ₁≠Σ₀)",
        "skewed_link_pi10": "Skewed Non-Logistic Link (π≈10%)",
        "quad_imbal_pi03": "Quadratic Nonlinear Skewed X (π=3%)",
        "asym_noise_t3": "Asymmetric Label Noise + t₃ X (π≈10%)",
    }
    colors = {
        "logreg_raw": "#1f77b4",
        "ridge_raw": "#ff7f0e",
        "logreg_spline": "#2ca02c",
        "ridge_spline": "#9467bd",
        "logreg_nystroem": "#8c564b",
        "hgb_shallow": "#e377c2",
        "hgb_deep": "#d62728",
    }
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    for ax, (reg_key, title) in zip(axes.flat, reg_titles.items()):
        data = part_a[reg_key]
        for fam in MODEL_FAMILIES:
            base = 100.0 * data[fam]["0.0"]["mean"]
            ys = [100.0 * data[fam][str(g)]["mean"] - base for g in GAMMA_GRID_SWEEP]
            ls = "--" if fam.startswith("hgb") else ("-." if "spline" in fam or "nystroem" in fam else "-")
            ax.plot(GAMMA_GRID_SWEEP, ys, marker="o", markersize=4.5, linestyle=ls,
                    color=colors[fam], label=MODEL_LABELS[fam], linewidth=1.7)
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle=":")
        ax.axvline(1.0, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Δ ROC-AUC vs. Unweighted (pp)")
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("Class-weight exponent γ  (0 = unweighted, 0.5 = √-balanced, 1 = balanced)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Effect of Class Weighting Exponent γ on Test ROC-AUC across Synthetic Regimes", fontsize=12.5, y=1.08)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_weight_synthetic_sweeps.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "07_class_weight_synthetic_sweeps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_part_b(part_b: dict) -> None:
    """Prevalence sweep: Δ ROC-AUC (balanced - unweighted) vs prevalence pi."""
    pis = [0.50, 0.20, 0.10, 0.05, 0.02]
    colors = {
        "logreg_raw": "#1f77b4",
        "ridge_raw": "#ff7f0e",
        "logreg_spline": "#2ca02c",
        "ridge_spline": "#9467bd",
        "logreg_nystroem": "#8c564b",
        "hgb_shallow": "#e377c2",
        "hgb_deep": "#d62728",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, (dgp_key, title) in zip(
        axes,
        [
            ("het_qda", "Heteroscedastic QDA (Σ₁ ≠ Σ₀)"),
            ("quad_nl", "Nonlinear Quadratic Boundary (Skewed Gamma X)"),
        ],
    ):
        for fam in MODEL_FAMILIES:
            ys = [
                100.0 * (part_b[dgp_key][str(pi)][fam]["1.0"]["mean"] - part_b[dgp_key][str(pi)][fam]["0.0"]["mean"])
                for pi in pis
            ]
            ls = "--" if fam.startswith("hgb") else ("-." if "spline" in fam or "nystroem" in fam else "-")
            ax.plot([100 * p for p in pis], ys, marker="o", linestyle=ls, color=colors[fam],
                    label=MODEL_LABELS[fam], linewidth=1.8)
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle=":")
        ax.invert_xaxis()
        ax.set_xscale("log")
        ax.set_xticks([50, 20, 10, 5, 2])
        ax.set_xticklabels(["50%", "20%", "10%", "5%", "2%"])
        ax.set_xlabel("Positive class prevalence π (log scale, decreasing →)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Δ ROC-AUC: balanced − unweighted (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.8, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_weight_prevalence_sweep.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "07_class_weight_prevalence_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_part_c(part_c: dict) -> None:
    """Real-world heatmap: Δ ROC-AUC for balanced (γ=1.0) and √-balanced (γ=0.5) vs unweighted."""
    ds_names = list(part_c.keys())
    rlabels = [f"{nm} ({100*part_c[nm]['pos_rate']:.1f}%)" for nm in ds_names]
    clabels = [MODEL_LABELS[f] for f in MODEL_FAMILIES]

    mat_bal = np.zeros((len(ds_names), len(MODEL_FAMILIES)))
    mat_sqrt = np.zeros((len(ds_names), len(MODEL_FAMILIES)))
    for i, nm in enumerate(ds_names):
        for j, fam in enumerate(MODEL_FAMILIES):
            fams = part_c[nm]["families"][fam]
            base = 100.0 * fams["0.0"]["mean"]
            mat_bal[i, j] = 100.0 * fams["1.0"]["mean"] - base
            mat_sqrt[i, j] = 100.0 * fams["0.5"]["mean"] - base

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), sharey=True)
    for ax, mat, title in [
        (ax1, mat_bal, "Exact `class_weight='balanced'` (γ = 1.0) vs. Unweighted (pp)"),
        (ax2, mat_sqrt, "Square-Root Balanced (γ = 0.5) vs. Unweighted (pp)"),
    ]:
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_xticks(np.arange(len(clabels)))
        ax.set_xticklabels(clabels, rotation=28, ha="right", fontsize=8.8)
        ax.set_yticks(np.arange(len(rlabels)))
        ax.set_yticklabels(rlabels, fontsize=9)
        ax.set_title(title, fontsize=10.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8.2, color="#111111")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Δ ROC-AUC (pp)")

    fig.suptitle(
        "Real-World Imbalanced Tabular Datasets (10 OpenML, 5-Fold CV): Impact of Class Weighting on ROC-AUC",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_weight_real_heatmap.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "07_class_weight_real_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _load_or_run(cache_path: Path, fn):
    if cache_path.exists():
        with open(cache_path) as fh:
            print(f"Loaded cached {cache_path.name}")
            return json.load(fh)
    res = fn()
    with open(cache_path, "w") as fh:
        json.dump(res, fh, indent=2)
    return res


def plot_part_d(part_d: dict) -> None:
    """Bar chart of HGBDT Δ ROC-AUC (balanced - unweighted) across regularization/ES configs."""
    datasets = list(part_d.keys())
    cfgs = [
        ("default_l2_0", "Default (L2=0, 100 trees)", "#d62728"),
        ("default_es_loss", "ES(loss), L2=0", "#ff7f0e"),
        ("es_auc_l2_0", "ES(AUC), L2=0", "#2ca02c"),
        ("es_auc_l2_10", "ES(AUC), L2=10", "#1f77b4"),
    ]
    x = np.arange(len(datasets))
    width = 0.20

    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    for k, (cfg_key, label, color) in enumerate(cfgs):
        deltas = [
            100.0 * (part_d[ds][cfg_key]["1.0"]["mean"] - part_d[ds][cfg_key]["0.0"]["mean"])
            for ds in datasets
        ]
        offset = (k - 1.5) * width
        bars = ax.bar(x + offset, deltas, width=width, label=label, color=color, alpha=0.88)
        for b, v in zip(bars, deltas):
            va = "bottom" if v >= 0 else "top"
            pad = 0.06 if v >= 0 else -0.06
            ax.text(b.get_x() + b.get_width() / 2, v + pad, f"{v:+.2f}", ha="center", va=va, fontsize=7.5)

    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.5)
    ax.set_ylabel("Δ ROC-AUC: balanced − unweighted (pp)")
    ax.set_title("HGBDT Mechanism Ablation: Why `class_weight='balanced'` Hurts Default HGBDT (and Interacts with L2)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_weight_hgb_ablation.svg", bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / "07_class_weight_hgb_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    part_a = _load_or_run(OUT_DIR / "part_a.json", run_part_a)
    part_b = _load_or_run(OUT_DIR / "part_b.json", run_part_b)
    part_c = _load_or_run(OUT_DIR / "part_c.json", run_part_c)
    part_d = _load_or_run(OUT_DIR / "part_d.json", run_part_d)

    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump(
            {"part_a": part_a, "part_b": part_b, "part_c": part_c, "part_d": part_d},
            fh,
            indent=2,
        )
    plot_part_a(part_a)
    plot_part_b(part_b)
    plot_part_c(part_c)
    plot_part_d(part_d)
    print(f"Completed Iteration 07 in {time.perf_counter() - t_all:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
