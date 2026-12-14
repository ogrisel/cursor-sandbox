"""Iteration 14: Quantile Splines vs. Uniform Splines in scikit-learn Pipelines.

Directly evaluates:
  1. SplineTransformer(knots='uniform') vs SplineTransformer(knots='quantile') across
     additive linear models (logreg, brier_sig_bal) and kernel pipelines (Spline + Nystroem).
  2. Two-stage alternatives:
       - PowerTransformer -> Spline(uniform)
       - QuantileTransformer(normal) -> Spline(uniform)
       - QuantileTransformer(uniform) -> Spline(uniform)
       - SquashingScaler -> Spline(uniform)
     plus Raw, PowerTransformer, and QuantileTransformer(normal) baselines.
  3. Whether `knots='quantile'` would be a better default for SplineTransformer in
     scikit-learn, via:
       - 12 diverse OpenML datasets (ROC-AUC and Log-loss)
       - 6 controlled synthetic regimes (uniform periodic, Gaussian nonlinear, heavy-tailed
         lognormal, single-outlier sensitivity, zero-inflated, low-cardinality discrete)
       - Structural diagnostics: knot collapse, duplicate knots, effective basis rank,
         condition number, extrapolation ('constant' vs 'linear'), and fit/transform speed.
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
from joblib import Parallel, delayed
from scipy import special
from scipy.stats import kurtosis
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import fit_linear_method, fit_regularization_path
from src.preprocessing import SquashingScaler, load_openml_binary
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "14-quantile-vs-uniform-splines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PREPROCS = (
    "raw",
    "power_only",
    "qt_norm_only",
    "spline_unif",
    "spline_quant",
    "power_spline_unif",
    "qt_norm_spline_unif",
    "qt_unif_spline_unif",
    "squash_spline_unif",
)

PREPROC_LABELS = {
    "raw": "Raw (StdScaler)",
    "power_only": "PowerTrans.",
    "qt_norm_only": "Quantile(norm)",
    "spline_unif": "Spline(uniform) [def.]",
    "spline_quant": "Spline(quantile)",
    "power_spline_unif": "Power -> Spline(unif)",
    "qt_norm_spline_unif": "QT(norm) -> Spline(unif)",
    "qt_unif_spline_unif": "QT(unif) -> Spline(unif)",
    "squash_spline_unif": "Squash -> Spline(unif)",
}

REAL_DATASETS = [
    ("mammography", "Mammography", 310, "1"),
    ("jm1", "JM1 Defects", 1053, "True"),
    ("spambase", "Spambase", 44, "1"),
    ("pc1", "PC1 Defects", 1068, "True"),
    ("pc3", "PC3 Defects", 1050, "True"),
    ("kc1", "KC1 Defects", 1067, "True"),
    ("phoneme", "Phoneme", 1489, "2"),
    ("pima", "Pima Diabetes", 37, "tested_positive"),
    ("blood", "Blood Transf.", 1464, "2"),
    ("ionosphere", "Ionosphere", 59, "g"),
    ("wilt", "Wilt", 40983, "2"),
    ("qsar_biodeg", "QSAR Biodeg", 1494, "2"),
]

NYSTROEM_SUBSET = {"mammography", "jm1", "spambase", "pc3", "phoneme", "ionosphere"}
ALPHAS = np.logspace(-4, 2, 7)
GAMMA_MULTS = (0.15, 0.5, 2.0)
N_NYSTROEM = 150


def _fit_transform_preproc(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    name: str,
    n_knots: int = 5,
    extrapolation: str = "constant",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit preprocessor strictly on X_tr, transform (X_tr, X_te), and return diagnostics."""
    t0 = time.perf_counter()
    n_q = min(1000, max(10, X_tr.shape[0]))
    diag: dict = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if name == "raw":
            sc = StandardScaler()
            Z_tr = sc.fit_transform(X_tr)
            t1 = time.perf_counter()
            Z_te = sc.transform(X_te)
            t2 = time.perf_counter()
        elif name == "power_only":
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            Z_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
            t1 = time.perf_counter()
            Z_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
            t2 = time.perf_counter()
        elif name == "qt_norm_only":
            qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed)
            Z_tr = qt.fit_transform(X_tr)
            t1 = time.perf_counter()
            Z_te = qt.transform(X_te)
            t2 = time.perf_counter()
        elif name in (
            "spline_unif",
            "spline_quant",
            "power_spline_unif",
            "qt_norm_spline_unif",
            "qt_unif_spline_unif",
            "squash_spline_unif",
        ):
            if name == "spline_unif":
                U_tr, U_te = X_tr, X_te
                knots_mode = "uniform"
            elif name == "spline_quant":
                U_tr, U_te = X_tr, X_te
                knots_mode = "quantile"
            elif name == "power_spline_unif":
                pt = PowerTransformer(method="yeo-johnson", standardize=True)
                U_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
                U_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
                knots_mode = "uniform"
            elif name == "qt_norm_spline_unif":
                qt = QuantileTransformer(
                    n_quantiles=n_q, output_distribution="normal", random_state=seed
                )
                U_tr = qt.fit_transform(X_tr)
                U_te = qt.transform(X_te)
                knots_mode = "uniform"
            elif name == "qt_unif_spline_unif":
                qt = QuantileTransformer(
                    n_quantiles=n_q, output_distribution="uniform", random_state=seed
                )
                U_tr = qt.fit_transform(X_tr)
                U_te = qt.transform(X_te)
                knots_mode = "uniform"
            elif name == "squash_spline_unif":
                sq = SquashingScaler(max_absolute_value=3.0)
                U_tr = sq.fit_transform(X_tr)
                U_te = sq.transform(X_te)
                knots_mode = "uniform"
            else:
                raise ValueError(name)

            sp = SplineTransformer(
                n_knots=n_knots,
                degree=3,
                knots=knots_mode,
                include_bias=False,
                extrapolation=extrapolation,
            )
            Z_tr = sp.fit_transform(U_tr)
            t1 = time.perf_counter()
            Z_te = sp.transform(U_te)
            t2 = time.perf_counter()

            # Compute spline knot diagnostics from base knots
            # sp.bsplines_ has one BSpline per feature; internal base knots are t[degree : -degree]
            deg = sp.degree
            dup_intervals = 0
            total_intervals = 0
            collapsed_bulk_fracs = []
            for j, bsp in enumerate(sp.bsplines_):
                base_k = bsp.t[deg : deg + n_knots]
                diffs = np.diff(base_k)
                total_intervals += len(diffs)
                dup_intervals += int(np.sum(diffs <= 1e-12))
                # Fraction of samples falling inside the most populated interval
                u_col = U_tr[:, j]
                counts = np.zeros(len(diffs), dtype=np.float64)
                for k_idx in range(len(diffs)):
                    lo, hi = base_k[k_idx], base_k[k_idx + 1]
                    if k_idx < len(diffs) - 1:
                        counts[k_idx] = np.sum((u_col >= lo) & (u_col < hi))
                    else:
                        counts[k_idx] = np.sum((u_col >= lo) & (u_col <= hi))
                collapsed_bulk_fracs.append(float(np.max(counts) / max(len(u_col), 1)))
            diag["dup_knot_frac"] = float(dup_intervals / max(total_intervals, 1))
            diag["max_interval_mass"] = float(np.mean(collapsed_bulk_fracs))
            diag["n_raw_cols"] = int(Z_tr.shape[1])
        else:
            raise ValueError(name)

    Z_tr = np.nan_to_num(Z_tr, nan=0.0, posinf=0.0, neginf=0.0)
    Z_te = np.nan_to_num(Z_te, nan=0.0, posinf=0.0, neginf=0.0)
    keep = np.std(Z_tr, axis=0) > 1e-10
    if not np.any(keep):
        keep = np.ones(Z_tr.shape[1], dtype=bool)
    diag["n_active_cols"] = int(np.sum(keep))
    diag["fit_ms"] = float((t1 - t0) * 1000.0)
    diag["transform_ms"] = float((t2 - t1) * 1000.0)
    diag["max_abs_te"] = float(np.max(np.abs(Z_te[:, keep])))
    return Z_tr[:, keep], Z_te[:, keep], diag


def _fit_fast_head_path(X: np.ndarray, y: np.ndarray, method: str, alphas_desc: np.ndarray):
    if method == "logreg":
        return fit_regularization_path(X, y, method="logreg", alphas=alphas_desc)
    # Fast single-continuation for brier_sig_bal
    fits = []
    init_fit = fit_linear_method(X, y, method="pair_sq", alpha=float(alphas_desc[0]))
    w_prev = init_fit.w.copy()
    b_prev = 0.0
    for a in alphas_desc:
        f = fit_linear_method(
            X, y, method="brier_sig_bal", alpha=float(a), warm_w=w_prev, warm_b=b_prev
        )
        fits.append(f)
        w_prev = f.w.copy()
        b_prev = f.b
    return fits


def _cv_linear_eval(
    Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray, method: str, seed: int
) -> tuple[float, float]:
    alphas_desc = np.sort(ALPHAS)[::-1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    val_auc = np.zeros((3, len(alphas_desc)), dtype=np.float64)
    for fi, (tr, va) in enumerate(skf.split(Z_tr, y_tr)):
        fits = _fit_fast_head_path(Z_tr[tr], y_tr[tr], method, alphas_desc)
        for ai, f in enumerate(fits):
            val_auc[fi, ai] = exact_auc_from_scores(f.decision_function(Z_tr[va]), y_tr[va])
    best_idx = int(np.argmax(np.mean(val_auc, axis=0)))
    best_a = float(alphas_desc[best_idx])
    if method == "logreg":
        best_fit = fit_linear_method(Z_tr, y_tr, method="logreg", alpha=best_a)
    else:
        full_fits = _fit_fast_head_path(Z_tr, y_tr, method, alphas_desc[: best_idx + 1])
        best_fit = full_fits[-1]
    scores = best_fit.decision_function(Z_te)
    auc = float(exact_auc_from_scores(scores, y_te))
    probs = np.clip(special.expit(scores), 1e-12, 1.0 - 1e-12)
    ll = float(log_loss(y_te, probs))
    return auc, ll


def _cv_nystroem_eval(
    Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray, seed: int
) -> tuple[float, float]:
    sc = StandardScaler()
    U_tr = sc.fit_transform(Z_tr)
    U_te = sc.transform(Z_te)
    d_in = max(U_tr.shape[1], 1)
    n_comp = min(N_NYSTROEM, U_tr.shape[0] - 5)
    alphas_desc = np.sort(ALPHAS)[::-1]
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)

    best_score = -1.0
    best_cfg = (GAMMA_MULTS[1], float(alphas_desc[2]))
    for gm in GAMMA_MULTS:
        gamma = gm / d_in
        fold_scores = np.zeros((2, len(alphas_desc)), dtype=np.float64)
        for fi, (tr, va) in enumerate(skf.split(U_tr, y_tr)):
            ny = Nystroem(
                kernel="rbf", gamma=gamma, n_components=min(n_comp, len(tr) - 2), random_state=seed
            )
            K_tr = ny.fit_transform(U_tr[tr])
            K_va = ny.transform(U_tr[va])
            fits = fit_regularization_path(K_tr, y_tr[tr], method="logreg", alphas=alphas_desc)
            for ai, f in enumerate(fits):
                fold_scores[fi, ai] = exact_auc_from_scores(f.decision_function(K_va), y_tr[va])
        mean_sc = np.mean(fold_scores, axis=0)
        bi = int(np.argmax(mean_sc))
        if mean_sc[bi] > best_score:
            best_score = float(mean_sc[bi])
            best_cfg = (gm, float(alphas_desc[bi]))

    gm_best, a_best = best_cfg
    ny = Nystroem(kernel="rbf", gamma=gm_best / d_in, n_components=n_comp, random_state=seed)
    K_tr = ny.fit_transform(U_tr)
    K_te = ny.transform(U_te)
    fit = fit_linear_method(K_tr, y_tr, method="logreg", alpha=a_best)
    scores = fit.decision_function(K_te)
    auc = float(exact_auc_from_scores(scores, y_te))
    probs = np.clip(special.expit(scores), 1e-12, 1.0 - 1e-12)
    ll = float(log_loss(y_te, probs))
    return auc, ll


# ---------------------------------------------------------------------------
# Part A: 12 Real-World OpenML Datasets
# ---------------------------------------------------------------------------
def _eval_real_fold(
    fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray, run_nystroem: bool
) -> dict:
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    out: dict = {}
    for p in PREPROCS:
        Z_tr, Z_te, diag = _fit_transform_preproc(X_tr, X_te, p, n_knots=5, extrapolation="constant", seed=fi)
        auc_lr, ll_lr = _cv_linear_eval(Z_tr, y_tr, Z_te, y_te, "logreg", seed=100 + fi)
        auc_bsb, ll_bsb = _cv_linear_eval(Z_tr, y_tr, Z_te, y_te, "brier_sig_bal", seed=200 + fi)
        entry = {
            "logreg_auc": auc_lr,
            "logreg_ll": ll_lr,
            "bsb_auc": auc_bsb,
            "bsb_ll": ll_bsb,
            "diag": diag,
        }
        if run_nystroem:
            auc_ny, ll_ny = _cv_nystroem_eval(Z_tr, y_tr, Z_te, y_te, seed=300 + fi)
            entry["nystroem_auc"] = auc_ny
            entry["nystroem_ll"] = ll_ny
        out[p] = entry
    return out


def run_part_a() -> dict:
    print("=== Part A: 12 Real-World OpenML Datasets ===", flush=True)
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for key, label, did, plab in REAL_DATASETS:
        t0 = time.perf_counter()
        X, y = load_openml_binary(did, plab)
        Xs = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-12)
        p90_kurt = float(np.nanpercentile(kurtosis(Xs, axis=0, fisher=True, nan_policy="omit"), 90))
        zero_frac = float(np.mean(X == 0.0))
        run_ny = key in NYSTROEM_SUBSET
        splits = list(skf.split(X, y))
        folds = Parallel(n_jobs=4)(
            delayed(_eval_real_fold)(fi, tr, te, X, y, run_ny) for fi, (tr, te) in enumerate(splits)
        )
        ds_res: dict = {
            "label": label,
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "prev": float(np.mean(y)),
            "p90_kurtosis": p90_kurt,
            "zero_frac": zero_frac,
            "preprocs": {},
        }
        for p in PREPROCS:
            entry = {
                "logreg_auc": float(np.mean([f[p]["logreg_auc"] for f in folds])),
                "logreg_auc_std": float(np.std([f[p]["logreg_auc"] for f in folds])),
                "logreg_ll": float(np.mean([f[p]["logreg_ll"] for f in folds])),
                "bsb_auc": float(np.mean([f[p]["bsb_auc"] for f in folds])),
                "fit_ms": float(np.mean([f[p]["diag"]["fit_ms"] for f in folds])),
                "transform_ms": float(np.mean([f[p]["diag"]["transform_ms"] for f in folds])),
                "n_active_cols": float(np.mean([f[p]["diag"]["n_active_cols"] for f in folds])),
                "dup_knot_frac": float(np.mean([f[p]["diag"].get("dup_knot_frac", 0.0) for f in folds])),
                "max_interval_mass": float(
                    np.mean([f[p]["diag"].get("max_interval_mass", 0.0) for f in folds])
                ),
            }
            if run_ny:
                entry["nystroem_auc"] = float(np.mean([f[p]["nystroem_auc"] for f in folds]))
                entry["nystroem_ll"] = float(np.mean([f[p]["nystroem_ll"] for f in folds]))
            ds_res["preprocs"][p] = entry
        results[key] = ds_res
        u = ds_res["preprocs"]["spline_unif"]["logreg_auc"] * 100
        q = ds_res["preprocs"]["spline_quant"]["logreg_auc"] * 100
        qtu = ds_res["preprocs"]["qt_unif_spline_unif"]["logreg_auc"] * 100
        sq = ds_res["preprocs"]["squash_spline_unif"]["logreg_auc"] * 100
        print(
            f"  {key:13s} ({time.perf_counter()-t0:4.1f}s): unif={u:5.2f} quant={q:5.2f} "
            f"qtU+sp={qtu:5.2f} squash+sp={sq:5.2f} (delta q-u={q-u:+5.2f}pp)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Part B: 6 Controlled Synthetic Stress Tests for Scikit-Learn Default Audit
# ---------------------------------------------------------------------------
def _make_synth(name: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 1500, 1500, 6

    if name == "clean_uniform_periodic":
        X = rng.uniform(0.0, 2.0 * np.pi, size=(n_tr + n_te, d))
        eta = 1.6 * np.sin(1.8 * X[:, 0]) + 1.4 * np.cos(1.8 * X[:, 1]) + 0.8 * (X[:, 2] - np.pi) / 2.0
    elif name == "clean_gaussian_nonlinear":
        X = rng.normal(0.0, 1.0, size=(n_tr + n_te, d))
        eta = 1.2 * (X[:, 0] ** 2 - 1.0) - 1.0 * np.sin(1.5 * X[:, 1]) + 0.9 * X[:, 2] - 0.6 * X[:, 3] ** 2
    elif name == "heavy_tail_lognormal":
        Z = rng.normal(0.0, 1.0, size=(n_tr + n_te, d))
        X = np.exp(1.6 * Z)
        eta = 1.4 * (Z[:, 0] ** 2 - 1.0) - 1.1 * np.sin(1.5 * Z[:, 1]) + 0.8 * Z[:, 2]
    elif name == "single_outlier_spike":
        X = rng.normal(0.0, 1.0, size=(n_tr + n_te, d))
        eta = 1.3 * (X[:, 0] ** 2 - 1.0) + 1.2 * np.sin(1.8 * X[:, 1]) + 0.7 * X[:, 2]
        # Inject ONE extreme outlier in training fold only per feature!
        X[0, :3] = 60.0
        X[1, 3:] = -60.0
    elif name == "zero_inflated_sparse":
        Z = rng.normal(0.0, 1.0, size=(n_tr + n_te, d))
        mask = rng.random(size=(n_tr + n_te, d)) < 0.75
        X = np.where(mask, 0.0, np.exp(0.8 * Z))
        active = (~mask).astype(float)
        eta = (
            1.2 * active[:, 0] * np.sin(Z[:, 0] * 1.5)
            + 1.0 * active[:, 1] * (Z[:, 1] ** 2 - 1.0)
            + 0.8 * (active[:, 2] - 0.25)
            + 0.6 * active[:, 3] * Z[:, 3]
        )
    elif name == "discrete_low_card":
        X = np.column_stack(
            [
                rng.integers(0, 4, size=n_tr + n_te),
                rng.integers(0, 3, size=n_tr + n_te),
                rng.integers(0, 2, size=n_tr + n_te),
                rng.integers(0, 5, size=n_tr + n_te),
                rng.normal(0, 1, size=n_tr + n_te),
                rng.exponential(1.0, size=n_tr + n_te),
            ]
        ).astype(np.float64)
        eta = (
            1.3 * ((X[:, 0] == 1) | (X[:, 0] == 2)).astype(float)
            - 1.0 * (X[:, 1] == 2).astype(float)
            + 0.9 * X[:, 2]
            + 0.8 * np.sin(X[:, 4] * 1.5)
            - 0.7 * np.log1p(X[:, 5])
        )
    else:
        raise ValueError(name)

    eta = eta - np.median(eta)
    p = special.expit(eta)
    y = rng.binomial(1, p).astype(np.float64)
    return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]


SYNTH_REGIMES = [
    ("clean_uniform_periodic", "Uniform Periodic (sin/cos)"),
    ("clean_gaussian_nonlinear", "Gaussian Nonlinear"),
    ("heavy_tail_lognormal", "Heavy-Tailed LogNormal"),
    ("single_outlier_spike", "Gaussian + 1 Outlier (60σ)"),
    ("zero_inflated_sparse", "Zero-Inflated (75% zeros)"),
    ("discrete_low_card", "Low-Cardinality Discrete + Cont."),
]


def _eval_synth_seed(name: str, seed: int) -> dict:
    X_tr, y_tr, X_te, y_te = _make_synth(name, seed)
    out = {}
    for p in PREPROCS:
        Z_tr, Z_te, diag = _fit_transform_preproc(X_tr, X_te, p, n_knots=5, extrapolation="constant", seed=seed)
        auc, ll = _cv_linear_eval(Z_tr, y_tr, Z_te, y_te, "logreg", seed=seed + 50)
        # Condition number of standardized Z_tr
        Zs = (Z_tr - Z_tr.mean(0)) / (Z_tr.std(0) + 1e-12)
        svals = np.linalg.svd(Zs, compute_uv=False)
        svals_pos = svals[svals > 1e-10]
        cond = float(svals_pos[0] / svals_pos[-1]) if len(svals_pos) > 1 else 1.0
        eff_rank = float(np.exp(-np.sum((svals_pos / svals_pos.sum()) * np.log(svals_pos / svals_pos.sum()))))
        out[p] = {
            "auc": auc,
            "ll": ll,
            "cond": cond,
            "eff_rank": eff_rank,
            "dup_knot_frac": diag.get("dup_knot_frac", 0.0),
            "max_interval_mass": diag.get("max_interval_mass", 0.0),
            "n_active_cols": diag["n_active_cols"],
        }
    return out


def run_part_b() -> dict:
    print("=== Part B: 6 Controlled Synthetic Regimes (Default Audit) ===", flush=True)
    res = {}
    for key, label in SYNTH_REGIMES:
        t0 = time.perf_counter()
        seeds = Parallel(n_jobs=4)(delayed(_eval_synth_seed)(key, s) for s in range(6))
        entry = {"label": label, "preprocs": {}}
        for p in PREPROCS:
            entry["preprocs"][p] = {
                "auc": float(np.mean([r[p]["auc"] for r in seeds])),
                "auc_std": float(np.std([r[p]["auc"] for r in seeds])),
                "ll": float(np.mean([r[p]["ll"] for r in seeds])),
                "cond": float(np.median([r[p]["cond"] for r in seeds])),
                "eff_rank": float(np.mean([r[p]["eff_rank"] for r in seeds])),
                "dup_knot_frac": float(np.mean([r[p]["dup_knot_frac"] for r in seeds])),
                "max_interval_mass": float(np.mean([r[p]["max_interval_mass"] for r in seeds])),
                "n_active_cols": float(np.mean([r[p]["n_active_cols"] for r in seeds])),
            }
        res[key] = entry
        u = entry["preprocs"]["spline_unif"]["auc"] * 100
        q = entry["preprocs"]["spline_quant"]["auc"] * 100
        qtu = entry["preprocs"]["qt_unif_spline_unif"]["auc"] * 100
        sq = entry["preprocs"]["squash_spline_unif"]["auc"] * 100
        print(
            f"  {key:25s} ({time.perf_counter()-t0:4.1f}s): unif={u:5.2f} quant={q:5.2f} "
            f"qtU+sp={qtu:5.2f} squash+sp={sq:5.2f} (dupQ={entry['preprocs']['spline_quant']['dup_knot_frac']*100:4.1f}%)",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Part C: Extrapolation & n_knots Ablation on Heavy-Tailed Real Datasets
# ---------------------------------------------------------------------------
def run_part_c() -> dict:
    print("=== Part C: Extrapolation ('constant' vs 'linear') & n_knots (5 vs 8) Ablation ===", flush=True)
    ablation = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for key, label, did, plab in [
        ("jm1", "JM1 Defects", 1053, "True"),
        ("spambase", "Spambase", 44, "1"),
        ("mammography", "Mammography", 310, "1"),
        ("phoneme", "Phoneme", 1489, "2"),
    ]:
        X, y = load_openml_binary(did, plab)
        splits = list(skf.split(X, y))
        ablation[key] = {}
        for mode in ("spline_unif", "spline_quant", "qt_unif_spline_unif", "squash_spline_unif"):
            for nk in (5, 8):
                for extrap in ("constant", "linear"):
                    aucs, max_tes = [], []
                    for fi, (tr, te) in enumerate(splits):
                        Z_tr, Z_te, d = _fit_transform_preproc(
                            X[tr], X[te], mode, n_knots=nk, extrapolation=extrap, seed=fi
                        )
                        auc, _ = _cv_linear_eval(Z_tr, y[tr], Z_te, y[te], "logreg", seed=400 + fi)
                        aucs.append(auc)
                        max_tes.append(d["max_abs_te"])
                    cfg_key = f"{mode}|k={nk}|{extrap}"
                    ablation[key][cfg_key] = {
                        "auc": float(np.mean(aucs)),
                        "max_abs_te": float(np.max(max_tes)),
                    }
        print(
            f"  {key:12s}: unif(k5,const)={ablation[key]['spline_unif|k=5|constant']['auc']*100:.2f} "
            f"quant(k5,const)={ablation[key]['spline_quant|k=5|constant']['auc']*100:.2f} "
            f"quant(k5,lin)={ablation[key]['spline_quant|k=5|linear']['auc']*100:.2f} "
            f"quant(k8,const)={ablation[key]['spline_quant|k=8|constant']['auc']*100:.2f} "
            f"(max|Z_te| lin={ablation[key]['spline_quant|k=5|linear']['max_abs_te']:.1f})",
            flush=True,
        )
    return ablation


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_plots(part_a: dict, part_b: dict, part_c: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Real-world 12-dataset delta heatmap vs Spline(uniform) [default]
    ds_keys = [k for k, _, _, _ in REAL_DATASETS]
    ds_labels = [part_a[k]["label"] for k in ds_keys]
    cols = [p for p in PREPROCS if p != "spline_unif"]
    col_labels = [PREPROC_LABELS[p] for p in cols]
    mat = np.zeros((len(ds_keys), len(cols)))
    for i, k in enumerate(ds_keys):
        base = part_a[k]["preprocs"]["spline_unif"]["logreg_auc"]
        for j, p in enumerate(cols):
            mat[i, j] = (part_a[k]["preprocs"][p]["logreg_auc"] - base) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    im = ax.imshow(mat, cmap="RdBu", vmin=-4.0, vmax=4.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(ds_keys)))
    ax.set_yticklabels(ds_labels, fontsize=8.5)
    for i in range(len(ds_keys)):
        for j in range(len(cols)):
            v = mat[i, j]
            color = "white" if abs(v) > 2.3 else "black"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color=color)
    ax.set_title("Delta ROC-AUC (pp) vs. SplineTransformer(knots='uniform') + LogReg\n(12 Real OpenML Datasets, 5-fold CV)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Delta ROC-AUC (pp)")

    # Right panel: Mean ROC-AUC across 12 datasets (logreg vs brier_sig_bal) + 6-dataset Nystroem
    ax2 = axes[1]
    y_pos = np.arange(len(PREPROCS))
    means_lr = [np.mean([part_a[k]["preprocs"][p]["logreg_auc"] for k in ds_keys]) * 100 for p in PREPROCS]
    means_bsb = [np.mean([part_a[k]["preprocs"][p]["bsb_auc"] for k in ds_keys]) * 100 for p in PREPROCS]
    means_ny = [
        np.mean([part_a[k]["preprocs"][p]["nystroem_auc"] for k in NYSTROEM_SUBSET]) * 100 for p in PREPROCS
    ]
    h = 0.27
    ax2.barh(y_pos - h, means_lr, height=h, label="Additive LogReg (12 ds)", color="#1f77b4")
    ax2.barh(y_pos, means_bsb, height=h, label="Additive Brier-sig-bal (12 ds)", color="#9467bd")
    ax2.barh(y_pos + h, means_ny, height=h, label="Preproc + Nystroem RBF (6 ds)", color="#2ca02c")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([PREPROC_LABELS[p] for p in PREPROCS], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(min(min(means_lr), min(means_bsb), min(means_ny)) - 1.5, max(means_ny) + 1.2)
    ax2.set_xlabel("Mean Test ROC-AUC (%)")
    ax2.set_title("Pipeline Comparison Across Model Families")
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "real12_spline_comparison.svg", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Synthetic stress tests + knot/mass diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    s_keys = [k for k, _ in SYNTH_REGIMES]
    s_labels = [part_b[k]["label"] for k in s_keys]
    sel_p = [
        "spline_unif",
        "spline_quant",
        "power_spline_unif",
        "qt_norm_spline_unif",
        "qt_unif_spline_unif",
        "squash_spline_unif",
    ]
    s_mat = np.zeros((len(s_keys), len(sel_p)))
    for i, k in enumerate(s_keys):
        base = part_b[k]["preprocs"]["spline_unif"]["auc"]
        for j, p in enumerate(sel_p):
            s_mat[i, j] = (part_b[k]["preprocs"][p]["auc"] - base) * 100.0

    ax = axes[0]
    im = ax.imshow(s_mat, cmap="RdBu", vmin=-6.0, vmax=6.0, aspect="auto")
    ax.set_xticks(range(len(sel_p)))
    ax.set_xticklabels([PREPROC_LABELS[p] for p in sel_p], rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(s_keys)))
    ax.set_yticklabels(s_labels, fontsize=8.5)
    for i in range(len(s_keys)):
        for j in range(len(sel_p)):
            v = s_mat[i, j]
            raw_v = part_b[s_keys[i]]["preprocs"][sel_p[j]]["auc"] * 100.0
            color = "white" if abs(v) > 3.5 else "black"
            txt = f"{raw_v:.1f}%" if j == 0 else f"{v:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    ax.set_title("Synthetic Default-Audit Stress Tests\n(Col 0 = Uniform Abs. AUC; Others = Delta pp vs. Uniform)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Delta ROC-AUC (pp)")

    # Right panel: Max interval mass (knot collapse diagnostic) across 12 real datasets
    ax2 = axes[1]
    diag_p = ["spline_unif", "spline_quant", "power_spline_unif", "qt_norm_spline_unif", "qt_unif_spline_unif", "squash_spline_unif"]
    x_idx = np.arange(len(diag_p))
    avg_mass = [np.mean([part_a[k]["preprocs"][p]["max_interval_mass"] for k in ds_keys]) * 100 for p in diag_p]
    avg_dup = [np.mean([part_a[k]["preprocs"][p]["dup_knot_frac"] for k in ds_keys]) * 100 for p in diag_p]
    w = 0.36
    ax2.bar(x_idx - w / 2, avg_mass, width=w, label="Mean max-interval sample mass (%) [ideal=25%]", color="#d62728", alpha=0.85)
    ax2.bar(x_idx + w / 2, avg_dup, width=w, label="Mean duplicate-knot interval frac. (%)", color="#ff7f0e", alpha=0.85)
    ax2.axhline(25.0, color="green", linestyle="--", linewidth=1.2, label="Ideal 4-interval balance (25%)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([PREPROC_LABELS[p] for p in diag_p], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Knot Utilization & Collapse Diagnostics (12 Real Datasets)")
    ax2.legend(fontsize=7.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "synth_and_knot_diagnostics.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    make_plots(part_a, part_b, part_c)

    payload = {"part_a": part_a, "part_b": part_b, "part_c": part_c, "runtime_s": time.perf_counter() - t0}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"Iteration 14 completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
