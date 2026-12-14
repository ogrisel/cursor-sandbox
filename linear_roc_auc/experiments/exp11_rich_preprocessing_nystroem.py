"""Iteration 11: Explaining Iteration 10 mechanisms & testing richer nonlinear preprocessing
(Quantile Splines, tuned Nystroem RBF, Power+Nystroem, and Spline+Nystroem).

Part A: 6 standout real-world OpenML datasets (mammography, pc3, jm1, pc1, spambase, phoneme)
        comparing 6 pipelines (raw, power, spline_quantile, nystroem_rbf, power_nystroem,
        spline_nystroem) with inner-CV-tuned kernel gamma and L2 alpha across 6 linear heads
        (logreg, logreg_bal, brier_sig_bal, pair_sq, pair_sqhinge, softrank_l2) + HGBDT reference.
Part B: 5 mechanistic synthetic regimes (het_qda_imbal, subpop_leverage, pu_false_neg,
        mnar_tail_noise, messy_tabular_cocktail) across the same pipelines to separate
        geometric/covariate misspecification from irreducible label-noise misspecification.
Part C: Explicit diagnostics on jm1 (tail saturation & uniform vs quantile knots) and
        mammography (residual covariance contrast in spline vs Nystroem space, plus
        brier_sig_bal local-minimum / saturation check).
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
from scipy import special
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp10_when_direct_auc_wins_after_l2 import (
    dgp_messy_tabular_cocktail,
    dgp_mnar_tail_noise,
    dgp_pu_false_neg,
)
from src.dgp import make_heteroscedastic_qda, make_nonlinear_subpopulation
from src.models import fit_linear_method, fit_regularization_path
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "11-rich-preprocessing-nystroem"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADS = ("logreg", "logreg_bal", "brier_sig_bal", "pair_sq", "pair_sqhinge", "softrank_l2")
ALPHAS = np.logspace(-4, 2, 6)
GAMMA_MULTS = (0.15, 0.5, 2.0)  # multiplied by 1 / d_in
N_NYSTROEM = 150

PIPELINES = (
    "raw",
    "power",
    "spline_q",
    "nystroem",
    "power_nystroem",
    "spline_nystroem",
)

PIPELINE_LABELS = {
    "raw": "Raw",
    "power": "PowerTrans.",
    "spline_q": "Spline (quant.)",
    "nystroem": "Nystroem RBF",
    "power_nystroem": "Power + Nystroem",
    "spline_nystroem": "Spline + Nystroem",
}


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


def _fit_transform_pipe(
    X_tr: np.ndarray, X_te: np.ndarray, pipe: str, gamma_mult: float = 0.5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Fit preprocessing strictly on X_tr and transform (X_tr, X_te)."""
    n_comp = min(N_NYSTROEM, X_tr.shape[0] - 5)

    if pipe == "raw":
        sc = StandardScaler()
        return sc.fit_transform(X_tr), sc.transform(X_te)

    if pipe == "power":
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        Z_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
        Z_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        return Z_tr, Z_te

    if pipe == "spline_q":
        sp = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="linear"
        )
        Z_tr = sp.fit_transform(X_tr)
        Z_te = sp.transform(X_te)
        keep = np.std(Z_tr, axis=0) > 1e-10
        return Z_tr[:, keep], Z_te[:, keep]

    if pipe == "nystroem":
        sc = StandardScaler()
        U_tr = sc.fit_transform(X_tr)
        U_te = sc.transform(X_te)
        gamma = gamma_mult / max(U_tr.shape[1], 1)
        ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=seed)
        return ny.fit_transform(U_tr), ny.transform(U_te)

    if pipe == "power_nystroem":
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        U_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
        U_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        gamma = gamma_mult / max(U_tr.shape[1], 1)
        ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=seed)
        return ny.fit_transform(U_tr), ny.transform(U_te)

    if pipe == "spline_nystroem":
        sp = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="linear"
        )
        S_tr = sp.fit_transform(X_tr)
        S_te = sp.transform(X_te)
        keep = np.std(S_tr, axis=0) > 1e-10
        S_tr, S_te = S_tr[:, keep], S_te[:, keep]
        sc = StandardScaler()
        U_tr = sc.fit_transform(S_tr)
        U_te = sc.transform(S_te)
        gamma = gamma_mult / max(U_tr.shape[1], 1)
        ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=seed)
        return ny.fit_transform(U_tr), ny.transform(U_te)

    raise ValueError(pipe)


def _fit_fast_path(
    X: np.ndarray, y: np.ndarray, method: str, alphas_desc: np.ndarray, maxiter: int = 100
):
    """Fast descending warm-start continuation (single start per alpha, 4x faster on d=150 Nystroem)."""
    fits = []
    warm_w = None
    warm_b = 0.0
    if method in ("brier_sig_bal", "softrank_l2"):
        # Initialize once from fast closed-form pair_sq at top alpha so non-convex starts in good basin
        init_fit = fit_linear_method(X, y, method="pair_sq", alpha=max(float(alphas_desc[0]), 0.1))
        nrm = float(np.linalg.norm(init_fit.w))
        warm_w = (init_fit.w / nrm * 0.8) if nrm > 1e-12 else np.zeros(X.shape[1])
        warm_b = 0.0
    for a in alphas_desc:
        fit = fit_linear_method(
            X, y, method=method, alpha=float(a), warm_w=warm_w, warm_b=warm_b, maxiter=maxiter
        )
        fits.append(fit)
        warm_w = fit.w
        warm_b = fit.b
    return fits


def _eval_pipe_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    pipe: str,
    seed: int,
    n_inner: int = 2,
) -> dict[str, dict]:
    """Tune (gamma_mult, alpha) by inner CV for each head; fit once per transform so all heads share Z."""
    alphas_desc = np.sort(ALPHAS)[::-1]
    g_grid = GAMMA_MULTS if "nystroem" in pipe else (0.5,)
    use_fast = ("nystroem" in pipe) or (X_tr.shape[0] > 3000)
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_splits = list(skf.split(X_tr, y_tr))

    # cv_scores[head][g_idx, fold_idx, a_idx]
    cv_scores = {h: np.zeros((len(g_grid), n_inner, len(alphas_desc))) for h in HEADS}

    for gi, gm in enumerate(g_grid):
        for fi, (itr, iva) in enumerate(inner_splits):
            Z_itr, Z_iva = _fit_transform_pipe(
                X_tr[itr], X_tr[iva], pipe, gamma_mult=gm, seed=seed * 100 + gi * 10 + fi
            )
            y_iva = y_tr[iva]
            for h in HEADS:
                if use_fast:
                    fits = _fit_fast_path(Z_itr, y_tr[itr], method=h, alphas_desc=alphas_desc, maxiter=90)
                else:
                    fits = fit_regularization_path(Z_itr, y_tr[itr], method=h, alphas=alphas_desc, maxiter=120)
                for ai, fit in enumerate(fits):
                    cv_scores[h][gi, fi, ai] = exact_auc_from_scores(fit.decision_function(Z_iva), y_iva)

    # Cache outer transform per chosen gamma_mult
    outer_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    out = {}
    for h in HEADS:
        mean_grid = np.mean(cv_scores[h], axis=1)  # (len(g_grid), len(alphas))
        flat = int(np.argmax(mean_grid))
        best_gi, best_ai = divmod(flat, len(alphas_desc))
        if best_gi not in outer_cache:
            outer_cache[best_gi] = _fit_transform_pipe(
                X_tr, X_te, pipe, gamma_mult=g_grid[best_gi], seed=seed * 100 + best_gi
            )
        Z_tr, Z_te = outer_cache[best_gi]
        if use_fast:
            fits = _fit_fast_path(Z_tr, y_tr, method=h, alphas_desc=alphas_desc[: best_ai + 1], maxiter=150)
        else:
            fits = fit_regularization_path(Z_tr, y_tr, method=h, alphas=alphas_desc[: best_ai + 1], maxiter=180)
        auc = float(exact_auc_from_scores(fits[-1].decision_function(Z_te), y_te))
        out[h] = {
            "auc": auc,
            "alpha": float(alphas_desc[best_ai]),
            "gamma_mult": float(g_grid[best_gi]),
        }
    return out


def _eval_hgb_ref(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, seed: int) -> float:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cands = [(15, 1.0), (31, 1.0), (31, 10.0), (7, 1.0)]
    best_sc, best_cfg = -1.0, cands[0]
    for cfg in cands:
        scs = []
        for itr, iva in skf.split(X_tr, y_tr):
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_leaf_nodes=cfg[0],
                l2_regularization=cfg[1],
                early_stopping=True,
                validation_fraction=0.15,
                random_state=seed,
            )
            clf.fit(X_tr[itr], y_tr[itr])
            scs.append(exact_auc_from_scores(clf.decision_function(X_tr[iva]), y_tr[iva]))
        m = float(np.mean(scs))
        if m > best_sc:
            best_sc, best_cfg = m, cfg
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_leaf_nodes=best_cfg[0],
        l2_regularization=best_cfg[1],
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    return float(exact_auc_from_scores(clf.decision_function(X_te), y_te))


# ---------------------------------------------------------------------------
# Part A: 6 Standout Real-World Datasets
# ---------------------------------------------------------------------------
REAL_TARGETS = [
    ("mammography", "Mammography (2.3%)", 310, "1"),
    ("pc3", "PC3 Defects (10.2%)", 1050, "True"),
    ("jm1", "JM1 Defects (19.3%, kurt=1004)", 1053, "True"),
    ("pc1", "PC1 Defects (6.9%)", 1068, "True"),
    ("spambase", "Spambase (39.4%, kurt=611)", 44, "1"),
    ("phoneme", "Phoneme (29.3%)", 1489, "2"),
]


def _run_real_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    res = {"pipes": {}}
    for pipe in PIPELINES:
        res["pipes"][pipe] = _eval_pipe_cv(X[tr], y[tr], X[te], y[te], pipe, seed=fi)
    res["hgb"] = _eval_hgb_ref(X[tr], y[tr], X[te], y[te], seed=fi)
    return res


def run_part_a() -> dict:
    print("=== Part A: 6 Real-World Datasets x 6 Rich Preprocessing Pipelines ===", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    part_a = {}
    for key, label, did, plab in REAL_TARGETS:
        t0 = time.perf_counter()
        X, y = _load_openml(did, plab)
        splits = list(skf.split(X, y))
        runs = Parallel(n_jobs=-1)(
            delayed(_run_real_fold)(fi, tr, te, X, y) for fi, (tr, te) in enumerate(splits)
        )
        entry = {
            "label": label,
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "prev": float(np.mean(y)),
            "hgb_auc": float(np.mean([r["hgb"] for r in runs])),
            "pipes": {},
        }
        for pipe in PIPELINES:
            p_res = {}
            for h in HEADS:
                aucs = np.array([r["pipes"][pipe][h]["auc"] for r in runs])
                p_res[h] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
                }
            bp_m = max(("logreg", "logreg_bal", "brier_sig_bal"), key=lambda mm: p_res[mm]["mean_auc"])
            bd_m = max(("pair_sq", "pair_sqhinge", "softrank_l2"), key=lambda mm: p_res[mm]["mean_auc"])
            diff = np.array([r["pipes"][pipe][bd_m]["auc"] - r["pipes"][pipe][bp_m]["auc"] for r in runs])
            p_res["best_proper"] = bp_m
            p_res["best_direct"] = bd_m
            p_res["delta_direct_vs_best_proper"] = float(p_res[bd_m]["mean_auc"] - p_res[bp_m]["mean_auc"])
            p_res["se_delta"] = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
            entry["pipes"][pipe] = p_res
        part_a[key] = entry
        dt = time.perf_counter() - t0
        sn = entry["pipes"]["spline_nystroem"]
        ny = entry["pipes"]["nystroem"]
        pn = entry["pipes"]["power_nystroem"]
        print(
            f"  {key:12s} ({dt:5.1f}s) | HGB={100*entry['hgb_auc']:.2f} | "
            f"Nyst: prop={100*ny[ny['best_proper']]['mean_auc']:.2f} vs auc={100*ny[ny['best_direct']]['mean_auc']:.2f} ({100*ny['delta_direct_vs_best_proper']:+.2f}) | "
            f"Pow+Nys: {100*pn[pn['best_proper']]['mean_auc']:.2f} vs {100*pn[pn['best_direct']]['mean_auc']:.2f} ({100*pn['delta_direct_vs_best_proper']:+.2f}) | "
            f"Spl+Nys: {100*sn[sn['best_proper']]['mean_auc']:.2f} vs {100*sn[sn['best_direct']]['mean_auc']:.2f} ({100*sn['delta_direct_vs_best_proper']:+.2f})",
            flush=True,
        )
    return part_a


# ---------------------------------------------------------------------------
# Part B: 5 Mechanistic Synthetic Regimes
# ---------------------------------------------------------------------------
def _dgp_het_qda(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_heteroscedastic_qda(n=n, d=10, prevalence=0.05, cov_contrast=6.0, seed=seed)
    return X, y


def _dgp_subpop(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_nonlinear_subpopulation(n=n, d=10, outlier_frac=0.15, leverage=5.0, seed=seed)
    return X, y


SYNTH_TARGETS = [
    ("het_qda_5pct", "Het. QDA (5% pos, geometric)", _dgp_het_qda, 1000),
    ("subpop_leverage", "High-leverage minority (15%, geometric)", _dgp_subpop, 800),
    ("pu_false_neg", "PU / 45% false neg (label ceiling)", dgp_pu_false_neg, 1000),
    ("mnar_tail_noise", "MNAR tail label noise (label noise)", dgp_mnar_tail_noise, 1000),
    ("messy_cocktail", "Messy cocktail (3% pos, skew, het, FN)", dgp_messy_tabular_cocktail, 1500),
]


def _run_synth_seed(idx: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    _, _, fn, n_tr = SYNTH_TARGETS[idx]
    X_tr, y_tr = fn(n=n_tr, seed=seed, clean_y=False)
    out = {"pipes": {}}
    for pipe in PIPELINES:
        out["pipes"][pipe] = _eval_pipe_cv(X_tr, y_tr, X_te, y_te, pipe, seed=seed)
    out["hgb"] = _eval_hgb_ref(X_tr, y_tr, X_te, y_te, seed=seed)
    return out


def run_part_b(n_seeds: int = 6) -> dict:
    print("=== Part B: 5 Mechanistic Synthetic Regimes x 6 Rich Preprocessing Pipelines ===", flush=True)
    part_b = {}
    for idx, (key, label, fn, _) in enumerate(SYNTH_TARGETS):
        t0 = time.perf_counter()
        X_te, y_te = fn(n=20000, seed=800_000 + idx, clean_y=True)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_synth_seed)(idx, s, X_te, y_te) for s in range(n_seeds)
        )
        entry = {"label": label, "hgb_auc": float(np.mean([r["hgb"] for r in runs])), "pipes": {}}
        for pipe in PIPELINES:
            p_res = {}
            for h in HEADS:
                aucs = np.array([r["pipes"][pipe][h]["auc"] for r in runs])
                p_res[h] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
                }
            bp_m = max(("logreg", "logreg_bal", "brier_sig_bal"), key=lambda mm: p_res[mm]["mean_auc"])
            bd_m = max(("pair_sq", "pair_sqhinge", "softrank_l2"), key=lambda mm: p_res[mm]["mean_auc"])
            p_res["best_proper"] = bp_m
            p_res["best_direct"] = bd_m
            p_res["delta_direct_vs_best_proper"] = float(p_res[bd_m]["mean_auc"] - p_res[bp_m]["mean_auc"])
            entry["pipes"][pipe] = p_res
        part_b[key] = entry
        dt = time.perf_counter() - t0
        rw = entry["pipes"]["raw"]
        sn = entry["pipes"]["spline_nystroem"]
        print(
            f"  {key:18s} ({dt:5.1f}s) | HGB={100*entry['hgb_auc']:.2f} | "
            f"Raw: prop={100*rw[rw['best_proper']]['mean_auc']:.2f} vs auc={100*rw[rw['best_direct']]['mean_auc']:.2f} | "
            f"Spl+Nys: prop={100*sn[sn['best_proper']]['mean_auc']:.2f} vs auc={100*sn[sn['best_direct']]['mean_auc']:.2f} ({100*sn['delta_direct_vs_best_proper']:+.2f})",
            flush=True,
        )
    return part_b


# ---------------------------------------------------------------------------
# Part C: Explicit Mechanistic Diagnostics (jm1 saturation + mammography cov contrast)
# ---------------------------------------------------------------------------
def run_part_c_diagnostics() -> dict:
    print("=== Part C: Explicit Mechanistic Diagnostics ===", flush=True)
    diag = {}

    # 1. jm1: uniform vs quantile spline knots + brier_sig_bal saturation on raw features
    X_jm1, y_jm1 = _load_openml(1053, "True")
    sp_u = SplineTransformer(n_knots=5, degree=3, knots="uniform", include_bias=False)
    sp_q = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)
    Zu = sp_u.fit_transform(X_jm1)
    Zq = sp_q.fit_transform(X_jm1)
    # Count fraction of points lying strictly in the leftmost uniform bin
    frac_left_u = float(np.mean([np.mean(X_jm1[:, j] < (X_jm1[:, j].min() + 0.25 * (X_jm1[:, j].max() - X_jm1[:, j].min()))) for j in range(X_jm1.shape[1])]))
    # Fit brier_sig_bal vs softrank_l2 on raw jm1 and measure active gradient fraction
    fit_br = fit_regularization_path(X_jm1, y_jm1, "brier_sig_bal", np.array([1e-1, 1e-2, 1e-3]))[-1]
    p_br = special.expit(fit_br.decision_function(X_jm1))
    dp_br = p_br * (1.0 - p_br)
    sat_frac_br = float(np.mean(dp_br < 0.02))
    diag["jm1"] = {
        "uniform_left_quarter_frac": frac_left_u,
        "uniform_active_cols": int(np.sum(np.std(Zu, axis=0) > 1e-10)),
        "quantile_active_cols": int(np.sum(np.std(Zq, axis=0) > 1e-10)),
        "brier_sig_bal_saturated_frac_dp_lt_002": sat_frac_br,
    }
    print(f"  jm1: uniform left-quarter frac={100*frac_left_u:.1f}%, brier_sig_bal saturated={100*sat_frac_br:.1f}%", flush=True)

    # 2. mammography: residual class covariance contrast across feature spaces
    X_mam, y_mam = _load_openml(310, "1")
    y_b = y_mam > 0.5
    mam_diag = {}
    for pipe in ("raw", "power", "spline_q", "nystroem", "spline_nystroem"):
        Z, _ = _fit_transform_pipe(X_mam, X_mam[:10], pipe, gamma_mult=0.5, seed=0)
        Zs = StandardScaler().fit_transform(Z)
        S1 = np.cov(Zs[y_b].T)
        S0 = np.cov(Zs[~y_b].T)
        cc = float(np.linalg.norm(S1 - S0, "fro") / (np.linalg.norm(S1 + S0, "fro") + 1e-12))
        vr = float(np.trace(S1) / (np.trace(S0) + 1e-12))
        mam_diag[pipe] = {"d_feat": int(Z.shape[1]), "cov_contrast": cc, "trace_ratio_pos_over_neg": vr}
        print(f"  mammography [{pipe:15s}]: d={Z.shape[1]:3d}, cov_contrast={cc:.3f}, tr(S1)/tr(S0)={vr:.2f}", flush=True)
    diag["mammography_geometry"] = mam_diag
    return diag


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_real_rich_fe(part_a: dict, out_path: Path) -> None:
    keys = [t[0] for t in REAL_TARGETS]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4))
    x = np.arange(len(PIPELINES))
    w = 0.14
    plot_heads = [
        ("logreg", "Log-loss", "#1f77b4"),
        ("logreg_bal", "Log-loss (bal.)", "#17becf"),
        ("brier_sig_bal", "Brier-sig (bal.)", "#9467bd"),
        ("pair_sq", "Pairwise Sq.", "#8c564b"),
        ("pair_sqhinge", "Pair-SqHinge", "#2ca02c"),
        ("softrank_l2", "Blondel SoftRank-L2", "#d62728"),
    ]

    for ax, k in zip(axes.flat, keys):
        entry = part_a[k]
        all_v = []
        for hi, (h, hl, col) in enumerate(plot_heads):
            vals = [100.0 * entry["pipes"][p][h]["mean_auc"] for p in PIPELINES]
            all_v.extend(vals)
            ax.plot(x, vals, "-o", color=col, lw=1.9, ms=4.5, label=hl)
        ax.axhline(100.0 * entry["hgb_auc"], color="k", ls="--", lw=1.2, alpha=0.75, label="HGBDT ref.")
        ax.set_xticks(x)
        ax.set_xticklabels([PIPELINE_LABELS[p] for p in PIPELINES], rotation=26, ha="right", fontsize=8.2)
        ax.set_title(entry["label"], fontsize=10.2, fontweight="bold")
        ax.set_ylabel("5-Fold Test ROC-AUC (%)", fontsize=8.8)
        ax.grid(True, alpha=0.28)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Real-World Datasets: Direct ROC-AUC vs. Proper Rules Across Rich Preprocessing Pipelines", fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_synth_rich_fe(part_b: dict, out_path: Path) -> None:
    keys = [t[0] for t in SYNTH_TARGETS]
    fig, axes = plt.subplots(1, len(keys), figsize=(16.5, 4.4))
    x = np.arange(len(PIPELINES))
    plot_heads = [
        ("logreg", "Log-loss", "#1f77b4"),
        ("logreg_bal", "Log-loss (bal.)", "#17becf"),
        ("brier_sig_bal", "Brier-sig (bal.)", "#9467bd"),
        ("pair_sq", "Pairwise Sq.", "#8c564b"),
        ("softrank_l2", "SoftRank-L2", "#d62728"),
    ]
    for ax, k in zip(axes, keys):
        entry = part_b[k]
        for h, hl, col in plot_heads:
            vals = [100.0 * entry["pipes"][p][h]["mean_auc"] for p in PIPELINES]
            ax.plot(x, vals, "-o", color=col, lw=1.8, ms=4.0, label=hl)
        ax.axhline(100.0 * entry["hgb_auc"], color="k", ls="--", lw=1.1, alpha=0.75, label="HGBDT")
        ax.set_xticks(x)
        ax.set_xticklabels([PIPELINE_LABELS[p] for p in PIPELINES], rotation=35, ha="right", fontsize=7.6)
        ax.set_title(entry["label"], fontsize=8.8, fontweight="bold")
        ax.set_ylabel("Clean Test ROC-AUC (%)", fontsize=8.5)
        ax.grid(True, alpha=0.28)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Synthetic Regimes: Geometric vs. Label-Noise Misspecification Under Rich Preprocessing", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b(n_seeds=6)
    part_c = run_part_c_diagnostics()

    results = {
        "part_a_real_rich_fe": part_a,
        "part_b_synth_rich_fe": part_b,
        "part_c_diagnostics": part_c,
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_real_rich_fe(part_a, OUT_DIR / "real_rich_preprocessing.svg")
    plot_synth_rich_fe(part_b, OUT_DIR / "synth_rich_preprocessing.svg")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
