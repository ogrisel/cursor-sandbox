"""Iteration 10: Discovering settings where direct ROC-AUC optimization genuinely beats
strictly proper scoring rules EVEN AFTER full L2 regularization tuning.

Part A: 8 new mechanistic synthetic regimes (PU / one-sided false negatives, one-sided
        false positives, heavy-tailed Cauchy link on skewed X, dispersed t3 anomalies,
        bimodal positive subtypes, multi-modal one-vs-rest negatives, MNAR tail label
        noise, and messy tabular cocktail), comparing direct ROC-AUC methods against
        L2-tuned logreg, logreg_bal, jointly tuned logreg_cw_cv, brier_sig_bal, and
        brier_lin.
Part B: 16 diverse real-world OpenML datasets (2x5-fold nested CV) with full L2 tuning
        and dataset meta-feature correlation analysis (skewness, kurtosis, prevalence,
        covariance contrast, variance dispersion ratio, d/n1).
Part C: Does feature engineering (PowerTransformer / SplineTransformer) erase the
        remaining direct-AUC wins on the winning synthetic and real regimes?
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
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.datasets import fetch_openml
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, SplineTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import LinearModelFit, fit_linear_method, fit_regularization_path
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "10-where-direct-auc-wins-after-l2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS_SYNTH = np.logspace(-4, 2.5, 14)
ALPHAS_REAL = np.logspace(-4, 2.5, 11)

METHODS_ALL = (
    "logreg",
    "logreg_bal",
    "brier_sig_bal",
    "brier_lin",
    "pair_sq",
    "pair_sqhinge",
    "softrank_l2",
    "softrank_kl",
    "smooth_auc",
)

PROPER_METHODS = ("logreg", "logreg_bal", "brier_sig_bal", "brier_lin")
DIRECT_AUC_METHODS = ("pair_sq", "pair_sqhinge", "softrank_l2", "softrank_kl", "smooth_auc")


# ---------------------------------------------------------------------------
# Helpers: CV alpha selection + jointly tuned class_weight logreg
# ---------------------------------------------------------------------------
def _select_alpha_cv_fast(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    method: str,
    alphas: np.ndarray,
    seed: int,
    n_splits: int = 3,
) -> tuple[LinearModelFit, float]:
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = np.zeros((n_splits, len(alphas_desc)), dtype=np.float64)
    for fi, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
        fits = fit_regularization_path(X_tr[tr], y_tr[tr], method=method, alphas=alphas_desc)
        y_va = y_tr[va]
        for ai, fit in enumerate(fits):
            scores[fi, ai] = exact_auc_from_scores(fit.decision_function(X_tr[va]), y_va)
    best_idx = int(np.argmax(np.mean(scores, axis=0)))
    full_fits = fit_regularization_path(X_tr, y_tr, method=method, alphas=alphas_desc[: best_idx + 1])
    return full_fits[-1], float(alphas_desc[best_idx])


def _fit_weighted_logreg_path(
    X: np.ndarray, y: np.ndarray, gamma: float, alphas_desc: np.ndarray
) -> list[LinearModelFit]:
    """Fit logistic regression with continuous class_weight exponent gamma along descending alphas."""
    from scipy.optimize import minimize

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Xs = (X - mean) / std
    y_f = np.asarray(y, dtype=np.float64)
    n, d = Xs.shape
    pi = float(np.mean(y_f))
    ratio = ((1.0 - pi) / max(pi, 1e-6)) ** gamma
    w0 = 1.0 / ((1.0 - pi) + pi * ratio)
    w1 = ratio * w0
    sw = np.where(y_f > 0.5, w1, w0) / n

    p_bar = float(np.clip(np.dot(sw, y_f), 1e-5, 1.0 - 1e-5))
    p_cur = np.zeros(d + 1, dtype=np.float64)
    p_cur[-1] = np.log(p_bar / (1.0 - p_bar))

    fits = []
    for a in alphas_desc:
        def obj(p):
            w, b = p[:-1], p[-1]
            z = Xs @ w + b
            loss_i = np.logaddexp(0.0, z) - y_f * z
            loss = float(np.dot(sw, loss_i)) + 0.5 * float(a) * float(np.dot(w, w))
            r = sw * (special.expit(z) - y_f)
            g = np.empty_like(p)
            g[:-1] = Xs.T @ r + float(a) * w
            g[-1] = float(np.sum(r))
            return loss, g

        res = minimize(obj, p_cur, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-7})
        p_cur = res.x
        fits.append(LinearModelFit(w=p_cur[:-1].copy(), b=float(p_cur[-1]), mean=mean, std=std, method=f"logreg_g{gamma}", alpha=float(a)))
    return fits


def _select_logreg_cw_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alphas: np.ndarray,
    seed: int,
    n_splits: int = 3,
    gammas: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> tuple[LinearModelFit, float, float]:
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = np.zeros((len(gammas), n_splits, len(alphas_desc)), dtype=np.float64)
    for fi, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
        y_va = y_tr[va]
        for gi, g in enumerate(gammas):
            fits = _fit_weighted_logreg_path(X_tr[tr], y_tr[tr], g, alphas_desc)
            for ai, fit in enumerate(fits):
                scores[gi, fi, ai] = exact_auc_from_scores(fit.decision_function(X_tr[va]), y_va)
    mean_scores = np.mean(scores, axis=1)  # (len(gammas), len(alphas))
    flat_best = int(np.argmax(mean_scores))
    best_gi, best_ai = divmod(flat_best, len(alphas_desc))
    best_g = gammas[best_gi]
    full_fits = _fit_weighted_logreg_path(X_tr, y_tr, best_g, alphas_desc[: best_ai + 1])
    return full_fits[-1], float(alphas_desc[best_ai]), float(best_g)


# ---------------------------------------------------------------------------
# Part A: 8 New Mechanistic Synthetic Regimes
# ---------------------------------------------------------------------------
def _make_skewed_X(rng: np.random.Generator, n: int, d: int, sigma: float = 0.85, rho: float = 0.45) -> np.ndarray:
    """Correlated skewed log-normal covariates standardized to zero mean, unit variance."""
    cov = rho ** np.abs(np.arange(d)[:, None] - np.arange(d)[None, :])
    L = np.linalg.cholesky(cov)
    Z = rng.standard_normal((n, d)) @ L.T
    X = np.exp(sigma * Z)
    X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-12)
    return X


def dgp_pu_false_neg(n: int, d: int = 10, fn_rate: float = 0.45, seed: int = 0, clean_y: bool = False):
    """PU / one-sided false negatives on skewed log-normal features."""
    rng = np.random.default_rng(seed)
    X = _make_skewed_X(rng, n, d, sigma=0.9, rho=0.4)
    w = np.zeros(d)
    w[:4] = [1.4, -1.1, 0.9, -0.7]
    w = w / np.linalg.norm(w) * 2.5
    p_clean = special.expit(X @ w - 1.2)
    y_clean = (rng.random(n) < p_clean).astype(np.float64)
    if clean_y:
        return X, y_clean
    # Unlabel 45% of positives -> observed y=0
    y_obs = y_clean.copy()
    pos_mask = y_clean > 0.5
    y_obs[pos_mask] = (rng.random(int(np.sum(pos_mask))) > fn_rate).astype(np.float64)
    return X, y_obs


def dgp_asym_false_pos(n: int, d: int = 10, fp_rate: float = 0.15, seed: int = 0, clean_y: bool = False):
    """One-sided false positives on imbalanced skewed covariates."""
    rng = np.random.default_rng(seed)
    X = _make_skewed_X(rng, n, d, sigma=0.9, rho=0.4)
    w = np.zeros(d)
    w[:4] = [1.4, -1.1, 0.9, -0.7]
    w = w / np.linalg.norm(w) * 2.6
    p_clean = special.expit(X @ w - 2.6)  # ~10% clean positive
    y_clean = (rng.random(n) < p_clean).astype(np.float64)
    if clean_y:
        return X, y_clean
    y_obs = y_clean.copy()
    neg_mask = y_clean < 0.5
    y_obs[neg_mask] = (rng.random(int(np.sum(neg_mask))) < fp_rate).astype(np.float64)
    return X, y_obs


def dgp_cauchy_tail_skew(n: int, d: int = 10, seed: int = 0, clean_y: bool = False):
    """Tail-thresholded heavy-tailed Student-t(1.5) latent risk on skewed log-normal X (~5% pos)."""
    rng = np.random.default_rng(seed)
    X = _make_skewed_X(rng, n, d, sigma=0.95, rho=0.5)
    w = np.zeros(d)
    w[:4] = [1.3, -1.0, 0.8, -0.6]
    w = w / np.linalg.norm(w) * 2.0
    eps = rng.standard_t(df=1.5, size=n) * 0.7
    z = X @ w + eps
    y = (z > 2.8).astype(np.float64)
    return X, y


def dgp_dispersed_anomalies(n: int, d: int = 10, prevalence: float = 0.05, seed: int = 0, clean_y: bool = False):
    """Dispersed heavy-tailed t3 positive anomalies with rotated anisotropic covariance vs tight Gaussian negatives."""
    rng = np.random.default_rng(seed)
    n1 = max(20, int(round(n * prevalence)))
    n0 = n - n1
    # Tight Gaussian negatives
    cov0 = np.eye(d) * 0.6
    cov0[0, 0] = 0.25
    cov0[1, 1] = 2.0
    X0 = rng.multivariate_normal(np.zeros(d), cov0, size=n0)

    # Dispersed heavy-tailed t3 positives with rotated covariance
    mu1 = np.zeros(d)
    mu1[0] = 1.6
    mu1[1] = 1.4
    mu1[2] = -0.8
    # Anisotropic positive covariance: huge variance along x0, tight along x1
    scales1 = np.ones(d) * 1.4
    scales1[0] = 3.2
    scales1[1] = 0.45
    scales1[2] = 2.0
    Z1 = rng.standard_t(df=3.0, size=(n1, d)) * scales1
    # Mix x0 and x1 via a 30-deg rotation
    c, s = np.cos(0.5), np.sin(0.5)
    R = np.eye(d)
    R[:2, :2] = [[c, -s], [s, c]]
    X1 = Z1 @ R.T + mu1

    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def dgp_bimodal_pos_subtypes(n: int, d: int = 10, prevalence: float = 0.15, seed: int = 0, clean_y: bool = False):
    """Two positive subtypes: 60% easy/high-margin along e0 vs 40% hard/overlapping along e1."""
    rng = np.random.default_rng(seed)
    n1 = max(20, int(round(n * prevalence)))
    n0 = n - n1
    n1_easy = int(round(0.6 * n1))
    n1_hard = n1 - n1_easy

    X0 = rng.standard_normal((n0, d))
    mu_easy = np.zeros(d)
    mu_easy[0] = 4.2
    mu_hard = np.zeros(d)
    mu_hard[0] = -0.4
    mu_hard[1] = 1.8
    mu_hard[2] = 0.8

    X1_easy = rng.standard_normal((n1_easy, d)) * 0.9 + mu_easy
    X1_hard = rng.standard_normal((n1_hard, d)) * 0.9 + mu_hard
    X = np.vstack([X0, X1_easy, X1_hard])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def dgp_bimodal_neg_ovr(n: int, d: int = 10, prevalence: float = 0.12, seed: int = 0, clean_y: bool = False):
    """One-vs-Rest multi-modal negative mixture (5 heterogeneous negative clusters vs 1 positive)."""
    rng = np.random.default_rng(seed)
    n1 = max(20, int(round(n * prevalence)))
    n0 = n - n1

    mu_pos = np.zeros(d)
    mu_pos[0] = 1.6
    mu_pos[1] = 1.2
    X1 = rng.standard_normal((n1, d)) * 0.9 + mu_pos

    # 5 negative clusters: 2 far/easy, 2 moderately close in different directions, 1 dispersed outlier cluster
    cluster_weights = [0.25, 0.25, 0.20, 0.18, 0.12]
    counts = rng.multinomial(n0, cluster_weights)
    mus = [
        np.array([-3.5, -1.0] + [0.0] * (d - 2)),
        np.array([0.0, -3.5] + [0.0] * (d - 2)),
        np.array([0.8, -0.3, 1.5] + [0.0] * (d - 3)),
        np.array([-0.4, 0.9, -1.5] + [0.0] * (d - 3)),
        np.array([2.4, 1.8, 0.0, 2.5] + [0.0] * (d - 4)),  # hard high-leverage negative subtype!
    ]
    scales = [0.8, 0.8, 0.7, 0.7, 1.8]
    X0_parts = [rng.standard_normal((c, d)) * sc + m for c, sc, m in zip(counts, scales, mus)]
    X = np.vstack([*X0_parts, X1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def dgp_mnar_tail_noise(n: int, d: int = 10, seed: int = 0, clean_y: bool = False):
    """Feature-dependent (MNAR) label flips concentrated in extreme values of a correlated feature."""
    rng = np.random.default_rng(seed)
    X = _make_skewed_X(rng, n, d, sigma=0.85, rho=0.5)
    w = np.zeros(d)
    w[:4] = [1.5, -1.2, 0.9, -0.6]
    w = w / np.linalg.norm(w) * 2.4
    p_clean = special.expit(X @ w - 1.0)
    y_clean = (rng.random(n) < p_clean).astype(np.float64)
    if clean_y:
        return X, y_clean
    # Label flips occur in the upper tail of X[:, 0] (correlated with signal) and X[:, 4]
    tail = (X[:, 0] > np.quantile(X[:, 0], 0.82)) | (X[:, 4] > np.quantile(X[:, 4], 0.90))
    y_obs = y_clean.copy()
    flip = tail & (rng.random(n) < 0.45)
    y_obs[flip] = 1.0 - y_obs[flip]
    return X, y_obs


def dgp_messy_tabular_cocktail(n: int, d: int = 10, seed: int = 0, clean_y: bool = False):
    """Realistic messy tabular cocktail: 3% prevalence + skewed X + asymmetric pos dispersion + 25% false negatives."""
    rng = np.random.default_rng(seed)
    n1 = max(20, int(round(n * 0.04)))  # ~4% clean -> ~3% observed after 25% FN
    n0 = n - n1
    X0 = _make_skewed_X(rng, n0, d, sigma=0.75, rho=0.4)
    Z1 = rng.standard_t(df=3.5, size=(n1, d))
    scales1 = np.ones(d) * 1.1
    scales1[0] = 2.6
    scales1[1] = 0.5
    scales1[2] = 1.8
    mu1 = np.zeros(d)
    mu1[0] = 1.7
    mu1[1] = 1.3
    mu1[2] = -0.7
    X1 = Z1 * scales1 + mu1
    X = np.vstack([X0, X1])
    y_clean = np.concatenate([np.zeros(n0), np.ones(n1)])
    perm = rng.permutation(n)
    X, y_clean = X[perm], y_clean[perm]
    if clean_y:
        return X, y_clean
    y_obs = y_clean.copy()
    pos_mask = y_clean > 0.5
    y_obs[pos_mask] = (rng.random(int(np.sum(pos_mask))) > 0.25).astype(np.float64)
    return X, y_obs


SYNTH_REGIMES = [
    ("pu_false_neg", "1. PU / 45% false negatives (skewed X)", dgp_pu_false_neg, 1000),
    ("asym_false_pos", "2. 15% one-sided false positives (skewed X)", dgp_asym_false_pos, 1000),
    ("cauchy_tail_skew", "3. Heavy-tail t(1.5) latent + 5% tail (skewed X)", dgp_cauchy_tail_skew, 1000),
    ("dispersed_anomalies", "4. Dispersed t3 anomalies (5% pos, rotated cov)", dgp_dispersed_anomalies, 1000),
    ("bimodal_pos_subtypes", "5. Two positive subtypes (60% easy / 40% hard)", dgp_bimodal_pos_subtypes, 1000),
    ("bimodal_neg_ovr", "6. Multi-modal OvR negatives (5 clusters)", dgp_bimodal_neg_ovr, 1000),
    ("mnar_tail_noise", "7. MNAR tail-concentrated label noise", dgp_mnar_tail_noise, 1000),
    ("messy_tabular_cocktail", "8. Messy cocktail (3% pos, skew, het, 25% FN)", dgp_messy_tabular_cocktail, 1500),
]


def _run_synth_seed(reg_idx: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    _, _, fn, n_tr = SYNTH_REGIMES[reg_idx]
    X_tr, y_tr = fn(n=n_tr, seed=seed, clean_y=False)
    res = {}
    for m in METHODS_ALL:
        fit, a = _select_alpha_cv_fast(X_tr, y_tr, m, ALPHAS_SYNTH, seed=seed, n_splits=3)
        res[m] = {"auc": float(exact_auc_from_scores(fit.decision_function(X_te), y_te)), "alpha": a}
    fit_cw, a_cw, g_cw = _select_logreg_cw_cv(X_tr, y_tr, ALPHAS_SYNTH, seed=seed, n_splits=3)
    res["logreg_cw_cv"] = {
        "auc": float(exact_auc_from_scores(fit_cw.decision_function(X_te), y_te)),
        "alpha": a_cw,
        "gamma": g_cw,
    }
    return res


def run_part_a(n_seeds: int = 10) -> dict:
    print("=== Part A: 8 New Mechanistic Synthetic Regimes (Full CV L2) ===", flush=True)
    part_a = {}
    all_keys = (*METHODS_ALL, "logreg_cw_cv")
    for idx, (key, label, fn, _) in enumerate(SYNTH_REGIMES):
        t0 = time.perf_counter()
        X_te, y_te = fn(n=25000, seed=500_000 + idx, clean_y=True)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_synth_seed)(idx, s, X_te, y_te) for s in range(n_seeds)
        )
        agg = {"label": label, "methods": {}}
        for m in all_keys:
            aucs = np.array([r[m]["auc"] for r in runs])
            agg["methods"][m] = {
                "mean_auc": float(np.mean(aucs)),
                "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(n_seeds)),
                "median_alpha": float(np.median([r[m]["alpha"] for r in runs])),
            }
        # Compute best proper vs best direct AUC
        best_proper_m = max((*PROPER_METHODS, "logreg_cw_cv"), key=lambda mm: agg["methods"][mm]["mean_auc"])
        best_direct_m = max(DIRECT_AUC_METHODS, key=lambda mm: agg["methods"][mm]["mean_auc"])
        bp = agg["methods"][best_proper_m]["mean_auc"]
        bd = agg["methods"][best_direct_m]["mean_auc"]
        lr = agg["methods"]["logreg"]["mean_auc"]
        # Paired SE of best_direct - best_proper
        diff_arr = np.array([r[best_direct_m]["auc"] - r[best_proper_m]["auc"] for r in runs])
        agg["best_proper"] = {"method": best_proper_m, "mean_auc": bp}
        agg["best_direct"] = {"method": best_direct_m, "mean_auc": bd}
        agg["delta_direct_vs_logreg"] = float(bd - lr)
        agg["delta_direct_vs_best_proper"] = float(bd - bp)
        agg["se_delta_vs_best_proper"] = float(np.std(diff_arr, ddof=1) / np.sqrt(n_seeds))

        part_a[key] = agg
        dt = time.perf_counter() - t0
        print(
            f"  {key:24s} ({dt:5.1f}s) | logreg={100*lr:.2f} | best_prop={best_proper_m}({100*bp:.2f}) | "
            f"best_auc={best_direct_m}({100*bd:.2f}) | Δprop={100*(bd-bp):+.2f} pp",
            flush=True,
        )
    return part_a


# ---------------------------------------------------------------------------
# Part B: 16 Diverse Real-World OpenML Datasets + Meta-Feature Correlation
# ---------------------------------------------------------------------------
REAL_SPECS = [
    ("mammography", "Mammography", 310, "1"),
    ("wilt", "Wilt (Remote Sens.)", 40983, "2"),
    ("sick", "Thyroid Sick", 38, "sick"),
    ("ozone_8hr", "Ozone 8hr", 1487, "2"),
    ("pc1", "PC1 Defects", 1068, "True"),
    ("pc3", "PC3 Defects", 1050, "True"),
    ("pc4", "PC4 Defects", 1049, "True"),
    ("kc1", "KC1 Defects", 1067, "True"),
    ("kc2", "KC2 Defects", 1063, "yes"),
    ("jm1", "JM1 Defects", 1053, "True"),
    ("optdigits_bin", "Optdigits (OvR)", 980, "P"),
    ("ilpd", "ILPD Liver", 1480, "2"),
    ("phoneme", "Phoneme", 1489, "2"),
    ("qsar_biodeg", "QSAR Biodeg", 1494, "2"),
    ("saheart", "SA Heart", 1498, "2"),
    ("spambase", "Spambase", 44, "1"),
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


def _dataset_metafeatures(X: np.ndarray, y: np.ndarray) -> dict:
    n, d = X.shape
    y_b = y > 0.5
    n1 = int(np.sum(y_b))
    prev = float(n1 / n)
    Xs = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-12)
    sk = np.abs(skew(Xs, axis=0, nan_policy="omit"))
    ku = kurtosis(Xs, axis=0, fisher=True, nan_policy="omit")
    S1 = np.cov(Xs[y_b].T) if n1 > 2 else np.eye(d)
    S0 = np.cov(Xs[~y_b].T) if (n - n1) > 2 else np.eye(d)
    S1 = np.atleast_2d(S1)
    S0 = np.atleast_2d(S0)
    cov_contrast = float(np.linalg.norm(S1 - S0, "fro") / (np.linalg.norm(S1 + S0, "fro") + 1e-12))
    tr1 = float(np.trace(S1)) + 1e-12
    tr0 = float(np.trace(S0)) + 1e-12
    var_ratio_log = float(abs(np.log(tr1 / tr0)))
    return {
        "n": int(n),
        "d": int(d),
        "prev": prev,
        "d_over_n1": float(d / max(n1, 1)),
        "mean_abs_skew": float(np.nanmean(sk)),
        "p90_kurtosis": float(np.nanpercentile(ku, 90)),
        "cov_contrast": cov_contrast,
        "var_ratio_log": var_ratio_log,
    }


def _run_real_fold(
    fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray, methods: tuple[str, ...]
) -> dict:
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    res = {}
    for m in methods:
        fit, a = _select_alpha_cv_fast(X_tr, y_tr, m, ALPHAS_REAL, seed=fi, n_splits=3)
        res[m] = {"auc": float(exact_auc_from_scores(fit.decision_function(X_te), y_te)), "alpha": a}
    fit_cw, a_cw, g_cw = _select_logreg_cw_cv(X_tr, y_tr, ALPHAS_REAL, seed=fi, n_splits=3)
    res["logreg_cw_cv"] = {
        "auc": float(exact_auc_from_scores(fit_cw.decision_function(X_te), y_te)),
        "alpha": a_cw,
        "gamma": g_cw,
    }
    return res


def run_part_b() -> dict:
    print("=== Part B: 16 Diverse Real-World OpenML Datasets (Full CV L2) ===", flush=True)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    part_b = {"datasets": {}, "metafeature_correlations": {}}

    for key, label, did, plab in REAL_SPECS:
        t0 = time.perf_counter()
        X, y = _load_openml(did, plab)
        meta = _dataset_metafeatures(X, y)
        n1 = int(np.sum(y > 0.5))
        n0 = len(y) - n1
        # Keep smooth_auc when n1*n0 <= 4e6 (all except jm1 which has 1.8e7 pairs)
        use_smooth = (n1 * n0) <= 4_500_000
        methods = METHODS_ALL if use_smooth else tuple(m for m in METHODS_ALL if m != "smooth_auc")

        splits = list(rskf.split(X, y))
        fold_runs = Parallel(n_jobs=-1)(
            delayed(_run_real_fold)(fi, tr, te, X, y, methods) for fi, (tr, te) in enumerate(splits)
        )
        n_folds = len(fold_runs)
        all_keys = (*methods, "logreg_cw_cv")
        ds_res = {"label": label, "meta": meta, "methods": {}}
        for m in all_keys:
            aucs = np.array([r[m]["auc"] for r in fold_runs])
            ds_res["methods"][m] = {
                "mean_auc": float(np.mean(aucs)),
                "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(n_folds)),
                "median_alpha": float(np.median([r[m]["alpha"] for r in fold_runs])),
            }

        avail_direct = tuple(m for m in DIRECT_AUC_METHODS if m in ds_res["methods"])
        best_proper_m = max((*PROPER_METHODS, "logreg_cw_cv"), key=lambda mm: ds_res["methods"][mm]["mean_auc"])
        best_direct_m = max(avail_direct, key=lambda mm: ds_res["methods"][mm]["mean_auc"])
        bp = ds_res["methods"][best_proper_m]["mean_auc"]
        bd = ds_res["methods"][best_direct_m]["mean_auc"]
        lr = ds_res["methods"]["logreg"]["mean_auc"]
        diff_prop = np.array([r[best_direct_m]["auc"] - r[best_proper_m]["auc"] for r in fold_runs])
        diff_lr = np.array([r[best_direct_m]["auc"] - r["logreg"]["auc"] for r in fold_runs])
        # Also track single fixed O(n log n) direct method softrank_l2 vs logreg and best_proper
        sr_diff_lr = float(ds_res["methods"]["softrank_l2"]["mean_auc"] - lr)
        sr_diff_prop = float(ds_res["methods"]["softrank_l2"]["mean_auc"] - bp)

        ds_res["best_proper"] = {"method": best_proper_m, "mean_auc": bp}
        ds_res["best_direct"] = {"method": best_direct_m, "mean_auc": bd}
        ds_res["delta_direct_vs_logreg"] = float(bd - lr)
        ds_res["se_delta_vs_logreg"] = float(np.std(diff_lr, ddof=1) / np.sqrt(n_folds))
        ds_res["delta_direct_vs_best_proper"] = float(bd - bp)
        ds_res["se_delta_vs_best_proper"] = float(np.std(diff_prop, ddof=1) / np.sqrt(n_folds))
        ds_res["softrank_l2_vs_logreg"] = sr_diff_lr
        ds_res["softrank_l2_vs_best_proper"] = sr_diff_prop

        part_b["datasets"][key] = ds_res
        dt = time.perf_counter() - t0
        print(
            f"  {key:14s} (n={meta['n']:5d}, d={meta['d']:2d}, {100*meta['prev']:4.1f}%, {dt:5.1f}s) | "
            f"lr={100*lr:.2f} | prop={best_proper_m}({100*bp:.2f}) | auc={best_direct_m}({100*bd:.2f}) | "
            f"Δlr={100*(bd-lr):+.2f} Δprop={100*(bd-bp):+.2f}",
            flush=True,
        )

    # Correlate meta-features with delta_direct_vs_logreg and delta_direct_vs_best_proper
    ds_keys = list(part_b["datasets"].keys())
    y_dlr = np.array([part_b["datasets"][k]["delta_direct_vs_logreg"] for k in ds_keys])
    y_dprop = np.array([part_b["datasets"][k]["delta_direct_vs_best_proper"] for k in ds_keys])
    y_sr_lr = np.array([part_b["datasets"][k]["softrank_l2_vs_logreg"] for k in ds_keys])

    for mf in ("prev", "d_over_n1", "mean_abs_skew", "p90_kurtosis", "cov_contrast", "var_ratio_log"):
        x_mf = np.array([part_b["datasets"][k]["meta"][mf] for k in ds_keys])
        r1, p1 = spearmanr(x_mf, y_dlr)
        r2, p2 = spearmanr(x_mf, y_dprop)
        r3, p3 = spearmanr(x_mf, y_sr_lr)
        part_b["metafeature_correlations"][mf] = {
            "spearman_vs_logreg": float(r1),
            "p_vs_logreg": float(p1),
            "spearman_vs_best_proper": float(r2),
            "p_vs_best_proper": float(p2),
            "spearman_softrank_vs_logreg": float(r3),
            "p_softrank_vs_logreg": float(p3),
        }
    return part_b


# ---------------------------------------------------------------------------
# Part C: Feature Engineering Check (PowerTransformer / SplineTransformer)
# ---------------------------------------------------------------------------
def _apply_fe(X_tr: np.ndarray, X_te: np.ndarray, fe: str) -> tuple[np.ndarray, np.ndarray]:
    if fe == "raw":
        return X_tr, X_te
    if fe == "power":
        tf = PowerTransformer(method="yeo-johnson", standardize=True)
        return tf.fit_transform(X_tr), tf.transform(X_te)
    if fe == "spline":
        tf = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")
        Z_tr = tf.fit_transform(X_tr)
        Z_te = tf.transform(X_te)
        keep = np.std(Z_tr, axis=0) > 1e-10
        return Z_tr[:, keep], Z_te[:, keep]
    raise ValueError(fe)


def _run_fe_synth_seed(reg_key: str, fn, n_tr: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    X_tr, y_tr = fn(n=n_tr, seed=seed, clean_y=False)
    fe_methods = ("logreg", "logreg_bal", "brier_sig_bal", "pair_sq", "pair_sqhinge", "softrank_l2")
    out = {}
    for fe in ("raw", "power", "spline"):
        Z_tr, Z_te = _apply_fe(X_tr, X_te, fe)
        out[fe] = {}
        for m in fe_methods:
            fit, _ = _select_alpha_cv_fast(Z_tr, y_tr, m, ALPHAS_REAL, seed=seed, n_splits=3)
            out[fe][m] = float(exact_auc_from_scores(fit.decision_function(Z_te), y_te))
    return out


def run_part_c(part_a: dict, n_seeds: int = 8) -> dict:
    print("=== Part C: Feature Engineering Check on Top Winning Regimes ===", flush=True)
    # Pick top 4 synthetic regimes where direct AUC beat best_proper most strongly
    ranked = sorted(
        SYNTH_REGIMES,
        key=lambda r: part_a[r[0]]["delta_direct_vs_best_proper"],
        reverse=True,
    )[:4]
    fe_methods = ("logreg", "logreg_bal", "brier_sig_bal", "pair_sq", "pair_sqhinge", "softrank_l2")
    part_c = {}
    for idx, (key, label, fn, n_tr) in enumerate(ranked):
        t0 = time.perf_counter()
        X_te, y_te = fn(n=25000, seed=700_000 + idx, clean_y=True)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_fe_synth_seed)(key, fn, n_tr, s, X_te, y_te) for s in range(n_seeds)
        )
        agg = {"label": label, "pipelines": {}}
        for fe in ("raw", "power", "spline"):
            agg["pipelines"][fe] = {
                m: float(np.mean([r[fe][m] for r in runs])) for m in fe_methods
            }
        part_c[key] = agg
        dt = time.perf_counter() - t0
        p_sp = agg["pipelines"]["spline"]
        p_pw = agg["pipelines"]["power"]
        print(
            f"  {key:24s} ({dt:5.1f}s) | Power: lr_bal={100*p_pw['logreg_bal']:.2f} vs sr={100*p_pw['softrank_l2']:.2f} | "
            f"Spline: lr_bal={100*p_sp['logreg_bal']:.2f} vs sr={100*p_sp['softrank_l2']:.2f}",
            flush=True,
        )
    return part_c


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_synthetic_wins(part_a: dict, out_path: Path) -> None:
    keys = [r[0] for r in SYNTH_REGIMES]
    labels = [r[1] for r in SYNTH_REGIMES]
    d_lr = [100.0 * part_a[k]["delta_direct_vs_logreg"] for k in keys]
    d_prop = [100.0 * part_a[k]["delta_direct_vs_best_proper"] for k in keys]
    se_prop = [100.0 * part_a[k]["se_delta_vs_best_proper"] for k in keys]
    winners = [part_a[k]["best_direct"]["method"] for k in keys]

    y_pos = np.arange(len(keys))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    ax.barh(y_pos - h / 2, d_lr, height=h, label="Best Direct AUC vs. CV-tuned Log-loss", color="#1f77b4", alpha=0.85)
    ax.barh(
        y_pos + h / 2,
        d_prop,
        height=h,
        xerr=se_prop,
        capsize=3,
        label="Best Direct AUC vs. Best Proper Rule (incl. CW-tuned Log-loss & Brier)",
        color="#d62728",
        alpha=0.9,
    )
    ax.axvline(0.0, color="k", lw=0.9)
    for i, (vp, w) in enumerate(zip(d_prop, winners)):
        offset = 0.12 if vp >= 0 else -0.12
        ha = "left" if vp >= 0 else "right"
        ax.text(vp + offset, i + h / 2, f"{vp:+.2f} pp ({w})", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Δ Test ROC-AUC after Full L2 Tuning (percentage points)", fontsize=10)
    ax.set_title("New Synthetic Regimes: Post-L2-Tuning Gain of Direct ROC-AUC", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_real_discovery(part_b: dict, out_path: Path) -> None:
    ds_items = sorted(
        part_b["datasets"].items(),
        key=lambda kv: kv[1]["delta_direct_vs_best_proper"],
        reverse=True,
    )
    keys = [kv[0] for kv in ds_items]
    labels = [
        f"{kv[1]['label']} ({100*kv[1]['meta']['prev']:.1f}%, skew={kv[1]['meta']['mean_abs_skew']:.1f})"
        for kv in ds_items
    ]
    d_lr = [100.0 * kv[1]["delta_direct_vs_logreg"] for kv in ds_items]
    d_prop = [100.0 * kv[1]["delta_direct_vs_best_proper"] for kv in ds_items]
    se_prop = [100.0 * kv[1]["se_delta_vs_best_proper"] for kv in ds_items]
    winners = [kv[1]["best_direct"]["method"] for kv in ds_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    y_pos = np.arange(len(keys))
    h = 0.36
    ax1.barh(y_pos - h / 2, d_lr, height=h, label="Best Direct AUC vs. CV-tuned Log-loss", color="#1f77b4", alpha=0.8)
    ax1.barh(
        y_pos + h / 2,
        d_prop,
        height=h,
        xerr=se_prop,
        capsize=2.5,
        label="Best Direct AUC vs. Best Proper Rule",
        color="#d62728",
        alpha=0.9,
    )
    ax1.axvline(0.0, color="k", lw=0.9)
    for i, (vp, w) in enumerate(zip(d_prop, winners)):
        off = 0.06 if vp >= 0 else -0.06
        ha = "left" if vp >= 0 else "right"
        ax1.text(vp + off, i + h / 2, f"{vp:+.2f} ({w})", va="center", ha=ha, fontsize=7.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Δ ROC-AUC after Full L2 Tuning (pp)", fontsize=9.5)
    ax1.set_title("16 OpenML Datasets Ranked by Gain over Best Proper Rule", fontsize=10.8, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right: Meta-feature Spearman correlations
    mf_names = {
        "cov_contrast": "Cov. contrast ||Σ1-Σ0||/||Σ1+Σ0||",
        "var_ratio_log": "Dispersion ratio |log(tr Σ1/tr Σ0)|",
        "p90_kurtosis": "Heavy tails (p90 kurtosis)",
        "mean_abs_skew": "Feature skewness (mean |skew|)",
        "prev": "Positive prevalence π",
        "d_over_n1": "Dimensionality ratio d / n1",
    }
    mfs = list(mf_names.keys())
    r_lr = [part_b["metafeature_correlations"][m]["spearman_vs_logreg"] for m in mfs]
    r_pr = [part_b["metafeature_correlations"][m]["spearman_vs_best_proper"] for m in mfs]
    yp2 = np.arange(len(mfs))
    ax2.barh(yp2 - 0.18, r_lr, height=0.35, label="Corr. with Δ vs. Log-loss", color="#1f77b4", alpha=0.8)
    ax2.barh(yp2 + 0.18, r_pr, height=0.35, label="Corr. with Δ vs. Best Proper", color="#d62728", alpha=0.9)
    ax2.axvline(0.0, color="k", lw=0.9)
    ax2.set_xlim(-0.85, 0.85)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([mf_names[m] for m in mfs], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Spearman rank correlation ρ (n=16 datasets)", fontsize=9.5)
    ax2.set_title("Dataset Properties Predicting Post-L2 Direct-AUC Gain", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_fe_followup(part_c: dict, out_path: Path) -> None:
    keys = list(part_c.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(14.5, 4.3), sharey=False)
    if len(keys) == 1:
        axes = [axes]
    fes = ["raw", "power", "spline"]
    fe_labels = ["Raw", "+ PowerTrans.", "+ Splines"]
    plot_methods = [
        ("logreg", "Log-loss", "#1f77b4"),
        ("logreg_bal", "Log-loss (bal.)", "#17becf"),
        ("brier_sig_bal", "Brier-sig (bal.)", "#9467bd"),
        ("pair_sqhinge", "Pair-SqHinge", "#2ca02c"),
        ("softrank_l2", "Blondel SoftRank-L2", "#d62728"),
    ]
    x = np.arange(len(fes))
    w = 0.15
    for ax, k in zip(axes, keys):
        entry = part_c[k]
        for mi, (m, ml, col) in enumerate(plot_methods):
            vals = [100.0 * entry["pipelines"][fe][m] for fe in fes]
            ax.bar(x + (mi - 2) * w, vals, width=w, label=ml, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(fe_labels, fontsize=8.8)
        ax.set_title(entry["label"], fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Clean Test ROC-AUC (%)", fontsize=8.8)
        all_v = [100.0 * entry["pipelines"][fe][m] for fe in fes for m, _, _ in plot_methods]
        lo = max(50.0, min(all_v) - 1.8)
        hi = min(100.0, max(all_v) + 1.2)
        ax.set_ylim(lo, hi)
        ax.grid(True, axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Do PowerTransformer or SplineTransformer Erase the Direct-AUC Wins?", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a(n_seeds=10)
    part_b = run_part_b()
    part_c = run_part_c(part_a, n_seeds=8)

    results = {
        "part_a_synthetic": part_a,
        "part_b_real_16": part_b,
        "part_c_fe_followup": part_c,
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_synthetic_wins(part_a, OUT_DIR / "new_synthetic_wins.svg")
    plot_real_discovery(part_b, OUT_DIR / "real16_discovery.svg")
    plot_fe_followup(part_c, OUT_DIR / "fe_followup.svg")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
