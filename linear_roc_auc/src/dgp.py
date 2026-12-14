"""Synthetic Data Generating Processes (DGPs) for linear ROC-AUC vs proper scoring rules.

Each DGP returns (X, y, meta) where meta may contain oracle linear weights w_oracle
and true conditional probabilities p_true (when analytically available).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit, ndtr


def _ar1_cov_cholesky(d: int, rho: float = 0.5) -> np.ndarray:
    idx = np.arange(d)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    return np.linalg.cholesky(cov)


def _calibrate_intercept(lin_pred: np.ndarray, target_prev: float, link=expit) -> float:
    """Find shift b so mean(link(lin_pred + b)) == target_prev via bisection."""
    lo, hi = -20.0, 20.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(np.mean(link(lin_pred + mid))) < target_prev:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_well_specified_logistic(
    n: int,
    d: int = 10,
    snr: float = 1.5,
    prevalence: float = 0.5,
    rho_cov: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Well-specified logistic regression with correlated Gaussian features."""
    rng = np.random.default_rng(seed)
    L = _ar1_cov_cholesky(d, rho=rho_cov)
    X = rng.standard_normal((n, d)) @ L.T

    w_raw = np.zeros(d, dtype=np.float64)
    k = min(d, 5)
    w_raw[:k] = np.linspace(1.0, 0.3, k) * np.where(np.arange(k) % 2 == 0, 1.0, -1.0)
    # Normalize so std(X @ w_true) == snr
    cov = L @ L.T
    w_true = w_raw * (snr / np.sqrt(float(w_raw @ cov @ w_raw)))

    # Calibrate intercept on a large reference sample from same distribution
    rng_ref = np.random.default_rng(99991)
    X_ref = rng_ref.standard_normal((20000, d)) @ L.T
    b_true = _calibrate_intercept(X_ref @ w_true, prevalence, link=expit)

    p = expit(X @ w_true + b_true)
    y = (rng.random(n) < p).astype(np.float64)
    return X, y, {"w_oracle": w_true, "p_true": p}


def make_label_flip_noise(
    n: int,
    d: int = 10,
    flip_prob: float = 0.15,
    heavy_tail_df: float | None = None,
    snr: float = 2.5,
    prevalence: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Logistic model corrupted by symmetric label flips, optionally with Student-t heavy-tailed X."""
    rng = np.random.default_rng(seed)
    L = _ar1_cov_cholesky(d, rho=0.5)
    Z = rng.standard_normal((n, d)) @ L.T
    if heavy_tail_df is not None:
        chi2 = rng.chisquare(df=heavy_tail_df, size=(n, 1))
        scale = np.sqrt(heavy_tail_df / chi2)
        X = Z * scale
    else:
        X = Z

    w_raw = np.zeros(d, dtype=np.float64)
    k = min(d, 5)
    w_raw[:k] = np.linspace(1.0, 0.3, k) * np.where(np.arange(k) % 2 == 0, 1.0, -1.0)
    cov = L @ L.T
    w_true = w_raw * (snr / np.sqrt(float(w_raw @ cov @ w_raw)))

    b_true = 0.0 if abs(prevalence - 0.5) < 1e-6 else -2.0
    p_clean = expit(X @ w_true + b_true)
    p_noisy = (1.0 - 2.0 * flip_prob) * p_clean + flip_prob
    y = (rng.random(n) < p_noisy).astype(np.float64)
    return X, y, {"w_oracle": w_true, "p_true": p_noisy}


def make_heteroscedastic_qda(
    n: int,
    d: int = 10,
    prevalence: float = 0.1,
    cov_contrast: float = 6.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Two Gaussians with unequal anisotropic covariances Sigma_1 != Sigma_0 (quadratic Bayes boundary).

    Exact population linear-AUC maximizer: w_oracle = (Sigma_1 + Sigma_0)^{-1} (mu_1 - mu_0).
    When prevalence << 0.5 and Sigma_1 != Sigma_0, unweighted OLS/Brier uses
    (pi*Sigma_1 + (1-pi)*Sigma_0)^{-1} (mu_1 - mu_0), which is strictly suboptimal.
    """
    rng = np.random.default_rng(seed)
    n1 = max(5, int(round(n * prevalence)))
    n0 = n - n1

    # Construct strongly mismatched, correlated covariances in the first 4 dimensions
    Sigma0 = np.eye(d, dtype=np.float64)
    Sigma1 = np.eye(d, dtype=np.float64)

    # Rotate Sigma0 and Sigma1 in opposite directions on the signal plane so (Sigma0)^{-1} delta
    # points in a very different direction from (Sigma1 + Sigma0)^{-1} delta!
    theta0 = np.deg2rad(35.0)
    theta1 = np.deg2rad(-35.0)
    R0 = np.array([[np.cos(theta0), -np.sin(theta0)], [np.sin(theta0), np.cos(theta0)]])
    R1 = np.array([[np.cos(theta1), -np.sin(theta1)], [np.sin(theta1), np.cos(theta1)]])
    D0 = np.diag([cov_contrast, 1.0 / cov_contrast])
    D1 = np.diag([1.0 / cov_contrast, cov_contrast * 2.5])

    Sigma0[:2, :2] = R0 @ D0 @ R0.T
    Sigma1[:2, :2] = R1 @ D1 @ R1.T
    if d >= 4:
        Sigma0[2:4, 2:4] = R0 @ np.diag([cov_contrast * 0.8, 0.3]) @ R0.T
        Sigma1[2:4, 2:4] = R1 @ np.diag([0.3, cov_contrast * 1.8]) @ R1.T

    mu0 = np.zeros(d, dtype=np.float64)
    mu1 = np.zeros(d, dtype=np.float64)
    mu1[0] = 1.1
    mu1[1] = 0.7
    if d >= 4:
        mu1[2] = 0.6
        mu1[3] = -0.5

    L0 = np.linalg.cholesky(Sigma0)
    L1 = np.linalg.cholesky(Sigma1)

    X0 = rng.standard_normal((n0, d)) @ L0.T + mu0
    X1 = rng.standard_normal((n1, d)) @ L1.T + mu1
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])

    perm = rng.permutation(n)
    X = X[perm]
    y = y[perm]

    w_oracle = np.linalg.solve(Sigma0 + Sigma1, mu1 - mu0)
    return X, y, {"w_oracle": w_oracle, "Sigma0": Sigma0, "Sigma1": Sigma1, "mu1": mu1}


def make_heteroscedastic_probit(
    n: int,
    d: int = 10,
    het_strength: float = 1.2,
    intercept: float = -1.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Latent heteroscedastic probit: P(Y=1|X) = Phi((w^T X + b) / exp(het_strength * gamma^T X)).

    gamma is orthogonal to w. In low-noise regions (gamma^T X < 0), signal is crisp;
    in high-noise regions (gamma^T X > 0), P(Y=1|X) -> 0.5.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))

    w = np.zeros(d, dtype=np.float64)
    w[0] = 1.2
    w[1] = -0.9
    if d >= 3:
        w[2] = 0.5

    gamma = np.zeros(d, dtype=np.float64)
    gamma[min(3, d - 1)] = 1.0
    # Ensure exact orthogonality
    gamma = gamma - (np.dot(gamma, w) / np.dot(w, w)) * w
    gamma = gamma / np.linalg.norm(gamma)

    sigma_x = np.exp(np.clip(het_strength * (X @ gamma), -3.0, 3.0))
    p = ndtr((X @ w + intercept) / sigma_x)
    y = (rng.random(n) < p).astype(np.float64)
    return X, y, {"w_signal": w, "gamma": gamma, "p_true": p}


def make_link_misspec_single_index(
    n: int,
    d: int = 10,
    non_elliptical: bool = True,
    link_type: str = "asymmetric_plateau",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Single-index model P(Y=1|X) = g(w_*^T X) with strongly non-logistic monotone link g.

    By Brillinger (1982) / Li & Duan (1989), if X is elliptically symmetric (Gaussian),
    even misspecified convex univariate losses recover w_* up to scale.
    When X is non-elliptical (skewed / asymmetric mixture), log-loss and Brier are
    asymptotically biased while direct ROC-AUC (Han's MRC) remains consistent for w_*!
    """
    rng = np.random.default_rng(seed)
    if non_elliptical:
        # Strongly skewed, correlated, non-elliptical covariates: log-normal + asymmetric bimodal mix
        L = _ar1_cov_cholesky(d, rho=0.6)
        Z = rng.standard_normal((n, d)) @ L.T
        X = np.empty_like(Z)
        # First half strongly right-skewed (shifted exponential / log-normal), second half bimodal
        half = max(1, d // 2)
        X[:, :half] = np.exp(0.75 * np.clip(Z[:, :half], -3.0, 3.0)) - np.exp(0.5 * 0.75**2)
        mix = rng.choice([-1.5, 2.5], size=(n, d - half), p=[0.75, 0.25])
        X[:, half:] = mix + 0.5 * Z[:, half:]
        # Standardize population-ish scale
        X = X / np.maximum(np.std(X, axis=0), 1e-6)
    else:
        L = _ar1_cov_cholesky(d, rho=0.6)
        X = rng.standard_normal((n, d)) @ L.T

    w_true = np.zeros(d, dtype=np.float64)
    k = min(d, 6)
    w_true[:k] = np.array([1.0, -0.8, 0.7, -0.6, 0.5, -0.4])[:k]
    w_true = w_true / np.linalg.norm(w_true)

    eta = X @ w_true
    if link_type == "asymmetric_plateau":
        # Flat plateau at 0.03 for eta < -0.5, sharp jump around 0.5, saturates at 0.80 (never 1.0!)
        # Creates massive log-loss penalty for high-eta negatives in the skewed right tail!
        p = 0.03 + 0.77 * expit(5.0 * (eta - 0.5))
    elif link_type == "cloglog_step":
        # Extreme-value / complementary log-log with asymmetric floor/ceiling
        p = 0.05 + 0.85 * (1.0 - np.exp(-np.exp(2.0 * (eta - 0.3))))
    else:
        raise ValueError(f"Unknown link_type: {link_type}")

    y = (rng.random(n) < p).astype(np.float64)
    return X, y, {"w_oracle": w_true, "p_true": p}


def make_nonlinear_subpopulation(
    n: int,
    d: int = 10,
    outlier_frac: float = 0.15,
    leverage: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Severe linear model misspecification: clean majority subpopulation + high-leverage minority.

    85% of samples follow clean linear boundary w_main.
    15% of samples form a high-leverage subpopulation with opposite / orthogonal relationship
    (mimicking unmodeled subgroup / regime shift / Long-Servedio style convex-surrogate trap).

    Unbounded convex losses (log-loss, pairwise logistic, pairwise squared, pairwise hinge)
    are pulled strongly to accommodate the high-leverage minority, degrading ROC-AUC on the
    overall population. Bounded non-convex direct AUC (smooth_auc, softrank) sacrifices the
    15% hard cluster to preserve near-optimal ranking on the 85% majority!
    """
    rng = np.random.default_rng(seed)
    n_out = max(4, int(round(n * outlier_frac)))
    n_main = n - n_out

    w_main = np.zeros(d, dtype=np.float64)
    w_main[0] = 1.0
    w_main[1] = 0.8
    if d >= 3:
        w_main[2] = -0.6
    w_main = w_main / np.linalg.norm(w_main)

    # Main subpopulation: clean linear logistic
    X_main = rng.standard_normal((n_main, d))
    p_main = expit(3.0 * (X_main @ w_main))
    y_main = (rng.random(n_main) < p_main).astype(np.float64)

    # High-leverage misspecified minority subpopulation:
    # Positives sit at -leverage * w_main + leverage * e_perp; negatives at +leverage * w_main + leverage * e_perp
    # So along w_main they are confidently misclassified with HUGE leverage, while along e_perp they overlap!
    e_perp = np.zeros(d, dtype=np.float64)
    e_perp[min(3, d - 1)] = 1.0
    e_perp = e_perp - np.dot(e_perp, w_main) * w_main
    e_perp = e_perp / np.linalg.norm(e_perp)

    n_out1 = n_out // 2
    n_out0 = n_out - n_out1
    X_out1 = rng.standard_normal((n_out1, d)) * 0.4 + (-leverage * w_main + 0.5 * leverage * e_perp)
    X_out0 = rng.standard_normal((n_out0, d)) * 0.4 + (+leverage * w_main - 0.5 * leverage * e_perp)
    y_out1 = np.ones(n_out1, dtype=np.float64)
    y_out0 = np.zeros(n_out0, dtype=np.float64)

    X = np.vstack([X_main, X_out1, X_out0])
    y = np.concatenate([y_main, y_out1, y_out0])
    perm = rng.permutation(n)
    return X[perm], y[perm], {"w_main": w_main}


def make_nonlinear_quadratic(
    n: int,
    d: int = 10,
    quad_strength: float = 1.5,
    prevalence: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Smooth nonlinear boundary (linear + quadratic + interaction) on skewed non-Gaussian features."""
    rng = np.random.default_rng(seed)
    # Right-skewed features (shifted Gamma / Chi-square)
    X = (rng.gamma(shape=2.0, scale=1.0, size=(n, d)) - 2.0) / np.sqrt(2.0)

    w_lin = np.zeros(d, dtype=np.float64)
    w_lin[0] = 1.0
    w_lin[1] = -0.8
    if d >= 3:
        w_lin[2] = 0.5

    f_nl = (
        X @ w_lin
        + quad_strength * (0.6 * X[:, 0] ** 2 - 0.5 * X[:, 1] ** 2 + 0.8 * X[:, 0] * X[:, 1])
    )
    rng_ref = np.random.default_rng(77771)
    X_ref = (rng_ref.gamma(shape=2.0, scale=1.0, size=(20000, d)) - 2.0) / np.sqrt(2.0)
    f_ref = (
        X_ref @ w_lin
        + quad_strength
        * (0.6 * X_ref[:, 0] ** 2 - 0.5 * X_ref[:, 1] ** 2 + 0.8 * X_ref[:, 0] * X_ref[:, 1])
    )
    b = _calibrate_intercept(f_ref, prevalence, link=expit)
    p = expit(f_nl + b)
    y = (rng.random(n) < p).astype(np.float64)
    return X, y, {"p_true": p}
