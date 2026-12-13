"""Linear binary classification models: strictly proper scoring rules vs direct ROC-AUC optimizers.

All models standardize features internally (fit on training set only) so L2 regularization
is fair across features and comparable across methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, ndtr

from .soft_rank import (
    fy_permutahedron_loss_and_grad,
    perturbed_rank_auc_grad_mc,
    softrank_auc_loss_and_grad,
)


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    return (X - mean) / std, mean, std


def _pairwise_sqhinge_loss_and_grad(
    scores: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Exact O(n log n) pairwise squared-hinge loss and gradient w.r.t. scores.

    L(s) = (1 / (n1 * n0)) * sum_{i in I1, j in I0} max(0, 1 - (s_i - s_j))^2
    """
    y_b = y > 0.5
    idx1 = np.nonzero(y_b)[0]
    idx0 = np.nonzero(~y_b)[0]
    n1 = idx1.shape[0]
    n0 = idx0.shape[0]
    inv_pairs = 1.0 / (n1 * n0)

    s1 = scores[idx1]
    s0 = scores[idx0]

    s0_sorted = np.sort(s0)
    s1_sorted = np.sort(s1)

    # Suffix sums of s0_sorted and s0_sorted^2 for active negatives (s_j > s_i - 1)
    cs0_1 = np.empty(n0 + 1, dtype=np.float64)
    cs0_2 = np.empty(n0 + 1, dtype=np.float64)
    cs0_1[0] = 0.0
    cs0_2[0] = 0.0
    np.cumsum(s0_sorted, out=cs0_1[1:])
    np.cumsum(s0_sorted * s0_sorted, out=cs0_2[1:])
    tot0_1 = cs0_1[n0]
    tot0_2 = cs0_2[n0]

    k = np.searchsorted(s0_sorted, s1 - 1.0, side="right")
    c_pos = (n0 - k).astype(np.float64)
    sum_s0 = tot0_1 - cs0_1[k]
    sum_s0_sq = tot0_2 - cs0_2[k]

    one_minus_s1 = 1.0 - s1
    loss = float(
        np.sum(c_pos * (one_minus_s1 * one_minus_s1) + 2.0 * one_minus_s1 * sum_s0 + sum_s0_sq)
    ) * inv_pairs
    g1 = -2.0 * inv_pairs * (c_pos * one_minus_s1 + sum_s0)

    # Prefix sums of s1_sorted for active positives (s_i < s_j + 1)
    cs1_1 = np.empty(n1 + 1, dtype=np.float64)
    cs1_1[0] = 0.0
    np.cumsum(s1_sorted, out=cs1_1[1:])

    m = np.searchsorted(s1_sorted, s0 + 1.0, side="left")
    c_neg = m.astype(np.float64)
    sum_s1 = cs1_1[m]
    g0 = 2.0 * inv_pairs * (c_neg * (1.0 + s0) - sum_s1)

    grad = np.empty_like(scores)
    grad[idx1] = g1
    grad[idx0] = g0
    return loss, grad


@njit(cache=True)
def _pair_log_kernel(s1: np.ndarray, s0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n1 = s1.shape[0]
    n0 = s0.shape[0]
    inv = 1.0 / (n1 * n0)
    loss = 0.0
    g1 = np.zeros(n1, dtype=np.float64)
    g0 = np.zeros(n0, dtype=np.float64)
    for i in range(n1):
        si = s1[i]
        acc1 = 0.0
        for j in range(n0):
            d = si - s0[j]
            if d >= 0.0:
                ed = np.exp(-d)
                loss += np.log1p(ed)
                p = ed / (1.0 + ed)
            else:
                ed = np.exp(d)
                loss += -d + np.log1p(ed)
                p = 1.0 / (1.0 + ed)
            acc1 -= p
            g0[j] += p
        g1[i] = acc1 * inv
    for j in range(n0):
        g0[j] *= inv
    return loss * inv, g1, g0


@njit(cache=True)
def _pair_sig_kernel(s1: np.ndarray, s0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n1 = s1.shape[0]
    n0 = s0.shape[0]
    inv = 1.0 / (n1 * n0)
    auc = 0.0
    g1 = np.zeros(n1, dtype=np.float64)
    g0 = np.zeros(n0, dtype=np.float64)
    for i in range(n1):
        si = s1[i]
        acc1 = 0.0
        for j in range(n0):
            d = si - s0[j]
            if d >= 0.0:
                sig = 1.0 / (1.0 + np.exp(-d))
            else:
                ed = np.exp(d)
                sig = ed / (1.0 + ed)
            auc += sig
            w = sig * (1.0 - sig)
            acc1 -= w
            g0[j] += w
        g1[i] = acc1 * inv
    for j in range(n0):
        g0[j] *= inv
    return 1.0 - auc * inv, g1, g0


def _pairwise_logistic_loss_and_grad(
    scores: np.ndarray, y: np.ndarray, chunk_size: int = 1024
) -> tuple[float, np.ndarray]:
    """Exact pairwise logistic AUC loss and gradient w.r.t. scores (Numba-accelerated, O(n1+n0) memory)."""
    y_b = y > 0.5
    idx1 = np.nonzero(y_b)[0]
    idx0 = np.nonzero(~y_b)[0]
    loss, g1, g0 = _pair_log_kernel(scores[idx1], scores[idx0])
    grad = np.empty_like(scores)
    grad[idx1] = g1
    grad[idx0] = g0
    return loss, grad


def _pairwise_sigmoid_auc_loss_and_grad(
    scores: np.ndarray, y: np.ndarray, chunk_size: int = 1024
) -> tuple[float, np.ndarray]:
    """Direct sigmoid-smoothed ROC-AUC loss (Ma & Huang 2005 SMRC): 1 - mean(sigmoid(s_i - s_j))."""
    y_b = y > 0.5
    idx1 = np.nonzero(y_b)[0]
    idx0 = np.nonzero(~y_b)[0]
    loss, g1, g0 = _pair_sig_kernel(scores[idx1], scores[idx0])
    grad = np.empty_like(scores)
    grad[idx1] = g1
    grad[idx0] = g0
    return loss, grad


def _pairwise_probit_auc_loss_and_grad(
    scores: np.ndarray, y: np.ndarray, sigma: float = 1.0, chunk_size: int = 1024
) -> tuple[float, np.ndarray]:
    """Exact expectation of Berthet-Blondel Perturbed-Rank AUC: 1 - mean(Phi((s_i - s_j)/(sqrt(2)*sigma)))."""
    y_b = y > 0.5
    idx1 = np.nonzero(y_b)[0]
    idx0 = np.nonzero(~y_b)[0]
    n1 = idx1.shape[0]
    n0 = idx0.shape[0]
    inv_pairs = 1.0 / (n1 * n0)
    scale = 1.0 / (np.sqrt(2.0) * sigma)
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    s1 = scores[idx1]
    s0 = scores[idx0]

    auc_sum = 0.0
    g1 = np.empty(n1, dtype=np.float64)
    g0 = np.zeros(n0, dtype=np.float64)

    for start in range(0, n1, chunk_size):
        end = min(start + chunk_size, n1)
        z = (s1[start:end, None] - s0[None, :]) * scale
        auc_sum += float(np.sum(ndtr(z)))
        pdf = inv_sqrt_2pi * np.exp(-0.5 * z * z) * scale
        g1[start:end] = -np.sum(pdf, axis=1) * inv_pairs
        g0 += np.sum(pdf, axis=0) * inv_pairs

    grad = np.empty_like(scores)
    grad[idx1] = g1
    grad[idx0] = g0
    return 1.0 - auc_sum * inv_pairs, grad


def _fit_pairwise_squared_std(Xs: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form solution to (1/(n1*n0)) sum (1 - w^T(x_i - x_j))^2 + alpha * ||w||^2.

    Note: penalty is alpha * ||w||^2 (so gradient is 2 * alpha * w, matching 0.5 * alpha_eff ||w||^2
    with alpha_eff = 2 * alpha). We standardize to (alpha/2)*||w||^2 here so:
        L(w) = w^T (Sigma_1 + Sigma_0) w + (w^T (mu_1 - mu_0) - 1)^2 + 0.5 * alpha * ||w||^2
        grad = 2 * [(Sigma_1 + Sigma_0 + 0.25 * alpha * I) w + (a^T w - 1) a] = 0
    """
    y_b = y > 0.5
    X1 = Xs[y_b]
    X0 = Xs[~y_b]
    mu1 = np.mean(X1, axis=0)
    mu0 = np.mean(X0, axis=0)
    diff = mu1 - mu0

    X1c = X1 - mu1
    X0c = X0 - mu0
    n1 = X1.shape[0]
    n0 = X0.shape[0]
    d = Xs.shape[1]

    S = (X1c.T @ X1c) / n1 + (X0c.T @ X0c) / n0
    S[np.diag_indices(d)] += max(0.5 * alpha, 1e-10)
    v = np.linalg.solve(S, diff)
    denom = 1.0 + float(np.dot(diff, v))
    return v / denom


def _fit_ridge_brier_std(
    Xs: np.ndarray, y: np.ndarray, alpha: float, balanced: bool = False
) -> tuple[np.ndarray, float]:
    """Closed-form weighted linear Brier score: min sum w_i (y_i - (x_i^T w + b))^2 + (alpha/2) ||w||^2."""
    n, d = Xs.shape
    if balanced:
        y_b = y > 0.5
        n1 = float(np.sum(y_b))
        n0 = float(n) - n1
        sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
    else:
        sw = np.full(n, 1.0 / n, dtype=np.float64)

    x_mean = sw @ Xs
    y_mean = float(sw @ y)
    Xc = Xs - x_mean
    yc = y - y_mean

    A = (Xc.T * sw) @ Xc
    A[np.diag_indices(d)] += max(0.5 * alpha, 1e-10)
    rhs = (Xc.T * sw) @ yc
    w = np.linalg.solve(A, rhs)
    b = y_mean - float(np.dot(x_mean, w))
    return w, b


def _univariate_logloss_obj(
    params: np.ndarray, Xs: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float
) -> tuple[float, np.ndarray]:
    w = params[:-1]
    b = params[-1]
    z = Xs @ w + b
    # loss = sum sw_i * (log(1 + exp(z_i)) - y_i * z_i) + 0.5 * alpha * ||w||^2
    loss = float(np.dot(sw, np.logaddexp(0.0, z) - y * z)) + 0.5 * alpha * float(np.dot(w, w))
    p = expit(z)
    r = sw * (p - y)
    gw = Xs.T @ r + alpha * w
    gb = float(np.sum(r))
    grad = np.empty_like(params)
    grad[:-1] = gw
    grad[-1] = gb
    return loss, grad


def _univariate_brier_sig_obj(
    params: np.ndarray, Xs: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float
) -> tuple[float, np.ndarray]:
    w = params[:-1]
    b = params[-1]
    z = Xs @ w + b
    p = expit(z)
    err = p - y
    loss = float(np.dot(sw, err * err)) + 0.5 * alpha * float(np.dot(w, w))
    r = 2.0 * sw * err * p * (1.0 - p)
    gw = Xs.T @ r + alpha * w
    gb = float(np.sum(r))
    grad = np.empty_like(params)
    grad[:-1] = gw
    grad[-1] = gb
    return loss, grad


@dataclass
class LinearModelFit:
    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray
    method: str
    alpha: float
    nit: int = 0

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean) / self.std
        return Xs @ self.w + self.b

    def predict_proba_sigmoid(self, X: np.ndarray) -> np.ndarray:
        return expit(self.decision_function(X))


def _lbfgs_solve(
    obj_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    maxiter: int = 200,
    gtol: float = 1e-7,
) -> tuple[np.ndarray, float, int]:
    res = minimize(
        obj_fn,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": gtol},
    )
    return res.x, float(res.fun), int(res.nit)


ALL_METHODS = (
    "logreg",
    "logreg_bal",
    "brier_sig",
    "brier_sig_bal",
    "brier_lin",
    "pair_sq",
    "pair_sqhinge",
    "pair_log",
    "fy_rank",
    "softrank_l2",
    "softrank_kl",
    "smooth_auc",
)

CORE_METHODS = (
    "logreg",
    "logreg_bal",
    "brier_sig",
    "brier_sig_bal",
    "brier_lin",
    "pair_sq",
    "pair_sqhinge",
    "pair_log",
    "fy_rank",
    "softrank_l2",
    "softrank_kl",
    "smooth_auc",
)


def _rank_meandiff_direction(Xs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Outlier-immune initial direction from feature-wise rank differences between classes."""
    n, d = Xs.shape
    y_b = y > 0.5
    w = np.empty(d, dtype=np.float64)
    for j in range(d):
        order = np.argsort(Xs[:, j])
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.linspace(-1.0, 1.0, n)
        w[j] = float(np.mean(ranks[y_b]) - np.mean(ranks[~y_b]))
    nrm = np.linalg.norm(w)
    return w / nrm if nrm > 1e-12 else np.zeros(d, dtype=np.float64)


def fit_linear_method(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    alpha: float = 1e-2,
    warm_w: np.ndarray | None = None,
    warm_b: float = 0.0,
    maxiter: int = 200,
    extra_inits: list[np.ndarray] | None = None,
) -> LinearModelFit:
    """Fit a single linear model with L2 regularization strength alpha."""
    Xs, mean, std = _standardize_fit(np.asarray(X, dtype=np.float64))
    y_f = np.asarray(y, dtype=np.float64)
    n, d = Xs.shape

    if method == "brier_lin":
        w, b = _fit_ridge_brier_std(Xs, y_f, alpha=alpha, balanced=False)
        return LinearModelFit(w=w, b=b, mean=mean, std=std, method=method, alpha=alpha)

    if method == "pair_sq":
        w = _fit_pairwise_squared_std(Xs, y_f, alpha=alpha)
        return LinearModelFit(w=w, b=0.0, mean=mean, std=std, method=method, alpha=alpha)

    if method in ("logreg", "logreg_bal"):
        if method == "logreg_bal":
            y_b = y_f > 0.5
            n1 = float(np.sum(y_b))
            n0 = float(n) - n1
            sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        else:
            sw = np.full(n, 1.0 / n, dtype=np.float64)
        p0 = np.zeros(d + 1, dtype=np.float64)
        if warm_w is not None:
            p0[:-1] = warm_w
            p0[-1] = warm_b
        else:
            p_bar = float(np.clip(np.dot(sw, y_f), 1e-5, 1.0 - 1e-5))
            p0[-1] = np.log(p_bar / (1.0 - p_bar))
        sol, _, nit = _lbfgs_solve(
            lambda p: _univariate_logloss_obj(p, Xs, y_f, sw, alpha), p0, maxiter=maxiter
        )
        return LinearModelFit(
            w=sol[:-1], b=float(sol[-1]), mean=mean, std=std, method=method, alpha=alpha, nit=nit
        )

    if method in ("brier_sig", "brier_sig_bal"):
        if method == "brier_sig_bal":
            y_b = y_f > 0.5
            n1 = float(np.sum(y_b))
            n0 = float(n) - n1
            sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        else:
            sw = np.full(n, 1.0 / n, dtype=np.float64)

        obj = lambda p: _univariate_brier_sig_obj(p, Xs, y_f, sw, alpha)
        inits = []
        if warm_w is not None:
            p0 = np.empty(d + 1, dtype=np.float64)
            p0[:-1] = warm_w
            p0[-1] = warm_b
            inits.append(p0)
        if extra_inits:
            p_bar = float(np.clip(np.dot(sw, y_f), 1e-5, 1.0 - 1e-5))
            b0 = float(np.log(p_bar / (1.0 - p_bar)))
            for ei in extra_inits:
                p_e = np.empty(d + 1, dtype=np.float64)
                p_e[:-1] = ei
                p_e[-1] = b0
                inits.append(p_e)
        if not inits:
            # Warm-start from logreg at same alpha + zero init to avoid bad non-convex local minima
            p_bar = float(np.clip(np.dot(sw, y_f), 1e-5, 1.0 - 1e-5))
            p_zero = np.zeros(d + 1, dtype=np.float64)
            p_zero[-1] = np.log(p_bar / (1.0 - p_bar))
            sol_lr, _, _ = _lbfgs_solve(
                lambda p: _univariate_logloss_obj(p, Xs, y_f, sw, alpha), p_zero, maxiter=100
            )
            inits.append(sol_lr)
            inits.append(p_zero)

        best_sol, best_val, best_nit = None, np.inf, 0
        for p0 in inits:
            sol, val, nit = _lbfgs_solve(obj, p0, maxiter=maxiter)
            if val < best_val:
                best_sol, best_val, best_nit = sol, val, nit
        return LinearModelFit(
            w=best_sol[:-1],
            b=float(best_sol[-1]),
            mean=mean,
            std=std,
            method=method,
            alpha=alpha,
            nit=best_nit,
        )

    # Ranking methods (no intercept needed)
    def _wrap_score_loss(
        score_loss_fn: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]
    ) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
        def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
            scores = Xs @ w
            loss, g_scores = score_loss_fn(scores, y_f)
            total_loss = loss + 0.5 * alpha * float(np.dot(w, w))
            grad_w = Xs.T @ g_scores + alpha * w
            return total_loss, grad_w

        return obj

    if method == "pair_sqhinge":
        w0 = np.zeros(d, dtype=np.float64) if warm_w is None else warm_w.copy()
        sol, _, nit = _lbfgs_solve(_wrap_score_loss(_pairwise_sqhinge_loss_and_grad), w0, maxiter=maxiter)
        return LinearModelFit(w=sol, b=0.0, mean=mean, std=std, method=method, alpha=alpha, nit=nit)

    if method == "pair_log":
        w0 = np.zeros(d, dtype=np.float64) if warm_w is None else warm_w.copy()
        sol, _, nit = _lbfgs_solve(_wrap_score_loss(_pairwise_logistic_loss_and_grad), w0, maxiter=maxiter)
        return LinearModelFit(w=sol, b=0.0, mean=mean, std=std, method=method, alpha=alpha, nit=nit)

    if method == "fy_rank":
        w0 = np.zeros(d, dtype=np.float64) if warm_w is None else warm_w.copy()
        sol, _, nit = _lbfgs_solve(
            _wrap_score_loss(lambda s, yy: fy_permutahedron_loss_and_grad(s, yy, eps=1.0)),
            w0,
            maxiter=maxiter,
        )
        return LinearModelFit(w=sol, b=0.0, mean=mean, std=std, method=method, alpha=alpha, nit=nit)

    if method in ("softrank_l2", "softrank_kl", "smooth_auc", "probit_auc"):
        if method == "softrank_l2":
            score_fn = lambda s, yy: softrank_auc_loss_and_grad(s, yy, eps=1.0, regularization="l2")
        elif method == "softrank_kl":
            score_fn = lambda s, yy: softrank_auc_loss_and_grad(s, yy, eps=1.0, regularization="kl")
        elif method == "smooth_auc":
            score_fn = _pairwise_sigmoid_auc_loss_and_grad
        else:
            score_fn = lambda s, yy: _pairwise_probit_auc_loss_and_grad(s, yy, sigma=1.0)

        obj = _wrap_score_loss(score_fn)
        inits: list[np.ndarray] = []
        if warm_w is not None:
            inits.append(warm_w.copy())
        if extra_inits:
            for ei in extra_inits:
                inits.append(ei.copy())
        if not inits:
            # Default: start from mean-difference direction and closed-form pair_sq
            w_sq = _fit_pairwise_squared_std(Xs, y_f, alpha=max(alpha, 1e-2))
            inits.append(w_sq)
            inits.append(np.zeros(d, dtype=np.float64))

        best_sol, best_val, best_nit = None, np.inf, 0
        for w0 in inits:
            sol, val, nit = _lbfgs_solve(obj, w0, maxiter=maxiter)
            if val < best_val:
                best_sol, best_val, best_nit = sol, val, nit
        return LinearModelFit(
            w=best_sol, b=0.0, mean=mean, std=std, method=method, alpha=alpha, nit=best_nit
        )

    raise ValueError(f"Unknown method: {method}")


def fit_regularization_path(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    alphas: np.ndarray,
    maxiter: int = 200,
) -> list[LinearModelFit]:
    """Fit method along a descending path of alphas with warm-starting / homotopy continuation.

    For non-convex direct AUC methods (softrank_l2, softrank_kl, smooth_auc, brier_sig),
    descending continuation acts as automatic coarse-to-fine smoothing, supplemented with
    a convex baseline warm-start so we reliably reach high-quality optima.
    """
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    Xs, mean, std = _standardize_fit(np.asarray(X, dtype=np.float64))
    y_f = np.asarray(y, dtype=np.float64)

    # Compute fast convex + robust reference directions for multi-start on non-convex losses
    ref_inits: list[np.ndarray] | None = None
    if method in ("softrank_l2", "softrank_kl", "smooth_auc", "probit_auc", "brier_sig", "brier_sig_bal"):
        w_sq = _fit_pairwise_squared_std(Xs, y_f, alpha=1e-1)
        w_sh, _, _ = _lbfgs_solve(
            lambda w: (
                lambda res: (
                    res[0] + 0.5 * 1e-2 * float(np.dot(w, w)),
                    Xs.T @ res[1] + 1e-2 * w,
                )
            )(_pairwise_sqhinge_loss_and_grad(Xs @ w, y_f)),
            np.zeros(Xs.shape[1], dtype=np.float64),
            maxiter=100,
        )
        w_rank = _rank_meandiff_direction(Xs, y_f)
        ref_inits = []
        for w_ref in (w_sq, w_sh, w_rank):
            nrm = np.linalg.norm(w_ref)
            if nrm > 1e-12:
                ref_inits.append(w_ref / nrm)

    fits: list[LinearModelFit] = []
    warm_w: np.ndarray | None = None
    warm_b: float = 0.0

    for a in alphas_desc:
        extra = None
        if ref_inits is not None:
            if method in ("softrank_l2", "softrank_kl"):
                # Keep initial scale in the active PAV gradient regime (avoid singleton-block plateau)
                cur_norm = float(np.linalg.norm(warm_w)) if warm_w is not None else 0.5
                target_scale = float(np.clip(cur_norm, 0.3, 1.5))
            else:
                target_scale = max(1.0, float(np.linalg.norm(warm_w)) if warm_w is not None else 1.0)
            extra = [r * target_scale for r in ref_inits]
        fit = fit_linear_method(
            X,
            y,
            method=method,
            alpha=float(a),
            warm_w=warm_w,
            warm_b=warm_b,
            maxiter=maxiter,
            extra_inits=extra,
        )
        fits.append(fit)
        warm_w = fit.w
        warm_b = fit.b

    return fits


def fit_perturbed_rank_sgd(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1e-2,
    sigma: float = 1.0,
    n_samples: int = 64,
    n_steps: int = 200,
    lr: float = 0.5,
    seed: int = 0,
) -> LinearModelFit:
    """Stochastic Adam optimizer for Berthet-Blondel Perturbed-Rank AUC (O(M n log n) per step)."""
    Xs, mean, std = _standardize_fit(np.asarray(X, dtype=np.float64))
    y_f = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Warm-start from fast closed-form pair_sq normalized to unit norm
    w = _fit_pairwise_squared_std(Xs, y_f, alpha=max(alpha, 1e-1))
    nrm = np.linalg.norm(w)
    if nrm > 1e-12:
        w = w / nrm

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    for t in range(1, n_steps + 1):
        scores = Xs @ w
        _, g_scores = perturbed_rank_auc_grad_mc(
            scores, y_f, sigma=sigma, n_samples=n_samples, rng=rng
        )
        g = Xs.T @ g_scores + alpha * w
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps_adam)

    return LinearModelFit(w=w, b=0.0, mean=mean, std=std, method="perturbed_auc", alpha=alpha, nit=n_steps)
