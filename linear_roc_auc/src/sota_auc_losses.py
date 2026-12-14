"""State-of-the-art direct ROC-AUC, Partial-AUC, Weakly-Supervised AUC, and imbalanced
deep learning objectives from the literature (Iteration 17):

  1. aucm_sig   : LibAUC Margin Loss on sigmoid probabilities (Yuan et al., ICCV 2021)
  2. aucm_lin   : AUC Margin Loss on raw linear scores (Yuan et al., ICCV 2021)
  3. rpauc      : Two-way Reversed Partial AUC / WSAUC (Xie, Liu, He, Li, Zhou, TPAMI 2024)
  4. pauc_top   : One-way Partial AUC focusing on top-FPR negatives (Zhu et al., ICML 2022)
  5. top_push   : Smooth O(n) TopPush / Infinity-Push (Li, Jin, Zhou, NeurIPS 2014)
  6. focal_bal  : Class-balanced Focal Loss, gamma=2.0 (Lin et al., ICCV 2017)

Also provides exact linear L-BFGS fitting (`fit_sota_linear`) and partial ROC-AUC metric
(`partial_auc_fpr`) for evaluating low-FPR screening regimes.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score

from .models import LinearModelFit, _fit_pairwise_squared_std, _pair_log_kernel, _standardize_fit

SOTA_OBJECTIVES = (
    "aucm_sig",
    "aucm_lin",
    "rpauc",
    "pauc_top",
    "top_push",
    "focal_bal",
)


def partial_auc_fpr(scores: np.ndarray, y: np.ndarray, max_fpr: float = 0.10) -> float:
    """Normalized McClish partial ROC-AUC in [0.5, 1.0] for FPR in [0, max_fpr]."""
    y_b = np.asarray(y, dtype=np.float64) > 0.5
    if np.all(y_b) or not np.any(y_b):
        return 0.5
    return float(roc_auc_score(y_b.astype(int), np.asarray(scores, dtype=np.float64), max_fpr=max_fpr))


def sota_score_loss_and_grad(
    scores: np.ndarray,
    y: np.ndarray,
    objective: str,
    margin: float = 1.0,
    trim_frac: float = 0.15,
    top_fpr: float = 0.20,
    top_push_tau: float = 2.0,
    focal_gamma: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Compute scalar loss and exact analytical gradient dL/d(scores) for SOTA objectives."""
    s = np.asarray(scores, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    y_b = y_f > 0.5
    n = s.shape[0]
    n1 = int(np.sum(y_b))
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0.0, np.zeros(n, dtype=np.float64)

    if objective == "aucm_sig":
        # LibAUC Margin Loss on probabilities p = sigmoid(s):
        # Var(p1) + Var(p0) + max(0, m - (mean(p1) - mean(p0)))^2
        p = expit(s)
        p1 = p[y_b]
        p0 = p[~y_b]
        a = float(np.mean(p1))
        b = float(np.mean(p0))
        v1 = float(np.mean((p1 - a) ** 2))
        v0 = float(np.mean((p0 - b) ** 2))
        gap = max(0.0, margin - (a - b))
        loss = v1 + v0 + gap * gap

        gp = np.empty(n, dtype=np.float64)
        gp[y_b] = (2.0 / n1) * ((p1 - a) - gap)
        gp[~y_b] = (2.0 / n0) * ((p0 - b) + gap)
        g = gp * p * (1.0 - p)
        return float(loss), g

    if objective == "aucm_lin":
        # AUC Margin Loss directly on raw scores s (turns off margin penalty on easy batches)
        s1 = s[y_b]
        s0 = s[~y_b]
        a = float(np.mean(s1))
        b = float(np.mean(s0))
        v1 = float(np.mean((s1 - a) ** 2))
        v0 = float(np.mean((s0 - b) ** 2))
        gap = max(0.0, margin - (a - b))
        loss = v1 + v0 + gap * gap

        g = np.empty(n, dtype=np.float64)
        g[y_b] = (2.0 / n1) * ((s1 - a) - gap)
        g[~y_b] = (2.0 / n0) * ((s0 - b) + gap)
        return float(loss), g

    if objective == "rpauc":
        # Xie et al. (TPAMI 2024): Reversed Partial AUC (WSAUC)
        # Retain top (1 - trim_frac) positives and bottom (1 - trim_frac) negatives
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        k1 = max(1, int(np.ceil((1.0 - trim_frac) * n1)))
        k0 = max(1, int(np.ceil((1.0 - trim_frac) * n0)))
        ord1 = np.argsort(s[idx1])[n1 - k1 :]  # top k1 positives
        ord0 = np.argsort(s[idx0])[:k0]  # bottom k0 negatives
        sel1 = idx1[ord1]
        sel0 = idx0[ord0]
        loss, g1, g0 = _pair_log_kernel(s[sel1], s[sel0])
        g = np.zeros(n, dtype=np.float64)
        g[sel1] = g1
        g[sel0] = g0
        return float(loss), g

    if objective == "pauc_top":
        # One-way Partial AUC focusing on the top `top_fpr` highest-scoring negatives
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        k0 = max(1, int(np.ceil(top_fpr * n0)))
        ord0 = np.argsort(s[idx0])[n0 - k0 :]  # top k0 hardest negatives
        sel0 = idx0[ord0]
        loss, g1, g0 = _pair_log_kernel(s[idx1], s[sel0])
        g = np.zeros(n, dtype=np.float64)
        g[idx1] = g1
        g[sel0] = g0
        return float(loss), g

    if objective == "top_push":
        # Smooth O(n) TopPush: compare every positive against LogSumExp soft-max negative
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        s1 = s[idx1]
        s0 = s[idx0]
        tau = float(top_push_tau)
        lse = float(logsumexp(tau * s0))
        m0 = (lse - np.log(n0)) / tau
        # Softmax weights over negatives: d(m0)/d(s0_j) = softmax(tau * s0)_j
        w0 = np.exp(tau * s0 - lse)

        d = s1 - m0
        # log(1 + exp(-d)) = logaddexp(0, -d)
        loss = float(np.mean(np.logaddexp(0.0, -d)))
        sig_neg_d = expit(-d)  # d/d(d) log(1 + exp(-d)) = -sigmoid(-d)
        g = np.zeros(n, dtype=np.float64)
        g[idx1] = -sig_neg_d / n1
        g[idx0] = float(np.mean(sig_neg_d)) * w0
        return loss, g

    if objective == "focal_bal":
        # Class-balanced Focal Loss (Lin et al., ICCV 2017): -sw * (1 - p_t)^gamma * log(p_t)
        sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        p = expit(s)
        # Stable log(p) = -logaddexp(0, -s), log(1-p) = -logaddexp(0, s)
        log_p = -np.logaddexp(0.0, -s)
        log_1mp = -np.logaddexp(0.0, s)
        p_t = np.where(y_b, p, 1.0 - p)
        log_pt = np.where(y_b, log_p, log_1mp)
        one_m_pt = np.clip(1.0 - p_t, 0.0, 1.0)
        gam = float(focal_gamma)
        mod = one_m_pt**gam
        loss = float(-np.dot(sw, mod * log_pt))

        # Exact derivative d/ds [-(1-p_t)^gam * log(p_t)]:
        # y=1: (1-p)^gam * (gam * p * log(p) - (1-p))
        # y=0: p^gam * (p - gam * (1-p) * log(1-p))
        g_pos = mod * (gam * p * log_p - (1.0 - p))
        g_neg = mod * (p - gam * (1.0 - p) * log_1mp)
        g = sw * np.where(y_b, g_pos, g_neg)
        return loss, g

    raise ValueError(f"Unknown SOTA objective: {objective}")


def fit_sota_linear(
    X: np.ndarray,
    y: np.ndarray,
    objective: str,
    alpha: float = 1e-2,
    maxiter: int = 180,
    warm_w: np.ndarray | None = None,
    warm_b: float = 0.0,
) -> LinearModelFit:
    """Fit a linear model under one of the SOTA objectives with L2 penalty alpha."""
    Xs, mean, std = _standardize_fit(np.asarray(X, dtype=np.float64))
    y_f = np.asarray(y, dtype=np.float64)
    n, d = Xs.shape
    needs_bias = objective in ("aucm_sig", "focal_bal")

    if needs_bias:
        def obj_b(p: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = p[:-1], float(p[-1])
            s = Xs @ w + b
            loss, gs = sota_score_loss_and_grad(s, y_f, objective)
            tot = loss + 0.5 * alpha * float(np.dot(w, w))
            g = np.empty_like(p)
            g[:-1] = Xs.T @ gs + alpha * w
            g[-1] = float(np.sum(gs))
            return tot, g

        inits = []
        if warm_w is not None:
            p0 = np.empty(d + 1, dtype=np.float64)
            p0[:-1] = warm_w
            p0[-1] = warm_b
            inits.append(p0)
        else:
            p_sq = np.zeros(d + 1, dtype=np.float64)
            p_sq[:-1] = _fit_pairwise_squared_std(Xs, y_f, alpha=max(alpha, 1e-2))
            inits.append(p_sq)
            inits.append(np.zeros(d + 1, dtype=np.float64))

        best_x, best_f, best_nit = None, np.inf, 0
        for p0 in inits:
            res = minimize(obj_b, p0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-10})
            if float(res.fun) < best_f:
                best_x, best_f, best_nit = res.x.copy(), float(res.fun), int(res.nit)
        return LinearModelFit(
            w=best_x[:-1], b=float(best_x[-1]), mean=mean, std=std, method=objective, alpha=alpha, nit=best_nit
        )

    def obj_w(w: np.ndarray) -> tuple[float, np.ndarray]:
        s = Xs @ w
        loss, gs = sota_score_loss_and_grad(s, y_f, objective)
        tot = loss + 0.5 * alpha * float(np.dot(w, w))
        return tot, Xs.T @ gs + alpha * w

    inits_w = []
    if warm_w is not None:
        inits_w.append(warm_w.copy())
    else:
        inits_w.append(_fit_pairwise_squared_std(Xs, y_f, alpha=max(alpha, 1e-2)))
        inits_w.append(np.zeros(d, dtype=np.float64))

    best_x, best_f, best_nit = None, np.inf, 0
    for w0 in inits_w:
        res = minimize(obj_w, w0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-10})
        if float(res.fun) < best_f:
            best_x, best_f, best_nit = res.x.copy(), float(res.fun), int(res.nit)
    return LinearModelFit(
        w=best_x, b=0.0, mean=mean, std=std, method=objective, alpha=alpha, nit=best_nit
    )


def fit_sota_linear_path(
    X: np.ndarray, y: np.ndarray, objective: str, alphas: np.ndarray, maxiter: int = 160
) -> list[LinearModelFit]:
    """Warm-started descending alpha path for SOTA objectives."""
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    fits: list[LinearModelFit] = []
    w_prev: np.ndarray | None = None
    b_prev: float = 0.0
    for a in alphas_desc:
        f = fit_sota_linear(
            X, y, objective=objective, alpha=float(a), maxiter=maxiter, warm_w=w_prev, warm_b=b_prev
        )
        fits.append(f)
        w_prev = f.w.copy()
        b_prev = f.b
    return fits
