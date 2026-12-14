"""Fast O(n log n) differentiable ranking operators following Mathieu Blondel et al.

Implements:
- L2-regularized and KL-regularized soft_rank via projection onto the permutahedron
  reduced to Pool Adjacent Violators (PAV) isotonic regression (Blondel et al., ICML 2020).
- Exact O(n) vector-Jacobian product (VJP) for SoftRank.
- Convex Fenchel-Young loss on the rank permutahedron (Blondel 2019; Blondel et al. 2020).
- Perturbed-Rank AUC estimator via Gaussian perturbations (Berthet, Blondel et al., NeurIPS 2020).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _isotonic_l2_descending(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve min_{v_0 >= v_1 >= ... >= v_{n-1}} 0.5 * ||v - y||_2^2 in O(n) via PAV.

    Returns
    -------
    sol : ndarray of shape (n,)
        Optimal non-increasing vector v.
    starts : ndarray of shape (n_blocks,)
        Inclusive start index of each constant block.
    ends : ndarray of shape (n_blocks,)
        Exclusive end index of each constant block.
    """
    n = y.shape[0]
    sums = np.empty(n, dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    starts = np.empty(n, dtype=np.int64)
    ends = np.empty(n, dtype=np.int64)

    top = 0
    for i in range(n):
        sums[top] = y[i]
        counts[top] = 1
        starts[top] = i
        ends[top] = i + 1
        top += 1
        while top >= 2 and sums[top - 2] * counts[top - 1] < sums[top - 1] * counts[top - 2]:
            sums[top - 2] += sums[top - 1]
            counts[top - 2] += counts[top - 1]
            ends[top - 2] = ends[top - 1]
            top -= 1

    sol = np.empty(n, dtype=np.float64)
    for b in range(top):
        mean = sums[b] / counts[b]
        for j in range(starts[b], ends[b]):
            sol[j] = mean

    return sol, starts[:top], ends[:top]


@njit(cache=True)
def _logsumexp_pair(a: float, b: float) -> float:
    if a >= b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


@njit(cache=True)
def _isotonic_kl_descending(
    s: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve KL isotonic regression for Blondel et al. (2020) Proposition 3 (Psi = E).

    Minimizes sum_i exp(s_i - v_i) - w_i * (s_i - v_i) ... equivalently solves
    v_i = log(sum_{j in B} exp(s_j)) - log(sum_{j in B} exp(w_j)) on each block B,
    enforcing v_0 >= v_1 >= ... >= v_{n-1}.
    """
    n = s.shape[0]
    lse_s = np.empty(n, dtype=np.float64)
    lse_w = np.empty(n, dtype=np.float64)
    starts = np.empty(n, dtype=np.int64)
    ends = np.empty(n, dtype=np.int64)

    top = 0
    for i in range(n):
        lse_s[top] = s[i]
        lse_w[top] = w[i]
        starts[top] = i
        ends[top] = i + 1
        top += 1
        while top >= 2 and (lse_s[top - 2] - lse_w[top - 2]) < (lse_s[top - 1] - lse_w[top - 1]):
            lse_s[top - 2] = _logsumexp_pair(lse_s[top - 2], lse_s[top - 1])
            lse_w[top - 2] = _logsumexp_pair(lse_w[top - 2], lse_w[top - 1])
            ends[top - 2] = ends[top - 1]
            top -= 1

    sol = np.empty(n, dtype=np.float64)
    for b in range(top):
        val = lse_s[b] - lse_w[b]
        for j in range(starts[b], ends[b]):
            sol[j] = val

    return sol, starts[:top], ends[:top]


@njit(cache=True)
def _vjp_l2_blocks(
    u_sorted: np.ndarray, starts: np.ndarray, ends: np.ndarray, scale: float
) -> np.ndarray:
    """Compute VJP of P_{l2}(z, w) = z - v(z_sigma - w) w.r.t. z in sorted order."""
    n = u_sorted.shape[0]
    out = np.empty(n, dtype=np.float64)
    for b in range(starts.shape[0]):
        st = starts[b]
        en = ends[b]
        m = en - st
        if m == 1:
            out[st] = 0.0
        else:
            acc = 0.0
            for j in range(st, en):
                acc += u_sorted[j]
            mean = acc / m
            for j in range(st, en):
                out[j] = (u_sorted[j] - mean) * scale
    return out


@njit(cache=True)
def _vjp_kl_blocks(
    u_sorted: np.ndarray,
    s_sorted: np.ndarray,
    r_sorted: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Compute VJP of r_kl(eta) = exp(P_kl(eta/eps, log(w))) in sorted order.

    Inside block B, r_j = exp(s_j - v_B) = exp(s_j) * sum_{k in B} exp(w_k) / sum_{k in B} exp(s_k).
    Thus dr_j / ds_m = r_j * (delta_{jm} - softmax_B(s)_m).
    Wait: notice softmax_B(s)_m = r_m / sum_{k in B} r_k!
    So (J^T u)_m = sum_{j in B} u_j * r_j * (delta_{jm} - r_m / sum_{k in B} r_k)
                 = r_m * (u_m - (sum_{j in B} u_j r_j) / (sum_{k in B} r_k)).
    """
    n = u_sorted.shape[0]
    out = np.empty(n, dtype=np.float64)
    for b in range(starts.shape[0]):
        st = starts[b]
        en = ends[b]
        if en - st == 1:
            out[st] = 0.0
        else:
            sum_r = 0.0
            sum_ur = 0.0
            for j in range(st, en):
                rj = r_sorted[j]
                sum_r += rj
                sum_ur += u_sorted[j] * rj
            weighted_mean = sum_ur / sum_r
            for j in range(st, en):
                out[j] = r_sorted[j] * (u_sorted[j] - weighted_mean) * scale
    return out


def soft_rank_l2_and_vjp(
    scores: np.ndarray,
    u: np.ndarray,
    eps: float = 1.0,
    normalize_ranks: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ascending L2 soft ranks r_eps(scores) and VJP J_r(scores)^T u in O(n log n).

    When normalize_ranks=True, uses target permutahedron rho = (n, n-1, ..., 1) / n
    so that the regularization parameter eps is invariant to sample size n.
    """
    scores = np.asarray(scores, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = scores.shape[0]

    # Descending order permutation
    perm = np.argsort(-scores, kind="mergesort")
    scale = 1.0 / eps
    s_sorted = scores[perm] * scale

    if normalize_ranks:
        w = np.arange(n, 0, -1, dtype=np.float64) / n
    else:
        w = np.arange(n, 0, -1, dtype=np.float64)

    v, starts, ends = _isotonic_l2_descending(s_sorted - w)
    r_sorted = s_sorted - v

    ranks = np.empty(n, dtype=np.float64)
    ranks[perm] = r_sorted

    grad_sorted = _vjp_l2_blocks(u[perm], starts, ends, scale)
    grad = np.empty(n, dtype=np.float64)
    grad[perm] = grad_sorted
    return ranks, grad


def soft_rank_kl_and_vjp(
    scores: np.ndarray,
    u: np.ndarray,
    eps: float = 1.0,
    normalize_ranks: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ascending KL soft ranks r_eps^KL(scores) and VJP J_r(scores)^T u in O(n log n)."""
    scores = np.asarray(scores, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = scores.shape[0]

    perm = np.argsort(-scores, kind="mergesort")
    scale = 1.0 / eps
    s_sorted = scores[perm] * scale

    if normalize_ranks:
        w_vals = np.arange(n, 0, -1, dtype=np.float64) / n
    else:
        w_vals = np.arange(n, 0, -1, dtype=np.float64)
    log_w = np.log(w_vals)

    v, starts, ends = _isotonic_kl_descending(s_sorted, log_w)
    r_sorted = np.exp(s_sorted - v)

    ranks = np.empty(n, dtype=np.float64)
    ranks[perm] = r_sorted

    grad_sorted = _vjp_kl_blocks(u[perm], s_sorted, r_sorted, starts, ends, scale)
    grad = np.empty(n, dtype=np.float64)
    grad[perm] = grad_sorted
    return ranks, grad


def softrank_auc_loss_and_grad(
    scores: np.ndarray,
    y: np.ndarray,
    eps: float = 1.0,
    regularization: str = "l2",
) -> tuple[float, np.ndarray]:
    """Negative soft ROC-AUC and gradient w.r.t. scores in O(n log n).

    Exact ROC-AUC identity:
        AUC(s, y) = (n / (n_1 * n_0)) * <y, r_norm(s)> - (n_1 + 1) / (2 * n_0)
    where r_norm(s) in P((n, n-1, ..., 1) / n).
    """
    n = scores.shape[0]
    y_f = np.asarray(y, dtype=np.float64)
    n1 = float(np.sum(y_f))
    n0 = float(n) - n1
    coeff = n / (n1 * n0)

    if regularization == "l2":
        ranks, vjp = soft_rank_l2_and_vjp(scores, y_f, eps=eps, normalize_ranks=True)
    elif regularization == "kl":
        ranks, vjp = soft_rank_kl_and_vjp(scores, y_f, eps=eps, normalize_ranks=True)
    else:
        raise ValueError(f"Unknown regularization: {regularization}")

    soft_auc = coeff * float(np.dot(y_f, ranks)) - (n1 + 1.0) / (2.0 * n0)
    loss = 1.0 - soft_auc
    grad = -coeff * vjp
    return loss, grad


def fy_permutahedron_loss_and_grad(
    scores: np.ndarray,
    y: np.ndarray,
    eps: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Convex Fenchel-Young loss on the normalized rank permutahedron P(rho).

    Target r_bar(y) is the tie-averaged normalized rank of binary labels y:
        r_bar_i = (n0 + (n1 + 1)/2) / n  if y_i == 1
        r_bar_i = ((n0 + 1)/2) / n       if y_i == 0

    Loss:
        L(s; y) = (1/n) * [ <s, r_eps(s) - r_bar(y)> - (eps/2) ||r_eps(s)||^2 + (eps/2) ||r_bar(y)||^2 ]
    Gradient:
        grad_s L(s; y) = (1/n) * (r_eps(s) - r_bar(y))
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    n = scores.shape[0]
    n1 = float(np.sum(y_f))
    n0 = float(n) - n1

    r_pos = (n0 + 0.5 * (n1 + 1.0)) / n
    r_neg = (0.5 * (n0 + 1.0)) / n
    r_target = np.where(y_f > 0.5, r_pos, r_neg)

    # Compute soft_rank_l2 (no need for VJP, gradient is direct via Danskin's theorem)
    perm = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[perm] / eps
    w = np.arange(n, 0, -1, dtype=np.float64) / n
    v, _, _ = _isotonic_l2_descending(s_sorted - w)
    r_sorted = s_sorted - v
    r_eps = np.empty(n, dtype=np.float64)
    r_eps[perm] = r_sorted

    diff = r_eps - r_target
    loss = (
        float(np.dot(scores, diff))
        - 0.5 * eps * float(np.dot(r_eps, r_eps))
        + 0.5 * eps * float(np.dot(r_target, r_target))
    ) / n
    grad = diff / n
    return loss, grad


def exact_auc_from_scores(scores: np.ndarray, y: np.ndarray) -> float:
    """Fast O(n log n) exact ROC-AUC with average-rank tie handling."""
    n = scores.shape[0]
    y_b = np.asarray(y, dtype=np.bool_)
    n1 = int(np.sum(y_b))
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    # Average ranks (1-based) for ties
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_b[order]]))
    return (sum_pos_ranks - 0.5 * n1 * (n1 + 1)) / (n1 * n0)


def perturbed_rank_auc_grad_mc(
    scores: np.ndarray,
    y: np.ndarray,
    sigma: float = 1.0,
    n_samples: int = 64,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """Antithetic Monte Carlo estimator of Perturbed-Rank AUC and its gradient.

    Following Berthet, Blondel et al. (NeurIPS 2020):
        F_sigma(s) = E_{Z ~ N(0, I)}[ AUC(s + sigma Z, y) ]
        grad_s F_sigma(s) = (1/sigma) E[ Z * AUC(s + sigma Z, y) ]

    In expectation, F_sigma(s) equals the exact Probit-smoothed pairwise AUC:
        (1/(n1*n0)) sum_{i in I1, j in I0} Phi((s_i - s_j) / (sqrt(2) * sigma)).
    Using antithetic pairs (Z, -Z) reduces variance substantially.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = scores.shape[0]
    y_b = np.asarray(y, dtype=np.bool_)
    n1 = int(np.sum(y_b))
    n0 = n - n1
    half = max(1, n_samples // 2)
    auc_acc = 0.0
    grad_acc = np.zeros(n, dtype=np.float64)

    for _ in range(half):
        z = rng.standard_normal(n)
        # No ties a.s. under continuous Gaussian noise -> fast argsort ranks
        s_plus = scores + sigma * z
        order_p = np.argsort(s_plus)
        pos_ranks_p = np.nonzero(y_b[order_p])[0] + 1.0
        auc_p = (float(np.sum(pos_ranks_p)) - 0.5 * n1 * (n1 + 1)) / (n1 * n0)

        s_minus = scores - sigma * z
        order_m = np.argsort(s_minus)
        pos_ranks_m = np.nonzero(y_b[order_m])[0] + 1.0
        auc_m = (float(np.sum(pos_ranks_m)) - 0.5 * n1 * (n1 + 1)) / (n1 * n0)

        auc_acc += 0.5 * (auc_p + auc_m)
        grad_acc += 0.5 * (auc_p - auc_m) * z / sigma

    return 1.0 - auc_acc / half, -grad_acc / half
