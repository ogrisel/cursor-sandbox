"""Histogram-based Gradient Boosting with custom direct ROC-AUC and proper scoring objectives.

Built directly on scikit-learn's internal `_BinMapper` and `TreeGrower` so every objective
shares the exact same histogram binning, split finding, L2 leaf regularization, and tree
structure as `HistGradientBoostingClassifier`.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.special import expit
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.ensemble._hist_gradient_boosting.common import G_H_DTYPE
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower

from .soft_rank import softrank_auc_loss_and_grad


def _pair_sqhinge_grad_hess(scores: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n log n) gradient and exact diagonal Hessian for pairwise squared-hinge AUC."""
    pos_idx = np.flatnonzero(y > 0.5)
    neg_idx = np.flatnonzero(y <= 0.5)
    n1 = len(pos_idx)
    n0 = len(neg_idx)
    if n1 == 0 or n0 == 0:
        return np.zeros_like(scores), np.ones_like(scores)

    inv_pairs = 1.0 / (n1 * n0)
    s1 = scores[pos_idx]
    s0 = scores[neg_idx]

    # Sort negatives ascending
    order0 = np.argsort(s0, kind="mergesort")
    s0_s = s0[order0]
    cs0 = np.concatenate(([0.0], np.cumsum(s0_s)))

    # For each positive i, violating negatives satisfy s0_j > s1_i - 1
    k0 = np.searchsorted(s0_s, s1 - 1.0, side="right")
    cnt1 = (n0 - k0).astype(np.float64)
    sum_s0_viol = cs0[n0] - cs0[k0]
    g1 = (-2.0 * inv_pairs) * (cnt1 * (1.0 - s1) + sum_s0_viol)
    h1 = (2.0 * inv_pairs) * cnt1

    # Sort positives ascending
    order1 = np.argsort(s1, kind="mergesort")
    s1_s = s1[order1]
    cs1 = np.concatenate(([0.0], np.cumsum(s1_s)))

    # For each negative j, violating positives satisfy s1_i < s0_j + 1
    k1 = np.searchsorted(s1_s, s0 + 1.0, side="left")
    cnt0 = k1.astype(np.float64)
    sum_s1_viol = cs1[k1]
    g0 = (2.0 * inv_pairs) * (cnt0 * (1.0 + s0) - sum_s1_viol)
    h0 = (2.0 * inv_pairs) * cnt0

    g = np.empty_like(scores)
    h = np.empty_like(scores)
    g[pos_idx] = g1
    g[neg_idx] = g0
    h[pos_idx] = h1
    h[neg_idx] = h0
    # Scale by n so per-sample hessian magnitude matches univariate losses O(1)
    n = len(scores)
    return g * n, np.maximum(h * n, 1e-4)


@njit(cache=True)
def _pair_log_gh_kernel(s1: np.ndarray, s0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n1 = s1.shape[0]
    n0 = s0.shape[0]
    g1 = np.zeros(n1, dtype=np.float64)
    g0 = np.zeros(n0, dtype=np.float64)
    h1 = np.zeros(n1, dtype=np.float64)
    h0 = np.zeros(n0, dtype=np.float64)
    inv_pairs = 1.0 / (n1 * n0)

    for i in range(n1):
        si = s1[i]
        gi = 0.0
        hi = 0.0
        for j in range(n0):
            d = si - s0[j]
            if d >= 0.0:
                e = np.exp(-d)
                p_err = e / (1.0 + e)
            else:
                e = np.exp(d)
                p_err = 1.0 / (1.0 + e)
            w = p_err * (1.0 - p_err)
            gi -= p_err
            g0[j] += p_err
            hi += w
            h0[j] += w
        g1[i] = gi * inv_pairs
        h1[i] = hi * inv_pairs
    for j in range(n0):
        g0[j] *= inv_pairs
        h0[j] *= inv_pairs
    return g1, g0, h1, h0


@njit(cache=True)
def _pair_sig_gh_kernel(
    s1: np.ndarray, s0: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n1 = s1.shape[0]
    n0 = s0.shape[0]
    g1 = np.zeros(n1, dtype=np.float64)
    g0 = np.zeros(n0, dtype=np.float64)
    h1 = np.zeros(n1, dtype=np.float64)
    h0 = np.zeros(n0, dtype=np.float64)
    inv_pairs = 1.0 / (n1 * n0)

    for i in range(n1):
        si = s1[i]
        gi = 0.0
        hi = 0.0
        for j in range(n0):
            d = beta * (si - s0[j])
            if d >= 0.0:
                e = np.exp(-d)
                p = 1.0 / (1.0 + e)
            else:
                e = np.exp(d)
                p = e / (1.0 + e)
            dp = beta * p * (1.0 - p)
            # Positive Gauss-Newton / upper-bound curvature: beta * dp
            gi -= dp
            g0[j] += dp
            curv = beta * dp
            hi += curv
            h0[j] += curv
        g1[i] = gi * inv_pairs
        h1[i] = hi * inv_pairs
    for j in range(n0):
        g0[j] *= inv_pairs
        h0[j] *= inv_pairs
    return g1, g0, h1, h0


def compute_grad_hess(
    scores: np.ndarray,
    y: np.ndarray,
    objective: str,
    softrank_eps: float = 0.5,
    smooth_beta: float = 1.0,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (gradients, hessians) scaled to O(1) per sample for TreeGrower."""
    n = len(scores)
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    if objective == "logloss":
        p = expit(scores)
        g = sw * (p - y)
        h = np.maximum(sw * p * (1.0 - p), 1e-6)
        return g, h

    if objective == "logloss_bal":
        n1 = max(1.0, float(np.sum(y > 0.5)))
        n0 = max(1.0, float(n - n1))
        w = np.where(y > 0.5, n / (2.0 * n1), n / (2.0 * n0))
        p = expit(scores)
        g = w * (p - y)
        h = np.maximum(w * p * (1.0 - p), 1e-6)
        return g, h

    if objective == "brier_id":
        # Squared error with identity link: L = 0.5 * sw * (s - y)^2
        g = sw * (scores - y)
        h = np.maximum(sw, 1e-6)
        return g, h

    if objective == "brier_sig":
        p = expit(scores)
        dp = p * (1.0 - p)
        g = 2.0 * sw * (p - y) * dp
        # Gauss-Newton positive diagonal Hessian (exact 2nd deriv can be negative in tails)
        h = np.maximum(2.0 * sw * dp * dp, 1e-6)
        return g, h

    if objective == "brier_sig_bal":
        n1 = max(1.0, float(np.sum(y > 0.5)))
        n0 = max(1.0, float(n - n1))
        w = np.where(y > 0.5, n / (2.0 * n1), n / (2.0 * n0))
        p = expit(scores)
        dp = p * (1.0 - p)
        g = 2.0 * w * (p - y) * dp
        h = np.maximum(2.0 * w * dp * dp, 1e-4)
        return g, h

    if objective == "pair_sqhinge":
        return _pair_sqhinge_grad_hess(scores, y)

    if objective == "pair_log":
        pos_idx = np.flatnonzero(y > 0.5)
        neg_idx = np.flatnonzero(y <= 0.5)
        g1, g0, h1, h0 = _pair_log_gh_kernel(scores[pos_idx], scores[neg_idx])
        g = np.empty(n, dtype=np.float64)
        h = np.empty(n, dtype=np.float64)
        g[pos_idx] = g1 * n
        g[neg_idx] = g0 * n
        h[pos_idx] = np.maximum(h1 * n, 1e-4)
        h[neg_idx] = np.maximum(h0 * n, 1e-4)
        return g, h

    if objective == "smooth_auc":
        pos_idx = np.flatnonzero(y > 0.5)
        neg_idx = np.flatnonzero(y <= 0.5)
        g1, g0, h1, h0 = _pair_sig_gh_kernel(scores[pos_idx], scores[neg_idx], smooth_beta)
        g = np.empty(n, dtype=np.float64)
        h = np.empty(n, dtype=np.float64)
        g[pos_idx] = g1 * n
        g[neg_idx] = g0 * n
        h[pos_idx] = np.maximum(h1 * n, 1e-3)
        h[neg_idx] = np.maximum(h0 * n, 1e-3)
        return g, h

    if objective == "softrank_l2":
        # Piecewise-linear PAV objective: exact 2nd derivative is 0 a.e., so use constant Hessian.
        # Scale eps relative to current score spread so PAV blocks stay active as scores grow,
        # and normalize the constant Hessian by the gradient scale so leaf updates are O(1).
        scale = max(0.5, float(np.std(scores)))
        eps_eff = softrank_eps * scale
        _, g = softrank_auc_loss_and_grad(scores, y, eps=eps_eff, regularization="l2")
        g_scaled = g * n
        g_norm = max(float(np.mean(np.abs(g_scaled))), 1e-6)
        h = np.full(n, 2.0 * g_norm, dtype=np.float64)
        return g_scaled, h

    raise ValueError(f"Unknown HGB objective: {objective}")


class CustomObjectiveHGBClassifier:
    """Histogram-based GBDT supporting custom proper-scoring and direct ROC-AUC objectives."""

    def __init__(
        self,
        objective: str = "logloss",
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        max_bins: int = 255,
        softrank_eps: float = 4.0,
        smooth_beta: float = 1.0,
        random_state: int = 0,
    ):
        self.objective = objective
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.softrank_eps = softrank_eps
        self.smooth_beta = smooth_beta
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CustomObjectiveHGBClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        self._bin_mapper = _BinMapper(
            n_bins=self.max_bins + 1,
            random_state=self.random_state,
        )
        X_binned = self._bin_mapper.fit_transform(X)
        n_bins_non_missing = self._bin_mapper.n_bins_non_missing_

        if sw is not None:
            p0 = float(np.clip(np.sum(sw * y) / np.sum(sw), 1e-6, 1.0 - 1e-6))
        else:
            p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))

        if self.objective in ("logloss", "brier_sig"):
            self._init_score = float(np.log(p0 / (1.0 - p0)))
        elif self.objective == "brier_id":
            self._init_score = p0
        else:
            self._init_score = 0.0

        raw = np.full(len(y), self._init_score, dtype=np.float64)
        self._predictors = []

        for _ in range(self.max_iter):
            g, h = compute_grad_hess(
                raw,
                y,
                self.objective,
                softrank_eps=self.softrank_eps,
                smooth_beta=self.smooth_beta,
                sample_weight=sw,
            )
            grower = TreeGrower(
                X_binned,
                g.astype(G_H_DTYPE),
                h.astype(G_H_DTYPE),
                n_bins=self.max_bins + 1,
                n_bins_non_missing=n_bins_non_missing,
                max_leaf_nodes=self.max_leaf_nodes,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                shrinkage=self.learning_rate,
                rng=rng,
            )
            grower.grow()
            predictor = grower.make_predictor(binning_thresholds=self._bin_mapper.bin_thresholds_)
            self._predictors.append(predictor)
            raw += predictor.predict_binned(
                X_binned,
                missing_values_bin_idx=self._bin_mapper.missing_values_bin_idx_,
                n_threads=1,
            )
        return self

    def decision_function(self, X: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        scores = np.full(X.shape[0], self._init_score, dtype=np.float64)
        cat_bits = np.zeros((0, 8), dtype=np.uint32)
        f_idx = np.zeros(0, dtype=np.uint32)
        preds = self._predictors if n_trees is None else self._predictors[:n_trees]
        for pred in preds:
            scores += pred.predict(X, known_cat_bitsets=cat_bits, f_idx_map=f_idx, n_threads=1)
        return scores

    def staged_decision_function(self, X: np.ndarray, step: int = 5):
        X = np.asarray(X, dtype=np.float64)
        scores = np.full(X.shape[0], self._init_score, dtype=np.float64)
        cat_bits = np.zeros((0, 8), dtype=np.uint32)
        f_idx = np.zeros(0, dtype=np.uint32)
        for i, pred in enumerate(self._predictors, start=1):
            scores += pred.predict(X, known_cat_bitsets=cat_bits, f_idx_map=f_idx, n_threads=1)
            if i % step == 0 or i == len(self._predictors):
                yield i, scores.copy()
