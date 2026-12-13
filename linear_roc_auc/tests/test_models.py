"""Unit tests verifying exact gradients, algebraic identities, and algorithmic equivalences."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.models import (
    CORE_METHODS,
    _fit_pairwise_squared_std,
    _fit_ridge_brier_std,
    _pairwise_logistic_loss_and_grad,
    _pairwise_probit_auc_loss_and_grad,
    _pairwise_sigmoid_auc_loss_and_grad,
    _pairwise_sqhinge_loss_and_grad,
    _univariate_brier_sig_obj,
    _univariate_logloss_obj,
    fit_linear_method,
    fit_regularization_path,
)
from src.soft_rank import (
    exact_auc_from_scores,
    fy_permutahedron_loss_and_grad,
    perturbed_rank_auc_grad_mc,
    soft_rank_kl_and_vjp,
    soft_rank_l2_and_vjp,
    softrank_auc_loss_and_grad,
)


def _finite_diff_grad(fn, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in range(x.shape[0]):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return grad


@pytest.mark.parametrize("eps", [0.05, 0.3, 1.0, 5.0])
def test_soft_rank_l2_gradient(eps):
    rng = np.random.default_rng(42)
    scores = rng.standard_normal(25)
    u = rng.standard_normal(25)
    ranks, vjp = soft_rank_l2_and_vjp(scores, u, eps=eps)
    fd = _finite_diff_grad(
        lambda s: float(np.dot(u, soft_rank_l2_and_vjp(s, u, eps=eps)[0])),
        scores,
    )
    np.testing.assert_allclose(vjp, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("eps", [0.1, 0.5, 2.0])
def test_soft_rank_kl_gradient(eps):
    rng = np.random.default_rng(7)
    scores = rng.standard_normal(20)
    u = rng.standard_normal(20)
    ranks, vjp = soft_rank_kl_and_vjp(scores, u, eps=eps)
    fd = _finite_diff_grad(
        lambda s: float(np.dot(u, soft_rank_kl_and_vjp(s, u, eps=eps)[0])),
        scores,
    )
    np.testing.assert_allclose(vjp, fd, rtol=1e-5, atol=1e-6)


def test_softrank_converges_to_exact_auc():
    rng = np.random.default_rng(123)
    scores = rng.standard_normal(40)
    y = rng.integers(0, 2, size=40).astype(float)
    exact = roc_auc_score(y, scores)
    assert np.isclose(exact_auc_from_scores(scores, y), exact, atol=1e-12)

    loss_l2, _ = softrank_auc_loss_and_grad(scores, y, eps=1e-6, regularization="l2")
    loss_kl, _ = softrank_auc_loss_and_grad(scores, y, eps=1e-4, regularization="kl")
    assert np.isclose(1.0 - loss_l2, exact, atol=1e-8)
    assert np.isclose(1.0 - loss_kl, exact, atol=1e-4)


def test_fy_permutahedron_gradient_and_convexity():
    rng = np.random.default_rng(11)
    scores = rng.standard_normal(30)
    y = (rng.random(30) < 0.35).astype(float)
    loss, grad = fy_permutahedron_loss_and_grad(scores, y, eps=0.5)
    fd = _finite_diff_grad(lambda s: fy_permutahedron_loss_and_grad(s, y, eps=0.5)[0], scores)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)
    assert loss >= -1e-12

    # Check convexity via midpoint inequality
    s2 = rng.standard_normal(30)
    l1, _ = fy_permutahedron_loss_and_grad(scores, y, eps=0.5)
    l2, _ = fy_permutahedron_loss_and_grad(s2, y, eps=0.5)
    lm, _ = fy_permutahedron_loss_and_grad(0.5 * (scores + s2), y, eps=0.5)
    assert lm <= 0.5 * (l1 + l2) + 1e-12


def test_pairwise_sqhinge_matches_naive_and_grad():
    rng = np.random.default_rng(99)
    scores = rng.standard_normal(35)
    y = (rng.random(35) < 0.3).astype(float)
    loss, grad = _pairwise_sqhinge_loss_and_grad(scores, y)

    # Naive O(n1 * n0) check
    s1 = scores[y > 0.5]
    s0 = scores[y <= 0.5]
    diff = np.maximum(0.0, 1.0 - (s1[:, None] - s0[None, :]))
    naive_loss = float(np.mean(diff * diff))
    assert np.isclose(loss, naive_loss, rtol=1e-12, atol=1e-12)

    fd = _finite_diff_grad(lambda s: _pairwise_sqhinge_loss_and_grad(s, y)[0], scores)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_pairwise_logistic_and_sigmoid_and_probit_gradients():
    rng = np.random.default_rng(5)
    scores = rng.standard_normal(24)
    y = (rng.random(24) < 0.4).astype(float)

    for fn in (
        _pairwise_logistic_loss_and_grad,
        _pairwise_sigmoid_auc_loss_and_grad,
        lambda s, yy: _pairwise_probit_auc_loss_and_grad(s, yy, sigma=0.7),
    ):
        _, grad = fn(scores, y)
        fd = _finite_diff_grad(lambda s: fn(s, y)[0], scores)
        np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_univariate_objectives_gradients():
    rng = np.random.default_rng(19)
    X = rng.standard_normal((30, 5))
    y = (rng.random(30) < 0.3).astype(float)
    sw = np.where(y > 0.5, 0.5 / y.sum(), 0.5 / (1.0 - y).sum())
    params = rng.standard_normal(6)

    for fn in (_univariate_logloss_obj, _univariate_brier_sig_obj):
        _, grad = fn(params, X, y, sw, 0.1)
        fd = _finite_diff_grad(lambda p: fn(p, X, y, sw, 0.1)[0], params)
        np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_pairwise_squared_equals_balanced_ridge_direction():
    """Verify exact mathematical identity: pair_sq == class-balanced linear Brier direction."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 6))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(200) > 1.2).astype(float)

    w_psq = _fit_pairwise_squared_std(X, y, alpha=1e-4)
    # Verify w_psq minimizes naive pairwise squared loss + 0.5 * alpha * ||w||^2
    s1 = (X[y > 0.5] @ w_psq)
    s0 = (X[y <= 0.5] @ w_psq)
    diff = 1.0 - (s1[:, None] - s0[None, :])
    g_naive = (
        -2.0
        * (
            X[y > 0.5].T @ np.sum(diff, axis=1)
            - X[y <= 0.5].T @ np.sum(diff, axis=0)
        )
        / (len(s1) * len(s0))
        + 1e-4 * w_psq
    )
    np.testing.assert_allclose(g_naive, 0.0, atol=1e-8)

    # Compare direction with class-balanced Ridge (alpha -> 0)
    w_bal_ridge, _ = _fit_ridge_brier_std(X, y, alpha=1e-8, balanced=True)
    w_psq0 = _fit_pairwise_squared_std(X, y, alpha=1e-8)
    cos_sim = float(np.dot(w_bal_ridge, w_psq0) / (np.linalg.norm(w_bal_ridge) * np.linalg.norm(w_psq0)))
    assert cos_sim > 0.999999


def test_perturbed_rank_matches_probit_auc_in_expectation():
    """Verify Berthet-Blondel Perturbed-Rank AUC equals Probit-smoothed pairwise AUC in expectation."""
    rng = np.random.default_rng(2026)
    scores = rng.standard_normal(30)
    y = (rng.random(30) < 0.4).astype(float)
    sigma = 0.8

    exact_loss, exact_grad = _pairwise_probit_auc_loss_and_grad(scores, y, sigma=sigma)
    mc_loss, mc_grad = perturbed_rank_auc_grad_mc(
        scores, y, sigma=sigma, n_samples=4000, rng=np.random.default_rng(0)
    )
    assert abs(mc_loss - exact_loss) < 5e-3
    cos_sim = float(np.dot(mc_grad, exact_grad) / (np.linalg.norm(mc_grad) * np.linalg.norm(exact_grad)))
    assert cos_sim > 0.98


def test_all_core_methods_smoke_fit_and_path():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((120, 5))
    w_true = np.array([2.0, -1.0, 0.5, 0.0, 0.0])
    y = (rng.random(120) < expit(X @ w_true)).astype(float)
    alphas = np.logspace(-3, 1, 5)

    for m in CORE_METHODS:
        fits = fit_regularization_path(X, y, method=m, alphas=alphas)
        assert len(fits) == len(alphas)
        best_auc = max(roc_auc_score(y, f.decision_function(X)) for f in fits)
        assert best_auc > 0.85, f"Method {m} achieved surprisingly low train AUC {best_auc:.3f}"
