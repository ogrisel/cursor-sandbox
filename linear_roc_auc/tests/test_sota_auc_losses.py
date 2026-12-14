"""Unit tests verifying exact analytical gradients for SOTA AUC objectives."""

from __future__ import annotations

import numpy as np
import pytest

from src.sota_auc_losses import SOTA_OBJECTIVES, fit_sota_linear, partial_auc_fpr, sota_score_loss_and_grad
from src.soft_rank import exact_auc_from_scores


@pytest.mark.parametrize("objective", SOTA_OBJECTIVES)
def test_sota_score_loss_and_grad_finite_diff(objective: str) -> None:
    rng = np.random.default_rng(2026)
    n = 30
    scores = rng.normal(0.0, 0.9, size=n)
    y = np.zeros(n, dtype=np.float64)
    y[:10] = 1.0
    rng.shuffle(y)

    loss0, grad = sota_score_loss_and_grad(scores, y, objective)
    assert np.isfinite(loss0)
    assert grad.shape == (n,)

    eps = 1e-6
    num_grad = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sp = scores.copy()
        sp[i] += eps
        sm = scores.copy()
        sm[i] -= eps
        lp, _ = sota_score_loss_and_grad(sp, y, objective)
        lm, _ = sota_score_loss_and_grad(sm, y, objective)
        num_grad[i] = (lp - lm) / (2.0 * eps)

    np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("objective", SOTA_OBJECTIVES)
def test_fit_sota_linear_learns_separable_problem(objective: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(300, 5))
    w_true = np.array([1.5, -1.2, 0.8, 0.0, 0.0])
    y = (X @ w_true + rng.normal(0.0, 0.5, size=300) > 0.5).astype(np.float64)
    fit = fit_sota_linear(X[:200], y[:200], objective=objective, alpha=1e-2)
    scores = fit.decision_function(X[200:])
    auc = exact_auc_from_scores(scores, y[200:])
    pauc = partial_auc_fpr(scores, y[200:], max_fpr=0.10)
    assert auc > 0.90
    assert pauc > 0.75
