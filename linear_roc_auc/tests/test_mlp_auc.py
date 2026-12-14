"""Unit tests for CustomObjectiveMLPClassifier and exact backpropagation gradients."""

from __future__ import annotations

import numpy as np
import pytest

from src.mlp_auc import MLP_OBJECTIVES, CustomObjectiveMLPClassifier, mlp_score_loss_and_grad
from src.soft_rank import exact_auc_from_scores


@pytest.mark.parametrize("objective", MLP_OBJECTIVES)
def test_mlp_score_loss_and_grad_finite_diff(objective: str) -> None:
    rng = np.random.default_rng(123)
    n = 24
    # Distinct scores avoiding PAV / hinge kinks
    scores = rng.normal(0.0, 0.8, size=n)
    y = np.zeros(n, dtype=np.float64)
    y[:9] = 1.0
    rng.shuffle(y)

    loss0, grad = mlp_score_loss_and_grad(scores, y, objective, softrank_eps=1.5)
    assert np.isfinite(loss0)
    assert grad.shape == (n,)

    eps = 1e-6
    num_grad = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sp = scores.copy()
        sp[i] += eps
        sm = scores.copy()
        sm[i] -= eps
        lp, _ = mlp_score_loss_and_grad(sp, y, objective, softrank_eps=1.5)
        lm, _ = mlp_score_loss_and_grad(sm, y, objective, softrank_eps=1.5)
        num_grad[i] = (lp - lm) / (2.0 * eps)

    np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("objective", ("logloss", "brier_sig_bal", "pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2"))
def test_mlp_backprop_weights_finite_diff(objective: str) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(20, 4))
    y = np.array([1.0] * 7 + [0.0] * 13)
    mlp = CustomObjectiveMLPClassifier(
        objective=objective,
        hidden_layer_sizes=(6, 4),
        weight_decay=0.05,
        softrank_eps=1.5,
        random_state=0,
    )
    mlp._init_params(4, y, rng)

    loss0, gW, gb = mlp.compute_loss_and_grads(X, y)
    assert np.isfinite(loss0)

    eps = 1e-6
    for layer_idx in range(len(mlp.weights_)):
        W = mlp.weights_[layer_idx]
        for r in range(W.shape[0]):
            for c in range(W.shape[1]):
                orig = W[r, c]
                W[r, c] = orig + eps
                lp, _, _ = mlp.compute_loss_and_grads(X, y)
                W[r, c] = orig - eps
                lm, _, _ = mlp.compute_loss_and_grads(X, y)
                W[r, c] = orig
                num = (lp - lm) / (2.0 * eps)
                assert abs(gW[layer_idx][r, c] - num) < 1e-4

        b = mlp.biases_[layer_idx]
        for c in range(b.shape[0]):
            orig = b[c]
            b[c] = orig + eps
            lp, _, _ = mlp.compute_loss_and_grads(X, y)
            b[c] = orig - eps
            lm, _, _ = mlp.compute_loss_and_grads(X, y)
            b[c] = orig
            num = (lp - lm) / (2.0 * eps)
            assert abs(gb[layer_idx][c] - num) < 1e-4


@pytest.mark.parametrize("objective", ("logloss", "brier_sig_bal", "pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2"))
def test_mlp_fit_learns_nonlinear_xor_circle(objective: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(400, 4))
    r2 = X[:, 0] ** 2 + X[:, 1] ** 2
    y = (r2 > 2.2).astype(np.float64)
    X_tr, y_tr = X[:300], y[:300]
    X_te, y_te = X[300:], y[300:]

    mlp = CustomObjectiveMLPClassifier(
        objective=objective,
        hidden_layer_sizes=(32, 16),
        lr=1e-2,
        weight_decay=1e-3,
        batch_size=128,
        max_epochs=60,
        patience=20,
        batch_sampling="balanced" if objective in ("pair_sq", "pair_sqhinge", "smooth_auc", "softrank_l2") else "stratified",
        random_state=0,
    ).fit(X_tr, y_tr)
    auc = exact_auc_from_scores(mlp.decision_function(X_te), y_te)
    assert auc > 0.90, f"{objective} failed to learn nonlinear circle: AUC={auc:.3f}"
