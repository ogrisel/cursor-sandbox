"""NumPy/Numba tabular MLP binary classifier supporting strictly proper scoring rules
(logloss, logreg_bal, brier_sig, brier_sig_bal) and direct ROC-AUC objectives
(pair_sq, pair_sqhinge, pair_log, smooth_auc, Blondel softrank_l2).

Uses exact analytical backpropagation (verified by finite-difference tests), AdamW with
cosine LR schedule, optional stratified/balanced mini-batching (critical for pairwise
and ranking losses under class imbalance), and validation ROC-AUC early stopping.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .models import (
    _pair_log_kernel,
    _pair_sig_kernel,
    _pairwise_sqhinge_loss_and_grad,
)
from .soft_rank import exact_auc_from_scores, softrank_auc_loss_and_grad
from .sota_auc_losses import SOTA_OBJECTIVES, sota_score_loss_and_grad

MLP_OBJECTIVES = (
    "logloss",
    "logloss_bal",
    "brier_sig",
    "brier_sig_bal",
    "pair_sq",
    "pair_sqhinge",
    "pair_log",
    "smooth_auc",
    "softrank_l2",
) + SOTA_OBJECTIVES


def mlp_score_loss_and_grad(
    scores: np.ndarray,
    y: np.ndarray,
    objective: str,
    pos_weight_scale: float = 1.0,
    softrank_eps: float = 1.0,
    adaptive_eps: bool = False,
) -> tuple[float, np.ndarray]:
    """Compute scalar loss and exact gradient dL/d(scores) for an MLP output vector."""
    n = scores.shape[0]
    y_f = np.asarray(y, dtype=np.float64)
    y_b = y_f > 0.5
    n1 = int(np.sum(y_b))
    n0 = n - n1

    if objective in ("logloss", "logloss_bal"):
        if objective == "logloss_bal":
            if n1 == 0 or n0 == 0:
                return 0.0, np.zeros(n, dtype=np.float64)
            sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        else:
            sw = np.full(n, 1.0 / n, dtype=np.float64)
        loss_i = np.logaddexp(0.0, scores) - y_f * scores
        loss = float(np.dot(sw, loss_i))
        g = sw * (expit(scores) - y_f)
        return loss, g

    if objective in ("brier_sig", "brier_sig_bal"):
        if objective == "brier_sig_bal":
            if n1 == 0 or n0 == 0:
                return 0.0, np.zeros(n, dtype=np.float64)
            sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        else:
            sw = np.full(n, 1.0 / n, dtype=np.float64)
        p = expit(scores)
        diff = p - y_f
        loss = float(np.dot(sw, diff * diff))
        g = 2.0 * sw * diff * p * (1.0 - p)
        return loss, g

    # Pairwise / ranking losses require both classes present in the batch
    if n1 == 0 or n0 == 0:
        return 0.0, np.zeros(n, dtype=np.float64)

    if objective == "pair_sq":
        # Exact O(n) pairwise squared AUC: (1/(n1*n0)) sum_{i in I1, j in I0} (1 - (s_i - s_j))^2
        s1 = scores[y_b]
        s0 = scores[~y_b]
        m1 = float(np.mean(s1))
        m0 = float(np.mean(s0))
        v1 = float(np.mean((s1 - m1) ** 2))
        v0 = float(np.mean((s0 - m0) ** 2))
        loss = (1.0 - (m1 - m0)) ** 2 + v1 + v0
        g = np.empty(n, dtype=np.float64)
        g[y_b] = (2.0 / n1) * ((s1 - m0) - 1.0)
        g[~y_b] = (2.0 / n0) * ((s0 - m1) + 1.0)
        return float(loss), g

    if objective == "pair_sqhinge":
        return _pairwise_sqhinge_loss_and_grad(scores, y_f)

    if objective == "pair_log":
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        loss, g1, g0 = _pair_log_kernel(scores[idx1], scores[idx0])
        g = np.empty(n, dtype=np.float64)
        g[idx1] = g1
        g[idx0] = g0
        return float(loss), g

    if objective == "smooth_auc":
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        loss, g1, g0 = _pair_sig_kernel(scores[idx1], scores[idx0])
        g = np.empty(n, dtype=np.float64)
        g[idx1] = g1
        g[idx0] = g0
        return float(loss), g

    if objective == "softrank_l2":
        eps = softrank_eps
        if adaptive_eps:
            std_s = float(np.std(scores))
            eps = max(softrank_eps, 2.5 * std_s)
        return softrank_auc_loss_and_grad(scores, y_f, eps=eps, regularization="l2")

    if objective in SOTA_OBJECTIVES:
        return sota_score_loss_and_grad(scores, y_f, objective)

    raise ValueError(f"Unknown MLP objective: {objective}")


class CustomObjectiveMLPClassifier:
    """2-hidden-layer (or arbitrary width) SiLU MLP trained with AdamW and custom score loss."""

    def __init__(
        self,
        objective: str = "logloss",
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 256,
        max_epochs: int = 120,
        patience: int = 20,
        validation_fraction: float = 0.15,
        batch_sampling: str = "stratified",  # "random", "stratified", or "balanced"
        softrank_eps: float = 1.0,
        adaptive_eps: bool = False,
        dropout: float = 0.0,
        standardize: bool = True,
        random_state: int = 0,
    ) -> None:
        self.objective = objective
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.validation_fraction = float(validation_fraction)
        self.batch_sampling = batch_sampling
        self.softrank_eps = float(softrank_eps)
        self.adaptive_eps = bool(adaptive_eps)
        self.dropout = float(dropout)
        self.standardize = bool(standardize)
        self.random_state = int(random_state)

        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.best_epoch_: int = 0
        self.best_val_auc_: float = 0.5
        self.val_auc_history_: list[float] = []

    def _init_params(self, d_in: int, y_tr: np.ndarray, rng: np.random.Generator) -> None:
        dims = (d_in, *self.hidden_layer_sizes, 1)
        self.weights_ = []
        self.biases_ = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            # He/Kaiming scale for SiLU; smaller scale on output layer to avoid early saturation
            scale = np.sqrt(2.0 / fan_in) if i < len(dims) - 2 else np.sqrt(0.5 / fan_in)
            W = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)
            b = np.zeros(fan_out, dtype=np.float64)
            self.weights_.append(W)
            self.biases_.append(b)

        # Initialize output bias properly for unweighted proper rules; 0 for balanced/ranking
        if self.objective in ("logloss", "brier_sig"):
            p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
            self.biases_[-1][0] = float(np.log(p_bar / (1.0 - p_bar)))
        else:
            self.biases_[-1][0] = 0.0

    def _forward(
        self, X: np.ndarray, training: bool = False, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, list[tuple]]:
        """Forward pass returning raw output scores (n,) and cache for backprop."""
        h = X
        cache = []
        n_layers = len(self.weights_)
        for i in range(n_layers):
            z = h @ self.weights_[i] + self.biases_[i]
            if i < n_layers - 1:
                sig = expit(z)
                a = z * sig  # SiLU activation
                mask = None
                if training and self.dropout > 0.0 and rng is not None:
                    keep = 1.0 - self.dropout
                    mask = (rng.random(a.shape) < keep).astype(np.float64) / keep
                    a = a * mask
                cache.append((h, z, sig, mask))
                h = a
            else:
                cache.append((h, z, None, None))
                h = z
        return h[:, 0], cache

    def _backward(
        self, g_scores: np.ndarray, cache: list[tuple]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Exact backpropagation from dL/d(scores) -> (grad_W, grad_b)."""
        n_layers = len(self.weights_)
        grad_W = [None] * n_layers
        grad_b = [None] * n_layers
        dz = g_scores[:, None]  # (n, 1)

        for i in range(n_layers - 1, -1, -1):
            h_prev, z, sig, mask = cache[i]
            if i < n_layers - 1:
                if mask is not None:
                    dz = dz * mask
                # d(SiLU(z))/dz = sig * (1 + z * (1 - sig))
                dsilu = sig * (1.0 + z * (1.0 - sig))
                dz = dz * dsilu
            grad_W[i] = h_prev.T @ dz
            grad_b[i] = np.sum(dz, axis=0)
            if i > 0:
                dz = dz @ self.weights_[i].T
        return grad_W, grad_b

    def compute_loss_and_grads(
        self, X_std: np.ndarray, y: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Compute total loss (incl. L2 penalty) and exact parameter gradients (useful for testing)."""
        scores, cache = self._forward(X_std, training=False)
        loss, g_scores = mlp_score_loss_and_grad(
            scores, y, self.objective, softrank_eps=self.softrank_eps, adaptive_eps=self.adaptive_eps
        )
        gW, gb = self._backward(g_scores, cache)
        l2 = 0.0
        for i in range(len(self.weights_)):
            l2 += 0.5 * self.weight_decay * float(np.sum(self.weights_[i] ** 2))
            gW[i] = gW[i] + self.weight_decay * self.weights_[i]
        return loss + l2, gW, gb

    def _iter_batches(self, y: np.ndarray, rng: np.random.Generator):
        n = len(y)
        bs = min(self.batch_size, n)
        if bs >= n:
            yield np.arange(n)
            return

        y_b = y > 0.5
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        n1, n0 = len(idx1), len(idx0)
        n_batches = max(1, int(np.ceil(n / bs)))

        if self.batch_sampling == "random" or n1 == 0 or n0 == 0:
            perm = rng.permutation(n)
            for b in range(n_batches):
                yield perm[b * bs : (b + 1) * bs]
            return

        if self.batch_sampling == "balanced":
            # Balanced mini-batches: b1 = b0 = bs // 2 (exact unbiased U-statistic for pairwise losses!)
            b1 = max(2, bs // 2)
            b0 = max(2, bs - b1)
            for _ in range(n_batches):
                sel1 = rng.choice(idx1, size=b1, replace=(b1 > n1))
                sel0 = rng.choice(idx0, size=b0, replace=(b0 > n0))
                batch = np.concatenate([sel1, sel0])
                rng.shuffle(batch)
                yield batch
            return

        # "stratified": preserve prevalence while guaranteeing at least 4 positives per batch
        b1 = max(min(4, n1), int(round(bs * (n1 / n))))
        b1 = min(b1, bs - 1)
        b0 = bs - b1
        p1 = rng.permutation(idx1)
        p0 = rng.permutation(idx0)
        for b in range(n_batches):
            s1 = (b * b1) % n1
            sel1 = np.take(p1, np.arange(s1, s1 + b1) % n1)
            s0 = (b * b0) % n0
            sel0 = np.take(p0, np.arange(s0, s0 + b0) % n0)
            batch = np.concatenate([sel1, sel0])
            rng.shuffle(batch)
            yield batch

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CustomObjectiveMLPClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        # Stratified train / validation split for early stopping
        if self.validation_fraction > 0.0 and len(y_arr) >= 60:
            y_b = y_arr > 0.5
            idx1 = rng.permutation(np.nonzero(y_b)[0])
            idx0 = rng.permutation(np.nonzero(~y_b)[0])
            v1 = max(2, int(round(len(idx1) * self.validation_fraction)))
            v0 = max(2, int(round(len(idx0) * self.validation_fraction)))
            va_idx = np.concatenate([idx1[:v1], idx0[:v0]])
            tr_idx = np.concatenate([idx1[v1:], idx0[v0:]])
            X_tr_raw, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_va_raw, y_va = X_arr[va_idx], y_arr[va_idx]
        else:
            X_tr_raw, y_tr = X_arr, y_arr
            X_va_raw, y_va = None, None

        if self.standardize:
            self.mean_ = np.mean(X_tr_raw, axis=0)
            std = np.std(X_tr_raw, axis=0)
            self.std_ = np.where(std > 1e-12, std, 1.0)
        else:
            self.mean_ = np.zeros(X_tr_raw.shape[1], dtype=np.float64)
            self.std_ = np.ones(X_tr_raw.shape[1], dtype=np.float64)
        X_tr = (X_tr_raw - self.mean_) / self.std_
        X_va = (X_va_raw - self.mean_) / self.std_ if X_va_raw is not None else None

        self._init_params(X_tr.shape[1], y_tr, rng)

        # AdamW state
        mW = [np.zeros_like(W) for W in self.weights_]
        vW = [np.zeros_like(W) for W in self.weights_]
        mb = [np.zeros_like(b) for b in self.biases_]
        vb = [np.zeros_like(b) for b in self.biases_]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0

        best_val = -1.0
        best_W = [W.copy() for W in self.weights_]
        best_b = [b.copy() for b in self.biases_]
        no_improve = 0
        self.val_auc_history_ = []

        # Note: for unweighted logloss/brier_sig, "balanced" batching would bias prevalence,
        # so keep batch_sampling as configured (caller sets stratified for univariate, balanced/stratified for pairwise)
        for epoch in range(1, self.max_epochs + 1):
            # Cosine LR annealing from lr down to 0.05 * lr
            lr_t = self.lr * (0.05 + 0.475 * (1.0 + np.cos(np.pi * (epoch - 1) / max(self.max_epochs, 1))))

            for batch_idx in self._iter_batches(y_tr, rng):
                Xb = X_tr[batch_idx]
                yb = y_tr[batch_idx]
                scores, cache = self._forward(Xb, training=True, rng=rng)
                _, g_scores = mlp_score_loss_and_grad(
                    scores,
                    yb,
                    self.objective,
                    softrank_eps=self.softrank_eps,
                    adaptive_eps=self.adaptive_eps,
                )
                gW, gb = self._backward(g_scores, cache)

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for i in range(len(self.weights_)):
                    # Gradient clipping for stability on heavy-tailed features
                    gn = float(np.linalg.norm(gW[i]))
                    if gn > 10.0:
                        gW[i] = gW[i] * (10.0 / gn)
                    mW[i] = beta1 * mW[i] + (1.0 - beta1) * gW[i]
                    vW[i] = beta2 * vW[i] + (1.0 - beta2) * (gW[i] ** 2)
                    mb[i] = beta1 * mb[i] + (1.0 - beta1) * gb[i]
                    vb[i] = beta2 * vb[i] + (1.0 - beta2) * (gb[i] ** 2)

                    # Decoupled AdamW weight decay on weights (not biases)
                    self.weights_[i] *= 1.0 - lr_t * self.weight_decay
                    self.weights_[i] -= lr_t * (mW[i] / bc1) / (np.sqrt(vW[i] / bc2) + eps_adam)
                    self.biases_[i] -= lr_t * (mb[i] / bc1) / (np.sqrt(vb[i] / bc2) + eps_adam)

            if X_va is not None:
                val_scores, _ = self._forward(X_va, training=False)
                val_auc = exact_auc_from_scores(val_scores, y_va)
                self.val_auc_history_.append(float(val_auc))
                if val_auc > best_val + 1e-5:
                    best_val = val_auc
                    best_W = [W.copy() for W in self.weights_]
                    best_b = [b.copy() for b in self.biases_]
                    self.best_epoch_ = epoch
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

        if X_va is not None:
            self.weights_ = best_W
            self.biases_ = best_b
            self.best_val_auc_ = float(best_val)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        scores, _ = self._forward(Xs, training=False)
        return scores
