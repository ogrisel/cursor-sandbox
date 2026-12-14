"""Reusable evaluation harness for comparing linear ROC-AUC methods with fair hyperparameter tuning."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import CORE_METHODS, LinearModelFit, fit_regularization_path
from .soft_rank import exact_auc_from_scores

DEFAULT_ALPHAS = np.logspace(-4, 2, 13)


def select_alpha_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: str,
    alphas: np.ndarray = DEFAULT_ALPHAS,
    n_splits: int = 3,
    seed: int = 0,
    criterion: str = "auc",
) -> tuple[LinearModelFit, float, float]:
    """Select L2 regularization alpha by stratified K-fold CV, then refit on full training set.

    Returns (best_fit_on_full_train, best_alpha, total_seconds).
    """
    t0 = time.perf_counter()
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    scores_grid = np.zeros((n_splits, len(alphas_desc)), dtype=np.float64)
    for fold_idx, (tr, va) in enumerate(skf.split(X_train, y_train)):
        fits = fit_regularization_path(X_train[tr], y_train[tr], method=method, alphas=alphas_desc)
        y_va = y_train[va]
        for a_idx, fit in enumerate(fits):
            if criterion == "auc":
                scores_grid[fold_idx, a_idx] = exact_auc_from_scores(
                    fit.decision_function(X_train[va]), y_va
                )
            elif criterion == "neg_logloss":
                p = np.clip(fit.predict_proba_sigmoid(X_train[va]), 1e-12, 1.0 - 1e-12)
                scores_grid[fold_idx, a_idx] = -log_loss(y_va, p)
            elif criterion == "neg_brier":
                p = np.clip(fit.predict_proba_sigmoid(X_train[va]), 0.0, 1.0)
                scores_grid[fold_idx, a_idx] = -brier_score_loss(y_va, p)
            else:
                raise ValueError(f"Unknown criterion: {criterion}")

    mean_scores = np.mean(scores_grid, axis=0)
    best_idx = int(np.argmax(mean_scores))
    best_alpha = float(alphas_desc[best_idx])

    # Refit along path down to best_alpha so continuation warm-starting is identical
    full_fits = fit_regularization_path(
        X_train, y_train, method=method, alphas=alphas_desc[: best_idx + 1]
    )
    best_fit = full_fits[-1]
    elapsed = time.perf_counter() - t0
    return best_fit, best_alpha, elapsed


def evaluate_dgp_across_seeds(
    dgp_fn: Callable[[int], tuple[np.ndarray, np.ndarray, dict]],
    dgp_test_fn: Callable[[int], tuple[np.ndarray, np.ndarray, dict]],
    methods: tuple[str, ...] = CORE_METHODS,
    n_seeds: int = 15,
    alphas: np.ndarray = DEFAULT_ALPHAS,
    n_cv_splits: int = 3,
) -> dict[str, dict]:
    """Evaluate all methods on a DGP across n_seeds independent train/test draws.

    Returns dict mapping method -> {aucs, mean_auc, std_auc, se_auc, mean_time, mean_alpha, ...}
    plus oracle linear / Bayes AUC if available from dgp_test_fn.
    """
    results: dict[str, list[float]] = {m: [] for m in methods}
    times: dict[str, list[float]] = {m: [] for m in methods}
    chosen_alphas: dict[str, list[float]] = {m: [] for m in methods}
    oracle_aucs: list[float] = []
    bayes_aucs: list[float] = []

    # Use one large shared test set per seed (or fixed large test set for low Monte Carlo noise)
    X_test, y_test, meta_test = dgp_test_fn(100_000)
    if "w_oracle" in meta_test:
        oracle_aucs.append(float(roc_auc_score(y_test, X_test @ meta_test["w_oracle"])))
    if "p_true" in meta_test:
        bayes_aucs.append(float(roc_auc_score(y_test, meta_test["p_true"])))

    for s in range(n_seeds):
        X_tr, y_tr, _ = dgp_fn(s)
        for m in methods:
            fit, best_a, dt = select_alpha_cv(
                X_tr, y_tr, method=m, alphas=alphas, n_splits=n_cv_splits, seed=s
            )
            test_auc = float(exact_auc_from_scores(fit.decision_function(X_test), y_test))
            results[m].append(test_auc)
            times[m].append(dt)
            chosen_alphas[m].append(best_a)

    summary: dict[str, dict] = {}
    logreg_aucs = np.array(results["logreg"]) if "logreg" in results else None

    for m in methods:
        arr = np.array(results[m], dtype=np.float64)
        entry = {
            "aucs": [float(v) for v in arr],
            "mean_auc": float(np.mean(arr)),
            "std_auc": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "se_auc": float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "mean_time_s": float(np.mean(times[m])),
            "median_alpha": float(np.median(chosen_alphas[m])),
        }
        if logreg_aucs is not None:
            diff = arr - logreg_aucs
            entry["delta_vs_logreg"] = float(np.mean(diff))
            entry["se_delta_vs_logreg"] = (
                float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
            )
            entry["win_rate_vs_logreg"] = float(np.mean(diff > 1e-6))
        summary[m] = entry

    summary["_meta"] = {
        "n_seeds": n_seeds,
        "n_test": int(X_test.shape[0]),
        "test_prevalence": float(np.mean(y_test)),
        "oracle_linear_auc": oracle_aucs[0] if oracle_aucs else None,
        "bayes_auc": bayes_aucs[0] if bayes_aucs else None,
    }
    return summary
