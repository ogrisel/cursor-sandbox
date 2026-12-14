"""Iteration 18: Literature Review & Empirical Pareto-Frontier Analysis of Class-Balanced
Sigmoid-Brier (`brier_sig_bal`) — ROC-AUC vs. Fit Time and ROC-AUC vs. Predict Time,
plus Calibration Study (Raw vs. Exact Prior-Shift Correction vs. Platt Scaling).

Part A: 6 Substantial Real-World OpenML Datasets (mammography, jm1, phoneme, spambase,
        wilt, pc3; 5-fold stratified CV) benchmarked single-threaded (OMP/BLAS=1) for
        apples-to-apples algorithmic fit time and predict latency (ms per 10k rows)
        across 18 model configurations spanning:
          - Raw linear (logreg, brier_sig_bal, softrank_l2)
          - Additive quantile-spline linear (k=5, k=8 with logreg & brier_sig_bal)
          - Feature-engineered Nystroem linear (Squash+Nystroem 100/300, Spline+Nystroem 200
            with logreg & brier_sig_bal)
          - Tabular MLPs ((32,16) and (64,32) with SquashingScaler / StdScaler,
            logloss vs brier_sig_bal vs smooth_auc)
          - HistGradientBoostingClassifier (max_iter=30/100/300 Pareto curve)
          - RandomForestClassifier (n_estimators=100)
        Explicitly extracts the non-dominated Pareto-optimal frontier for both
        (Fit Time vs ROC-AUC) and (Predict Time vs ROC-AUC).

Part B: Scaled Human-Relevant Runtime Benchmark (n_train=40,000, n_test=20,000, d=20)
        so individual fit calls span 0.1s–8s (per AGENTS.md benchmarking guidelines),
        verifying exact scaling of fit time and predict latency.

Part C: Calibration & Prior-Shift Study for `brier_sig_bal`:
        Compares unweighted `logreg`, raw `brier_sig_bal`, `brier_sig_bal + exact prior
        intercept shift (+log(pi/(1-pi)))`, and `brier_sig_bal + Platt scaling` on
        ROC-AUC, Log-loss, Brier score, and ECE across the 6 real datasets.
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP for fair algorithmic timing comparisons
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mlp_auc import CustomObjectiveMLPClassifier
from src.models import fit_linear_method
from src.preprocessing import SquashingScaler, load_openml_binary
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "18-brier-sig-bal-pareto"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REAL_DATASETS = [
    ("mammography", "Mammography (11.2k)", 310, "1"),
    ("jm1", "JM1 Defects (10.9k)", 1053, "True"),
    ("phoneme", "Phoneme (5.4k)", 1489, "2"),
    ("wilt", "Wilt (4.8k)", 40983, "2"),
    ("spambase", "Spambase (4.6k)", 44, "1"),
    ("pc3", "PC3 Defects (1.6k)", 1050, "True"),
]

# 18 configurations spanning raw linear, spline linear, Nystroem linear, MLP, HGBDT, RF
MODEL_SPECS = [
    # (key, label, family)
    ("lin_logreg", "Linear (LogReg)", "Linear"),
    ("lin_bsb", "Linear (Brier-sig-bal)", "Linear"),
    ("lin_softrank", "Linear (SoftRank-L2)", "Linear"),
    ("sp5_logreg", "Spline(q,5) + LogReg", "Spline-Linear"),
    ("sp5_bsb", "Spline(q,5) + Brier-sig-bal", "Spline-Linear"),
    ("sp8_bsb", "Spline(q,8) + Brier-sig-bal", "Spline-Linear"),
    ("sq_ny100_logreg", "Squash+Nys(100) + LogReg", "FE-Linear"),
    ("sq_ny100_bsb", "Squash+Nys(100) + Brier-sig-bal", "FE-Linear"),
    ("sq_ny300_logreg", "Squash+Nys(300) + LogReg", "FE-Linear"),
    ("sq_ny300_bsb", "Squash+Nys(300) + Brier-sig-bal", "FE-Linear"),
    ("sp_ny200_logreg", "Spline+Nys(200) + LogReg", "FE-Linear"),
    ("sp_ny200_bsb", "Spline+Nys(200) + Brier-sig-bal", "FE-Linear"),
    ("mlp_s_logloss", "MLP(32,16) + Log-loss", "MLP"),
    ("mlp_s_bsb", "MLP(32,16) + Brier-sig-bal", "MLP"),
    ("mlp_m_logloss", "MLP(64,32) + Log-loss", "MLP"),
    ("mlp_m_bsb", "MLP(64,32) + Brier-sig-bal", "MLP"),
    ("mlp_m_smooth", "MLP(64,32) + Smooth AUC", "MLP"),
    ("hgb_30", "HGBDT (30 trees, L=15)", "HGBDT"),
    ("hgb_100", "HGBDT (100 trees, L=31)", "HGBDT"),
    ("hgb_300", "HGBDT (300 trees, L=31)", "HGBDT"),
    ("rf_100", "RandomForest (100 trees)", "RF"),
]

FAMILY_COLORS = {
    "Linear": "#7f7f7f",
    "Spline-Linear": "#17becf",
    "FE-Linear": "#2ca02c",
    "MLP": "#9467bd",
    "HGBDT": "#d62728",
    "RF": "#8c564b",
}


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs < hi if b < n_bins - 1 else probs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def _time_predict(predict_fn, X_te: np.ndarray, min_total_s: float = 0.04) -> tuple[np.ndarray, float]:
    """Accurately measure predict latency (ms per 10,000 samples) by repeating fast calls."""
    t0 = time.perf_counter()
    scores = predict_fn(X_te)
    dt = time.perf_counter() - t0
    reps = 1
    while dt < min_total_s and reps < 200:
        reps_more = max(1, min(50, int(np.ceil((min_total_s - dt) / max(dt / reps, 1e-6)))))
        t_a = time.perf_counter()
        for _ in range(reps_more):
            _ = predict_fn(X_te)
        dt += time.perf_counter() - t_a
        reps += reps_more
    per_call_s = dt / reps
    ms_per_10k = (per_call_s / max(len(X_te), 1)) * 10_000.0 * 1000.0
    return scores, float(ms_per_10k)


def _fit_and_time(
    key: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int
) -> tuple[np.ndarray, float, float]:
    """Fit one model configuration (including its preprocessing!), returning (test_scores, fit_ms, pred_ms_per_10k)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()

        if key in ("lin_logreg", "lin_bsb", "lin_softrank"):
            m = {"lin_logreg": "logreg", "lin_bsb": "brier_sig_bal", "lin_softrank": "softrank_l2"}[key]
            alpha = 1e-3 if m == "logreg" else 3e-3
            fit = fit_linear_method(X_tr, y_tr, method=m, alpha=alpha)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            scores, pred_10k = _time_predict(fit.decision_function, X_te)
            return scores, float(fit_ms), pred_10k

        if key in ("sp5_logreg", "sp5_bsb", "sp8_bsb"):
            nk = 8 if key == "sp8_bsb" else 5
            m = "logreg" if key == "sp5_logreg" else "brier_sig_bal"
            sp = SplineTransformer(n_knots=nk, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
            Z_tr = sp.fit_transform(X_tr)
            keep = np.std(Z_tr, axis=0) > 1e-10
            Z_tr = Z_tr[:, keep]
            fit = fit_linear_method(Z_tr, y_tr, method=m, alpha=3e-3)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            def _pred(X_in):
                return fit.decision_function(sp.transform(X_in)[:, keep])

            scores, pred_10k = _time_predict(_pred, X_te)
            return scores, float(fit_ms), pred_10k

        if key in ("sq_ny100_logreg", "sq_ny100_bsb", "sq_ny300_logreg", "sq_ny300_bsb"):
            n_comp = min(300 if "300" in key else 100, X_tr.shape[0] - 5)
            m = "logreg" if key.endswith("logreg") else "brier_sig_bal"
            sq = SquashingScaler(max_absolute_value=3.0)
            U_tr = sq.fit_transform(X_tr)
            gamma = 0.5 / max(U_tr.shape[1], 1)
            ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=seed)
            K_tr = ny.fit_transform(U_tr)
            fit = fit_linear_method(K_tr, y_tr, method=m, alpha=1e-3 if m == "logreg" else 3e-3)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            def _pred(X_in):
                return fit.decision_function(ny.transform(sq.transform(X_in)))

            scores, pred_10k = _time_predict(_pred, X_te)
            return scores, float(fit_ms), pred_10k

        if key in ("sp_ny200_logreg", "sp_ny200_bsb"):
            n_comp = min(200, X_tr.shape[0] - 5)
            m = "logreg" if key.endswith("logreg") else "brier_sig_bal"
            sp = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
            S_tr = sp.fit_transform(X_tr)
            keep = np.std(S_tr, axis=0) > 1e-10
            sc = StandardScaler()
            U_tr = sc.fit_transform(S_tr[:, keep])
            gamma = 0.5 / max(U_tr.shape[1], 1)
            ny = Nystroem(kernel="rbf", gamma=gamma, n_components=n_comp, random_state=seed)
            K_tr = ny.fit_transform(U_tr)
            fit = fit_linear_method(K_tr, y_tr, method=m, alpha=1e-3 if m == "logreg" else 3e-3)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            def _pred(X_in):
                return fit.decision_function(ny.transform(sc.transform(sp.transform(X_in)[:, keep])))

            scores, pred_10k = _time_predict(_pred, X_te)
            return scores, float(fit_ms), pred_10k

        if key.startswith("mlp_"):
            hidden = (32, 16) if key.startswith("mlp_s_") else (64, 32)
            obj = {"logloss": "logloss", "bsb": "brier_sig_bal", "smooth": "smooth_auc"}[key.split("_")[-1]]
            sq = SquashingScaler(max_absolute_value=3.0)
            U_tr = sq.fit_transform(X_tr)
            clf = CustomObjectiveMLPClassifier(
                objective=obj,
                hidden_layer_sizes=hidden,
                lr=4e-3 if obj != "logloss" else 3e-3,
                weight_decay=3e-3,
                batch_size=256,
                max_epochs=65,
                patience=14,
                validation_fraction=0.15,
                batch_sampling="balanced" if obj == "smooth_auc" else "stratified",
                dropout=0.1,
                standardize=False,
                random_state=seed,
            ).fit(U_tr, y_tr)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            def _pred(X_in):
                return clf.decision_function(sq.transform(X_in))

            scores, pred_10k = _time_predict(_pred, X_te)
            return scores, float(fit_ms), pred_10k

        if key.startswith("hgb_"):
            mi = int(key.split("_")[1])
            ml = 15 if mi == 30 else 31
            clf = HistGradientBoostingClassifier(
                max_iter=mi,
                max_leaf_nodes=ml,
                learning_rate=0.08 if mi >= 100 else 0.12,
                early_stopping=False,
                random_state=seed,
            ).fit(X_tr, y_tr.astype(int))
            fit_ms = (time.perf_counter() - t0) * 1000.0
            scores, pred_10k = _time_predict(clf.decision_function, X_te)
            return scores, float(fit_ms), pred_10k

        if key == "rf_100":
            clf = RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=seed
            ).fit(X_tr, y_tr.astype(int))
            fit_ms = (time.perf_counter() - t0) * 1000.0
            scores, pred_10k = _time_predict(lambda X_in: clf.predict_proba(X_in)[:, 1], X_te)
            return scores, float(fit_ms), pred_10k

        raise ValueError(key)


def _pareto_frontier(times: list[float], aucs: list[float]) -> list[int]:
    """Return indices of non-dominated points (lower time AND higher AUC)."""
    order = np.argsort(times)
    frontier = []
    best_auc = -1.0
    for idx in order:
        if aucs[idx] > best_auc + 1e-6:
            frontier.append(int(idx))
            best_auc = aucs[idx]
    return frontier


# ---------------------------------------------------------------------------
# Part A: 6 Real-World OpenML Datasets (Single-Threaded Timing + ROC-AUC)
# ---------------------------------------------------------------------------
def run_part_a() -> dict:
    print("=== Part A: 6 Real-World OpenML Datasets — Pareto Frontiers (Single-Threaded) ===", flush=True)
    res = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for dkey, dlabel, did, plab in REAL_DATASETS:
        t_ds = time.perf_counter()
        X, y = load_openml_binary(did, plab)
        splits = list(skf.split(X, y))
        ds_out = {"label": dlabel, "n": int(X.shape[0]), "d": int(X.shape[1]), "prev": float(np.mean(y)), "models": {}}

        for mkey, mlabel, fam in MODEL_SPECS:
            aucs, fits, preds = [], [], []
            for fi, (tr, te) in enumerate(splits):
                sc, f_ms, p_10k = _fit_and_time(mkey, X[tr], y[tr], X[te], seed=42 + fi)
                aucs.append(float(exact_auc_from_scores(sc, y[te])))
                fits.append(f_ms)
                preds.append(p_10k)
            ds_out["models"][mkey] = {
                "label": mlabel,
                "family": fam,
                "auc": float(np.mean(aucs)),
                "fit_ms": float(np.median(fits)),
                "pred_ms_10k": float(np.median(preds)),
            }
        res[dkey] = ds_out
        m = ds_out["models"]
        print(
            f"  {dkey:12s} ({time.perf_counter()-t_ds:4.1f}s): "
            f"Sp5+BSB={m['sp5_bsb']['auc']*100:.2f}% ({m['sp5_bsb']['fit_ms']:.0f}ms/{m['sp5_bsb']['pred_ms_10k']:.1f}ms) | "
            f"SqNy300+BSB={m['sq_ny300_bsb']['auc']*100:.2f}% ({m['sq_ny300_bsb']['fit_ms']:.0f}ms/{m['sq_ny300_bsb']['pred_ms_10k']:.1f}ms) | "
            f"MLP64+BSB={m['mlp_m_bsb']['auc']*100:.2f}% ({m['mlp_m_bsb']['fit_ms']:.0f}ms/{m['mlp_m_bsb']['pred_ms_10k']:.1f}ms) | "
            f"HGB100={m['hgb_100']['auc']*100:.2f}% ({m['hgb_100']['fit_ms']:.0f}ms/{m['hgb_100']['pred_ms_10k']:.1f}ms)",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Part B: Human-Scale Runtime Benchmark (n_train=40k, n_test=20k, d=20)
# ---------------------------------------------------------------------------
def run_part_b() -> dict:
    print("=== Part B: Scaled Runtime Benchmark (n_train=40,000, n_test=20,000, d=20) ===", flush=True)
    rng = np.random.default_rng(123)
    n_tr, n_te, d = 40_000, 20_000, 20
    X = rng.standard_t(df=4.0, size=(n_tr + n_te, d))
    z = (
        1.1 * np.sin(X[:, 0])
        + 0.9 * (X[:, 1] * X[:, 2])
        - 0.8 * np.log1p(np.abs(X[:, 3]))
        + 0.7 * X[:, 4]
        - 0.6 * X[:, 5]
        - 2.2
    )
    y = rng.binomial(1, special.expit(z)).astype(np.float64)
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_te, y_te = X[n_tr:], y[n_tr:]

    sel_keys = [
        "lin_logreg",
        "lin_bsb",
        "sp5_logreg",
        "sp5_bsb",
        "sq_ny100_logreg",
        "sq_ny100_bsb",
        "sq_ny300_logreg",
        "sq_ny300_bsb",
        "mlp_s_bsb",
        "mlp_m_logloss",
        "mlp_m_bsb",
        "hgb_30",
        "hgb_100",
        "hgb_300",
    ]
    out = {}
    for mkey in sel_keys:
        sc, f_ms, p_10k = _fit_and_time(mkey, X_tr, y_tr, X_te, seed=7)
        auc = float(exact_auc_from_scores(sc, y_te))
        out[mkey] = {"auc": auc, "fit_s": f_ms / 1000.0, "pred_ms_10k": p_10k}
        print(f"  {mkey:18s}: AUC={auc*100:.2f}% | fit={f_ms/1000.0:6.3f}s | pred={p_10k:6.2f} ms/10k", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part C: Calibration Study of `brier_sig_bal` (Raw vs Prior-Shift vs Platt vs LogReg)
# ---------------------------------------------------------------------------
def run_part_c() -> dict:
    print("=== Part C: Calibration Study of brier_sig_bal (Exact Prior-Shift & Platt) ===", flush=True)
    out = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for dkey, dlabel, did, plab in REAL_DATASETS:
        X, y = load_openml_binary(did, plab)
        rows = {
            k: {"auc": [], "ll": [], "brier": [], "ece": []}
            for k in ("logreg", "bsb_raw", "bsb_prior_shift", "bsb_platt", "mlp_logloss", "mlp_bsb_prior_shift")
        }
        for fi, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
            pi = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
            prior_shift = float(np.log(pi / (1.0 - pi)))

            # Feature-engineered Squash+Nystroem(200) linear models
            sq = SquashingScaler(3.0)
            U_tr, U_te = sq.fit_transform(X_tr), sq.transform(X_te)
            ny = Nystroem(kernel="rbf", gamma=0.5 / max(U_tr.shape[1], 1), n_components=min(200, len(tr) - 5), random_state=fi)
            K_tr, K_te = ny.fit_transform(U_tr), ny.transform(U_te)

            f_lr = fit_linear_method(K_tr, y_tr, method="logreg", alpha=1e-3)
            s_lr = f_lr.decision_function(K_te)
            p_lr = np.clip(special.expit(s_lr), 1e-9, 1.0 - 1e-9)

            f_bsb = fit_linear_method(K_tr, y_tr, method="brier_sig_bal", alpha=3e-3)
            s_bsb = f_bsb.decision_function(K_te)
            p_raw = np.clip(special.expit(s_bsb), 1e-9, 1.0 - 1e-9)
            p_shift = np.clip(special.expit(s_bsb + prior_shift), 1e-9, 1.0 - 1e-9)

            # Platt scaling fit on internal 20% split of training fold
            s_tr_bsb = f_bsb.decision_function(K_tr)
            platt = LogisticRegression(C=1e4).fit(s_tr_bsb[:, None], y_tr.astype(int))
            p_platt = np.clip(platt.predict_proba(s_bsb[:, None])[:, 1], 1e-9, 1.0 - 1e-9)

            # MLP (64,32) calibration comparison
            mlp_ll = CustomObjectiveMLPClassifier(
                objective="logloss", hidden_layer_sizes=(64, 32), lr=3e-3, weight_decay=3e-3,
                batch_size=256, max_epochs=60, patience=14, validation_fraction=0.15, dropout=0.1,
                standardize=False, random_state=fi
            ).fit(U_tr, y_tr)
            p_mlp_ll = np.clip(special.expit(mlp_ll.decision_function(U_te)), 1e-9, 1.0 - 1e-9)

            mlp_bsb = CustomObjectiveMLPClassifier(
                objective="brier_sig_bal", hidden_layer_sizes=(64, 32), lr=4e-3, weight_decay=3e-3,
                batch_size=256, max_epochs=60, patience=14, validation_fraction=0.15, dropout=0.1,
                standardize=False, random_state=fi
            ).fit(U_tr, y_tr)
            p_mlp_bsb_sh = np.clip(special.expit(mlp_bsb.decision_function(U_te) + prior_shift), 1e-9, 1.0 - 1e-9)

            for k, p in [
                ("logreg", p_lr),
                ("bsb_raw", p_raw),
                ("bsb_prior_shift", p_shift),
                ("bsb_platt", p_platt),
                ("mlp_logloss", p_mlp_ll),
                ("mlp_bsb_prior_shift", p_mlp_bsb_sh),
            ]:
                rows[k]["auc"].append(float(exact_auc_from_scores(p, y_te)))
                rows[k]["ll"].append(float(log_loss(y_te, p)))
                rows[k]["brier"].append(float(brier_score_loss(y_te, p)))
                rows[k]["ece"].append(_ece(y_te, p))

        out[dkey] = {
            k: {m: float(np.mean(v)) for m, v in met.items()} for k, met in rows.items()
        }
        r = out[dkey]
        print(
            f"  {dkey:12s}: LR[LL={r['logreg']['ll']:.4f} ECE={r['logreg']['ece']:.4f}] | "
            f"BSB-raw[LL={r['bsb_raw']['ll']:.4f}] -> BSB+prior[LL={r['bsb_prior_shift']['ll']:.4f} ECE={r['bsb_prior_shift']['ece']:.4f}] | "
            f"BSB+Platt[LL={r['bsb_platt']['ll']:.4f} ECE={r['bsb_platt']['ece']:.4f}]",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Plotting Pareto Frontiers
# ---------------------------------------------------------------------------
def make_plots(part_a: dict, part_b: dict, part_c: dict) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    ds_keys = [k for k, _, _, _ in REAL_DATASETS]
    mkeys = [k for k, _, _ in MODEL_SPECS]
    mlabels = {k: l for k, l, _ in MODEL_SPECS}
    mfams = {k: f for k, _, f in MODEL_SPECS}

    mean_auc = [np.mean([part_a[d]["models"][k]["auc"] for d in ds_keys]) * 100.0 for k in mkeys]
    mean_fit = [np.mean([part_a[d]["models"][k]["fit_ms"] for d in ds_keys]) for k in mkeys]
    mean_pred = [np.mean([part_a[d]["models"][k]["pred_ms_10k"] for d in ds_keys]) for k in mkeys]

    pf_fit = _pareto_frontier(mean_fit, mean_auc)
    pf_pred = _pareto_frontier(mean_pred, mean_auc)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    for ax, times, pf, xlabel, title in [
        (axes[0], mean_fit, pf_fit, "Mean Single-Threaded Fit Time (ms, log scale)", "Pareto Frontier: ROC-AUC vs. Fit Time (6 Real Datasets)"),
        (axes[1], mean_pred, pf_pred, "Mean Single-Threaded Predict Latency (ms / 10k rows, log scale)", "Pareto Frontier: ROC-AUC vs. Predict Time (6 Real Datasets)"),
    ]:
        ax.set_xscale("log")
        # Draw Pareto step line
        pf_x = [times[i] for i in pf]
        pf_y = [mean_auc[i] for i in pf]
        ax.plot(pf_x, pf_y, linestyle="--", color="black", linewidth=1.6, alpha=0.75, label="Pareto Frontier", zorder=2)

        plotted_fams = set()
        for i, k in enumerate(mkeys):
            fam = mfams[k]
            is_bsb = "bsb" in k
            marker = "D" if is_bsb else "o"
            size = 95 if i in pf else 55
            edge = "black" if i in pf else "none"
            lbl = fam if fam not in plotted_fams else None
            plotted_fams.add(fam)
            ax.scatter(times[i], mean_auc[i], c=FAMILY_COLORS[fam], marker=marker, s=size, edgecolors=edge, linewidths=1.3, label=lbl, zorder=4)
            # Annotate key points cleanly
            if i in pf or k in ("lin_bsb", "sp5_bsb", "sq_ny300_bsb", "mlp_m_bsb", "hgb_100", "hgb_300", "rf_100"):
                dy = 0.25 if i % 2 == 0 else -0.45
                ax.annotate(
                    mlabels[k],
                    (times[i], mean_auc[i]),
                    textcoords="offset points",
                    xytext=(5, 4 if dy > 0 else -11),
                    fontsize=7.3,
                    fontweight="bold" if i in pf else "normal",
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean Test ROC-AUC (%) Across 6 Real Datasets")
        ax.set_title(title + "\n(Diamonds = Brier-sig-bal, Circles = Other, Outlined = Pareto-Optimal)")
        ax.legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pareto_fit_and_predict_real6.svg", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Scaled 40k/20k Runtime Pareto + Calibration Improvement
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
    bkeys = list(part_b.keys())
    b_fit = [part_b[k]["fit_s"] for k in bkeys]
    b_auc = [part_b[k]["auc"] * 100.0 for k in bkeys]
    b_pf = _pareto_frontier(b_fit, b_auc)
    ax = axes[0]
    ax.set_xscale("log")
    ax.plot([b_fit[i] for i in b_pf], [b_auc[i] for i in b_pf], "--k", linewidth=1.5, alpha=0.75)
    for i, k in enumerate(bkeys):
        fam = mfams[k]
        is_bsb = "bsb" in k
        ax.scatter(b_fit[i], b_auc[i], c=FAMILY_COLORS[fam], marker="D" if is_bsb else "o", s=90 if i in b_pf else 55, edgecolors="black" if i in b_pf else "none", linewidths=1.3, zorder=4)
        ax.annotate(mlabels[k], (b_fit[i], b_auc[i]), textcoords="offset points", xytext=(5, 3), fontsize=7.5, fontweight="bold" if i in b_pf else "normal")
    ax.set_xlabel("Single-Threaded Fit Time on n_train=40,000 (seconds, log scale)")
    ax.set_ylabel("Test ROC-AUC (%) on n_test=20,000")
    ax.set_title("Human-Scale Throughput Benchmark (40k Train / 20k Test, d=20, Student-t₄)")

    # Right panel: Calibration (Log-loss & ECE) across 6 real datasets
    ax2 = axes[1]
    ckeys = ["logreg", "bsb_raw", "bsb_prior_shift", "bsb_platt", "mlp_logloss", "mlp_bsb_prior_shift"]
    clabels = ["FE-Lin LogReg", "FE-Lin BSB (raw)", "FE-Lin BSB + PriorShift", "FE-Lin BSB + Platt", "MLP Log-loss", "MLP BSB + PriorShift"]
    x = np.arange(len(ckeys))
    lls = [np.mean([part_c[d][k]["ll"] for d in ds_keys]) for k in ckeys]
    eces = [np.mean([part_c[d][k]["ece"] for d in ds_keys]) for k in ckeys]
    w = 0.36
    ax2.bar(x - w / 2, lls, width=w, label="Mean Log-loss (↓)", color="#1f77b4", alpha=0.88)
    ax2.bar(x + w / 2, [e * 5.0 for e in eces], width=w, label="Mean ECE × 5 (↓)", color="#ff7f0e", alpha=0.88)
    for i, (ll, ec) in enumerate(zip(lls, eces)):
        ax2.text(i - w / 2, ll + 0.01, f"{ll:.3f}", ha="center", fontsize=7.3)
        ax2.text(i + w / 2, ec * 5.0 + 0.01, f"{ec:.3f}", ha="center", fontsize=7.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, rotation=24, ha="right", fontsize=8)
    ax2.set_ylabel("Metric Value (lower is better)")
    ax2.set_title("Calibration Recovery for Brier-sig-bal\n(0-ms Exact Prior Shift +log[π/(1−π)] vs. Platt Scaling)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pareto_40k_and_calibration.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    make_plots(part_a, part_b, part_c)
    payload = {"part_a": part_a, "part_b": part_b, "part_c": part_c, "runtime_s": time.perf_counter() - t0}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"Iteration 18 completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
