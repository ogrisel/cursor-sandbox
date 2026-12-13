"""Iteration 05: Feature engineering vs. bounded direct ROC-AUC under subpopulation misspecification.

Evaluates whether standard scikit-learn feature-engineering pipelines (PowerTransformer,
SplineTransformer, Nystroem RBF, PolynomialFeatures) recover ROC-AUC on the high-leverage
minority subpopulation DGP (`make_nonlinear_subpopulation`) and on two overlapping-minority
controls, compared against raw linear models (`logreg`, Blondel `softrank_l2`),
HistGradientBoostingClassifier, and the closed-form Bayes-optimal scorer.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, log_expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    PowerTransformer,
    SplineTransformer,
    StandardScaler,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval_harness import select_alpha_cv  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "05-feature-engineering-subpopulation"
D = 10
SIGMA = 0.4
SOFT_ALPHAS = np.logspace(-4, 2, 9)


def _w_and_e() -> tuple[np.ndarray, np.ndarray]:
    w = np.zeros(D)
    w[0], w[1], w[2] = 1.0, 0.8, -0.6
    w /= np.linalg.norm(w)
    e = np.zeros(D)
    e[3] = 1.0
    e -= (e @ w) * w
    e /= np.linalg.norm(e)
    return w, e


def gen_subpop(n: int, rng: np.random.Generator, frac: float = 0.15, lev: float = 5.0):
    """Mirror of src/dgp.py::make_nonlinear_subpopulation with group membership and mixture params."""
    w, e = _w_and_e()
    n_out = max(4, int(round(n * frac)))
    n_main = n - n_out
    n1 = n_out // 2
    n0 = n_out - n1
    Xm = rng.standard_normal((n_main, D))
    ym = (rng.random(n_main) < expit(3.0 * Xm @ w)).astype(float)
    mu1 = -lev * w + 0.5 * lev * e
    mu0 = lev * w - 0.5 * lev * e
    Xo1 = rng.standard_normal((n1, D)) * SIGMA + mu1
    Xo0 = rng.standard_normal((n0, D)) * SIGMA + mu0
    X = np.vstack([Xm, Xo1, Xo0])
    y = np.concatenate([ym, np.ones(n1), np.zeros(n0)])
    g = np.concatenate([np.zeros(n_main), np.ones(n_out)])
    perm = rng.permutation(n)
    info = dict(n=n, n_main=n_main, n1=n1, n0=n0, w=w, mu1=mu1, mu0=mu0)
    return X[perm], y[perm], g[perm], info


def bayes_subpop(X: np.ndarray, info: dict) -> np.ndarray:
    """Closed-form log-odds of the high-leverage minority mixture."""
    w, n, n_main, n1, n0 = info["w"], info["n"], info["n_main"], info["n1"], info["n0"]
    z = 3.0 * X @ w
    log_main = -0.5 * np.sum(X**2, axis=1) - 0.5 * D * np.log(2 * np.pi)

    def log_comp(mu):
        return (
            -0.5 * np.sum((X - mu) ** 2, axis=1) / SIGMA**2
            - 0.5 * D * np.log(2 * np.pi * SIGMA**2)
        )

    lp1 = np.logaddexp(
        np.log(n_main / n) + log_main + log_expit(z),
        np.log(n1 / n) + log_comp(info["mu1"]),
    )
    lp0 = np.logaddexp(
        np.log(n_main / n) + log_main + log_expit(-z),
        np.log(n0 / n) + log_comp(info["mu0"]),
    )
    return lp1 - lp0


def gen_overlap(n: int, rng: np.random.Generator, frac: float = 0.15):
    """Reversed-label minority drawn from the same N(0, I) covariate distribution as the majority."""
    w, _ = _w_and_e()
    n_out = max(4, int(round(n * frac)))
    n_main = n - n_out
    X = rng.standard_normal((n, D))
    z = X @ w
    p = np.empty(n)
    p[:n_main] = expit(3.0 * z[:n_main])
    p[n_main:] = expit(-3.0 * z[n_main:])
    y = (rng.random(n) < p).astype(float)
    g = np.concatenate([np.zeros(n_main), np.ones(n_out)])
    perm = rng.permutation(n)
    info = dict(w=w, pi_main=n_main / n)
    return X[perm], y[perm], g[perm], info


def bayes_overlap(X: np.ndarray, info: dict) -> np.ndarray:
    z = X @ info["w"]
    a = np.log(info["pi_main"])
    b = np.log(1.0 - info["pi_main"])
    lp1 = np.logaddexp(a + log_expit(3.0 * z), b + log_expit(-3.0 * z))
    lp0 = np.logaddexp(a + log_expit(-3.0 * z), b + log_expit(3.0 * z))
    return lp1 - lp0


def auc_triplet(s: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    return (
        float(roc_auc_score(y, s)),
        float(roc_auc_score(y[g == 0], s[g == 0])),
        float(roc_auc_score(y[g == 1], s[g == 1])),
    )


def cv_pipe(pipe, grid, X_tr, y_tr):
    gs = GridSearchCV(
        pipe,
        grid,
        scoring="roc_auc",
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
        n_jobs=1,
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def run_methods(X_tr, y_tr, X_te, y_te, g_te, seed: int) -> dict[str, tuple[float, float, float]]:
    C = {"logisticregression__C": np.logspace(-3, 3, 7)}
    out: dict[str, tuple[float, float, float]] = {}

    def score_of(est):
        if hasattr(est, "decision_function"):
            return est.decision_function(X_te)
        return est.predict_proba(X_te)[:, 1]

    specs = {
        "logreg (raw)": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            C,
        ),
        "logreg + PowerTransformer": (
            make_pipeline(
                StandardScaler(),
                PowerTransformer(method="yeo-johnson"),
                LogisticRegression(max_iter=5000),
            ),
            C,
        ),
        "logreg + SplineTransformer": (
            make_pipeline(
                StandardScaler(),
                SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear"),
                LogisticRegression(max_iter=5000),
            ),
            C,
        ),
        "logreg + Nystroem RBF": (
            make_pipeline(
                StandardScaler(),
                Nystroem(kernel="rbf", n_components=300, random_state=seed),
                LogisticRegression(max_iter=5000),
            ),
            {**C, "nystroem__gamma": [0.01, 0.03, 0.1, 0.3]},
        ),
        "logreg + PolynomialFeatures(2)": (
            make_pipeline(
                StandardScaler(),
                PolynomialFeatures(2),
                LogisticRegression(max_iter=5000),
            ),
            C,
        ),
    }
    for name, (pipe, grid) in specs.items():
        est = cv_pipe(pipe, grid, X_tr, y_tr)
        out[name] = auc_triplet(score_of(est), y_te, g_te)

    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X_tr, y_tr)
    out["HistGradientBoosting"] = auc_triplet(hgb.predict_proba(X_te)[:, 1], y_te, g_te)

    fit, _, _ = select_alpha_cv(
        X_tr, y_tr, method="softrank_l2", alphas=SOFT_ALPHAS, n_splits=3, seed=seed
    )
    out["Blondel softrank_l2 (raw)"] = auc_triplet(fit.decision_function(X_te), y_te, g_te)

    sp = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear"),
    ).fit(X_tr)
    Str, Ste = sp.transform(X_tr), sp.transform(X_te)
    fit, _, _ = select_alpha_cv(
        Str, y_tr, method="softrank_l2", alphas=SOFT_ALPHAS, n_splits=3, seed=seed
    )
    out["Blondel softrank_l2 + Spline"] = auc_triplet(fit.decision_function(Ste), y_te, g_te)
    return out


def plot_results(results: dict) -> None:
    scenarios = [
        ("subpop_n2000", "High-leverage minority\n(lev=5, n=2000)"),
        ("subpop_n500", "High-leverage minority\n(lev=5, n=500)"),
        ("overlap_offset_n2000", "Weak-offset minority\n(lev=1, n=2000)"),
        ("overlap_full_n2000", "Fully overlapping minority\n(unidentifiable, n=2000)"),
    ]
    methods = [
        "logreg (raw)",
        "Blondel softrank_l2 (raw)",
        "logreg + PowerTransformer",
        "logreg + PolynomialFeatures(2)",
        "logreg + SplineTransformer",
        "Blondel softrank_l2 + Spline",
        "logreg + Nystroem RBF",
        "HistGradientBoosting",
    ]
    colors = [
        "#1f77b4",
        "#d62728",
        "#7f7f7f",
        "#8c564b",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#17becf",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), sharey=True)
    y_pos = np.arange(len(methods))

    for ax, (key, title) in zip(axes, scenarios):
        sc = results[key]
        means = [100.0 * float(np.mean(sc[m]["all"])) for m in methods]
        stds = [100.0 * float(np.std(sc[m]["all"])) for m in methods]
        bayes = 100.0 * float(np.mean(sc["Bayes-optimal"]["all"]))

        ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.88, capsize=3)
        ax.axvline(bayes, color="#111111", linestyle="--", linewidth=1.4, label=f"Bayes ({bayes:.1f}%)")
        for idx, val in enumerate(means):
            ax.text(val + 0.6, idx, f"{val:.1f}", va="center", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(55, 100)
        ax.set_xlabel("Test ROC-AUC (%)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(methods, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Feature Engineering vs. Bounded Direct ROC-AUC under Subpopulation Misspecification (5 seeds)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fe_subpop_comparison.svg", bbox_inches="tight")
    art = Path("/opt/cursor/artifacts")
    if art.exists():
        fig.savefig(art / "05_fe_subpop_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = [
        dict(key="subpop_n2000", kind="subpop", n=2000, frac=0.15, lev=5.0),
        dict(key="subpop_n500", kind="subpop", n=500, frac=0.15, lev=5.0),
        dict(key="overlap_offset_n2000", kind="subpop", n=2000, frac=0.15, lev=1.0),
        dict(key="overlap_full_n2000", kind="overlap", n=2000, frac=0.15, lev=0.0),
    ]
    n_seeds = 5
    results = {}

    for sc in scenarios:
        t0 = time.perf_counter()
        rows = []
        for seed in range(n_seeds):
            rng_tr = np.random.default_rng(1000 + seed)
            rng_te = np.random.default_rng(777 + seed)
            if sc["kind"] == "subpop":
                X_tr, y_tr, _, _ = gen_subpop(sc["n"], rng_tr, frac=sc["frac"], lev=sc["lev"])
                X_te, y_te, g_te, info = gen_subpop(40000, rng_te, frac=sc["frac"], lev=sc["lev"])
                bayes_s = bayes_subpop(X_te, info)
            else:
                X_tr, y_tr, _, _ = gen_overlap(sc["n"], rng_tr, frac=sc["frac"])
                X_te, y_te, g_te, info = gen_overlap(40000, rng_te, frac=sc["frac"])
                bayes_s = bayes_overlap(X_te, info)

            r = run_methods(X_tr, y_tr, X_te, y_te, g_te, seed)
            r["Bayes-optimal"] = auc_triplet(bayes_s, y_te, g_te)
            r["Oracle linear w"] = auc_triplet(X_te @ info["w"], y_te, g_te)
            rows.append(r)

        names = list(rows[0].keys())
        summary = {}
        for nm in names:
            arr = np.array([row[nm] for row in rows])
            summary[nm] = dict(
                all=arr[:, 0].tolist(),
                main=arr[:, 1].tolist(),
                minority=arr[:, 2].tolist(),
            )
        results[sc["key"]] = summary
        print(f"Finished {sc['key']} in {time.perf_counter() - t0:.1f}s")

    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    plot_results(results)
    print(f"Saved results and figure to {OUT_DIR}")


if __name__ == "__main__":
    main()
