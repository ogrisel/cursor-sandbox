"""Iteration 16: Educational Deep Dive into Setting 2 — Root Causes of Direct ROC-AUC Gains
under Extreme Kurtosis, Positive-Unlabeled (PU) False Negatives, and MNAR Tail Noise.

Part A (Extreme Kurtosis / Heavy Tails):
  - Sweeps Student-t degrees of freedom (nu in {inf, 10, 5, 3, 2.2}) AND skewed lognormal
    heavy-tail exponent (sigma_x in {0.3, 0.7, 1.1, 1.5, 1.9}, kurtosis 0 -> 1000+).
  - Measures: Test ROC-AUC, cosine alignment cos(w_hat, w*), and Top-1% tail gradient
    leverage share across logreg, logreg_bal, brier_sig_bal, pair_sq, smooth_auc, softrank_l2.
  - Also computes the exact same Top-1% tail gradient leverage diagnostic on real-world `jm1`.

Part B (Positive-Unlabeled One-Sided False Negatives):
  - Demonstrates the exact concave log-odds ceiling logit(c * eta) <= log(c / (1 - c)).
  - Sweeps labeling propensity c in {1.0, 0.7, 0.5, 0.35, 0.2} on BOTH:
      (i) Elliptical Gaussian X (Brillinger's theorem holds: linear logreg survives!)
      (ii) Non-elliptical skewed/heteroscedastic X (Brillinger breaks: logreg tilts away from w*!)
  - Measures: Clean test ROC-AUC and cosine alignment cos(w_hat, w*).

Part C (MNAR Tail Label Noise):
  - Sweeps upper-tail flip probability rho_tail in {0.0, 0.15, 0.30, 0.45, 0.60} on top-15%
    true-score region (modeling intervention/audit confounding or tail misannotation).
  - Visualizes observed posterior dip eta_tilde(z), per-sample gradient profile |g(z)|,
    hyperplane alignment cos(w_hat, w*), and clean test ROC-AUC.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy import special
from scipy.stats import kurtosis
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import fit_linear_method, fit_regularization_path
from src.preprocessing import load_openml_binary
from src.soft_rank import exact_auc_from_scores, softrank_auc_loss_and_grad

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "16-setting2-root-causes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ("logreg", "logreg_bal", "brier_sig_bal", "pair_sq", "smooth_auc", "softrank_l2")
METHOD_LABELS = {
    "logreg": "Log-loss",
    "logreg_bal": "Log-loss (bal.)",
    "brier_sig_bal": "Brier-sig (bal.)",
    "pair_sq": "Pairwise Sq.",
    "smooth_auc": "Smooth AUC",
    "softrank_l2": "Blondel SoftRank-L2",
}
METHOD_COLORS = {
    "logreg": "#1f77b4",
    "logreg_bal": "#17becf",
    "brier_sig_bal": "#9467bd",
    "pair_sq": "#8c564b",
    "smooth_auc": "#ff7f0e",
    "softrank_l2": "#d62728",
}
ALPHAS = np.logspace(-4, 2, 10)


def _select_alpha(X_tr: np.ndarray, y_tr: np.ndarray, method: str, seed: int):
    alphas_desc = np.sort(ALPHAS)[::-1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    sc = np.zeros((3, len(alphas_desc)), dtype=np.float64)
    for fi, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
        fits = fit_regularization_path(X_tr[tr], y_tr[tr], method=method, alphas=alphas_desc)
        for ai, f in enumerate(fits):
            sc[fi, ai] = exact_auc_from_scores(f.decision_function(X_tr[va]), y_tr[va])
    bi = int(np.argmax(np.mean(sc, axis=0)))
    full_fits = fit_regularization_path(X_tr, y_tr, method=method, alphas=alphas_desc[: bi + 1])
    return full_fits[-1], float(alphas_desc[bi])


def _score_grads_at_fit(fit, X: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    """Per-sample score gradient |dL/ds_i| evaluated at the fitted model."""
    s = fit.decision_function(X)
    y_f = np.asarray(y, dtype=np.float64)
    y_b = y_f > 0.5
    n = len(y_f)
    n1 = max(int(np.sum(y_b)), 1)
    n0 = max(n - n1, 1)

    if method == "logreg":
        return (special.expit(s) - y_f) / n
    if method == "logreg_bal":
        sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        return sw * (special.expit(s) - y_f)
    if method == "brier_sig_bal":
        sw = np.where(y_b, 0.5 / n1, 0.5 / n0)
        p = special.expit(s)
        return 2.0 * sw * (p - y_f) * p * (1.0 - p)
    if method == "pair_sq":
        s1, s0 = s[y_b], s[~y_b]
        m1, m0 = float(np.mean(s1)), float(np.mean(s0))
        g = np.empty(n, dtype=np.float64)
        g[y_b] = (2.0 / n1) * ((s1 - m0) - 1.0)
        g[~y_b] = (2.0 / n0) * ((s0 - m1) + 1.0)
        return g
    if method == "smooth_auc":
        # Exact pairwise sigmoid gradient (subsampled if huge)
        idx1 = np.nonzero(y_b)[0]
        idx0 = np.nonzero(~y_b)[0]
        if n1 * n0 > 2_000_000:
            rng = np.random.default_rng(0)
            sub0 = rng.choice(idx0, size=min(len(idx0), 1000), replace=False)
            diff = s[idx1, None] - s[None, sub0]
            sig = special.expit(-diff)
            dp = sig * (1.0 - sig)
            g = np.zeros(n, dtype=np.float64)
            g[idx1] = -np.mean(dp, axis=1) / n1
            sub1 = rng.choice(idx1, size=min(len(idx1), 1000), replace=False)
            diff2 = s[sub1, None] - s[None, idx0]
            sig2 = special.expit(-diff2)
            g[idx0] = np.mean(sig2 * (1.0 - sig2), axis=0) / n0
            return g
        diff = s[idx1, None] - s[None, idx0]
        sig = special.expit(-diff)
        dp = sig * (1.0 - sig)
        g = np.zeros(n, dtype=np.float64)
        g[idx1] = -np.sum(dp, axis=1) / (n1 * n0)
        g[idx0] = np.sum(dp, axis=0) / (n1 * n0)
        return g
    if method == "softrank_l2":
        _, g = softrank_auc_loss_and_grad(s, y_f, eps=1.0, regularization="l2")
        return g
    raise ValueError(method)


def _tail_leverage_share(fit, X: np.ndarray, y: np.ndarray, method: str, top_frac: float = 0.01) -> float:
    """Fraction of total L2 gradient norm sum_i ||g_i x_i|| contributed by top-1% ||x_i|| samples."""
    Xs = (X - fit.mean) / fit.std
    g = _score_grads_at_fit(fit, X, y, method)
    x_norm = np.linalg.norm(Xs, axis=1)
    torque = np.abs(g) * x_norm
    tot = float(np.sum(torque)) + 1e-30
    k = max(1, int(np.ceil(top_frac * len(x_norm))))
    top_idx = np.argpartition(x_norm, -k)[-k:]
    return float(np.sum(torque[top_idx]) / tot)


def _cos_align(fit, w_true: np.ndarray) -> float:
    # Convert standardized fit.w back to raw-feature coordinates: s(x) = ((x - mean)/std) @ w + b
    w_raw = fit.w / fit.std
    return float(np.dot(w_raw, w_true) / ((np.linalg.norm(w_raw) + 1e-12) * (np.linalg.norm(w_true) + 1e-12)))


# ---------------------------------------------------------------------------
# Part A: Extreme Kurtosis & Heavy Tails (Symmetric t_nu + Skewed LogNormal + Real jm1)
# ---------------------------------------------------------------------------
def _run_kurtosis_point(kind: str, param: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 1500, 3000, 10
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:4] = np.array([1.2, -1.0, 0.8, -0.6])
    w_true /= np.linalg.norm(w_true)

    def _sample(n: int, noisy: bool):
        if kind == "student_t":
            if np.isinf(param):
                X = rng.normal(0.0, 1.0, size=(n, d))
            else:
                X = rng.standard_t(df=param, size=(n, d))
                # Normalize scale to unit MAD so bulk SNR stays constant while tails explode
                X = X / np.sqrt(param / max(param - 2.0, 0.25))
            z = 1.6 * (X @ w_true)
        else:  # skewed_lognormal (mimicking jm1)
            G = rng.normal(0.0, 1.0, size=(n, d))
            X = np.exp(param * G)
            # True risk is linear in standardized rank/log-scale + moderate linear component
            # Using linear z in G makes raw-X linear model misspecified in tails, just like jm1!
            # Wait: let's keep true signal linear in raw X? No, in real jm1, extreme tail points have
            # huge ||x|| while true log-odds saturates (logarithmic in x)! Let's test BOTH:
            # Here true z = 1.6 * (G @ w_true), and observed features are X = exp(param * G) (skewed heavy tail)
            z = 1.6 * (G @ w_true) - 1.2  # ~25% positive, mimicking jm1!
        p = special.expit(z)
        y_clean = rng.binomial(1, p).astype(np.float64)
        if noisy:
            flips = rng.random(n) < 0.15
            y_obs = np.where(flips, 1.0 - y_clean, y_clean)
        else:
            y_obs = y_clean
        return X, y_obs, y_clean

    X_tr, y_tr, _ = _sample(n_tr, noisy=(kind == "student_t"))
    X_te, _, y_te = _sample(n_te, noisy=False)
    Xs = (X_tr - X_tr.mean(0)) / (X_tr.std(0) + 1e-12)
    emp_kurt = float(np.nanpercentile(kurtosis(Xs, axis=0, fisher=True), 90))

    res = {"emp_kurt": emp_kurt, "methods": {}}
    for m in METHODS:
        fit, _ = _select_alpha(X_tr, y_tr, m, seed=seed + 10)
        auc = float(exact_auc_from_scores(fit.decision_function(X_te), y_te))
        cos = _cos_align(fit, w_true) if kind == "student_t" else float("nan")
        lev = _tail_leverage_share(fit, X_tr, y_tr, m, top_frac=0.01)
        res["methods"][m] = {"auc": auc, "cos": cos, "tail_lev": lev}
    return res


def run_part_a() -> dict:
    print("=== Part A: Extreme Kurtosis & Heavy-Tail Leverage Dissection ===", flush=True)
    t_dfs = [float("inf"), 10.0, 5.0, 3.0, 2.2]
    ln_sigmas = [0.2, 0.6, 1.0, 1.4, 1.8]
    out = {"student_t": {}, "skewed_lognormal": {}, "real_jm1": {}}

    for nu in t_dfs:
        runs = Parallel(n_jobs=4)(delayed(_run_kurtosis_point)("student_t", nu, s) for s in range(6))
        key = "inf" if np.isinf(nu) else f"{nu:.1f}"
        out["student_t"][key] = {
            "emp_kurt": float(np.mean([r["emp_kurt"] for r in runs])),
            "methods": {
                m: {
                    "auc": float(np.mean([r["methods"][m]["auc"] for r in runs])),
                    "cos": float(np.mean([r["methods"][m]["cos"] for r in runs])),
                    "tail_lev": float(np.mean([r["methods"][m]["tail_lev"] for r in runs])),
                }
                for m in METHODS
            },
        }
        r = out["student_t"][key]["methods"]
        print(
            f"  Student-t (nu={key:>3s}, kurt={out['student_t'][key]['emp_kurt']:6.1f}): "
            f"LL={r['logreg']['auc']*100:.2f} (lev={r['logreg']['tail_lev']*100:4.1f}%) | "
            f"BSB={r['brier_sig_bal']['auc']*100:.2f} (lev={r['brier_sig_bal']['tail_lev']*100:4.1f}%) | "
            f"SR={r['softrank_l2']['auc']*100:.2f} (lev={r['softrank_l2']['tail_lev']*100:4.1f}%)",
            flush=True,
        )

    for sig in ln_sigmas:
        runs = Parallel(n_jobs=4)(delayed(_run_kurtosis_point)("skewed_lognormal", sig, s) for s in range(6))
        key = f"{sig:.1f}"
        out["skewed_lognormal"][key] = {
            "emp_kurt": float(np.mean([r["emp_kurt"] for r in runs])),
            "methods": {
                m: {
                    "auc": float(np.mean([r["methods"][m]["auc"] for r in runs])),
                    "tail_lev": float(np.mean([r["methods"][m]["tail_lev"] for r in runs])),
                }
                for m in METHODS
            },
        }
        r = out["skewed_lognormal"][key]["methods"]
        print(
            f"  LogNormal (sig={key}, kurt={out['skewed_lognormal'][key]['emp_kurt']:6.1f}): "
            f"LL={r['logreg']['auc']*100:.2f} (lev={r['logreg']['tail_lev']*100:4.1f}%) | "
            f"BSB={r['brier_sig_bal']['auc']*100:.2f} (lev={r['brier_sig_bal']['tail_lev']*100:4.1f}%) | "
            f"SR={r['softrank_l2']['auc']*100:.2f} (lev={r['softrank_l2']['tail_lev']*100:4.1f}%)",
            flush=True,
        )

    # Real jm1 tail gradient leverage diagnostic
    X_jm1, y_jm1 = load_openml_binary(1053, "True")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(skf.split(X_jm1, y_jm1))
    for m in ("logreg", "logreg_bal", "brier_sig_bal", "pair_sq", "softrank_l2"):
        fit, a = _select_alpha(X_jm1[tr], y_jm1[tr], m, seed=42)
        auc = float(exact_auc_from_scores(fit.decision_function(X_jm1[te]), y_jm1[te]))
        lev = _tail_leverage_share(fit, X_jm1[tr], y_jm1[tr], m, top_frac=0.01)
        out["real_jm1"][m] = {"auc": auc, "tail_lev": lev, "alpha": a}
    print(
        "  Real jm1 (top-1% tail leverage): "
        + " | ".join(
            f"{m}: AUC={out['real_jm1'][m]['auc']*100:.2f}% lev={out['real_jm1'][m]['tail_lev']*100:.1f}%"
            for m in out["real_jm1"]
        ),
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Part B: Positive-Unlabeled (PU) One-Sided False Negatives
# ---------------------------------------------------------------------------
def _run_pu_point(cov_type: str, c_prop: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 2000, 3000, 10
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:4] = np.array([1.2, -1.0, 0.9, -0.7])
    w_true /= np.linalg.norm(w_true)

    def _sample(n: int, apply_pu: bool):
        if cov_type == "elliptical_gauss":
            X = rng.normal(0.0, 1.0, size=(n, d))
        else:
            # Skewed + non-elliptical covariates (chi-square centered + gamma) so Brillinger breaks!
            G1 = rng.gamma(shape=1.5, scale=1.0, size=(n, d // 2)) - 1.5
            G2 = rng.standard_t(df=4.0, size=(n, d - d // 2)) / np.sqrt(2.0)
            X = np.hstack([G1, G2])
        z = 2.0 * (X @ w_true) - 0.5
        eta = special.expit(z)
        y_clean = rng.binomial(1, eta).astype(np.float64)
        if apply_pu and c_prop < 1.0:
            kept = rng.random(n) < c_prop
            y_obs = np.where((y_clean > 0.5) & kept, 1.0, 0.0)
        else:
            y_obs = y_clean
        return X, y_obs, y_clean

    X_tr, y_tr, _ = _sample(n_tr, apply_pu=True)
    X_te, _, y_te = _sample(n_te, apply_pu=False)

    res = {}
    for m in METHODS:
        fit, _ = _select_alpha(X_tr, y_tr, m, seed=seed + 20)
        auc = float(exact_auc_from_scores(fit.decision_function(X_te), y_te))
        cos = _cos_align(fit, w_true)
        res[m] = {"auc": auc, "cos": cos}
    return res


def run_part_b() -> dict:
    print("=== Part B: PU False Negatives (Concave Log-Odds Ceiling & Brillinger Breakdown) ===", flush=True)
    cs = [1.0, 0.7, 0.5, 0.35, 0.2]
    out = {"elliptical_gauss": {}, "skewed_non_elliptical": {}}
    for ctype in ("elliptical_gauss", "skewed_non_elliptical"):
        for c in cs:
            runs = Parallel(n_jobs=4)(delayed(_run_pu_point)(ctype, c, s) for s in range(6))
            key = f"{c:.2f}"
            out[ctype][key] = {
                m: {
                    "auc": float(np.mean([r[m]["auc"] for r in runs])),
                    "cos": float(np.mean([r[m]["cos"] for r in runs])),
                }
                for m in METHODS
            }
            r = out[ctype][key]
            print(
                f"  {ctype:21s} c={key}: LL={r['logreg']['auc']*100:.2f} (cos={r['logreg']['cos']:.3f}) | "
                f"BSB={r['brier_sig_bal']['auc']*100:.2f} (cos={r['brier_sig_bal']['cos']:.3f}) | "
                f"SmAUC={r['smooth_auc']['auc']*100:.2f} (cos={r['smooth_auc']['cos']:.3f}) | "
                f"SR={r['softrank_l2']['auc']*100:.2f} (cos={r['softrank_l2']['cos']:.3f})",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Part C: MNAR Tail Label Noise (Selective High-Score Corruption)
# ---------------------------------------------------------------------------
def _run_mnar_point(rho_tail: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 2000, 3000, 10
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:4] = np.array([1.2, -1.0, 0.8, -0.6])
    w_true /= np.linalg.norm(w_true)

    def _sample(n: int, corrupt: bool):
        # Asymmetric / mildly heavy-tailed covariates + nuisance direction correlated with tail
        X = rng.normal(0.0, 1.0, size=(n, d))
        z = 1.8 * (X @ w_true) - 0.6
        # Add realistic tail expansion on positive risk direction
        X[:, 0] += 0.35 * np.maximum(z, 0.0) ** 1.5
        eta = special.expit(z)
        y_clean = rng.binomial(1, eta).astype(np.float64)
        y_obs = y_clean.copy()
        if corrupt and rho_tail > 0.0:
            thr = np.quantile(z, 0.85)
            in_tail = (z > thr) & (y_clean > 0.5)
            flips = in_tail & (rng.random(n) < rho_tail)
            y_obs[flips] = 0.0
        return X, y_obs, y_clean

    X_tr, y_tr, _ = _sample(n_tr, corrupt=True)
    X_te, _, y_te = _sample(n_te, corrupt=False)
    res = {}
    for m in METHODS:
        fit, _ = _select_alpha(X_tr, y_tr, m, seed=seed + 30)
        auc = float(exact_auc_from_scores(fit.decision_function(X_te), y_te))
        cos = _cos_align(fit, w_true)
        res[m] = {"auc": auc, "cos": cos}
    return res


def run_part_c() -> dict:
    print("=== Part C: MNAR Tail Label Noise (Selective Upper-Tail Corruption) ===", flush=True)
    rhos = [0.0, 0.15, 0.30, 0.45, 0.60]
    out = {}
    for rho in rhos:
        runs = Parallel(n_jobs=4)(delayed(_run_mnar_point)(rho, s) for s in range(6))
        key = f"{rho:.2f}"
        out[key] = {
            m: {
                "auc": float(np.mean([r[m]["auc"] for r in runs])),
                "cos": float(np.mean([r[m]["cos"] for r in runs])),
            }
            for m in METHODS
        }
        r = out[key]
        print(
            f"  MNAR rho_tail={key}: LL={r['logreg']['auc']*100:.2f} (cos={r['logreg']['cos']:.3f}) | "
            f"BSB={r['brier_sig_bal']['auc']*100:.2f} (cos={r['brier_sig_bal']['cos']:.3f}) | "
            f"SmAUC={r['smooth_auc']['auc']*100:.2f} (cos={r['smooth_auc']['cos']:.3f}) | "
            f"SR={r['softrank_l2']['auc']*100:.2f} (cos={r['softrank_l2']['cos']:.3f})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Educational Figures
# ---------------------------------------------------------------------------
def make_plots(part_a: dict, part_b: dict, part_c: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: Root Cause 2A (Extreme Kurtosis & Heavy-Tail Gradient Leverage)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    # Panel 1: Skewed LogNormal ROC-AUC vs sigma_x (kurtosis)
    ax = axes[0]
    sigs = list(part_a["skewed_lognormal"].keys())
    x = np.arange(len(sigs))
    kurts = [part_a["skewed_lognormal"][k]["emp_kurt"] for k in sigs]
    for m in METHODS:
        vals = [part_a["skewed_lognormal"][k]["methods"][m]["auc"] * 100 for k in sigs]
        ax.plot(x, vals, marker="o", linewidth=2, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"σ={k}\n(κ≈{ku:.0f})" for k, ku in zip(sigs, kurts)], fontsize=8)
    ax.set_ylabel("Clean Test ROC-AUC (%)")
    ax.set_title("2A(i): Skewed LogNormal Heavy Tails\n(Mimicking Real-World jm1)")
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel 2: Student-t ROC-AUC & cosine alignment vs df
    ax = axes[1]
    dfs = list(part_a["student_t"].keys())
    x2 = np.arange(len(dfs))
    for m in METHODS:
        vals = [part_a["student_t"][k]["methods"][m]["auc"] * 100 for k in dfs]
        ax.plot(x2, vals, marker="s", linewidth=2, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
    ax.set_xticks(x2)
    ax.set_xticklabels([f"ν={k}" for k in dfs], fontsize=8.5)
    ax.set_ylabel("Clean Test ROC-AUC (%)")
    ax.set_title("2A(ii): Student-t Heavy Tails + 15% Flips\n(Convex Divergence vs. Bounded Stability)")

    # Panel 3: Top-1% Tail Gradient Leverage Share (Synthetic LogNormal sig=1.8 & Real jm1)
    ax = axes[2]
    sel_m = ["logreg", "logreg_bal", "pair_sq", "brier_sig_bal", "softrank_l2"]
    x3 = np.arange(len(sel_m))
    lev_ln = [part_a["skewed_lognormal"]["1.8"]["methods"][m]["tail_lev"] * 100 for m in sel_m]
    lev_jm1 = [part_a["real_jm1"][m]["tail_lev"] * 100 for m in sel_m]
    w = 0.36
    ax.bar(x3 - w / 2, lev_ln, width=w, label="LogNormal (σ=1.8, κ>400)", color="#1f77b4", alpha=0.88)
    ax.bar(x3 + w / 2, lev_jm1, width=w, label="Real jm1 (κ>1000)", color="#d62728", alpha=0.88)
    ax.set_xticks(x3)
    ax.set_xticklabels([METHOD_LABELS[m] for m in sel_m], rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Top-1% Tail Gradient Torque Share (%)")
    ax.set_title("2A(iii): Fraction of Total Gradient Torque\nSpent on the Top-1% Extreme Tail Points")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "root_cause_2a_kurtosis.svg", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Root Cause 2B (PU False Negatives — Concave Log-Odds Ceiling & Brillinger Breakdown)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    # Panel 1: Analytical diagram of logit(c * sigma(z)) vs z
    ax = axes[0]
    z_grid = np.linspace(-4, 6, 300)
    eta = special.expit(z_grid)
    for c, col in [(1.0, "#1f77b4"), (0.7, "#2ca02c"), (0.5, "#ff7f0e"), (0.25, "#d62728")]:
        lo = special.logit(np.clip(c * eta, 1e-9, 1.0 - 1e-9))
        ax.plot(z_grid, lo, linewidth=2.2, color=col, label=f"c = {c:.2f}" + ("" if c == 1.0 else f" (ceil={np.log(c/(1-c)):+.2f})"))
        if c < 1.0:
            ax.axhline(np.log(c / (1.0 - c)), color=col, linestyle=":", linewidth=1.1, alpha=0.7)
    ax.set_xlabel("True linear score z = w*ᵀx + b*")
    ax.set_ylabel("True observed PU log-odds  logit(c · σ(z))")
    ax.set_title("2B(i): Why PU Labeling Breaks the Logistic Link\n(Hard Concave Ceiling at log[c/(1−c)])")
    ax.set_ylim(-4.5, 5.5)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel 2: Elliptical Gaussian vs Skewed Non-Elliptical (Clean Test AUC vs c)
    cs = list(part_b["elliptical_gauss"].keys())
    xc = np.arange(len(cs))
    for ax, ctype, title in [
        (axes[1], "elliptical_gauss", "2B(ii): Elliptical Gaussian X\n(Brillinger's Theorem Protects Log-loss)"),
        (axes[2], "skewed_non_elliptical", "2B(iii): Skewed Non-Elliptical X\n(Brillinger Fails -> Log-loss Tilts Off w*)"),
    ]:
        for m in METHODS:
            vals = [part_b[ctype][k][m]["auc"] * 100 for k in cs]
            ax.plot(xc, vals, marker="o", linewidth=2, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
        ax.set_xticks(xc)
        ax.set_xticklabels([f"c={k}" for k in cs], fontsize=8.5)
        ax.set_xlabel("Positive labeling propensity c  (1 − c = hidden false negatives)")
        ax.set_ylabel("Clean Test ROC-AUC (%)")
        ax.set_title(title)
        if ctype == "skewed_non_elliptical":
            ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "root_cause_2b_pu_false_neg.svg", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Root Cause 2C (MNAR Tail Noise — Gradient Profile + Hyperplane Alignment + AUC)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    # Panel 1: Per-sample gradient magnitude |dL/dz| for a flipped negative (y_obs=0) at score z
    ax = axes[0]
    z = np.linspace(-3, 6, 300)
    p = special.expit(z)
    g_ll = p  # |p - 0|
    g_bsb = 2.0 * p * p * (1.0 - p)  # |2 (p-0) p(1-p)|
    g_sm = special.expit(-z) * (1.0 - special.expit(-z))  # approx pairwise sig against z_pos ~ 0
    # Normalize each curve to peak 1.0 for clean visual shape comparison
    ax.plot(z, g_ll / g_ll.max(), linewidth=2.3, color=METHOD_COLORS["logreg"], label="Log-loss: |g| = σ(z) → 1 (unbounded torque)")
    ax.plot(z, g_bsb / g_bsb.max(), linewidth=2.3, color=METHOD_COLORS["brier_sig_bal"], label="Brier-sig-bal: 2σ²(1−σ) → 0")
    ax.plot(z, g_sm / g_sm.max(), linewidth=2.3, color=METHOD_COLORS["smooth_auc"], label="Smooth AUC: σ'(z−z₁) → 0")
    ax.axvspan(2.2, 6.0, color="#d62728", alpha=0.10, label="MNAR corrupted upper tail (z > q₈₅)")
    ax.set_xlabel("Model score z on a corrupted upper-tail negative (y_obs = 0)")
    ax.set_ylabel("Normalized gradient magnitude |g(z)|")
    ax.set_title("2C(i): Why Bounded Losses Ignore MNAR Tail Flips\n(Per-Sample Gradient on a False Negative at z)")
    ax.legend(fontsize=7.3, loc="center left")

    # Panel 2: Hyperplane cosine alignment cos(w_hat, w*) vs rho_tail
    rhos = list(part_c.keys())
    xr = np.arange(len(rhos))
    ax = axes[1]
    for m in METHODS:
        vals = [part_c[k][m]["cos"] for k in rhos]
        ax.plot(xr, vals, marker="o", linewidth=2, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
    ax.set_xticks(xr)
    ax.set_xticklabels([f"ρ={k}" for k in rhos], fontsize=8.5)
    ax.set_xlabel("Upper-tail positive-to-negative flip rate ρ_tail")
    ax.set_ylabel("Hyperplane Cosine Alignment  cos(ŵ, w*)")
    ax.set_title("2C(ii): Hyperplane Rotation Away from Bayes w*")

    # Panel 3: Clean Test ROC-AUC vs rho_tail
    ax = axes[2]
    for m in METHODS:
        vals = [part_c[k][m]["auc"] * 100 for k in rhos]
        ax.plot(xr, vals, marker="s", linewidth=2, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
    ax.set_xticks(xr)
    ax.set_xticklabels([f"ρ={k}" for k in rhos], fontsize=8.5)
    ax.set_xlabel("Upper-tail positive-to-negative flip rate ρ_tail")
    ax.set_ylabel("Clean Test ROC-AUC (%)")
    ax.set_title("2C(iii): Clean Test ROC-AUC Under MNAR Tail Noise")
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "root_cause_2c_mnar_tail.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    make_plots(part_a, part_b, part_c)
    payload = {"part_a": part_a, "part_b": part_b, "part_c": part_c, "runtime_s": time.perf_counter() - t0}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"Iteration 16 completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
