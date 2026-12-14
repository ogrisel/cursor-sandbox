"""Iteration 13: Does `brier_sig_bal` Benefit Histogram-Based Gradient Boosting (HGBDT)?

Extends Iteration 08 with three targeted tests specifically isolating `brier_sig_bal` vs
`brier_sig`, `logloss`, and `logloss_bal` in HGBDT (`_BinMapper` + `TreeGrower`):
  Part A: Label-noise / PU / MNAR synthetic regimes (label_flip_t3, pu_false_neg,
          mnar_tail_noise, messy_cocktail, het_qda_5pct) at shallow (4 leaves) and
          deep (31 leaves) capacities with Hessian-matched L2 tuning {0.1, 1, 5, 20, 50}.
  Part B: 8 real-world OpenML datasets (mammography, wilt, pc1, pc3, jm1, credit_g,
          ozone_8hr, spambase) with Hessian-matched L2 tuning {0.1, 1, 5, 20, 50}
          at shallow (4) and deep (31) capacities.
  Part C: Tree-boosting memorization dynamics (no early stopping, 200 trees, 31 leaves)
          on label_flip_t3 and pu_false_neg.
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
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp10_when_direct_auc_wins_after_l2 import (
    dgp_messy_tabular_cocktail,
    dgp_mnar_tail_noise,
    dgp_pu_false_neg,
)
from src.dgp import make_heteroscedastic_qda, make_label_flip_noise
from src.hgb_auc import CustomObjectiveHGBClassifier
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "13-hgb-brier-sig-bal"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 4 HGBDT objectives: (key, hgb_objective, balanced)
HGB_SPECS = (
    ("logloss", "logloss", False),
    ("logloss_bal", "logloss", True),
    ("brier_sig", "brier_sig", False),
    ("brier_sig_bal", "brier_sig", True),
)

L2_GRID = (0.1, 1.0, 5.0, 20.0, 50.0)


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    pi = float(np.mean(y))
    w0 = 0.5 / max(1.0 - pi, 1e-6)
    w1 = 0.5 / max(pi, 1e-6)
    return np.where(y > 0.5, w1, w0)


def _fit_tuned_hgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    obj_name: str,
    balanced: bool,
    max_leaf_nodes: int,
    seed: int,
    max_iter: int = 160,
) -> tuple[float, float, int]:
    """Tune (l2_regularization, n_trees) on a 20% stratified inner validation split by ROC-AUC."""
    rng = np.random.default_rng(seed)
    y_b = y_tr > 0.5
    i1 = rng.permutation(np.nonzero(y_b)[0])
    i0 = rng.permutation(np.nonzero(~y_b)[0])
    v1 = max(2, int(round(0.20 * len(i1))))
    v0 = max(2, int(round(0.20 * len(i0))))
    va = np.concatenate([i1[:v1], i0[:v0]])
    tr = np.concatenate([i1[v1:], i0[v0:]])

    sw_tr = _balanced_weights(y_tr[tr]) if balanced else None
    best_val = -1.0
    best_l2 = L2_GRID[0]
    best_nt = max_iter

    for l2 in L2_GRID:
        clf = CustomObjectiveHGBClassifier(
            objective=obj_name,
            max_iter=max_iter,
            learning_rate=0.08,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=20,
            l2_regularization=l2,
            random_state=seed,
        ).fit(X_tr[tr], y_tr[tr], sample_weight=sw_tr)
        for nt, sc in clf.staged_decision_function(X_tr[va], step=10):
            va_auc = exact_auc_from_scores(sc, y_tr[va])
            if va_auc > best_val:
                best_val = va_auc
                best_l2 = l2
                best_nt = nt

    sw_full = _balanced_weights(y_tr) if balanced else None
    final_clf = CustomObjectiveHGBClassifier(
        objective=obj_name,
        max_iter=best_nt,
        learning_rate=0.08,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=20,
        l2_regularization=best_l2,
        random_state=seed,
    ).fit(X_tr, y_tr, sample_weight=sw_full)
    test_auc = float(exact_auc_from_scores(final_clf.decision_function(X_te), y_te))
    return test_auc, float(best_l2), int(best_nt)


# ---------------------------------------------------------------------------
# Part A: 5 Synthetic Regimes (Label Noise / PU / MNAR / Heteroscedasticity)
# ---------------------------------------------------------------------------
def _dgp_het_qda(n: int, seed: int, clean_y: bool = False):
    X, y, _ = make_heteroscedastic_qda(n=n, d=10, prevalence=0.05, cov_contrast=6.0, seed=seed)
    return X, y


def _dgp_flip_t3(n: int, seed: int, clean_y: bool = False):
    X, y, meta = make_label_flip_noise(n=n, d=10, flip_prob=0.20, heavy_tail_df=3.0, snr=2.5, seed=seed)
    if clean_y:
        y_clean = (np.random.default_rng(seed + 777).random(n) < meta["p_true"]).astype(np.float64)
        return X, y_clean
    return X, y


SYNTH_REGIMES = [
    ("het_qda_5pct", "Het. QDA (5% pos)", _dgp_het_qda, 1200),
    ("label_flip_t3", "20% label flips + t3 X", _dgp_flip_t3, 1000),
    ("pu_false_neg", "PU / 45% false neg (skewed X)", dgp_pu_false_neg, 1200),
    ("mnar_tail_noise", "MNAR tail label noise", dgp_mnar_tail_noise, 1200),
    ("messy_cocktail", "Messy cocktail (3% pos, skew, het, FN)", dgp_messy_tabular_cocktail, 1500),
]


def _run_synth_seed(r_idx: int, seed: int, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    _, _, fn, n_tr = SYNTH_REGIMES[r_idx]
    X_tr, y_tr = fn(n=n_tr, seed=seed, clean_y=False)
    out = {}
    for cap, leaves in (("shallow_4", 4), ("deep_31", 31)):
        out[cap] = {}
        for key, obj, bal in HGB_SPECS:
            auc, l2, nt = _fit_tuned_hgb(X_tr, y_tr, X_te, y_te, obj, bal, leaves, seed=seed)
            out[cap][key] = {"auc": auc, "l2": l2, "nt": nt}
    return out


def run_part_a(n_seeds: int = 6) -> dict:
    print("=== Part A: HGBDT brier_sig_bal on Label-Noise / PU / MNAR / Imbalanced Synthetic Regimes ===", flush=True)
    part_a = {}
    for idx, (key, label, fn, _) in enumerate(SYNTH_REGIMES):
        t0 = time.perf_counter()
        X_te, y_te = fn(n=15000, seed=950_000 + idx, clean_y=True)
        runs = Parallel(n_jobs=-1)(delayed(_run_synth_seed)(idx, s, X_te, y_te) for s in range(n_seeds))
        agg = {"label": label}
        for cap in ("shallow_4", "deep_31"):
            agg[cap] = {}
            for mkey, _, _ in HGB_SPECS:
                aucs = np.array([r[cap][mkey]["auc"] for r in runs])
                agg[cap][mkey] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(n_seeds)),
                    "median_l2": float(np.median([r[cap][mkey]["l2"] for r in runs])),
                }
        part_a[key] = agg
        dt = time.perf_counter() - t0
        s4, d31 = agg["shallow_4"], agg["deep_31"]
        print(
            f"  {key:16s} ({dt:4.1f}s) | Sh(4): log={100*s4['logloss']['mean_auc']:.2f} "
            f"br={100*s4['brier_sig']['mean_auc']:.2f} br_bal={100*s4['brier_sig_bal']['mean_auc']:.2f} | "
            f"Deep(31): log={100*d31['logloss']['mean_auc']:.2f} br={100*d31['brier_sig']['mean_auc']:.2f} "
            f"br_bal={100*d31['brier_sig_bal']['mean_auc']:.2f}",
            flush=True,
        )
    return part_a


# ---------------------------------------------------------------------------
# Part B: 8 Real-World OpenML Datasets with Hessian-Matched L2 Tuning
# ---------------------------------------------------------------------------
REAL_DATASETS = [
    ("mammography", "Mammography (2.3%)", 310, "1"),
    ("wilt", "Wilt (5.4%)", 40983, "2"),
    ("ozone_8hr", "Ozone 8hr (6.3%)", 1487, "2"),
    ("pc1", "PC1 Defects (6.9%)", 1068, "True"),
    ("pc3", "PC3 Defects (10.2%)", 1050, "True"),
    ("jm1", "JM1 Defects (19.3%)", 1053, "True"),
    ("credit_g", "German Credit (30.0%)", 31, "bad"),
    ("spambase", "Spambase (39.4%)", 44, "1"),
]


def _load_openml(data_id: int, pos_label: str) -> tuple[np.ndarray, np.ndarray]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = ds.data.copy()
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].astype(str).fillna("MISSING")
    df_enc = pd.get_dummies(df, drop_first=True, dtype=float)
    X = df_enc.to_numpy(dtype=np.float64, copy=True)
    keep = np.std(X, axis=0) > 1e-12
    X = X[:, keep]
    y = (ds.target.astype(str) == str(pos_label)).to_numpy(dtype=np.float64)
    return X, y


def _run_real_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for cap, leaves in (("shallow_4", 4), ("deep_31", 31)):
        out[cap] = {}
        for key, obj, bal in HGB_SPECS:
            auc, l2, nt = _fit_tuned_hgb(X[tr], y[tr], X[te], y[te], obj, bal, leaves, seed=fi)
            out[cap][key] = {"auc": auc, "l2": l2, "nt": nt}
    return out


def run_part_b() -> dict:
    print("=== Part B: 8 Real-World OpenML Datasets (Hessian-Matched L2 Tuning) ===", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    part_b = {}
    for key, label, did, plab in REAL_DATASETS:
        t0 = time.perf_counter()
        X, y = _load_openml(did, plab)
        runs = Parallel(n_jobs=-1)(
            delayed(_run_real_fold)(fi, tr, te, X, y) for fi, (tr, te) in enumerate(skf.split(X, y))
        )
        entry = {"label": label, "n": int(X.shape[0]), "d": int(X.shape[1]), "prev": float(np.mean(y))}
        for cap in ("shallow_4", "deep_31"):
            entry[cap] = {}
            for mkey, _, _ in HGB_SPECS:
                aucs = np.array([r[cap][mkey]["auc"] for r in runs])
                entry[cap][mkey] = {
                    "mean_auc": float(np.mean(aucs)),
                    "se_auc": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
                    "median_l2": float(np.median([r[cap][mkey]["l2"] for r in runs])),
                }
        part_b[key] = entry
        dt = time.perf_counter() - t0
        s4, d31 = entry["shallow_4"], entry["deep_31"]
        print(
            f"  {key:12s} ({dt:4.1f}s) | Sh(4): log={100*s4['logloss']['mean_auc']:.2f} "
            f"br={100*s4['brier_sig']['mean_auc']:.2f} br_bal={100*s4['brier_sig_bal']['mean_auc']:.2f} | "
            f"Deep(31): log={100*d31['logloss']['mean_auc']:.2f} br={100*d31['brier_sig']['mean_auc']:.2f} "
            f"br_bal={100*d31['brier_sig_bal']['mean_auc']:.2f} (L2={d31['brier_sig_bal']['median_l2']:.0f})",
            flush=True,
        )
    return part_b


# ---------------------------------------------------------------------------
# Part C: HGBDT Memorization Dynamics (No Early Stopping, 200 trees, 31 leaves)
# ---------------------------------------------------------------------------
def run_part_c(n_seeds: int = 5) -> dict:
    print("=== Part C: HGBDT Label-Noise Memorization Dynamics (200 trees, 31 leaves) ===", flush=True)
    part_c = {}
    for rkey, fn in (("label_flip_t3", _dgp_flip_t3), ("pu_false_neg", dgp_pu_false_neg)):
        X_te, y_te = fn(15000, seed=960_000, clean_y=True)

        def _one_seed(s: int):
            X_tr, y_tr = fn(1000, seed=s, clean_y=False)
            out = {}
            for mkey, obj, bal in HGB_SPECS:
                sw = _balanced_weights(y_tr) if bal else None
                clf = CustomObjectiveHGBClassifier(
                    objective=obj,
                    max_iter=200,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=s,
                ).fit(X_tr, y_tr, sample_weight=sw)
                nts, aucs = [], []
                for nt, sc in clf.staged_decision_function(X_te, step=10):
                    nts.append(int(nt))
                    aucs.append(float(exact_auc_from_scores(sc, y_te)))
                out[mkey] = (nts, aucs)
            return out

        runs = Parallel(n_jobs=-1)(delayed(_one_seed)(s) for s in range(n_seeds))
        nts = runs[0]["logloss"][0]
        curves = {mkey: [float(v) for v in np.mean([r[mkey][1] for r in runs], axis=0)] for mkey, _, _ in HGB_SPECS}
        part_c[rkey] = {"n_trees": nts, "curves": curves}
        print(f"  {rkey}:", flush=True)
        for mkey, _, _ in HGB_SPECS:
            c = curves[mkey]
            print(f"    {mkey:14s}: peak={100*max(c):.2f} -> t200={100*c[-1]:.2f} (drop={100*(c[-1]-max(c)):+.2f} pp)", flush=True)
    return part_c


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_hgb_brier_summary(part_a: dict, part_b: dict, part_c: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    colors = {
        "logloss": "#1f77b4",
        "logloss_bal": "#17becf",
        "brier_sig": "#bcbd22",
        "brier_sig_bal": "#9467bd",
    }
    labels = {
        "logloss": "Log-loss",
        "logloss_bal": "Log-loss (bal.)",
        "brier_sig": "Brier-sig (unw.)",
        "brier_sig_bal": "Brier-sig (bal.)",
    }

    # Panel 1: Synthetic Deep(31) delta vs logloss
    s_keys = [r[0] for r in SYNTH_REGIMES]
    s_labs = [r[1] for r in SYNTH_REGIMES]
    x = np.arange(len(s_keys))
    w = 0.25
    for mi, m in enumerate(("logloss_bal", "brier_sig", "brier_sig_bal")):
        vals = [100.0 * (part_a[k]["deep_31"][m]["mean_auc"] - part_a[k]["deep_31"]["logloss"]["mean_auc"]) for k in s_keys]
        axes[0].bar(x + (mi - 1) * w, vals, width=w, color=colors[m], label=labels[m], alpha=0.9)
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(s_labs, rotation=28, ha="right", fontsize=8.0)
    axes[0].set_ylabel("Δ vs. Log-loss (pp)", fontsize=9.0)
    axes[0].set_title("Deep HGBDT (31 leaves): Synthetic Regimes", fontsize=10.0, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # Panel 2: Real 8 datasets Shallow(4) & Deep(31) mean delta vs logloss
    r_keys = [r[0] for r in REAL_DATASETS]
    caps = ("shallow_4", "deep_31")
    xc = np.arange(len(caps))
    for mi, m in enumerate(("logloss_bal", "brier_sig", "brier_sig_bal")):
        vals = [100.0 * np.mean([part_b[k][c][m]["mean_auc"] - part_b[k][c]["logloss"]["mean_auc"] for k in r_keys]) for c in caps]
        axes[1].bar(xc + (mi - 1) * 0.24, vals, width=0.24, color=colors[m], label=labels[m], alpha=0.9)
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(["Shallow (4 leaves)", "Deep (31 leaves)"], fontsize=9.2)
    axes[1].set_ylabel("Mean Δ vs. Log-loss across 8 OpenML Datasets (pp)", fontsize=8.8)
    axes[1].set_title("Real Datasets (Hessian-Matched L2 Tuning)", fontsize=10.0, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.0)

    # Panel 3: Memorization dynamics on label_flip_t3
    nts = part_c["label_flip_t3"]["n_trees"]
    for m in ("logloss", "logloss_bal", "brier_sig", "brier_sig_bal"):
        axes[2].plot(nts, [100.0 * v for v in part_c["label_flip_t3"]["curves"][m]], lw=2.0, color=colors[m], label=labels[m])
    axes[2].set_xlabel("Number of Boosting Trees (31 leaves, L2=1.0)", fontsize=9.0)
    axes[2].set_ylabel("Clean Test ROC-AUC (%)", fontsize=9.0)
    axes[2].set_title("HGBDT Memorization (20% Flips + t3 X)", fontsize=10.0, fontweight="bold")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    part_a = run_part_a(n_seeds=6)
    part_b = run_part_b()
    part_c = run_part_c(n_seeds=5)

    results = {
        "part_a_synthetic": part_a,
        "part_b_real_8": part_b,
        "part_c_memorization": part_c,
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_hgb_brier_summary(part_a, part_b, part_c, OUT_DIR / "hgb_brier_sig_bal_summary.svg")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
