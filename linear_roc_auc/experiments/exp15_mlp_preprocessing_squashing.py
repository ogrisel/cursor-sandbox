"""Iteration 15: Tabular MLP Experiments with Rich Preprocessing Options including
SquashingScaler (skrub / TabICL / RealMLP).

Part A: 8 Real-World OpenML Datasets (same suite as Iteration 12) x 7 Preprocessors
        (StandardScaler, SquashingScaler, PowerTransformer, Quantile(normal),
        Quantile(uniform), Spline(quantile), SquashingScaler -> Spline(uniform))
        x 6 MLP Objectives (logloss, logloss_bal, brier_sig_bal, pair_sq, smooth_auc,
        Blondel softrank_l2), 5-fold stratified CV with inner-val tuned weight_decay.
Part B: 4 Mechanistic Synthetic Regimes (flip_t3_20, subpop_leverage, pu_false_neg,
        het_qda_imbal) dissecting how SquashingScaler interacts with feature leverage
        vs pure label noise across MLP objectives.
Part C: SquashingScaler ablation: max_absolute_value B in {1.5, 3.0, 5.0, 10.0} and
        whether re-standardizing after SquashingScaler harms sparse/skewed datasets.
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
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp10_when_direct_auc_wins_after_l2 import dgp_pu_false_neg
from src.dgp import (
    make_heteroscedastic_qda,
    make_label_flip_noise,
    make_nonlinear_subpopulation,
)
from src.mlp_auc import CustomObjectiveMLPClassifier
from src.preprocessing import SquashingScaler, load_openml_binary
from src.soft_rank import exact_auc_from_scores

OUT_DIR = Path(__file__).resolve().parents[1] / "journal" / "15-mlp-preprocessing-squashing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PREPROCS = (
    "std",
    "squash",
    "power",
    "qt_norm",
    "qt_unif",
    "spline_q",
    "squash_spline",
)

PREPROC_LABELS = {
    "std": "StandardScaler",
    "squash": "SquashingScaler (B=3)",
    "power": "PowerTrans. (YJ)",
    "qt_norm": "Quantile (normal)",
    "qt_unif": "Quantile (uniform)",
    "spline_q": "Spline (quantile)",
    "squash_spline": "Squash -> Spline(unif)",
}

OBJECTIVES = (
    "logloss",
    "logloss_bal",
    "brier_sig_bal",
    "pair_sq",
    "smooth_auc",
    "softrank_l2",
)

OBJ_LABELS = {
    "logloss": "Log-loss",
    "logloss_bal": "Log-loss (bal.)",
    "brier_sig_bal": "Brier-sig (bal.)",
    "pair_sq": "Pairwise Sq.",
    "smooth_auc": "Smooth AUC",
    "softrank_l2": "Blondel SoftRank-L2",
}

PAIRWISE_OBJS = ("pair_sq", "smooth_auc", "softrank_l2")
WD_GRID = (1e-4, 3e-3, 3e-2)

REAL_DATASETS = [
    ("mammography", "Mammography", 310, "1"),
    ("pc3", "PC3 Defects", 1050, "True"),
    ("jm1", "JM1 Defects", 1053, "True"),
    ("pc1", "PC1 Defects", 1068, "True"),
    ("spambase", "Spambase", 44, "1"),
    ("phoneme", "Phoneme", 1489, "2"),
    ("pima", "Pima Diabetes", 37, "tested_positive"),
    ("kc1", "KC1 Defects", 1067, "True"),
]


def _transform_preproc(
    X_tr: np.ndarray, X_te: np.ndarray, preproc: str, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    n_q = min(1000, max(10, X_tr.shape[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if preproc == "std":
            sc = StandardScaler()
            Z_tr, Z_te = sc.fit_transform(X_tr), sc.transform(X_te)
        elif preproc == "squash":
            sq = SquashingScaler(max_absolute_value=3.0)
            Z_tr, Z_te = sq.fit_transform(X_tr), sq.transform(X_te)
        elif preproc == "power":
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            Z_tr = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
            Z_te = np.nan_to_num(pt.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        elif preproc == "qt_norm":
            qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed)
            Z_tr, Z_te = qt.fit_transform(X_tr), qt.transform(X_te)
        elif preproc == "qt_unif":
            qt = QuantileTransformer(n_quantiles=n_q, output_distribution="uniform", random_state=seed)
            # Zero-center uniform [0, 1] -> [-1, 1] for MLP activations
            Z_tr = 2.0 * qt.fit_transform(X_tr) - 1.0
            Z_te = 2.0 * qt.transform(X_te) - 1.0
        elif preproc == "spline_q":
            sp = SplineTransformer(
                n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="constant"
            )
            S_tr, S_te = sp.fit_transform(X_tr), sp.transform(X_te)
            keep = np.std(S_tr, axis=0) > 1e-10
            sc = StandardScaler()
            Z_tr = sc.fit_transform(S_tr[:, keep])
            Z_te = sc.transform(S_te[:, keep])
        elif preproc == "squash_spline":
            sq = SquashingScaler(max_absolute_value=3.0)
            U_tr, U_te = sq.fit_transform(X_tr), sq.transform(X_te)
            sp = SplineTransformer(
                n_knots=5, degree=3, knots="uniform", include_bias=False, extrapolation="constant"
            )
            S_tr, S_te = sp.fit_transform(U_tr), sp.transform(U_te)
            keep = np.std(S_tr, axis=0) > 1e-10
            sc = StandardScaler()
            Z_tr = sc.fit_transform(S_tr[:, keep])
            Z_te = sc.transform(S_te[:, keep])
        else:
            raise ValueError(preproc)

    Z_tr = np.nan_to_num(Z_tr, nan=0.0, posinf=0.0, neginf=0.0)
    Z_te = np.nan_to_num(Z_te, nan=0.0, posinf=0.0, neginf=0.0)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    return Z_tr, Z_te, float(fit_ms)


def _fit_tuned_mlp(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    seed: int,
    hidden: tuple[int, ...] = (64, 32),
    max_epochs: int = 70,
    batch_size: int = 256,
    standardize: bool = False,
) -> float:
    best_val = -1.0
    best_model = None
    sampling = "balanced" if objective in PAIRWISE_OBJS else "stratified"
    lr = 4e-3 if objective in ("brier_sig_bal", "smooth_auc", "softrank_l2") else 3e-3

    bs = 512 if len(y_tr) > 5000 else batch_size
    for wd in WD_GRID:
        clf = CustomObjectiveMLPClassifier(
            objective=objective,
            hidden_layer_sizes=hidden,
            lr=lr,
            weight_decay=wd,
            batch_size=bs,
            max_epochs=max_epochs,
            patience=15,
            validation_fraction=0.18,
            batch_sampling=sampling,
            softrank_eps=1.0,
            adaptive_eps=(objective == "softrank_l2"),
            dropout=0.1,
            standardize=standardize,
            random_state=seed,
        ).fit(Z_tr, y_tr)
        if clf.best_val_auc_ > best_val:
            best_val = clf.best_val_auc_
            best_model = clf

    return float(exact_auc_from_scores(best_model.decision_function(Z_te), y_te))


# ---------------------------------------------------------------------------
# Part A: 8 Real-World OpenML Datasets x 7 Preprocessors x 6 Objectives
# ---------------------------------------------------------------------------
def _eval_real_fold(fi: int, tr: np.ndarray, te: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    out: dict = {}
    for p in PREPROCS:
        Z_tr, Z_te, p_ms = _transform_preproc(X_tr, X_te, p, seed=fi)
        row: dict = {"preproc_ms": p_ms}
        for obj in OBJECTIVES:
            row[obj] = _fit_tuned_mlp(Z_tr, y_tr, Z_te, y_te, obj, seed=100 + fi, standardize=False)
        out[p] = row
    return out


def run_part_a() -> dict:
    print("=== Part A: 8 Real-World OpenML Datasets x 7 Preprocs x 6 MLP Objectives ===", flush=True)
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for key, label, did, plab in REAL_DATASETS:
        t0 = time.perf_counter()
        X, y = load_openml_binary(did, plab)
        splits = list(skf.split(X, y))
        folds = Parallel(n_jobs=4)(
            delayed(_eval_real_fold)(fi, tr, te, X, y) for fi, (tr, te) in enumerate(splits)
        )
        ds_res = {"label": label, "n": int(X.shape[0]), "d": int(X.shape[1]), "prev": float(np.mean(y)), "grid": {}}
        for p in PREPROCS:
            ds_res["grid"][p] = {
                obj: float(np.mean([f[p][obj] for f in folds])) for obj in OBJECTIVES
            }
            ds_res["grid"][p]["preproc_ms"] = float(np.mean([f[p]["preproc_ms"] for f in folds]))
        results[key] = ds_res
        s_ll = ds_res["grid"]["std"]["logloss"] * 100
        sq_ll = ds_res["grid"]["squash"]["logloss"] * 100
        sq_bsb = ds_res["grid"]["squash"]["brier_sig_bal"] * 100
        pw_bsb = ds_res["grid"]["power"]["brier_sig_bal"] * 100
        sp_bsb = ds_res["grid"]["squash_spline"]["brier_sig_bal"] * 100
        print(
            f"  {key:12s} ({time.perf_counter()-t0:4.1f}s): std+LL={s_ll:5.2f} | "
            f"squash+LL={sq_ll:5.2f} squash+BSB={sq_bsb:5.2f} | "
            f"power+BSB={pw_bsb:5.2f} sq+sp+BSB={sp_bsb:5.2f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Part B: 4 Mechanistic Synthetic Regimes
# ---------------------------------------------------------------------------
def _make_synth(regime: str, seed: int):
    n_tr, n_te = 1600, 1600
    if regime == "flip_t3_20":
        X_tr, y_tr, _ = make_label_flip_noise(n=n_tr, d=10, flip_prob=0.20, heavy_tail_df=3.0, seed=seed)
        X_te, y_te, _ = make_label_flip_noise(n=n_te, d=10, flip_prob=0.0, heavy_tail_df=3.0, seed=seed + 1000)
    elif regime == "subpop_leverage":
        X_tr, y_tr, _ = make_nonlinear_subpopulation(n=n_tr, d=10, outlier_frac=0.10, seed=seed)
        X_te, y_te, _ = make_nonlinear_subpopulation(n=n_te, d=10, outlier_frac=0.10, seed=seed + 1000)
    elif regime == "pu_false_neg":
        X_tr, y_tr = dgp_pu_false_neg(n=n_tr, d=10, seed=seed, clean_y=False)
        X_te, y_te = dgp_pu_false_neg(n=n_te, d=10, seed=seed + 1000, clean_y=True)
    elif regime == "het_qda_imbal":
        X_tr, y_tr, _ = make_heteroscedastic_qda(n=n_tr, d=10, prevalence=0.05, cov_contrast=6.0, seed=seed)
        X_te, y_te, _ = make_heteroscedastic_qda(n=n_te, d=10, prevalence=0.05, cov_contrast=6.0, seed=seed + 1000)
    else:
        raise ValueError(regime)
    return X_tr, y_tr, X_te, y_te


SYNTH_REGIMES = [
    ("flip_t3_20", "20% Label Flips + Student-t3"),
    ("subpop_leverage", "High-Leverage Subpopulation"),
    ("pu_false_neg", "PU One-Sided False Negatives"),
    ("het_qda_imbal", "Heteroscedastic QDA (5% pos)"),
]


def _eval_synth_seed(regime: str, seed: int) -> dict:
    X_tr, y_tr, X_te, y_te = _make_synth(regime, seed)
    out = {}
    for p in PREPROCS:
        Z_tr, Z_te, _ = _transform_preproc(X_tr, X_te, p, seed=seed)
        out[p] = {
            obj: _fit_tuned_mlp(Z_tr, y_tr, Z_te, y_te, obj, seed=seed + 50, standardize=False)
            for obj in OBJECTIVES
        }
    return out


def run_part_b() -> dict:
    print("=== Part B: 4 Synthetic Regimes x 7 Preprocs x 6 MLP Objectives ===", flush=True)
    res = {}
    for key, label in SYNTH_REGIMES:
        t0 = time.perf_counter()
        seeds = Parallel(n_jobs=4)(delayed(_eval_synth_seed)(key, s) for s in range(4))
        entry = {"label": label, "grid": {}}
        for p in PREPROCS:
            entry["grid"][p] = {obj: float(np.mean([r[p][obj] for r in seeds])) for obj in OBJECTIVES}
        res[key] = entry
        print(
            f"  {key:16s} ({time.perf_counter()-t0:4.1f}s): "
            f"std[LL={entry['grid']['std']['logloss']*100:.2f}, BSB={entry['grid']['std']['brier_sig_bal']*100:.2f}, SR={entry['grid']['std']['softrank_l2']*100:.2f}] | "
            f"squash[LL={entry['grid']['squash']['logloss']*100:.2f}, BSB={entry['grid']['squash']['brier_sig_bal']*100:.2f}, SR={entry['grid']['squash']['softrank_l2']*100:.2f}]",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Part C: SquashingScaler Ablation (B in {1.5, 3.0, 5.0, 10.0} & post-std)
# ---------------------------------------------------------------------------
def run_part_c() -> dict:
    print("=== Part C: SquashingScaler B & Post-Standardization Ablation ===", flush=True)
    ablation = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for key, label, did, plab in [
        ("mammography", "Mammography", 310, "1"),
        ("jm1", "JM1 Defects", 1053, "True"),
        ("spambase", "Spambase", 44, "1"),
        ("pc3", "PC3 Defects", 1050, "True"),
    ]:
        X, y = load_openml_binary(did, plab)
        splits = list(skf.split(X, y))
        ablation[key] = {}
        cfgs = [
            ("B=1.5", 1.5, False),
            ("B=3.0 (default)", 3.0, False),
            ("B=5.0", 5.0, False),
            ("B=10.0", 10.0, False),
            ("B=3.0 + post-StdScaler", 3.0, True),
        ]

        def _run_cfg(cname, B, post_std):
            ll_aucs, bsb_aucs = [], []
            for fi, (tr, te) in enumerate(splits):
                sq = SquashingScaler(max_absolute_value=B)
                Z_tr, Z_te = sq.fit_transform(X[tr]), sq.transform(X[te])
                ll_aucs.append(
                    _fit_tuned_mlp(Z_tr, y[tr], Z_te, y[te], "logloss", seed=200 + fi, standardize=post_std)
                )
                bsb_aucs.append(
                    _fit_tuned_mlp(
                        Z_tr, y[tr], Z_te, y[te], "brier_sig_bal", seed=200 + fi, standardize=post_std
                    )
                )
            return cname, float(np.mean(ll_aucs)), float(np.mean(bsb_aucs))

        outs = Parallel(n_jobs=4)(delayed(_run_cfg)(c, b, ps) for c, b, ps in cfgs)
        for cname, ll_a, bsb_a in outs:
            ablation[key][cname] = {"logloss": ll_a, "brier_sig_bal": bsb_a}
        print(
            f"  {key:12s}: "
            + " | ".join(
                f"{c}: LL={ablation[key][c]['logloss']*100:.2f}/BSB={ablation[key][c]['brier_sig_bal']*100:.2f}"
                for c, _, _ in cfgs
            ),
            flush=True,
        )
    return ablation


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_plots(part_a: dict, part_b: dict, part_c: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    ds_keys = [k for k, _, _, _ in REAL_DATASETS]

    # Plot 1: 7 Preprocs x 6 Objectives Mean Real-World ROC-AUC Heatmap + Per-Dataset Gain of SquashingScaler
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.2]})
    mat = np.zeros((len(PREPROCS), len(OBJECTIVES)))
    for i, p in enumerate(PREPROCS):
        for j, obj in enumerate(OBJECTIVES):
            mat[i, j] = np.mean([part_a[k]["grid"][p][obj] for k in ds_keys]) * 100.0

    ax = axes[0]
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(OBJECTIVES)))
    ax.set_xticklabels([OBJ_LABELS[o] for o in OBJECTIVES], rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(PREPROCS)))
    ax.set_yticklabels([PREPROC_LABELS[p] for p in PREPROCS], fontsize=8.5)
    v_mid = 0.5 * (mat.min() + mat.max())
    for i in range(len(PREPROCS)):
        for j in range(len(OBJECTIVES)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v < v_mid else "black", fontweight="bold" if v >= mat.max() - 0.05 else "normal")
    ax.set_title("Mean Test ROC-AUC (%) Across 8 Real OpenML Datasets\n(7 Preprocessors × 6 MLP Objectives)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Mean ROC-AUC (%)")

    # Right panel: Per-dataset comparison of StandardScaler vs SquashingScaler vs Power vs QT(norm) vs Squash->Spline (with brier_sig_bal)
    ax2 = axes[1]
    sel_p = ["std", "squash", "power", "qt_norm", "spline_q", "squash_spline"]
    colors = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    x = np.arange(len(ds_keys))
    w = 0.13
    for idx, (p, col) in enumerate(zip(sel_p, colors)):
        deltas = [(part_a[k]["grid"][p]["brier_sig_bal"] - part_a[k]["grid"]["std"]["logloss"]) * 100.0 for k in ds_keys]
        ax2.bar(x + (idx - 2.5) * w, deltas, width=w, label=PREPROC_LABELS[p], color=col)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([part_a[k]["label"] for k in ds_keys], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Delta ROC-AUC vs. StdScaler + Log-loss (pp)")
    ax2.set_title("Per-Dataset Gain of Preprocessor + Brier-sig-bal MLP\nover StandardScaler + Log-loss Baseline")
    ax2.legend(fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mlp_preproc_real8.svg", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Synthetic regimes (StandardScaler vs SquashingScaler vs QT(norm) vs Squash->Spline across objectives)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.3), sharey=False)
    for ax, (rkey, rlabel) in zip(axes, SYNTH_REGIMES):
        grid = part_b[rkey]["grid"]
        sel = ["std", "squash", "power", "qt_norm", "squash_spline"]
        m = np.array([[grid[p][o] * 100.0 for o in OBJECTIVES] for p in sel])
        im = ax.imshow(m, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(OBJECTIVES)))
        ax.set_xticklabels(["LL", "LL-b", "BSB", "P-Sq", "SmAUC", "SR-L2"], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(sel)))
        ax.set_yticklabels([PREPROC_LABELS[p] for p in sel] if ax is axes[0] else [""] * len(sel), fontsize=8)
        vm = 0.5 * (m.min() + m.max())
        for i in range(len(sel)):
            for j in range(len(OBJECTIVES)):
                ax.text(j, i, f"{m[i,j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if m[i, j] < vm else "black")
        ax.set_title(rlabel, fontsize=9)
    fig.suptitle("Synthetic Stress Tests: How Preprocessing Interacts with MLP Objectives (Test ROC-AUC %)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mlp_preproc_synthetic.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    pa_path = OUT_DIR / "part_a.json"
    pb_path = OUT_DIR / "part_b.json"
    pc_path = OUT_DIR / "part_c.json"
    if pa_path.exists():
        part_a = json.loads(pa_path.read_text())
    else:
        part_a = run_part_a()
        pa_path.write_text(json.dumps(part_a, indent=2))
    if pb_path.exists():
        part_b = json.loads(pb_path.read_text())
    else:
        part_b = run_part_b()
        pb_path.write_text(json.dumps(part_b, indent=2))
    if pc_path.exists():
        part_c = json.loads(pc_path.read_text())
    else:
        part_c = run_part_c()
        pc_path.write_text(json.dumps(part_c, indent=2))
    make_plots(part_a, part_b, part_c)
    payload = {"part_a": part_a, "part_b": part_b, "part_c": part_c, "runtime_s": time.perf_counter() - t0}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"Iteration 15 completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
