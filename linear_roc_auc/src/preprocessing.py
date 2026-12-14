"""Reusable tabular preprocessing utilities, including SquashingScaler (skrub / RealMLP / TabICL)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import fetch_openml


class SquashingScaler(BaseEstimator, TransformerMixin):
    """Robust centering/scaling followed by smooth injective soft-clipping.

    Matches ``skrub.SquashingScaler`` and RealMLP's ``RobustScaleSmoothClipTransform``
    (Holzmüller et al., NeurIPS 2024; TabICL):

    .. math::
        a_j = \\begin{cases}
            1 / (q_{\\beta, j} - q_{\\alpha, j}) & \\text{if } q_{\\beta, j} \\ne q_{\\alpha, j} \\\\
            2 / (\\max_j - \\min_j) & \\text{if } q_{\\beta, j} = q_{\\alpha, j} \\text{ and } \\max_j \\ne \\min_j \\\\
            0 & \\text{otherwise}
        \\end{cases}
    .. math::
        z_j = a_j (x_j - q_{0.5, j}), \\qquad
        x_{\\text{out}, j} = \\frac{z_j}{\\sqrt{1 + (z_j / B)^2}}

    where :math:`B` = ``max_absolute_value`` (default 3.0) and
    :math:`(\\alpha, \\beta)` = ``quantile_range`` (default (25.0, 75.0)).
    Infinite values map smoothly to :math:`\\pm B`; NaNs are preserved.
    """

    def __init__(
        self,
        max_absolute_value: float = 3.0,
        quantile_range: tuple[float, float] = (25.0, 75.0),
    ):
        self.max_absolute_value = max_absolute_value
        self.quantile_range = quantile_range

    def fit(self, X: np.ndarray, y=None) -> "SquashingScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if self.max_absolute_value <= 0:
            raise ValueError("max_absolute_value must be positive.")
        q_low, q_high = self.quantile_range
        if not (0.0 <= q_low < q_high <= 100.0):
            raise ValueError("quantile_range must satisfy 0 <= q_low < q_high <= 100.")

        n_features = X_arr.shape[1]
        medians = np.zeros(n_features, dtype=np.float64)
        scales = np.zeros(n_features, dtype=np.float64)

        for j in range(n_features):
            col = X_arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                medians[j] = 0.0
                scales[j] = 0.0
                continue
            ql, q50, qh = np.percentile(finite, [q_low, 50.0, q_high])
            medians[j] = float(q50)
            iqr = float(qh - ql)
            if iqr > 0.0:
                scales[j] = 1.0 / iqr
            else:
                span = float(np.max(finite) - np.min(finite))
                if span > 0.0:
                    scales[j] = 2.0 / span
                else:
                    scales[j] = 0.0

        self.center_ = medians
        self.scale_ = scales
        self.n_features_in_ = n_features
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        squeeze = False
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
            squeeze = True
        B = float(self.max_absolute_value)
        out = np.empty_like(X_arr, dtype=np.float64)

        for j in range(X_arr.shape[1]):
            col = X_arr[:, j]
            res = np.full(col.shape, np.nan, dtype=np.float64)
            is_pos_inf = np.isposinf(col)
            is_neg_inf = np.isneginf(col)
            is_fin = np.isfinite(col)
            if np.any(is_fin):
                z = self.scale_[j] * (col[is_fin] - self.center_[j])
                res[is_fin] = z / np.sqrt(1.0 + (z / B) ** 2)
            if np.any(is_pos_inf):
                res[is_pos_inf] = B
            if np.any(is_neg_inf):
                res[is_neg_inf] = -B
            out[:, j] = res

        return out[:, 0] if squeeze else out


def load_openml_binary(data_id: int, pos_label: str) -> tuple[np.ndarray, np.ndarray]:
    """Load an OpenML binary classification dataset with median/one-hot numeric encoding."""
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
