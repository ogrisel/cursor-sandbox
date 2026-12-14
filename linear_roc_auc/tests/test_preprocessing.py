"""Unit tests for SquashingScaler matching skrub / RealMLP exact formulas."""

import numpy as np
import pytest

from src.preprocessing import SquashingScaler


def test_squashing_scaler_matches_skrub_docstring_examples():
    # Example 1 from skrub.SquashingScaler docstring: [inf, -inf, 3, -1, nan, 2]
    X1 = np.array([[np.inf], [-np.inf], [3.0], [-1.0], [np.nan], [2.0]])
    out1 = SquashingScaler(max_absolute_value=3.0).fit_transform(X1)
    expected1 = np.array([[3.0], [-3.0], [0.49319696], [-1.34164079], [np.nan], [0.0]])
    np.testing.assert_allclose(out1, expected1, atol=1e-6, equal_nan=True)

    # Example 2: equal quartiles -> fallback to 2 / (max - min)
    X2 = np.array([[0.0], [1.0], [1.0], [1.0], [2.0], [np.nan]])
    out2 = SquashingScaler(max_absolute_value=3.0).fit_transform(X2)
    expected2 = np.array([[-0.9486833], [0.0], [0.0], [0.0], [0.9486833], [np.nan]])
    np.testing.assert_allclose(out2, expected2, atol=1e-6, equal_nan=True)

    # Example 3: constant column -> zeros (NaN preserved)
    X3 = np.array([[1.0], [1.0], [1.0], [np.nan]])
    out3 = SquashingScaler(max_absolute_value=3.0).fit_transform(X3)
    expected3 = np.array([[0.0], [0.0], [0.0], [np.nan]])
    np.testing.assert_allclose(out3, expected3, atol=1e-12, equal_nan=True)


def test_squashing_scaler_bounded_and_monotone():
    rng = np.random.default_rng(0)
    X = rng.standard_cauchy(size=(500, 4))
    sc = SquashingScaler(max_absolute_value=3.0).fit(X)
    Z = sc.transform(X)
    assert np.all(np.isfinite(Z))
    assert np.all(np.abs(Z) <= 3.0 + 1e-12)
    # Strict monotonicity within each column
    for j in range(4):
        order = np.argsort(X[:, j])
        assert np.all(np.diff(Z[order, j]) >= -1e-12)


def test_squashing_scaler_validation_errors():
    with pytest.raises(ValueError):
        SquashingScaler(max_absolute_value=0.0).fit(np.ones((5, 2)))
    with pytest.raises(ValueError):
        SquashingScaler(quantile_range=(75.0, 25.0)).fit(np.ones((5, 2)))
