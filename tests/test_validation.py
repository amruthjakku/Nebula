"""Train-time dataset validation."""

import numpy as np
import pytest

from model.train import validate_dataset


def _rows(count: int = 30):
    X = np.linspace(0.1, 0.9, count * 4).reshape(count, 4)
    y = np.array(["low", "high"] * (count // 2))
    return X, y


def test_accepts_valid_dataset():
    validate_dataset(*_rows())


def test_rejects_non_finite_features():
    X, y = _rows()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_dataset(X, y)


def test_rejects_single_class():
    X, y = _rows()
    y = np.array(["low"] * len(y))
    with pytest.raises(ValueError, match="at least two label classes"):
        validate_dataset(X, y)


def test_rejects_too_few_rows():
    X, y = _rows(10)
    with pytest.raises(ValueError, match="at least 20 rows"):
        validate_dataset(X, y)


def test_rejects_empty_labels():
    X, y = _rows()
    y[0] = " "
    with pytest.raises(ValueError, match="empty labels"):
        validate_dataset(X, y)
