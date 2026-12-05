"""Baseline estimator used by the training and evaluation phases.

The class lives in its own module (rather than in ``train_models.py``) so that
joblib always pickles it under a stable import path, even when training is run
with ``python -m src.train_models``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

BASELINE_INPUT_COLUMNS = ["position", "pts_roll3"]


class BaselineRegressor:
    """Predict ``pts_roll3``; fall back to the training mean for the position."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BaselineRegressor":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=BASELINE_INPUT_COLUMNS)
        missing = set(BASELINE_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(
                "BaselineRegressor input is missing: " + ", ".join(sorted(missing))
            )

        target = pd.Series(np.asarray(y, dtype=float), index=X.index, name="target")
        position_means = (
            pd.DataFrame(
                {"position": X["position"].astype(str), "target": target}
            )
            .groupby("position")["target"]
            .mean()
        )
        self.position_means_ = {
            str(position): float(value) for position, value in position_means.items()
        }
        self.global_mean_ = float(target.mean())
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "position_means_"):
            raise NotFittedError("BaselineRegressor has not been fitted yet")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=BASELINE_INPUT_COLUMNS)
        missing = set(BASELINE_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(
                "BaselineRegressor input is missing: " + ", ".join(sorted(missing))
            )

        previous = pd.to_numeric(X["pts_roll3"], errors="coerce")
        fallback = X["position"].astype(str).map(self.position_means_)
        fallback = fallback.fillna(self.global_mean_)
        return previous.fillna(fallback).to_numpy(dtype=float)
