"""Probability calibration helpers stored in an importable module for clean joblib serialization."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Wrapper supporting raw, Platt (sigmoid), and isotonic probability calibration."""

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self._model: Any = None

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.int32)
        if self.method == "raw":
            self._model = None
        elif self.method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, solver="lbfgs")
            lr.fit(logits, y)
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
            iso.fit(p, y)
            self._model = iso
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "raw" or self._model is None:
            return p
        if self.method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            return np.clip(self._model.predict_proba(logits)[:, 1], 1e-4, 1.0 - 1e-4)
        return np.clip(self._model.predict(p), 1e-4, 1.0 - 1e-4)
