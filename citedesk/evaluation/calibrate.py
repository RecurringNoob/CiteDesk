"""Fit the confidence calibrator (logistic regression, Newton/IRLS with L2).

Honest-by-default: the fit is refused on small samples, and a k-fold
cross-validated Brier score is reported next to the in-sample one so
over-fitting is visible rather than hidden.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from citedesk.calibration import FEATURE_NAMES, Calibrator
from citedesk.evaluation.metrics import brier_score, expected_calibration_error

MIN_SAMPLES = 50


def _design(table: List[Dict[str, Any]]) -> np.ndarray:
    return np.array([[r["features"][n] for n in FEATURE_NAMES] for r in table], dtype=float)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Return weights ``[intercept, w_1..w_k]``; the intercept is not regularised."""
    A = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(A.shape[1])
    reg = l2 * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        grad = A.T @ (p - y) + reg @ w
        hess = (A.T * (p * (1 - p))) @ A + reg + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.hstack([np.ones((len(X), 1)), X]) @ w, -30, 30)))


def cross_validated_brier(X: np.ndarray, y: np.ndarray, l2: float, k: int = 5) -> float:
    """Deterministic k-fold (fold = index mod k) out-of-sample Brier score."""
    preds = np.zeros(len(y))
    for fold in range(k):
        test = np.arange(len(y)) % k == fold
        if test.all() or not test.any():
            continue
        preds[test] = _predict(fit_logistic(X[~test], y[~test], l2), X[test])
    return brier_score(preds, y)


def fit_calibrator(table: List[Dict[str, Any]], l2: float = 1.0, force: bool = False) -> Calibrator:
    n = len(table)
    if n < MIN_SAMPLES and not force:
        raise ValueError(
            f"Only {n} labeled tickets; need at least {MIN_SAMPLES} for a trustworthy fit "
            "(pass force=True / --force to override).")
    X, y = _design(table), np.array([r["correct"] for r in table], dtype=float)
    if len(set(y.tolist())) < 2:
        raise ValueError("Labels contain a single class; calibration is undefined.")

    w = fit_logistic(X, y, l2)
    fitted = _predict(w, X)
    raw = X[:, FEATURE_NAMES.index("raw")]
    meta = {
        "n_train": n, "l2": l2,
        "brier_raw": brier_score(raw, y), "brier_fitted_in_sample": brier_score(fitted, y),
        "brier_fitted_cv": cross_validated_brier(X, y, l2),
        "ece_raw": expected_calibration_error(raw, y), "ece_fitted": expected_calibration_error(fitted, y),
    }
    return Calibrator(coef={n_: float(c) for n_, c in zip(FEATURE_NAMES, w[1:])},
                      intercept=float(w[0]), identity=False, meta=meta)
