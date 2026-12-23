"""Fit the confidence calibrator (logistic regression, Newton/IRLS with L2).

Honest-by-default: the fit is refused on small samples, and a k-fold
cross-validated Brier score is reported next to the in-sample one so
over-fitting is visible rather than hidden.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from citedesk.calibration import FEATURE_NAMES, Calibrator
from citedesk.evaluation.metrics import brier_score, expected_calibration_error, roc_auc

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


def cross_validated_predictions(X: np.ndarray, y: np.ndarray, l2: float, k: int = 5) -> np.ndarray:
    """Deterministic k-fold (fold = index mod k) out-of-sample predictions."""
    preds = np.zeros(len(y))
    for fold in range(k):
        test = np.arange(len(y)) % k == fold
        if test.all() or not test.any():
            continue
        preds[test] = _predict(fit_logistic(X[~test], y[~test], l2), X[test])
    return preds


def cross_validated_brier(X: np.ndarray, y: np.ndarray, l2: float, k: int = 5) -> float:
    return brier_score(cross_validated_predictions(X, y, l2, k), y)


# A calibrator only deserves to be used if, out of sample, it beats simply predicting the base rate by a
# real margin AND can rank correct above incorrect cases. Beating the raw score is not enough: a raw score
# that is badly scaled loses to a flat guess.
MIN_BRIER_GAIN = 0.01
MIN_AUC = 0.60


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
    cv_preds = cross_validated_predictions(X, y, l2)
    brier_cv, brier_const = brier_score(cv_preds, y), brier_score([y.mean()] * len(y), y)
    auc_cv = roc_auc(cv_preds, y)
    meta = {
        "n_train": n, "l2": l2, "base_rate_correct": float(y.mean()),
        "brier_constant_baseline": brier_const,
        "brier_raw": brier_score(raw, y), "brier_fitted_in_sample": brier_score(fitted, y),
        "brier_fitted_cv": brier_cv,
        "ece_raw": expected_calibration_error(raw, y), "ece_fitted": expected_calibration_error(fitted, y),
        "auc_raw": roc_auc(raw, y), "auc_fitted_cv": auc_cv,
        # True only if the calibrator carries real information about whether routing was right.
        "informative": bool(brier_cv <= brier_const - MIN_BRIER_GAIN and auc_cv >= MIN_AUC),
    }
    return Calibrator(coef={n_: float(c) for n_, c in zip(FEATURE_NAMES, w[1:])},
                      intercept=float(w[0]), identity=False, meta=meta)
