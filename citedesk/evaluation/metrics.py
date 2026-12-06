"""Pure-Python/NumPy evaluation metrics (no pandas or scikit-learn needed)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    p, y = np.asarray(probs, float), np.asarray(outcomes, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def reliability_bins(probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10) -> List[Dict[str, float]]:
    """Per-bin mean confidence vs. observed accuracy."""
    p, y = np.asarray(probs, float), np.asarray(outcomes, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        if m.any():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                        "mean_confidence": float(p[m].mean()), "accuracy": float(y[m].mean())})
    return out


def expected_calibration_error(probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10) -> float:
    bins, total = reliability_bins(probs, outcomes, n_bins), len(probs)
    if not total:
        return float("nan")
    return float(sum(b["n"] / total * abs(b["mean_confidence"] - b["accuracy"]) for b in bins))


def routing_report(pred: Sequence[str], gold: Sequence[str]) -> Dict[str, float]:
    """Status accuracy plus precision/recall for the 'escalated' class."""
    n = len(pred)
    tp = sum(p == g == "escalated" for p, g in zip(pred, gold))
    fp = sum(p == "escalated" and g != "escalated" for p, g in zip(pred, gold))
    fn = sum(p != "escalated" and g == "escalated" for p, g in zip(pred, gold))
    return {
        "n": n,
        "status_accuracy": sum(p == g for p, g in zip(pred, gold)) / n if n else float("nan"),
        "escalation_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "escalation_recall": tp / (tp + fn) if tp + fn else float("nan"),
        "missed_escalations": fn,   # the costly error: should have escalated, replied instead
        "over_escalations": fp,
    }
