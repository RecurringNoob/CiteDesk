"""Runtime confidence calibration (no third-party dependencies).

The raw heuristic score reflects *retrieval strength*, but what a reader wants
is P(this ticket's outcome is correct). Those differ: a correctly-refused
out-of-scope question has weak retrieval yet a very likely-correct outcome.

The calibrator is a small logistic model over a handful of interpretable
features. It is fitted offline by ``citedesk calibrate`` and stored as JSON in
``data/calibration.json``. When no file exists the identity mapping is used and
the raw score is reported unchanged.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from citedesk.config import CALIBRATION_PATH, CONF_MAX, CONF_MIN

FEATURE_NAMES: List[str] = [
    "raw", "is_invalid", "is_high_risk", "is_blocked", "is_policy_threat", "no_chunks",
]


def features_from_state(state: Dict[str, Any], raw: float) -> Dict[str, float]:
    """Numeric features describing a ticket's outcome, all derived from pipeline state."""
    return {
        "raw": float(raw),
        "is_invalid": float(state.get("request_type") == "invalid"),
        "is_high_risk": float(state.get("risk_level") in ("high", "critical")),
        "is_blocked": float(state.get("status") == "SECURITY_BLOCK"),
        "is_policy_threat": float(state.get("threat_type") in
                                  ("BUSINESS_POLICY_VIOLATION", "IMPOSSIBLE_REQUEST", "HARMFUL_REQUEST")),
        "no_chunks": float(not state.get("retrieved_chunks")),
    }


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class Calibrator:
    """Logistic calibration map. ``identity=True`` returns the raw score."""

    coef: Dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    identity: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)

    def apply(self, features: Dict[str, float]) -> float:
        if self.identity:
            return min(max(features["raw"], CONF_MIN), CONF_MAX)
        z = self.intercept + sum(self.coef.get(n, 0.0) * features.get(n, 0.0) for n in FEATURE_NAMES)
        return min(max(_sigmoid(z), CONF_MIN), CONF_MAX)

    def to_json(self) -> Dict[str, Any]:
        return {"version": 1, "features": FEATURE_NAMES, "coef": self.coef,
                "intercept": self.intercept, "meta": self.meta}

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "Calibrator":
        if data.get("version") != 1:
            raise ValueError(f"Unsupported calibration file version: {data.get('version')!r}")
        return cls(coef={k: float(v) for k, v in data["coef"].items()},
                   intercept=float(data["intercept"]), identity=False, meta=data.get("meta", {}))


_cached: Optional[Calibrator] = None


def load_calibrator(path: Path = CALIBRATION_PATH, refresh: bool = False) -> Calibrator:
    """Load ``data/calibration.json`` if present, else the identity calibrator."""
    global _cached
    if _cached is not None and not refresh:
        return _cached
    try:
        _cached = Calibrator.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError:
        _cached = Calibrator()
    return _cached


def set_calibrator(cal: Optional[Calibrator]) -> None:
    """Override the process-wide calibrator (tests)."""
    global _cached
    _cached = cal
