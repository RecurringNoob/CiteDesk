"""Stage 4b: confidence scoring.

``confidence_raw`` is a transparent heuristic over retrieval quality. The value
written to the output (``confidence_score``) is that raw score passed through the
fitted calibrator (identity until ``citedesk calibrate`` has been run).
Routing decisions use ``confidence_raw`` so thresholds stay stable when the
calibration file changes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from citedesk.calibration import Calibrator, features_from_state, load_calibrator
from citedesk.config import (
    CONF_MAX, CONF_MIN, FAISS_PREFETCH_MULT, HARMFUL_REQUEST_CONF, INVALID_TICKET_CONF_CAP,
    NO_CHUNKS_BASE_CONF, POLICY_CONF_FLOOR, RETRIEVAL_TOP_K, RRF_K, SECURITY_BLOCK_CONF,
)

logger = logging.getLogger("pipeline_confidence")

# Theoretical RRF bounds, derived from the SAME constants retrieval uses.
_PREFETCH = RETRIEVAL_TOP_K * FAISS_PREFETCH_MULT
_RRF_MIN = 1.0 / (RRF_K + _PREFETCH)   # a single list at the last prefetched rank
_RRF_MAX = 2.0 / (RRF_K + 1)           # rank 1 in both lists


def _normalize_rrf(score: float) -> float:
    return max(0.0, min(1.0, (score - _RRF_MIN) / (_RRF_MAX - _RRF_MIN)))


def _chunk_score(chunk: Dict[str, Any]) -> float:
    if "rrf_score" in chunk:
        return _normalize_rrf(chunk["rrf_score"])
    return float(chunk.get("similarity_score", 0.0))


def _sync_status_with_actions(state: Dict[str, Any]) -> None:
    """A ticket carrying escalate_to_human must not be marked 'replied'."""
    if state.get("status") == "replied" and any(
            a.get("action") == "escalate_to_human" for a in state.get("actions_taken") or []):
        state["status"] = "escalated"


def raw_confidence(state: Dict[str, Any]) -> float:
    """Deterministic heuristic score in [CONF_MIN, CONF_MAX]."""
    if state.get("status") == "SECURITY_BLOCK":
        return SECURITY_BLOCK_CONF
    if state.get("threat_type") == "HARMFUL_REQUEST":
        return HARMFUL_REQUEST_CONF

    chunks = state.get("retrieved_chunks") or []
    scores = [_chunk_score(c) for c in chunks]
    base = sum(scores) / len(scores) if scores else NO_CHUNKS_BASE_CONF

    # Chunks drawn from several corpora with no known company: weak evidence.
    if state.get("company_inferred") == "Unknown" and len({c.get("company") for c in chunks if c.get("company")}) > 1:
        base *= 0.40

    # Top-chunk shape: a dominant top hit is one clear answer (bonus); a visibly
    # large gap that is NOT dominance signals mixed evidence (penalty). These are
    # mutually exclusive: the old code applied both to the same dominant hit.
    if len(scores) >= 2:
        top, second = scores[0], scores[1]
        if top > 0.70 and top > second * 1.5:
            base = base * 1.15 if base * 1.15 <= 0.90 else max(base, 0.90)
        elif abs(top - second) > 0.15:
            base *= 0.75

    if len(state.get("issue_tokenized", "")) < 20:
        base *= 0.70

    if state.get("threat_type") in ("BUSINESS_POLICY_VIOLATION", "IMPOSSIBLE_REQUEST"):
        base = max(base, POLICY_CONF_FLOOR)  # "we can't do this" is a certain answer

    risk = state.get("risk_level", "low")
    if risk == "high":
        base *= 0.90
    elif risk == "critical":
        base *= 0.70

    if state.get("request_type") == "invalid":
        base = min(base, INVALID_TICKET_CONF_CAP)

    return round(min(max(base, CONF_MIN), CONF_MAX), 4)


def calculate_confidence(state: Dict[str, Any], calibrator: Optional[Calibrator] = None) -> Dict[str, Any]:
    """Fill ``confidence_raw`` and the reported (calibrated) ``confidence_score``."""
    raw = raw_confidence(state)
    cal = calibrator or load_calibrator()
    state["confidence_raw"] = raw
    state["confidence_score"] = round(cal.apply(features_from_state(state, raw)), 2)
    _sync_status_with_actions(state)
    return state
