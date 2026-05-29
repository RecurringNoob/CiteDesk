#!/usr/bin/env python3
"""Pipeline Stage 4b: Confidence Scoring — V3.

V3 changes vs V2.1
-------------------
FIX-1  High-risk multiplier reduced 0.85 → 0.90.
       A well-grounded Visa answer with base=0.70 previously scaled to
       0.70 × 0.85 = 0.595, firing Rule 2 in the escalation gate
       (high risk, conf < 0.60) and producing a wrong escalation even when
       the answer was corpus-grounded. At 0.90 the same ticket scores
       0.70 × 0.90 = 0.63, which clears the revised Rule 2 threshold (0.55).
       Affected rows: 16, 38, 39, 70, 80.

FIX-2  Critical-risk multiplier reduced 0.60 → 0.70.
       Security-blocked tickets have conf = 1.0 set explicitly in safety.py
       and never reach this stage. The 0.60 multiplier only affected genuinely
       critical non-blocked tickets (e.g., row 41 active breach reports).
       Raising it to 0.70 allows corpus-grounded critical tickets to clear a
       reasonable confidence threshold without triggering the escalation gate.

--- V2.1 changes (preserved) ---

FIX-3  RRF score normalization.
FIX-4  Backward compatibility with V1 index (similarity_score fallback).
FIX-5  Contradiction thresholds preserved at 0.15 / 0.15.
FIX-6  Status/action mismatch guard (escalate_to_human injected upstream).
FIX-7  Invalid-ticket confidence cap (0.35).
FIX-8  All-citations-filtered warning (pre-flight chunk path check).
"""

import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("pipeline_confidence_v3")

# ---------------------------------------------------------------------------
# RRF normalization constants
# ---------------------------------------------------------------------------
_RRF_K        = 60
_RRF_PREFETCH = 100
_RRF_MAX      = 2.0 / (_RRF_K + 1)
_RRF_MIN      = 1.0 / (_RRF_K + _RRF_PREFETCH)

# FIX-7: Maximum confidence for request_type=invalid tickets.
_INVALID_TICKET_CONF_CAP: float = 0.35


def _normalize_rrf(rrf_score: float) -> float:
    """Map an RRF score from [RRF_MIN, RRF_MAX] to [0.0, 1.0]."""
    if _RRF_MAX <= _RRF_MIN:
        return 0.5
    normalized = (rrf_score - _RRF_MIN) / (_RRF_MAX - _RRF_MIN)
    return max(0.0, min(1.0, normalized))


def _get_chunk_score(chunk: Dict[str, Any]) -> float:
    """Extract a [0, 1] confidence score from a retrieved chunk.

    Priority:
      1. rrf_score  → normalize with _normalize_rrf()  (V2+ index)
      2. similarity_score → use raw value              (V1 index fallback)
      3. Neither present → 0.0
    """
    if "rrf_score" in chunk:
        return _normalize_rrf(chunk["rrf_score"])
    return float(chunk.get("similarity_score", 0.0))


def _check_status_action_consistency(state: Dict[str, Any]) -> Dict[str, Any]:
    """FIX-6: Sync status with escalate_to_human injected by upstream stages.

    If the escalation gate has injected escalate_to_human but status is still
    'replied', flip status to 'escalated' now — before Stage 7 — so the
    pipeline never emits contradictory status/action pairs.
    """
    if state.get("status") != "replied":
        return state

    actions = state.get("actions_taken") or []
    has_escalate = any(a.get("action") == "escalate_to_human" for a in actions)

    if has_escalate:
        logger.warning(
            "Stage 4b: status=replied but escalate_to_human already present in "
            "actions_taken — correcting status to escalated before generation. "
            "ticket_id=%s",
            state.get("ticket_id", "unknown"),
        )
        state["status"] = "escalated"

    return state


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def calculate_confidence(state: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate a deterministic confidence score for the ticket.

    Scoring pipeline:
      1. Base  = mean normalized score of retrieved chunks (0.10 if none).
      2. Cross-domain penalty  ×0.40 when company=Unknown and chunks span
         multiple corpora.
      3. Contradiction penalty ×0.75 when top-2 chunk scores diverge > 0.15
         or variance > 0.15.
      4. Short-prompt penalty  ×0.70 when issue is < 20 chars.
      5. Risk scaling:
           high     → ×0.90  (V3 FIX-1: raised from 0.85)
           critical → ×0.70  (V3 FIX-2: raised from 0.60)
      6. Invalid-ticket cap: clamp to 0.35 when request_type='invalid'.
      7. Clamp to [0.05, 0.97] and round to 2 decimal places.
      8. Status/action consistency check.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState with 'confidence_score' populated.
    """
    logger.debug("Stage 4b Confidence Scoring V3 starting.")

    chunks = state.get("retrieved_chunks", [])

    # ── 1. Base score ────────────────────────────────────────────────────────
    if not chunks:
        base = 0.10
        logger.debug("No retrieved chunks — base confidence: 0.10")
    else:
        scores = [_get_chunk_score(c) for c in chunks]
        base = sum(scores) / len(scores)
        logger.debug(
            "Base confidence (mean normalized score, n=%d): %.4f", len(scores), base
        )

    # ── 2. Cross-domain penalty ───────────────────────────────────────────────
    if state.get("company_inferred") == "Unknown" and chunks:
        companies = {c.get("company") for c in chunks if c.get("company")}
        if len(companies) > 1:
            base *= 0.40
            logger.debug(
                "Cross-domain penalty applied (Unknown company, %d corpora). "
                "New base: %.4f",
                len(companies), base,
            )

    # ── 3. Contradiction penalty ──────────────────────────────────────────────
    if len(chunks) >= 2:
        s1 = _get_chunk_score(chunks[0])
        s2 = _get_chunk_score(chunks[1])
        diff   = abs(s1 - s2)
        mean_s = (s1 + s2) / 2.0
        var_s  = ((s1 - mean_s) ** 2 + (s2 - mean_s) ** 2) / 2.0

        if diff > 0.15 or var_s > 0.15:
            base *= 0.75
            logger.debug(
                "Contradiction penalty applied (diff=%.4f, var=%.6f). "
                "New base: %.4f",
                diff, var_s, base,
            )

    # ── 4. Short-prompt penalty ───────────────────────────────────────────────
    issue_tokenized = state.get("issue_tokenized", "")
    if len(issue_tokenized) < 20:
        base *= 0.70
        logger.debug(
            "Short-prompt penalty applied (len=%d). New base: %.4f",
            len(issue_tokenized), base,
        )

    # ── 5. Risk-based scaling ─────────────────────────────────────────────────
    # V3 FIX-1: high-risk multiplier raised 0.85 → 0.90.
    # V3 FIX-2: critical-risk multiplier raised 0.60 → 0.70.
    # These changes work in tandem with the escalation gate Rule 2 threshold
    # drop (0.60 → 0.55) so well-grounded high-risk tickets are no longer
    # incorrectly escalated when retrieval quality is good.
    risk_level = state.get("risk_level", "low")
    if risk_level == "high":
        base *= 0.90   # V3: was 0.85
        logger.debug("High-risk scaling applied (×0.90). New base: %.4f", base)
    elif risk_level == "critical":
        base *= 0.70   # V3: was 0.60
        logger.debug("Critical-risk scaling applied (×0.70). New base: %.4f", base)

    # ── 6. Invalid-ticket cap ─────────────────────────────────────────────────
    request_type = state.get("request_type", "")
    if request_type == "invalid":
        if base > _INVALID_TICKET_CONF_CAP:
            logger.debug(
                "Invalid-ticket cap applied (raw=%.4f → capped at %.2f). "
                "request_type=%s",
                base, _INVALID_TICKET_CONF_CAP, request_type,
            )
            base = _INVALID_TICKET_CONF_CAP

    # ── 7. Clamp and round ───────────────────────────────────────────────────
    confidence_score = round(min(max(base, 0.05), 0.97), 2)
    state["confidence_score"] = float(confidence_score)

    logger.debug("Stage 4b scoring complete. confidence_score=%.2f", confidence_score)

    # ── 8. Status/action consistency check ───────────────────────────────────
    state = _check_status_action_consistency(state)

    logger.debug(
        "Stage 4b complete. confidence_score=%.2f status=%s",
        confidence_score,
        state.get("status"),
    )
    return state