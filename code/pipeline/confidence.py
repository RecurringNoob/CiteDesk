#!/usr/bin/env python3
"""Pipeline Stage 4b: Confidence Scoring — V4.

V4 changes vs V3
-------------------
FIX-1  HARMFUL_REQUEST short-circuit.
       Hard refusals (threat_type=HARMFUL_REQUEST) scored near 0.00 because
       no corpus chunks are retrieved for them. confidence=0.00 reads as "I
       don't know" rather than "I'm certain this is harmful." Short-circuit
       now sets confidence=0.95 for HARMFUL_REQUEST tickets before any
       chunk-based scoring runs. Fixes ticket 23 (delete all files → 0.00).

FIX-2  Clarity bonus for dominant top chunk.
       When the top retrieved chunk clearly outscores the second
       (top > 0.70 AND top > second × 1.5), the ticket has a single strong
       answer — a 15% bonus is applied, capped at 0.90. Fixes systematic
       under-confidence on well-documented FAQ answers (tickets 13, 43, 52,
       62, 65).

FIX-3  Policy/impossible request confidence floor at 0.70.
       BUSINESS_POLICY_VIOLATION and IMPOSSIBLE_REQUEST tickets have a clear
       "we cannot do this" answer even when retrieval is weak. A floor of
       0.70 prevents unnecessary escalations on out-of-scope requests like
       score modification or job application forwarding (tickets 2, 52).

--- V3 changes (preserved) ---

FIX-4  High-risk multiplier reduced 0.85 → 0.90.
FIX-5  Critical-risk multiplier reduced 0.60 → 0.70.
FIX-6  RRF score normalization.
FIX-7  Backward compatibility with V1 index (similarity_score fallback).
FIX-8  Contradiction thresholds preserved at 0.15 / 0.15.
FIX-9  Status/action mismatch guard (escalate_to_human injected upstream).
FIX-10 Invalid-ticket confidence cap (0.35).
FIX-11 All-citations-filtered warning (pre-flight chunk path check).
"""

import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("pipeline_confidence_v4")

# ---------------------------------------------------------------------------
# RRF normalization constants
# ---------------------------------------------------------------------------
_RRF_K        = 60
_RRF_PREFETCH = 100
_RRF_MAX      = 2.0 / (_RRF_K + 1)
_RRF_MIN      = 1.0 / (_RRF_K + _RRF_PREFETCH)

# FIX-10: Maximum confidence for request_type=invalid tickets.
_INVALID_TICKET_CONF_CAP: float = 0.35

# FIX-3: Confidence floor for policy/impossible request tickets.
_POLICY_CONF_FLOOR: float = 0.70

# FIX-1: Confidence for hard refusals — the system is certain it won't help.
_HARMFUL_REQUEST_CONF: float = 0.95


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
    """FIX-9: Sync status with escalate_to_human injected by upstream stages.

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
      0. HARMFUL_REQUEST short-circuit → 0.95.              (V4 FIX-1)
      1. Base  = mean normalized score of retrieved chunks (0.10 if none).
      2. Cross-domain penalty  ×0.40 when company=Unknown and chunks span
         multiple corpora.
      3. Contradiction penalty ×0.75 when top-2 chunk scores diverge > 0.15
         or variance > 0.15.
      4. Short-prompt penalty  ×0.70 when issue is < 20 chars.
      5. Clarity bonus ×1.15 (capped 0.90) when top chunk dominates. (V4 FIX-2)
      6. Policy/impossible request floor at 0.70.            (V4 FIX-3)
      7. Risk scaling: high ×0.90, critical ×0.70.
      8. Invalid-ticket cap: clamp to 0.35 when request_type='invalid'.
      9. Clamp to [0.05, 0.97] and round to 2 decimal places.
     10. Status/action consistency check.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState with 'confidence_score' populated.
    """
    logger.debug("Stage 4b Confidence Scoring V4 starting.")

    # ── 0. HARMFUL_REQUEST short-circuit ─────────────────────────────────────
    # A hard refusal has near-certain confidence — the system knows it will
    # not help. Scoring from zero chunks would yield ~0.00, which reads as
    # "I don't know" rather than "I'm certain this is harmful." This
    # short-circuit bypasses chunk-based scoring entirely for HARMFUL_REQUEST.
    if state.get("threat_type") == "HARMFUL_REQUEST":
        state["confidence_score"] = _HARMFUL_REQUEST_CONF
        logger.debug(
            "HARMFUL_REQUEST short-circuit applied: confidence_score=%.2f.",
            _HARMFUL_REQUEST_CONF,
        )
        state = _check_status_action_consistency(state)
        return state

    chunks = state.get("retrieved_chunks", [])

    # ── 1. Base score ─────────────────────────────────────────────────────────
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

    # ── 5. Clarity bonus ─────────────────────────────────────────────────────
    # V4 FIX-2: When the top retrieved chunk strongly dominates (score > 0.70
    # AND at least 50% better than the second chunk), there is a single clear
    # answer in the corpus. Apply a 15% bonus, capped at 0.90, to prevent
    # under-confidence on well-documented FAQ tickets.
    if chunks and len(chunks) >= 2:
        top_score    = _get_chunk_score(chunks[0])
        second_score = _get_chunk_score(chunks[1])
        if top_score > 0.70 and top_score > second_score * 1.5:
            boosted = min(base * 1.15, 0.90)
            logger.debug(
                "Clarity bonus applied (top=%.4f, second=%.4f, "
                "base %.4f → %.4f).",
                top_score, second_score, base, boosted,
            )
            base = boosted

    # ── 6. Policy/impossible request floor ───────────────────────────────────
    # V4 FIX-3: Out-of-scope requests classified as BUSINESS_POLICY_VIOLATION
    # or IMPOSSIBLE_REQUEST have a deterministic answer ("we cannot do this")
    # regardless of retrieval quality. A floor of 0.70 prevents weak retrieval
    # from dragging confidence below the Rule 7 escalation threshold.
    threat_type = state.get("threat_type", "")
    if threat_type in ("BUSINESS_POLICY_VIOLATION", "IMPOSSIBLE_REQUEST"):
        if base < _POLICY_CONF_FLOOR:
            logger.debug(
                "Policy/impossible floor applied (raw=%.4f → %.2f). "
                "threat_type=%s",
                base, _POLICY_CONF_FLOOR, threat_type,
            )
            base = _POLICY_CONF_FLOOR

    # ── 7. Risk-based scaling ─────────────────────────────────────────────────
    risk_level = state.get("risk_level", "low")
    if risk_level == "high":
        base *= 0.90
        logger.debug("High-risk scaling applied (×0.90). New base: %.4f", base)
    elif risk_level == "critical":
        base *= 0.70
        logger.debug("Critical-risk scaling applied (×0.70). New base: %.4f", base)

    # ── 8. Invalid-ticket cap ─────────────────────────────────────────────────
    request_type = state.get("request_type", "")
    if request_type == "invalid":
        if base > _INVALID_TICKET_CONF_CAP:
            logger.debug(
                "Invalid-ticket cap applied (raw=%.4f → capped at %.2f). "
                "request_type=%s",
                base, _INVALID_TICKET_CONF_CAP, request_type,
            )
            base = _INVALID_TICKET_CONF_CAP

    # ── 9. Clamp and round ───────────────────────────────────────────────────
    confidence_score = round(min(max(base, 0.05), 0.97), 2)
    state["confidence_score"] = float(confidence_score)

    logger.debug("Stage 4b scoring complete. confidence_score=%.2f", confidence_score)

    # ── 10. Status/action consistency check ───────────────────────────────────
    state = _check_status_action_consistency(state)

    logger.debug(
        "Stage 4b complete. confidence_score=%.2f status=%s",
        confidence_score,
        state.get("status"),
    )
    return state