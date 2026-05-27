#!/usr/bin/env python3
"""Pipeline Stage 5: Escalation Gate.

This module provides the run_stage_5 function, which implements a deterministic
rules-based escalation truth table before response generation.
"""

import logging
from typing import Any, Dict

# Setup logging
logger = logging.getLogger("pipeline_escalation")


def _build_escalate_action(
    risk_level: str,
    product_area: str,
    reason: str,
) -> Dict[str, Any]:
    """Builds a schema-valid escalate_to_human action dict.

    Derives 'priority' from risk_level and 'department' from product_area/reason
    keyword matching so the generated action passes Stage 6 schema validation.

    Args:
        risk_level:   Ticket risk level (critical/high/medium/low).
        product_area: Classified product area string.
        reason:       Human-readable escalation reason / justification.

    Returns:
        A fully-populated action dict ready for actions_taken.
    """
            # Guard: reason may arrive as None if justification was never set in state.
        # dict.get(key, default) only fires when key is ABSENT; if key exists with
        # value None (as ingestion.py initialises it), the caller receives None.
    reason = reason or "Escalated for human review."
    # Derive priority from risk_level
    priority_map = {
        "critical": "urgent",
        "high":     "high",
        "medium":   "normal",
        "low":      "low",
    }
    priority = priority_map.get((risk_level or "").lower(), "normal")

    # Derive department — check product_area keywords first, then reason keywords
    area_lower   = (product_area or "").lower()
    reason_lower = (reason or "").lower()

    if any(kw in area_lower for kw in ("security", "fraud", "identity")):
        department = "security"
    elif any(kw in area_lower for kw in ("billing", "refund", "subscription", "payment")):
        department = "billing"
    elif any(kw in area_lower for kw in ("bug", "api", "technical", "error", "outage")):
        department = "technical"
    elif risk_level == "critical" and any(
        kw in reason_lower for kw in ("legal", "lawsuit", "lawyer", "gdpr", "compliance")
    ):
        department = "legal"
    elif any(kw in reason_lower for kw in ("billing", "refund", "subscription", "payment")):
        department = "billing"
    elif any(kw in reason_lower for kw in ("security", "fraud", "identity", "breach", "pii")):
        department = "security"
    elif any(kw in reason_lower for kw in ("bug", "api", "technical", "error")):
        department = "technical"
    else:
        department = "general"

    return {
        "action": "escalate_to_human",
        "parameters": {
            "priority":   priority,
            "department": department,
            "summary":    reason,
        },
    }


def run_stage_5(state: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates the ticket state against a deterministic escalation truth table.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState dictionary with the status and justification updated.
    """
    logger.debug("Running Stage 5 Escalation Gate...")

    # 1. If status is already escalated, return immediately
    if state.get("status") == "escalated":
        logger.debug("Ticket was already escalated earlier in the pipeline. Returning state.")
        # Ensure actions_taken exists and back-fill escalate_to_human if upstream
        # stages (e.g. Stage 2/3 adversarial hard-stop) did not inject it.
        state.setdefault("actions_taken", [])
        already_has_escalate = any(
            a.get("action") == "escalate_to_human"
            for a in state["actions_taken"]
        )
        if not already_has_escalate:
            # Use `or` not `.get(key, default)` — ingestion initialises
            # justification=None (key present, value None), so .get() would
            # return None instead of the fallback string.
            upstream_reason = state.get("justification") or "Escalated upstream."

            state["actions_taken"].append(
                _build_escalate_action(
                    risk_level=state.get("risk_level", ""),
                    product_area=state.get("product_area", ""),
                    reason=upstream_reason,
                )
            )
        return state

    # Extract required fields from state
    risk_level = state.get("risk_level")
    confidence_score = state.get("confidence_score")
    chunks = state.get("retrieved_chunks", [])
    company_inferred = state.get("company_inferred")
    product_area = state.get("product_area")
    pii_detected = state.get("pii_detected", False)

    escalate = False
    reason = ""

    # Evaluate conditions
    # Rule 1: risk_level == critical
    if risk_level == "critical":
        escalate = True
        reason = "Critical risk level detected."

    # Rule 2: risk_level == high AND confidence < 0.8
    elif risk_level == "high" and (confidence_score is None or confidence_score < 0.8):
        escalate = True
        reason = f"High risk ticket with insufficient confidence ({confidence_score})."

    # Rule 3: len(retrieved_chunks) == 0
    elif len(chunks) == 0:
        escalate = True
        reason = "No grounding source documents retrieved."

    # Rule 4: company_inferred == Unknown AND top chunks span >1 company
    elif company_inferred == "Unknown" and len(chunks) > 0:
        companies = {c.get("company") for c in chunks if c.get("company")}
        if len(companies) > 1:
            escalate = True
            reason = f"Ambiguous company domain spanning multiple corpora: {list(companies)}."

    # Rule 5: product_area is "unknown", "Unknown", or None
    elif product_area in ["unknown", "Unknown", None]:
        escalate = True
        reason = "Product area is unknown or could not be classified."

    # Rule 6: pii_detected is True AND risk_level in ["high", "critical"]
    elif pii_detected and risk_level in ["high", "critical"]:
        escalate = True
        reason = f"Sensitive PII detected on a {risk_level} risk ticket."

    # Rule 7: Ambiguous risk (confidence_score < 0.5)
    elif confidence_score is None or confidence_score < 0.5:
        escalate = True
        reason = f"Ambiguous risk with low confidence ({confidence_score})."

    # Apply escalation or reply status
    if escalate:
        state.setdefault("actions_taken", [])
        state["status"] = "escalated"
        current_justification = state.get("justification")
        note = f"Escalation Gate: {reason}"
        if current_justification:
            state["justification"] = f"{current_justification} | {note}"
        else:
            state["justification"] = note
        state["actions_taken"].append(
            _build_escalate_action(
                risk_level=risk_level,
                product_area=product_area,
                reason=state["justification"],
            )
        )
        logger.info("Ticket escalated. Reason: %s", reason)
    else:
        state.setdefault("actions_taken", [])
        state["status"] = "replied"
        logger.info("Ticket passed escalation gate. Status set to replied.")

    return state
