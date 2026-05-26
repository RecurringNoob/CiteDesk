#!/usr/bin/env python3
"""Pipeline Stage 5: Escalation Gate.

This module provides the run_stage_5 function, which implements a deterministic
rules-based escalation truth table before response generation.
"""

import logging
from typing import Any, Dict

# Setup logging
logger = logging.getLogger("pipeline_escalation")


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
        state["status"] = "escalated"
        current_justification = state.get("justification")
        note = f"Escalation Gate: {reason}"
        if current_justification:
            state["justification"] = f"{current_justification} | {note}"
        else:
            state["justification"] = note
        logger.info("Ticket escalated. Reason: %s", reason)
    else:
        state["status"] = "replied"
        logger.info("Ticket passed escalation gate. Status set to replied.")

    return state
