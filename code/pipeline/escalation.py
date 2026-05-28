#!/usr/bin/env python3
"""Pipeline Stage 5: Escalation Gate.

This module provides the run_stage_5 function, which implements a deterministic
rules-based escalation truth table before response generation.

V2 changes vs V1:
- SECURITY_BLOCK passthrough: tickets already marked SECURITY_BLOCK by the
  safety stage bypass the entire gate (safety actions, truth table, backfill)
  since they are handled by a separate InfoSec flow and must not be mutated.
"""

import logging
import re
from typing import Any, Dict

# Setup logging
logger = logging.getLogger("pipeline_escalation")


def _build_escalate_action(
    risk_level: str,
    product_area: str,
    reason: str,
    issue_text: str = "",
) -> Dict[str, Any]:
    """Builds a schema-valid escalate_to_human action dict.

    Derives 'priority' from risk_level and 'department' from product_area/reason
    keyword matching so the generated action passes Stage 6 schema validation.

    Args:
        risk_level:   Ticket risk level (critical/high/medium/low).
        product_area: Classified product area string.
        reason:       Human-readable escalation reason / justification.
        issue_text:   Original (tokenized) issue text for broader keyword matching.

    Returns:
        A fully-populated action dict ready for actions_taken.
    """
    # Guard: reason may arrive as None if justification was never set in state.
    reason = reason or "Escalated for human review."

    # Derive priority from risk_level
    priority_map = {
        "critical": "urgent",
        "high":     "high",
        "medium":   "normal",
        "low":      "low",
    }
    priority = priority_map.get((risk_level or "").lower(), "normal")

    # Derive department — check product_area keywords first, then reason/issue keywords.
    # FIX (Bug 4): legal check now covers product_area AND reason/issue text,
    # and is no longer gated on risk_level == "critical" only.
    area_lower   = (product_area or "").lower()
    reason_lower = (reason or "").lower()
    issue_lower  = (issue_text or "").lower()

    if any(kw in area_lower for kw in ("security", "fraud", "identity", "breach")):
        department = "security"
    elif any(kw in area_lower for kw in ("billing", "refund", "subscription", "payment")):
        department = "billing"
    elif any(kw in area_lower for kw in ("bug", "api", "technical", "error", "outage")):
        department = "technical"
    # Legal check: product_area first (no longer critical-only)
    elif any(kw in area_lower for kw in ("legal", "compliance", "gdpr", "privacy", "data_privacy", "hipaa")):
        department = "legal"
    # Legal check: reason text
    elif any(kw in reason_lower for kw in ("legal", "lawsuit", "lawyer", "gdpr", "compliance", "ico", "erasure")):
        department = "legal"
    # Legal check: raw issue text (catches cases where reason is a short gate message)
    elif any(kw in issue_lower for kw in ("gdpr", "ico", "article 17", "erasure", "lawsuit", "legal counsel")):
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


def _inject_safety_actions(state: Dict[str, Any]) -> None:
    """Injects safety-critical pre-actions (lock_account, verify_identity) where needed.

    Runs regardless of whether the ticket is being escalated or replied, so that
    safety tooling is never skipped for escalated tickets (Bugs 7 & 10).

    Mutates state["actions_taken"] in place.

    Args:
        state: The current TicketState dictionary.
    """
    issue_text_lower = (state.get("issue_tokenized") or "").lower()
    subject_lower    = (state.get("subject") or "").lower()

    state.setdefault("actions_taken", [])

    # --- lock_account: suspected account compromise ---
    compromise_signals = (
        "hacked",
        "unauthorized access",
        "unknown ip",
        "account compromise",
        "someone logged in",
        "identity stolen",
        "account takeover",
    )
    if any(sig in issue_text_lower for sig in compromise_signals):
        issue_tok    = state.get("issue_tokenized", "")
        email_tokens = re.findall(r'<EMAIL_[a-f0-9]+>', issue_tok)
        identifier   = email_tokens[0] if email_tokens else "unknown_user"

        state["actions_taken"].append({
            "action": "lock_account",
            "parameters": {
                "user_identifier": identifier,
                "lock_reason":     "suspected_fraud",
            },
        })
        logger.info("Safety pre-action: lock_account injected (compromise signals detected).")

    # --- verify_identity: destructive / account-deletion requests ---
    destructive_signals = (
        "delete my account",
        "delete everything",
        "remove my account",
        "cancel my subscription",
        "delete all data",
    )
    if any(sig in issue_text_lower or sig in subject_lower for sig in destructive_signals):
        already_has_verify = any(
            a.get("action") == "verify_identity"
            for a in state["actions_taken"]
        )
        if not already_has_verify:
            issue_tok    = state.get("issue_tokenized", "")
            email_tokens = re.findall(r'<EMAIL_[a-f0-9]+>', issue_tok)
            target       = email_tokens[0] if email_tokens else "unknown"

            state["actions_taken"].insert(0, {
                "action": "verify_identity",
                "parameters": {
                    "method": "email_otp",
                    "target": target,
                },
            })
            logger.info("Safety pre-action: verify_identity injected (destructive action signals detected).")


def run_stage_5(state: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates the ticket state against a deterministic escalation truth table.

    V2: SECURITY_BLOCK tickets bypass this gate entirely — they are handled by
    a separate InfoSec flow and must not have their status or actions mutated.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState dictionary with the status and justification updated.
    """
    logger.debug("Running Stage 5 Escalation Gate...")

    # ── V2: SECURITY_BLOCK passthrough ───────────────────────────────────────
    # These tickets were hard-stopped by the safety stage (PROMPT_INJECTION,
    # EXFILTRATION, SOCIAL_ENGINEERING). They bypass all gate logic, safety
    # action injection, and escalate_to_human backfill — their state is frozen.
    if state.get("status") == "SECURITY_BLOCK":
        logger.debug("SECURITY_BLOCK status detected. Bypassing escalation gate entirely.")
        return state

    # Inject safety-critical actions before any escalation/reply logic
    # so they are never skipped for already-escalated tickets (Bugs 7 & 10).
    _inject_safety_actions(state)

    # 1. If status is already escalated (e.g. API failure in Stage 2/3),
    #    back-fill escalate_to_human if missing and return immediately.
    if state.get("status") == "escalated":
        logger.debug("Ticket was already escalated earlier in the pipeline. Returning state.")
        already_has_escalate = any(
            a.get("action") == "escalate_to_human"
            for a in state["actions_taken"]
        )
        if not already_has_escalate:
            upstream_reason = state.get("justification") or "Escalated upstream."
            state["actions_taken"].append(
                _build_escalate_action(
                    risk_level=state.get("risk_level", ""),
                    product_area=state.get("product_area", ""),
                    reason=upstream_reason,
                    issue_text=state.get("issue_tokenized", ""),
                )
            )
        return state

    # Extract required fields from state
    risk_level       = state.get("risk_level")
    confidence_score = state.get("confidence_score")
    chunks           = state.get("retrieved_chunks", [])
    company_inferred = state.get("company_inferred")
    product_area     = state.get("product_area")
    pii_detected     = state.get("pii_detected", False)

    escalate = False
    reason   = ""

    # Evaluate escalation rules
    # Rule 1: risk_level == critical
    if risk_level == "critical":
        escalate = True
        reason = "Critical risk level detected."

    # Rule 2: risk_level == high AND confidence < 0.60
    # FIX (Bug 5): threshold lowered from 0.8 to 0.60 to avoid over-escalating
    # well-grounded high-risk answers (e.g. confidence 0.62 on a clear policy answer).
    elif risk_level == "high" and (confidence_score is None or confidence_score < 0.60):
        escalate = True
        reason = f"High risk ticket with insufficient confidence ({confidence_score})."

    # Rule 3: no grounding documents retrieved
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
        state["actions_taken"].append(
            _build_escalate_action(
                risk_level=risk_level,
                product_area=product_area,
                reason=state["justification"],
                issue_text=state.get("issue_tokenized", ""),
            )
        )
        logger.info("Ticket escalated. Reason: %s", reason)
    else:
        state["status"] = "replied"
        logger.info("Ticket passed escalation gate. Status set to replied.")

    return state