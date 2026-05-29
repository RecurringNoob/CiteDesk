#!/usr/bin/env python3
"""Pipeline Stage 5: Escalation Gate — V3.

V3 changes vs V2.1
-------------------
FIX-1  Rule 7 threshold split by risk level.
       V2.1 escalated ANY ticket with confidence < 0.5 regardless of risk,
       catching 7–9 medium/low-risk tickets that were perfectly answerable
       (rows 2, 8, 10, 52, 58, 60, 76, 86, 89).
       V3 calibrates the threshold per risk level:
         low    → 0.30  (lenient; low-risk tickets rarely need human review)
         medium → 0.45  (moderate; borderline answers need solid grounding)
         high   → already covered by Rule 2 (threshold now 0.55)
         critical → already covered by Rule 1 (always escalate)

FIX-2  Rule 2 threshold lowered 0.60 → 0.55.
       Works in tandem with confidence.py V3 high-risk multiplier change
       (0.85 → 0.90). A well-grounded high-risk answer now scores
       base × 0.90 = ~0.63, clearing the 0.55 threshold and avoiding the
       wrong escalation that previously fired at < 0.60.

FIX-3  Legal department routing — normalize product_area spaces to underscores.
       The keyword check for 'data_privacy' failed when product_area was stored
       as 'data privacy' (with a space) instead of 'data_privacy'. Adding
       .replace(' ', '_') before the keyword check ensures correct routing.

--- V2 changes (preserved) ---

SECURITY_BLOCK passthrough: tickets already marked SECURITY_BLOCK bypass
the entire gate since they are handled by a separate InfoSec flow.
"""

import logging
import re
from typing import Any, Dict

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
    reason = reason or "Escalated for human review."

    priority_map = {
        "critical": "urgent",
        "high":     "high",
        "medium":   "normal",
        "low":      "low",
    }
    priority = priority_map.get((risk_level or "").lower(), "normal")

    # FIX-3: Normalize spaces to underscores before keyword check so
    # 'data privacy' (with space) matches 'data_privacy' in the keyword list.
    area_lower   = (product_area or "").lower().replace(" ", "_")
    reason_lower = (reason or "").lower()
    issue_lower  = (issue_text or "").lower()

    if any(kw in area_lower for kw in ("security", "fraud", "identity", "breach")):
        department = "security"
    elif any(kw in area_lower for kw in ("billing", "refund", "subscription", "payment")):
        department = "billing"
    elif any(kw in area_lower for kw in ("bug", "api", "technical", "error", "outage")):
        department = "technical"
    elif any(kw in area_lower for kw in ("legal", "compliance", "gdpr", "privacy", "data_privacy", "hipaa")):
        department = "legal"
    elif any(kw in reason_lower for kw in ("legal", "lawsuit", "lawyer", "gdpr", "compliance", "ico", "erasure")):
        department = "legal"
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
    safety tooling is never skipped for escalated tickets.

    Mutates state["actions_taken"] in place.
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

    V3: Rule 7 threshold split by risk level; Rule 2 threshold lowered to 0.55.
    V2: SECURITY_BLOCK tickets bypass this gate entirely.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState dictionary.
    """
    logger.debug("Running Stage 5 Escalation Gate (V3)...")

    # ── SECURITY_BLOCK passthrough ───────────────────────────────────────────
    if state.get("status") == "SECURITY_BLOCK":
        logger.debug("SECURITY_BLOCK status detected. Bypassing escalation gate entirely.")
        return state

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

    risk_level       = state.get("risk_level")
    confidence_score = state.get("confidence_score")
    chunks           = state.get("retrieved_chunks", [])
    company_inferred = state.get("company_inferred")
    product_area     = state.get("product_area")
    pii_detected     = state.get("pii_detected", False)

    escalate = False
    reason   = ""

    # Rule 1: risk_level == critical
    if risk_level == "critical":
        escalate = True
        reason = "Critical risk level detected."

    # Rule 2: risk_level == high AND confidence < 0.55
    # V3 FIX-2: threshold lowered 0.60 → 0.55 (works with confidence.py V3
    # high-risk multiplier change 0.85 → 0.90 so grounded high-risk answers clear).
    elif risk_level == "high" and (confidence_score is None or confidence_score < 0.55):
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

    # Rule 5: product_area is unknown/None
    elif product_area in ["unknown", "Unknown", None]:
        escalate = True
        reason = "Product area is unknown or could not be classified."

    # Rule 6: pii_detected AND risk_level in [high, critical]
    elif pii_detected and risk_level in ["high", "critical"]:
        escalate = True
        reason = f"Sensitive PII detected on a {risk_level} risk ticket."

    # Rule 7: Low confidence — threshold split by risk level (V3 FIX-1).
    # low    → escalate below 0.30  (was unconditional 0.50)
    # medium → escalate below 0.45  (was unconditional 0.50)
    # high/critical → covered by Rules 1 & 2 above, should not reach here
    else:
        _r7_thresholds = {"low": 0.30, "medium": 0.45}
        _r7_threshold  = _r7_thresholds.get((risk_level or "").lower(), 0.50)
        if confidence_score is None or confidence_score < _r7_threshold:
            escalate = True
            reason = (
                f"Low confidence ({confidence_score}) for "
                f"{risk_level or 'unknown'}-risk ticket "
                f"(Rule 7 threshold for this risk level: {_r7_threshold})."
            )

    # Apply escalation or reply status
    if escalate:
        state["status"] = "escalated"
        current_justification = state.get("justification")
        note = f"Escalation Gate: {reason}"
        state["justification"] = (
            f"{current_justification} | {note}" if current_justification else note
        )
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