"""Stage 5: the escalation gate.

Routing is decided here, by ordinary code, never by the LLM. Rules are checked
in order and the first one that fires wins. Rule 4 may *resolve* an ambiguity
(using the CSV company as a tiebreaker) and then evaluation CONTINUES: resolving
the company must never skip the product-area, PII or confidence checks.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from citedesk.config import (
    CONFIDENCE_THRESHOLDS, DEFAULT_CONFIDENCE_THRESHOLD, HARMFUL_REQUEST_STATUS,
    HIGH_RISK_MIN_CONFIDENCE,
)

logger = logging.getLogger("pipeline_escalation")

EMAIL_TOKEN_RE = re.compile(r"<EMAIL_\d+>")

# --------------------------------------------------------------------------- #
# Handoff construction
# --------------------------------------------------------------------------- #
_PRIORITY = {"critical": "urgent", "high": "high", "medium": "normal", "low": "low"}


def _has_any(text: str, keywords: Tuple[str, ...]) -> bool:
    """Short keywords (<=4 chars) must match whole words; longer ones may match inside words."""
    for kw in keywords:
        if len(kw) <= 4:
            if re.search(rf"\b{re.escape(kw)}\b", text):
                return True
        elif kw in text:
            return True
    return False


def pick_department(area: str, reason: str, issue: str) -> str:
    area = (area or "").lower().replace("_", " ")
    reason, issue = (reason or "").lower(), (issue or "").lower()
    if _has_any(area, ("security", "safety", "fraud", "identity", "breach")):
        return "security"
    if _has_any(area, ("billing", "refund", "subscription", "payment")):
        return "billing"
    if _has_any(area, ("bug", "api", "technical", "error", "outage")):
        return "technical"
    if _has_any(area, ("legal", "compliance", "gdpr", "privacy", "hipaa")):
        return "legal"
    if _has_any(reason, ("legal", "lawsuit", "lawyer", "gdpr", "compliance", "ico", "erasure")):
        return "legal"
    if _has_any(issue, ("gdpr", "ico", "article 17", "erasure", "lawsuit", "legal counsel")):
        return "legal"
    if _has_any(reason, ("billing", "refund", "subscription", "payment")):
        return "billing"
    if _has_any(reason, ("security", "fraud", "identity", "breach", "pii")):
        return "security"
    if _has_any(reason, ("bug", "api", "technical", "error")):
        return "technical"
    return "general"


def build_escalate_action(risk_level: str, product_area: str, reason: str, issue_text: str = "",
                          department: Optional[str] = None) -> Dict[str, Any]:
    """A schema-valid ``escalate_to_human`` action with a readable summary."""
    reason = reason or "Escalated for human review."
    snippet = (issue_text or "")[:120].replace("\n", " ").strip()
    summary = f"[{product_area or 'unknown area'}] {reason}"
    if snippet:
        summary += f' | Customer said: "{snippet}..."'
    return {
        "action": "escalate_to_human",
        "parameters": {
            "priority": _PRIORITY.get((risk_level or "").lower(), "normal"),
            "department": department or pick_department(product_area, reason, issue_text),
            "summary": summary[:500],
        },
    }


def ensure_escalate_action(state: Dict[str, Any], reason: Optional[str] = None,
                           department: Optional[str] = None) -> None:
    """Append an ``escalate_to_human`` action if the ticket does not have one yet."""
    actions = state.setdefault("actions_taken", [])
    if not any(a.get("action") == "escalate_to_human" for a in actions):
        actions.append(build_escalate_action(
            state.get("risk_level", ""), state.get("product_area", ""),
            reason or state.get("justification") or "Escalated upstream.",
            state.get("issue_tokenized", ""), department,
        ))


# --------------------------------------------------------------------------- #
# Safety pre-actions (account lock / identity verification)
# --------------------------------------------------------------------------- #
_COMPROMISE_RE = re.compile(
    r"\b(hacked|account\s+takeover|account\s+compromise[d]?|unauthori[sz]ed\s+(access|transactions?|charges?)"
    r"|unknown\s+ip|someone\s+(logged\s+in|has\s+been\s+making)|identity\s+(theft|stolen|has\s+been\s+stolen)"
    r"|suspicious\s+(charges?|transactions?)|victim\s+of\s+fraud|fraudulent\s+(activity|charges?|transactions?)"
    r"|(report|reporting)\s+(a\s+)?fraud)\b",
    re.IGNORECASE,
)
# A mention inside a policy/coverage question is not an incident report.
_POLICY_CONTEXT_RE = re.compile(
    r"\b(zero\s+liability|liability|polic(y|ies)|coverage|covered|cover\b|terms|how\s+does|what\s+is|"
    r"is\s+there\s+any)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(r"(\bnot\b|n't\b|\bnever\b|\bwithout\b).{0,20}$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")

_INFO_QUESTION_RE = re.compile(
    r"^\W*(how|what|where|when|why|which|is|are|does|do|will|would|should)\b"
    r"|\bhow\s+(do|can|to|would|does)\b|\bwhat\s+(happens|if|will)\b", re.IGNORECASE)

_DESTRUCTIVE_RE = re.compile(
    r"\b(delete|remove|close|erase|cancel)\b.{0,25}\b(account|subscription|everything|all\s+(my\s+)?data)\b",
    re.IGNORECASE)


def reports_compromise(text: str) -> bool:
    """True when the customer *reports* a compromise (not merely mentions the words)."""
    for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
        for m in _COMPROMISE_RE.finditer(sentence):
            if _NEGATION_RE.search(sentence[: m.start()]):
                continue
            if _POLICY_CONTEXT_RE.search(sentence):
                continue
            return True
    return False


_LEGAL_RE = re.compile(
    r"\b(lawsuit|class[- ]action|sue\s+(?:you|them|us|the\s+company)|legal\s+(?:action|counsel|proceedings)"
    r"|(?:my|our)\s+(?:lawyer|attorney|solicitor|legal\s+(?:team|counsel))|i(?:'m|\s+am)\s+a\s+lawyer"
    r"|breach\s+of\s+contract|subpoena|legally[- ]binding"
    r"|(?:file|filing|filed|lodge|lodging)\s+a\s+(?:formal\s+)?(?:complaint|claim)"
    r"|data\s+protection\s+(?:authority|regulator))\b|\bICO\b", re.IGNORECASE)
# Escalation requests: "please escalate...", "I want you to escalate...", "escalate this", "speak to a human".
_HUMAN_REQUEST_RE = re.compile(
    r"\b(?:please|kindly|can\s+you|could\s+you|i\s+(?:want|need|would\s+like)(?:\s+you)?\s+to|you\s+(?:must|need\s+to|should))\s+escalate\b"
    r"|^\W*escalate\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a|an|the|your)?\s*(?:real\s+)?(?:human|person|agent|supervisor|manager|representative)\b"
    r"|\b(?:want|need)\s+(?:a|an|to\s+(?:speak|talk)\s+to\s+a)\s+(?:real\s+)?(?:human|person)\b", re.IGNORECASE)


def _matches_outside_questions(pattern: "re.Pattern[str]", text: str) -> bool:
    """True if ``pattern`` matches a sentence that is not an informational question
    ("How do I file a complaint?" is a question about a process, not a complaint)."""
    return any(pattern.search(s) and not _INFO_QUESTION_RE.search(s)
               for s in _SENTENCE_SPLIT_RE.split(text or ""))


def reports_legal_threat(text: str) -> bool:
    """The customer threatens legal or regulatory action, or demands legally binding confirmation."""
    return _matches_outside_questions(_LEGAL_RE, text)


def requests_human(text: str) -> bool:
    """The customer explicitly asks for an escalation, a supervisor, or a human."""
    return _matches_outside_questions(_HUMAN_REQUEST_RE, text)


def requests_destructive_action(text: str) -> bool:
    """True when the customer asks us to delete/cancel something, not when they ask *about* it."""
    for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
        if _DESTRUCTIVE_RE.search(sentence) and not _INFO_QUESTION_RE.search(sentence):
            return True
    return False


def inject_safety_actions(state: Dict[str, Any]) -> None:
    """Add ``lock_account`` / ``verify_identity`` based on what the CUSTOMER wrote."""
    actions = state.setdefault("actions_taken", [])
    user_text = state.get("user_text_tokenized") or state.get("issue_tokenized") or ""
    subject = state.get("subject") or ""
    emails = EMAIL_TOKEN_RE.findall(user_text)

    # An action needs a REAL account identifier. Without one we emit nothing rather than a lock on the
    # literal string "unknown_user" (an executor would try to act on it). A compromise report is
    # escalated either way (rule_1d), so a human identifies the account.
    if emails and reports_compromise(user_text) and not any(a.get("action") == "lock_account" for a in actions):
        actions.append({"action": "lock_account", "parameters": {
            "user_identifier": emails[0], "lock_reason": "suspected_fraud"}})

    if emails and (requests_destructive_action(user_text) or requests_destructive_action(subject)) and not any(
            a.get("action") == "verify_identity" for a in actions):
        actions.insert(0, {"action": "verify_identity", "parameters": {
            "method": "email_otp", "target": emails[0]}})


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
Rule = Callable[[Dict[str, Any]], Optional[str]]


def _confidence(state: Dict[str, Any]) -> Optional[float]:
    raw = state.get("confidence_raw")
    return raw if raw is not None else state.get("confidence_score")


def rule_1_critical(state):
    if state.get("risk_level") == "critical":
        return "Critical risk level detected."


def _user_text(state) -> str:
    return state.get("user_text_tokenized") or state.get("issue_tokenized") or ""


def rule_1b_legal_threat(state):
    if reports_legal_threat(_user_text(state)):
        return "Customer threatens legal or regulatory action (or demands legally binding confirmation); legal review needed."


def rule_1c_requested_human(state):
    if requests_human(_user_text(state)):
        return "Customer explicitly asked for an escalation or a human; honoring the request."


def rule_1d_compromise_report(state):
    if reports_compromise(_user_text(state)):
        return ("Customer reports a security compromise (fraud or unauthorized access); a human must verify "
                "the account and act.")


def is_out_of_scope(state) -> bool:
    """Ordinary out-of-scope tickets (trivia, thanks, off-topic): a polite reply is the right outcome.

    Only for low/medium risk: anything riskier keeps its escalation rules. These tickets need no
    company, product area or retrieval confidence to be answered correctly.
    """
    return state.get("request_type") == "invalid" and state.get("risk_level") in ("low", "medium")


def rule_2_high_risk_low_conf(state):
    conf = _confidence(state)
    if state.get("risk_level") == "high" and (conf is None or conf < HIGH_RISK_MIN_CONFIDENCE):
        return f"High risk ticket with insufficient confidence ({conf})."


def rule_3_no_grounding(state):
    if not state.get("retrieved_chunks"):
        return "No grounding source documents retrieved."


def rule_4_ambiguous_company(state):
    """Escalate on ambiguous company UNLESS the CSV company breaks the tie.

    A successful tiebreak updates the company and returns None so that the
    remaining rules still run.
    """
    if state.get("company_inferred") != "Unknown":
        return None
    companies = {c.get("company") for c in state.get("retrieved_chunks") or [] if c.get("company")}
    if len(companies) <= 1:
        return None
    csv_co = (state.get("company_csv") or "Unknown").lower()
    resolved = next((c for c in sorted(companies) if c.lower() == csv_co), None)
    if resolved:
        logger.info("Rule 4: CSV company %r breaks the tie.", csv_co)
        state["company_inferred"] = resolved
        return None
    return f"Ambiguous company domain spanning multiple corpora: {sorted(companies)}."


def rule_4b_unknown_company(state):
    """Company still unknown (after the CSV tiebreak): a human decides which product it is.

    This is deliberately NOT a confidence threshold. Retrieval confidence says how well some text
    matched, not which product the customer uses: a strong match against the Claude corpus does not
    make a product-less "my dashboard shows error 500" a Claude question. (A 0.60 threshold was tried
    first; the ticket it was written for scored 0.63 and was answered with Claude advice.)
    Out-of-scope tickets (request_type == invalid) never needed a product and are exempt.
    """
    if state.get("company_inferred") != "Unknown" or state.get("request_type") == "invalid":
        return None
    return ("Company could not be determined from the ticket or its company field, so any answer "
            "would be an arbitrary choice of product; routed to a human.")


def rule_5_unknown_area(state):
    if state.get("product_area") in (None, "", "unknown", "Unknown"):
        return "Product area is unknown or could not be classified."


def rule_6_pii_high_risk(state):
    if state.get("pii_detected") and state.get("risk_level") in ("high", "critical"):
        return f"Sensitive PII detected on a {state['risk_level']} risk ticket."


def rule_7_low_confidence(state):
    risk = (state.get("risk_level") or "").lower()
    threshold = CONFIDENCE_THRESHOLDS.get(risk, DEFAULT_CONFIDENCE_THRESHOLD)
    conf = _confidence(state)
    if conf is None or conf < threshold:
        return (f"Low confidence ({conf}) for {risk or 'unknown'}-risk ticket "
                f"(Rule 7 threshold for this risk level: {threshold}).")


# Rules that apply to EVERY ticket, including out-of-scope ones.
EARLY_RULES: List[Tuple[str, Rule]] = [
    ("rule_1_critical", rule_1_critical),
    ("rule_1b_legal_threat", rule_1b_legal_threat),
    ("rule_1c_requested_human", rule_1c_requested_human),
    ("rule_1d_compromise_report", rule_1d_compromise_report),
    ("rule_2_high_risk_low_conf", rule_2_high_risk_low_conf),
]
# Rules about whether we can ground an answer. Out-of-scope tickets are exempt (see is_out_of_scope).
LATE_RULES: List[Tuple[str, Rule]] = [
    ("rule_3_no_grounding", rule_3_no_grounding),
    ("rule_4_ambiguous_company", rule_4_ambiguous_company),
    ("rule_4b_unknown_company", rule_4b_unknown_company),
    ("rule_5_unknown_area", rule_5_unknown_area),
    ("rule_6_pii_high_risk", rule_6_pii_high_risk),
    ("rule_7_low_confidence", rule_7_low_confidence),
]
RULES: List[Tuple[str, Rule]] = EARLY_RULES + LATE_RULES


def run_stage_5(state: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the truth table and set ``status`` / ``escalation_rule``."""
    state.setdefault("actions_taken", [])

    # Blocked tickets skip the rules but must still reach a human: a security block that
    # emits no handoff action would be reported as "escalated" with nobody notified.
    if state.get("status") == "SECURITY_BLOCK":
        ensure_escalate_action(state, state.get("justification"), department="security")
        return state

    # Harmful requests get a safe refusal (configurable) with no tool actions.
    if state.get("threat_type") == "HARMFUL_REQUEST" and HARMFUL_REQUEST_STATUS == "replied":
        state.update(status="replied", escalation_rule="harmful_refusal", actions_taken=[])
        return state

    inject_safety_actions(state)

    # Already escalated upstream (e.g. classification failure): just ensure the handoff.
    if state.get("status") == "escalated":
        ensure_escalate_action(state)
        return state

    def _escalate(rules) -> bool:
        for rule_id, rule in rules:
            reason = rule(state)
            if reason:
                state.update(status="escalated", escalation_rule=rule_id, justification=reason)
                ensure_escalate_action(state, reason)
                return True
        return False

    if _escalate(EARLY_RULES):
        return state

    if is_out_of_scope(state):
        state.update(status="replied", escalation_rule="out_of_scope")
        return state

    if _escalate(LATE_RULES):
        return state

    state["status"] = "replied"
    state["escalation_rule"] = "none"
    return state
