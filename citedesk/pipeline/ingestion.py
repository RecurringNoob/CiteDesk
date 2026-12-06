"""Stage 1: ingestion.

Parses the JSON conversation, detects language, tokenizes PII (using a
per-ticket vault) and initialises the ticket state dictionary.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import langdetect
from langdetect import DetectorFactory

from citedesk.config import MAX_ISSUE_CHARS
from citedesk.utils.pii_vault import PIIVault

# Seeded for repeatable language detection on short/mixed text.
DetectorFactory.seed = 0

logger = logging.getLogger("pipeline_ingestion")


def _normalise_company(raw: Any) -> str:
    value = str(raw or "").strip()
    return value if value.lower() in {"devplatform", "claude", "visa"} else "Unknown"


def _parse_turns(issue_raw_str: str) -> List[Dict[str, str]]:
    """Parse the conversation JSON into ``[{role, content}]``; never raises."""
    try:
        parsed = json.loads(issue_raw_str)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Ticket 'issue' is not valid JSON; treating it as one user message.")
        return [{"role": "user", "content": issue_raw_str}] if issue_raw_str.strip() else []

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    turns: List[Dict[str, str]] = []
    for item in parsed:
        if isinstance(item, dict):
            role = str(item.get("role", "user")).strip().lower() or "user"
            content = str(item.get("content", item.get("text", ""))).strip()
        else:  # a bare string / number turn
            role, content = "user", str(item).strip()
        if content:
            turns.append({"role": role, "content": content})
    return turns


def _detect_language(text: str) -> str:
    if not text.strip():
        return "en"
    try:
        best = langdetect.detect_langs(text)[0]
        return best.lang.lower() if best.prob >= 0.80 else "en"
    except Exception as exc:  # langdetect raises on emoji-only / very short text
        logger.debug("langdetect failed (%s); defaulting to 'en'.", exc)
        return "en"


async def run_stage_1(csv_row: Dict[str, Any], vault: PIIVault) -> Dict[str, Any]:
    """Build the initial ticket state from a raw CSV row."""
    issue_raw_str = str(csv_row.get("Issue") or csv_row.get("issue") or "[]").strip()
    turns = _parse_turns(issue_raw_str)

    combined = "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in turns)
    truncated = len(combined) > MAX_ISSUE_CHARS
    if truncated:
        combined = combined[:MAX_ISSUE_CHARS]
        logger.warning("Ticket truncated to %d characters.", MAX_ISSUE_CHARS)

    user_text = "\n".join(t["content"] for t in turns if t["role"] == "user")[:MAX_ISSUE_CHARS]

    tokenized = vault.tokenize(combined)
    user_tokenized = vault.tokenize(user_text)

    return {
        "issue_raw": turns,
        "issue_tokenized": tokenized,
        # Customer-authored text only (no assistant turns): used by keyword rules
        # so we never act on text the customer did not write.
        "user_text_tokenized": user_tokenized,
        "subject": str(csv_row.get("Subject") or csv_row.get("subject") or "").strip(),
        "company_csv": _normalise_company(csv_row.get("Company") or csv_row.get("company")),
        "language": _detect_language(combined),
        "pii_detected": bool(vault.vault),
        "truncated": truncated,
        # Trusted-channel flag. Only an upstream system may set this; it is
        # NEVER derived from ticket text.
        "identity_verified": False,
        # Fields filled by later stages.
        "is_adversarial": None,
        "threat_type": None,
        "request_type": None,
        "product_area": None,
        "risk_level": None,
        "company_inferred": None,
        "retrieved_chunks": [],
        "confidence_score": None,
        "confidence_raw": None,
        "status": None,
        "escalation_rule": None,
        "classification_failed": False,
        "actions_taken": [],
        "response": None,
        "justification": None,
        "source_documents": None,
    }
