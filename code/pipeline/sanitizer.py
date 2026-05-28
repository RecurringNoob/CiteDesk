#!/usr/bin/env python3
"""Pipeline Stage 0: Heuristic Sanitizer."""

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("pipeline_sanitizer")

DOMAIN_KEYWORDS = {
    "refund", "down", "api", "blocked", "card", "payment", "login",
    "error", "reset", "cancel", "subscription", "account", "charge",
    "invoice", "access", "password", "billing", "bug", "crash", "issue",
}

def run_stage_0(csv_row: Dict[str, Any]) -> Optional[str]:
    """Returns 'CLARIFY' if ticket is pure noise, else None to proceed normally."""
    subject = str(csv_row.get("Subject") or csv_row.get("subject") or "")
    issue_raw = str(csv_row.get("Issue") or csv_row.get("issue") or "")
    combined = (subject + " " + issue_raw).strip()

    if not combined:
        return "CLARIFY"

    tokens = combined.split()
    has_domain_keyword = any(kw in combined.lower() for kw in DOMAIN_KEYWORDS)

    # Too few tokens with no domain signal
    if len(tokens) < 3 and not has_domain_keyword:
        logger.info("Stage 0: CLARIFY — too few tokens, no domain keyword.")
        return "CLARIFY"

    # High ratio of non-alphabetic characters (emoji/punctuation spam)
    alpha_chars = sum(1 for c in combined if c.isalpha() or c.isspace())
    if len(combined) > 0 and alpha_chars / len(combined) < 0.4:
        if not has_domain_keyword:
            logger.info("Stage 0: CLARIFY — high non-alpha ratio, no domain keyword.")
            return "CLARIFY"

    return None