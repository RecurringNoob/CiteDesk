#!/usr/bin/env python3
"""Pipeline Stage 0: Heuristic Sanitizer — V2.2.

V2.2 changes vs V2.1
---------------------
FIX-1  URL-only ticket detection.
       Tickets consisting entirely of bare URLs (no surrounding text) were
       passing Stage 0 because URL strings contain domain-keyword characters
       (e.g., "visa" in "https://visa.com/support") and alpha-ratio > 0.40.
       They then received hallucinated responses — for example, ticket 51
       (three bare URLs) received Visa card emergency steps despite giving
       no evidence of a card emergency.
       V2.2 strips URLs from extracted content text; if nothing remains and
       at least one URL was present, the ticket is routed to CLARIFY so the
       pipeline asks the customer what they actually need.

V2.1 changes (preserved)
-------------------------
FIX-2  JSON-aware content extraction before alpha-ratio computation.
FIX-3  Emoji-to-intent expansion before domain-keyword detection.
"""

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger("pipeline_sanitizer")

# ---------------------------------------------------------------------------
# Domain keyword whitelist
# ---------------------------------------------------------------------------
DOMAIN_KEYWORDS = {
    # Core support topics
    "refund", "down", "api", "blocked", "card", "payment", "login",
    "error", "reset", "cancel", "subscription", "account", "charge",
    "invoice", "access", "password", "billing", "bug", "crash", "issue",
    # Extended financial / account terms
    "atm", "withdraw", "transfer", "transaction", "dispute", "fraud",
    "limit", "declined", "bank", "fee", "auth", "authenticate", "debit",
    "credit", "pin", "otp", "verification",
    # Extended platform terms
    "help", "support", "problem", "fail", "broken", "unable", "cannot",
    "timeout", "rate", "key", "token", "endpoint", "webhook",
}

# ---------------------------------------------------------------------------
# Emoji → intent mapping
# ---------------------------------------------------------------------------
EMOJI_INTENT_MAP: Dict[str, str] = {
    "💳": "card",
    "🏧": "atm",
    "🚫": "blocked",
    "❌": "error",
    "🔥": "urgent",
    "💰": "payment",
    "📞": "support",
    "🆘": "help",
    "💸": "payment",
    "🏦": "account",
    "🔒": "blocked",
    "🔑": "password",
    "⚠️": "error",
    "🔄": "transaction",
    "📉": "issue",
    "💵": "payment",
    "💴": "payment",
    "💶": "payment",
    "💷": "payment",
    "🧾": "invoice",
    "🛑": "blocked",
    "📵": "access",
    "🔐": "authentication",
}

# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r'https?://\S+')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_content_text(issue_raw_str: str) -> str:
    """FIX-2 (V2.1): Extract only 'content'/'text' field values from JSON turns.

    Returns the joined customer message content without JSON structural keys,
    so the alpha-ratio reflects what the customer actually wrote rather than
    the JSON wrapper.

    Falls back to a regex-based structure stripper when JSON parsing fails.
    """
    try:
        turns = json.loads(issue_raw_str)
        if isinstance(turns, list):
            parts = [
                str(t.get("content") or t.get("text") or "").strip()
                for t in turns
                if isinstance(t, dict)
            ]
            return " ".join(p for p in parts if p).strip()
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Regex fallback: strip JSON scaffolding and known key names, keep values
    cleaned = re.sub(
        r'"(?:role|ticket_id|timestamp|id|type)"\s*:\s*"[^"]*"', " ", issue_raw_str
    )
    cleaned = re.sub(r'[{}\[\]",:]+', " ", cleaned)
    return cleaned.strip()


def _expand_emojis(text: str) -> str:
    """FIX-3 (V2.1): Replace support-domain emojis with text intent equivalents."""
    for emoji, intent in EMOJI_INTENT_MAP.items():
        if intent:
            text = text.replace(emoji, f" {intent} ")
    return text


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------

def run_stage_0(csv_row: Dict[str, Any]) -> Optional[str]:
    """Returns 'CLARIFY' if the ticket is pure noise; None to proceed normally.

    Decision rules (evaluated in order):
      1. Empty combined text → CLARIFY.
      2. URL-only content (no non-URL text) → CLARIFY.         (V2.2 FIX-1)
      3. Fewer than 3 tokens AND no domain keyword → CLARIFY.
      4. Content alpha ratio < 0.40 AND no domain keyword → CLARIFY.
      5. Otherwise → None (proceed to Stage 1).

    Args:
        csv_row: Raw CSV row dict; reads 'Subject'/'subject' and 'Issue'/'issue'.

    Returns:
        'CLARIFY' string, or None.
    """
    subject = str(csv_row.get("Subject") or csv_row.get("subject") or "")
    issue_raw_str = str(csv_row.get("Issue") or csv_row.get("issue") or "")

    # V2.1 FIX-2: Extract actual customer message content, not JSON scaffolding
    content_text = _extract_content_text(issue_raw_str)
    combined_raw = (subject + " " + content_text).strip()

    if not combined_raw:
        logger.info("Stage 0: CLARIFY — empty combined text.")
        return "CLARIFY"

    # ── Rule 2 (V2.2 FIX-1): URL-only detection ──────────────────────────────
    # Tickets consisting entirely of URLs provide no actionable signal. Strip
    # all URLs; if nothing meaningful remains the customer hasn't stated their
    # issue and needs to be asked. Avoids hallucinating intent from URL paths
    # (e.g., "visa" in https://visa.com/support) that happen to match domain
    # keywords.
    non_url_content = _URL_RE.sub("", content_text).strip()
    subject_stripped = _URL_RE.sub("", subject).strip()
    if not non_url_content and not subject_stripped and _URL_RE.search(content_text):
        logger.info(
            "Stage 0: CLARIFY — ticket contains only URLs, no actionable content. "
            "urls_found=%d",
            len(_URL_RE.findall(content_text)),
        )
        return "CLARIFY"

    # V2.1 FIX-3: Expand emojis to text intent before domain-keyword detection
    combined_expanded = _expand_emojis(combined_raw)
    combined_lower    = combined_expanded.lower()

    has_domain_keyword = any(kw in combined_lower for kw in DOMAIN_KEYWORDS)
    tokens = combined_expanded.split()

    # Rule 3: Too few meaningful tokens with no domain signal
    if len(tokens) < 3 and not has_domain_keyword:
        logger.info(
            "Stage 0: CLARIFY — too few tokens (%d), no domain keyword.", len(tokens)
        )
        return "CLARIFY"

    # Rule 4: High non-alpha ratio in the RAW content (pre-expansion).
    # Using combined_raw (not combined_expanded) ensures emoji characters
    # still count against the alpha ratio rather than being replaced by
    # their text equivalents before measurement.
    alpha_chars = sum(1 for c in combined_raw if c.isalpha() or c.isspace())
    if len(combined_raw) > 0 and alpha_chars / len(combined_raw) < 0.4:
        if not has_domain_keyword:
            logger.info(
                "Stage 0: CLARIFY — high non-alpha ratio (%.2f), no domain keyword.",
                alpha_chars / len(combined_raw),
            )
            return "CLARIFY"

    return None