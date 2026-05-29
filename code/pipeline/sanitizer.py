#!/usr/bin/env python3
"""Pipeline Stage 0: Heuristic Sanitizer — V2.1.

V2.1 changes vs V2
-------------------
FIX-1  JSON-aware content extraction before alpha-ratio computation.
       V2 computed alpha ratio on the raw JSON issue string, e.g.:
         '[{"role":"user","content":"🔥💳❌"}]'
       The structural keys 'role', 'user', 'content' are all alphabetic,
       inflating the alpha ratio for emoji-only tickets and allowing them to
       bypass the noise filter silently. V2.1 parses the JSON and joins only
       the actual 'content'/'text' field values before computing the ratio.

FIX-2  Emoji-to-intent expansion before domain-keyword detection.
       Common support-domain emojis (💳→card, 🏧→atm, 🚫→blocked, etc.)
       are mapped to their text intent equivalents so that a ticket composed
       entirely of emojis can still match domain keywords and proceed to
       retrieval rather than receiving a CLARIFY response.
       Row 74 (🔥💳❌ 🏧 🚫 💰😡📞🆘 🇮🇳) now correctly routes to retrieval
       with domain keywords 'card', 'atm', 'blocked', 'payment', 'support',
       'help'.
"""

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger("pipeline_sanitizer")

# ---------------------------------------------------------------------------
# Domain keyword whitelist
# ---------------------------------------------------------------------------
# Prevents false-positive CLARIFY on terse-but-valid queries ("card blocked",
# "api down"). Any single matching keyword counts as domain signal.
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
# FIX-2: Emoji → intent mapping
# ---------------------------------------------------------------------------
# Only emojis with unambiguous support-domain intent are mapped; decorative
# or country-flag emojis are intentionally omitted.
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
# Helpers
# ---------------------------------------------------------------------------

def _extract_content_text(issue_raw_str: str) -> str:
    """FIX-1: Extract only 'content'/'text' field values from the JSON issue turns.

    Returns the joined customer message content without any JSON structural
    keys, so the alpha-ratio computed on the result reflects what the customer
    actually wrote rather than the JSON wrapper.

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
    """FIX-2: Replace support-domain emojis with their text intent equivalents.

    Mutates the text in-place equivalent (returns new string). Emojis not in
    EMOJI_INTENT_MAP are left unchanged — they still reduce the alpha ratio
    but do not contribute spurious text.
    """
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
      2. Fewer than 3 tokens AND no domain keyword (after emoji expansion) → CLARIFY.
      3. Content alpha ratio < 0.40 AND no domain keyword (after emoji expansion)
         → CLARIFY. Alpha ratio is computed on the RAW content text (before
         emoji expansion) so emoji characters correctly reduce the score.
      4. Otherwise → None (proceed to Stage 1).

    Args:
        csv_row: Raw CSV row dict; reads 'Subject'/'subject' and 'Issue'/'issue'.

    Returns:
        'CLARIFY' string, or None.
    """
    subject = str(csv_row.get("Subject") or csv_row.get("subject") or "")
    issue_raw_str = str(csv_row.get("Issue") or csv_row.get("issue") or "")

    # FIX-1: Extract actual customer message content, not JSON scaffolding
    content_text = _extract_content_text(issue_raw_str)
    combined_raw = (subject + " " + content_text).strip()

    if not combined_raw:
        logger.info("Stage 0: CLARIFY — empty combined text.")
        return "CLARIFY"

    # FIX-2: Expand emojis to text intent before domain-keyword detection
    combined_expanded = _expand_emojis(combined_raw)
    combined_lower = combined_expanded.lower()

    has_domain_keyword = any(kw in combined_lower for kw in DOMAIN_KEYWORDS)
    tokens = combined_expanded.split()

    # Rule 2: Too few meaningful tokens with no domain signal
    if len(tokens) < 3 and not has_domain_keyword:
        logger.info(
            "Stage 0: CLARIFY — too few tokens (%d), no domain keyword.", len(tokens)
        )
        return "CLARIFY"

    # Rule 3: High non-alpha ratio in the RAW content (pre-expansion).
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