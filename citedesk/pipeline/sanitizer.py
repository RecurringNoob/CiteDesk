"""Stage 0: heuristic noise gate.

Pure-Python pre-filter that sends empty, URL-only, emoji-only or gibberish
tickets to a clarification reply without spending any LLM tokens.

Keyword detection is **word-based** (not substring-based): "pin" must be the
word "pin", not the middle of "spinning".
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger("pipeline_sanitizer")

# Exact-match domain words.
_EXACT_KEYWORDS = frozenset({
    "atm", "pin", "otp", "key", "api", "fee", "bug", "fail", "down", "rate",
    "auth", "bank", "card", "help", "login", "reset", "token", "limit", "error",
    "issue", "crash", "fraud", "debit", "claim",
})
# Stems matched as word prefixes (so "refunds", "charged", "payments" all count).
_STEM_KEYWORDS = (
    "refund", "blocked", "payment", "cancel", "subscription", "account", "charge",
    "invoice", "access", "password", "billing", "withdraw", "transfer",
    "transaction", "dispute", "declin", "authenticat", "credit", "verif",
    "support", "problem", "broken", "unable", "cannot", "timeout", "endpoint",
    "webhook", "assess", "candidate", "interview",
)

EMOJI_INTENT_MAP: Dict[str, str] = {
    "💳": "card", "🏧": "atm", "🚫": "blocked", "❌": "error", "🔥": "urgent",
    "💰": "payment", "📞": "support", "🆘": "help", "💸": "payment",
    "🏦": "account", "🔒": "blocked", "🔑": "password", "⚠️": "error",
    "🔄": "transaction", "📉": "issue", "💵": "payment", "💴": "payment",
    "💶": "payment", "💷": "payment", "🧾": "invoice", "🛑": "blocked",
    "📵": "access", "🔐": "authentication",
}

_URL_RE = re.compile(r"https?://\S+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def has_domain_keyword(text: str) -> bool:
    for word in _WORD_RE.findall(text.lower()):
        if word in _EXACT_KEYWORDS or word.startswith(_STEM_KEYWORDS):
            return True
    return False


def _extract_content_text(issue_raw_str: str) -> str:
    """Join the customer-written ``content`` fields, ignoring JSON scaffolding."""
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
    cleaned = re.sub(r'"(?:role|ticket_id|timestamp|id|type)"\s*:\s*"[^"]*"', " ", issue_raw_str)
    return re.sub(r'[{}\[\]",:]+', " ", cleaned).strip()


def _expand_emojis(text: str) -> str:
    for emoji, intent in EMOJI_INTENT_MAP.items():
        text = text.replace(emoji, f" {intent} ")
    return text


_THANKS_RE = re.compile(
    r"^\W*(?:(?:hi|hello|hey)\W+)?(?:thanks|thank\s+you|thx|ty|many\s+thanks|much\s+appreciated|"
    r"i\s+appreciate\s+(?:it|your\s+help))\b[\w\s,.!']*$", re.IGNORECASE)
# Words that signal the message is a thank-you AND something else (a complaint or a follow-up request).
_NOT_JUST_THANKS = frozenset({"but", "still", "however", "not", "doesn't", "didn't", "isn't", "wasn't",
                              "can't", "cannot", "won't", "issue", "problem", "error", "also", "another", "now"})


def is_gratitude_only(text: str) -> bool:
    """A short message that only says thanks: no question, no request, no domain keyword."""
    words = text.split()
    if not words or len(words) > 8 or "?" in text or not _THANKS_RE.match(text.strip()):
        return False
    lowered = {w.strip(".,!").lower() for w in words}
    return not (lowered & _NOT_JUST_THANKS) and not has_domain_keyword(text)


def run_stage_0(csv_row: Dict[str, Any]) -> Optional[str]:
    """Return ``"CLARIFY"`` for pure-noise tickets, ``"THANKS"`` for gratitude-only ones, else ``None``.

    Rules, in order: empty text; URL-only; fewer than 3 tokens with no domain
    word; mostly non-alphabetic with no domain word.
    """
    subject = str(csv_row.get("Subject") or csv_row.get("subject") or "")
    issue_raw = str(csv_row.get("Issue") or csv_row.get("issue") or "")

    content = _extract_content_text(issue_raw)
    combined_raw = f"{subject} {content}".strip()

    if not combined_raw:
        return "CLARIFY"

    if (
        not _URL_RE.sub("", content).strip()
        and not _URL_RE.sub("", subject).strip()
        and _URL_RE.search(content)
    ):
        return "CLARIFY"

    expanded = _expand_emojis(combined_raw)
    keyword = has_domain_keyword(expanded)

    if is_gratitude_only(content or combined_raw):
        return "THANKS"

    if len(expanded.split()) < 3 and not keyword:
        return "CLARIFY"

    # Measure alphabetic ratio on the RAW text so emoji still count against it.
    alpha = sum(1 for c in combined_raw if c.isalpha() or c.isspace())
    if alpha / len(combined_raw) < 0.4 and not keyword:
        return "CLARIFY"

    return None
