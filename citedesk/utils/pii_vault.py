"""PII vault: tokenize sensitive values before any LLM sees them, restore them
only inside validated tool-call parameters.

Design notes
------------
* **One vault per ticket.** A vault never holds another customer's data, so a
  token written into a ticket (or invented by a model) cannot be resolved to
  somebody else's PII.
* **Deterministic tokens.** Tokens are numbered per type in order of first
  appearance (``<EMAIL_1>``, ``<CREDIT_CARD_1>``...). The same ticket always
  yields the same tokens, so prompts, caches and outputs are reproducible.
* **Output scrubbing.** ``scrub`` removes any token or raw vaulted value from
  free text (the customer-facing response, the justification) so neither a
  placeholder nor real PII can leak into a CSV cell.
* The Presidio engine is expensive to build, so it is created lazily and shared
  across vaults; only the token map is per-ticket.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("pii_vault")

# Token grammar: <TYPE_n>. Types are upper-case letters/underscores.
TOKEN_RE = re.compile(r"<([A-Z][A-Z_]*)_(\d+)>")

# Presidio entity -> token prefix.
_ENTITY_PREFIX: Dict[str, str] = {
    "EMAIL_ADDRESS": "EMAIL",
    "CREDIT_CARD": "CREDIT_CARD",
    "US_SSN": "US_SSN",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "IBAN_CODE": "IBAN",
}

# Generic labels substituted for tokens when scrubbing free text.
_TOKEN_LABEL: Dict[str, str] = {
    "EMAIL": "[email on file]",
    "CREDIT_CARD": "[card on file]",
    "US_SSN": "[SSN redacted]",
    "PHONE_NUMBER": "[phone on file]",
    "IBAN": "[bank account on file]",
}

_URL_RE = re.compile(r"https?://\S+")

# "ending in 3847", "last 4 digits: 5678" -- truncated references that Presidio's
# CREDIT_CARD recognizer ignores because there is no full number.
_PARTIAL_CARD_RE = re.compile(
    r"\b(?:card\s+)?(?:ending\s+(?:in\s+)?|last\s+(?:four|4)(?:\s+digits?)?[:\s]+)(\d{4})\b",
    re.IGNORECASE,
)
# "4532-XXXX-XXXX-8901" -- partially masked full numbers.
_MASKED_CARD_RE = re.compile(r"\b\d{4}[- ]?(?:[Xx*]{4}[- ]?){2}\d{4}\b")

_analyzer = None
_analyzer_lock = threading.Lock()


def _get_analyzer():
    """Build (once) and return the shared Presidio analyzer."""
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                model = os.environ.get("PRESIDIO_SPACY_MODEL", "en_core_web_lg")
                provider = NlpEngineProvider(
                    nlp_configuration={
                        "nlp_engine_name": "spacy",
                        "models": [{"lang_code": "en", "model_name": model}],
                    }
                )
                _analyzer = AnalyzerEngine(
                    nlp_engine=provider.create_engine(),
                    supported_languages=["en"],
                )
                logger.info("Presidio analyzer ready (spaCy model: %s)", model)
    return _analyzer


class PIIVault:
    """Per-ticket reversible tokenizer."""

    def __init__(self) -> None:
        self.vault: Dict[str, str] = {}  # token -> raw value
        self._reverse: Dict[str, str] = {}  # raw value -> token
        self._counters: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Token bookkeeping
    # ------------------------------------------------------------------ #
    def _token_for(self, prefix: str, raw: str) -> str:
        existing = self._reverse.get(raw)
        if existing:
            return existing
        n = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = n
        token = f"<{prefix}_{n}>"
        self.vault[token] = raw
        self._reverse[raw] = token
        return token

    # ------------------------------------------------------------------ #
    # Tokenization
    # ------------------------------------------------------------------ #
    def _tokenize_card_fragments(self, text: str) -> str:
        """Regex pre-pass for partial / masked card references."""
        text = _MASKED_CARD_RE.sub(lambda m: self._token_for("CREDIT_CARD", m.group(0)), text)
        return _PARTIAL_CARD_RE.sub(lambda m: self._token_for("CREDIT_CARD", m.group(0)), text)

    def tokenize(self, text: str) -> str:
        """Replace PII in ``text`` with deterministic tokens."""
        if not text:
            return text

        text = self._tokenize_card_fragments(text)

        # Hide URLs from the analyzer: numeric path segments look like phone numbers.
        placeholders: Dict[str, str] = {}

        def _hide_url(m: re.Match) -> str:
            key = f"__URL{len(placeholders)}__"
            placeholders[key] = m.group(0)
            return key

        sanitized = _URL_RE.sub(_hide_url, text)

        results = _get_analyzer().analyze(
            text=sanitized, language="en", entities=list(_ENTITY_PREFIX)
        )
        spans = _resolve_overlaps(results)

        out: List[str] = []
        cursor = 0
        for start, end, entity in spans:
            out.append(sanitized[cursor:start])
            out.append(self._token_for(_ENTITY_PREFIX[entity], sanitized[start:end]))
            cursor = end
        out.append(sanitized[cursor:])
        result = "".join(out)

        for key, url in placeholders.items():
            result = result.replace(key, url)
        return result

    # ------------------------------------------------------------------ #
    # Restoration and scrubbing
    # ------------------------------------------------------------------ #
    def devault_dict(self, data: Any) -> Any:
        """Recursively replace this vault's tokens with their raw values."""
        if isinstance(data, dict):
            return {self.devault_dict(k): self.devault_dict(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self.devault_dict(item) for item in data]
        if isinstance(data, str):
            return TOKEN_RE.sub(lambda m: self.vault.get(m.group(0), m.group(0)), data)
        return data

    def scrub(self, text: Optional[str]) -> str:
        """Remove every token and every raw vaulted value from free text."""
        if not text:
            return text or ""

        def _label(m: re.Match) -> str:
            return _TOKEN_LABEL.get(m.group(1), "[redacted]")

        text = TOKEN_RE.sub(_label, text)
        # Longest values first so a full number is masked before any fragment of it.
        for raw in sorted(self._reverse, key=len, reverse=True):
            if len(raw) >= 4 and raw in text:
                text = text.replace(raw, "[redacted]")
        return text


def _resolve_overlaps(results) -> List[Tuple[int, int, str]]:
    """Pick a non-overlapping set of spans: higher score wins, then longer."""
    ranked = sorted(results, key=lambda r: (-r.score, -(r.end - r.start), r.start))
    chosen: List[Tuple[int, int, str]] = []
    for r in ranked:
        if all(r.end <= s or r.start >= e for s, e, _ in chosen):
            chosen.append((r.start, r.end, r.entity_type))
    return sorted(chosen)
