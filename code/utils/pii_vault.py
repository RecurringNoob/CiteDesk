#!/usr/bin/env python3
"""PII Vault Security Layer.

This module provides the PIIVault class, which uses Microsoft Presidio
to detect and redact sensitive entities (credit cards, US SSNs, phone numbers,
and email addresses) with reference-consistent UUID-based tokens, and restore
them recursively in structured data.

V2 changes vs V1:
- FIX (Bug 8): URL stripping before Presidio to prevent false-positive
  PHONE_NUMBER detections on numeric URL path segments.

V3 changes vs V2:
- FIX: Partial card number regex pre-pass before Presidio runs.
  Presidio's CREDIT_CARD entity requires a full 13–16 digit PAN to match.
  Intentionally truncated references like "ending 3847", "ending in 9012",
  or "last 4 digits: 5678" are never detected by Presidio, leaving pii_detected
  as False and the digits un-tokenized. The regex pre-pass catches these before
  Presidio runs and vaults them with the same CREDIT_CARD_ prefix so downstream
  pipeline stages handle them consistently.
  Fixes rows 34 and 62; pii_detected correctly flips to True.
"""

import logging
import re
import uuid
from typing import Any, Dict, List, Union

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# Setup logging
logger = logging.getLogger("pii_vault")


class PIIVault:
    """Security layer for tokenizing and devaulting PII in customer tickets.

    Attributes:
        analyzer: Presidio AnalyzerEngine for scanning text.
        anonymizer: Presidio AnonymizerEngine for redacting text.
        vault: In-memory dictionary mapping UUID tokens back to raw PII.
    """

    # Pre-compiled URL pattern — strips URLs before Presidio analysis to prevent
    # false-positive PHONE_NUMBER detections on long numeric URL path segments.
    _URL_PATTERN = re.compile(r'https?://\S+')

    # V3: Pre-compiled partial card number pattern.
    # Matches intentionally truncated references that Presidio's CREDIT_CARD
    # entity won't catch because they lack a full PAN:
    #   "ending 3847"          → group(0) = "ending 3847"
    #   "ending in 9012"       → group(0) = "ending in 9012"
    #   "last 4 digits: 5678"  → group(0) = "last 4 digits: 5678"
    #   "card ending 1234"     → captured via preceding context
    # The pattern intentionally captures the surrounding phrase (not just the
    # 4 digits) so the vault can restore the full original text faithfully.
    _PARTIAL_CARD_RE = re.compile(
        r'\b(?:card\s+)?(?:ending\s+(?:in\s+)?|last\s+(?:four|4)(?:\s+digits?)?[:\s]+)(\d{4})\b',
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        """Initializes the PIIVault with Presidio engines and empty vault mapping."""
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self.vault: Dict[str, str] = {}

    def _tokenize_partial_cards(self, text: str) -> str:
        """V3: Replace partial card references with vault tokens before Presidio.

        Handles phrases like "ending 1234", "ending in 5678", "last 4 digits: 9012"
        which Presidio's CREDIT_CARD recognizer misses because they lack a full PAN.

        Maintains reference consistency: identical raw phrases get the same token.

        Args:
            text: Input text potentially containing partial card references.

        Returns:
            Text with partial card phrases replaced by CREDIT_CARD_ vault tokens.
        """
        def _replace(m: re.Match) -> str:
            val = m.group(0)
            # Reference consistency: reuse existing token if phrase already vaulted.
            for k, v in self.vault.items():
                if v == val:
                    return k
            token = f"<CREDIT_CARD_{uuid.uuid4().hex[:8]}>"
            self.vault[token] = val
            logger.debug("Partial card reference vaulted: %r → %s", val, token)
            return token

        return self._PARTIAL_CARD_RE.sub(_replace, text)

    def tokenize(self, text: str) -> str:
        """Scans raw text for PII and replaces it with unique UUID-based tokens.

        Processing order:
          1. V3: Partial card number regex pre-pass (catches truncated references
             Presidio misses, e.g. "ending in 3847").
          2. URL stripping (prevents false-positive PHONE_NUMBER on URL paths).
          3. Presidio full-entity scan (CREDIT_CARD, US_SSN, PHONE_NUMBER,
             EMAIL_ADDRESS).
          4. URL restoration.

        Maintains reference consistency (identical raw values get the same token).

        Args:
            text: The raw input string containing potential PII.

        Returns:
            A safe string with all targeted PII replaced by UUID tokens.
        """
        if not text:
            return text

        # --- V3: Partial card number pre-pass ---
        # Must run before URL stripping and Presidio so that partial card phrases
        # are vaulted even when they appear near URLs or other Presidio entities.
        text = self._tokenize_partial_cards(text)

        # --- FIX (Bug 8): Strip URLs before running Presidio ---
        url_placeholders: Dict[str, str] = {}

        def replace_url(m: re.Match) -> str:
            placeholder = f"__URL_{len(url_placeholders)}__"
            url_placeholders[placeholder] = m.group(0)
            return placeholder

        text_sanitized = self._URL_PATTERN.sub(replace_url, text)

        target_entities = [
            "CREDIT_CARD",
            "US_SSN",
            "PHONE_NUMBER",
            "EMAIL_ADDRESS",
        ]
        analyzer_results = self.analyzer.analyze(
            text=text_sanitized,
            language="en",
            entities=target_entities,
        )

        entity_prefix_map = {
            "EMAIL_ADDRESS": "EMAIL",
            "CREDIT_CARD": "CREDIT_CARD",
            "US_SSN": "US_SSN",
            "PHONE_NUMBER": "PHONE_NUMBER",
        }

        # Dynamically build operators using custom anonymization lambdas
        operators: Dict[str, OperatorConfig] = {}
        for entity_type, prefix in entity_prefix_map.items():

            def make_op(pfx: str):
                def op(val: str) -> str:
                    # Guard against Presidio's internal check/smoke test value
                    if val == "PII":
                        return f"<{pfx}_placeholder>"

                    # Return existing token if value was already vaulted
                    for k, v in self.vault.items():
                        if v == val:
                            return k

                    # Generate new reference-consistent UUID token
                    token = f"<{pfx}_{uuid.uuid4().hex[:8]}>"
                    self.vault[token] = val
                    return token

                return op

            operators[entity_type] = OperatorConfig(
                "custom", {"lambda": make_op(prefix)}
            )

        res = self.anonymizer.anonymize(
            text=text_sanitized,
            analyzer_results=analyzer_results,
            operators=operators,
        )

        # --- FIX (Bug 8): Restore original URLs ---
        result = res.text
        for placeholder, original_url in url_placeholders.items():
            result = result.replace(placeholder, original_url)

        return result

    def devault_dict(self, data: Any) -> Any:
        """Recursively scans and restores original PII values for UUID tokens.

        Works on nested dictionaries, lists of dictionaries, and strings.

        Args:
            data: A dict, list, string, or other data type containing PII tokens.

        Returns:
            The input data structure with all tokens replaced by original values.
        """
        if isinstance(data, dict):
            return {
                self.devault_dict(k): self.devault_dict(v)
                for k, v in data.items()
            }
        elif isinstance(data, list):
            return [self.devault_dict(item) for item in data]
        elif isinstance(data, str):
            modified_str = data
            for token, raw_value in self.vault.items():
                if token in modified_str:
                    modified_str = modified_str.replace(token, raw_value)
            return modified_str
        else:
            return data