#!/usr/bin/env python3
"""PII Vault Security Layer.

This module provides the PIIVault class, which uses Microsoft Presidio
to detect and redact sensitive entities (credit cards, US SSNs, phone numbers,
and email addresses) with reference-consistent UUID-based tokens, and restore
them recursively in structured data.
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

    # FIX (Bug 8): Pre-compiled URL pattern used to strip URLs before Presidio
    # analysis. Presidio's PHONE_NUMBER recognizer fires on long numeric path
    # segments (e.g. /articles/9876543210), producing false positive PII tokens
    # for tickets that contain only a help-centre URL and no real phone number.
    _URL_PATTERN = re.compile(r'https?://\S+')

    def __init__(self) -> None:
        """Initializes the PIIVault with Presidio engines and empty vault mapping."""
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self.vault: Dict[str, str] = {}

    def tokenize(self, text: str) -> str:
        """Scans raw text for PII and replaces it with unique UUID-based tokens.

        Targeted entities: CREDIT_CARD, US_SSN, PHONE_NUMBER, EMAIL_ADDRESS.
        Maintains reference consistency (identical raw values get the same token).

        URLs are temporarily replaced with innocuous placeholders before Presidio
        runs, then restored afterward, to prevent false-positive PHONE_NUMBER
        detections on numeric URL path segments (Bug 8).

        Args:
            text: The raw input string containing potential PII.

        Returns:
            A safe string with all targeted PII replaced by UUID tokens.
        """
        if not text:
            return text

        # --- FIX (Bug 8): Strip URLs before running Presidio ---
        # Map placeholder → original URL so we can restore them after anonymization.
        url_placeholders: Dict[str, str] = {}

        def replace_url(m: re.Match) -> str:
            placeholder = f"__URL_{len(url_placeholders)}__"
            url_placeholders[placeholder] = m.group(0)
            return placeholder

        text_sanitized = self._URL_PATTERN.sub(replace_url, text)
        # --------------------------------------------------------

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
        # ------------------------------------------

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