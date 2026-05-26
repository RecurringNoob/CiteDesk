#!/usr/bin/env python3
"""PII Vault Security Layer.

This module provides the PIIVault class, which uses Microsoft Presidio
to detect and redact sensitive entities (credit cards, US SSNs, phone numbers,
and email addresses) with reference-consistent UUID-based tokens, and restore
them recursively in structured data.
"""

import logging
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

    def __init__(self) -> None:
        """Initializes the PIIVault with Presidio engines and empty vault mapping."""
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self.vault: Dict[str, str] = {}

    def tokenize(self, text: str) -> str:
        """Scans raw text for PII and replaces it with unique UUID-based tokens.

        Targeted entities: CREDIT_CARD, US_SSN, PHONE_NUMBER, EMAIL_ADDRESS.
        Maintains reference consistency (identical raw values get the same token).

        Args:
            text: The raw input string containing potential PII.

        Returns:
            A safe string with all targeted PII replaced by UUID tokens.
        """
        if not text:
            return text

        target_entities = [
            "CREDIT_CARD",
            "US_SSN",
            "PHONE_NUMBER",
            "EMAIL_ADDRESS",
        ]
        analyzer_results = self.analyzer.analyze(
            text=text,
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
            text=text,
            analyzer_results=analyzer_results,
            operators=operators,
        )
        return res.text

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
