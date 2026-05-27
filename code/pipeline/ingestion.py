#!/usr/bin/env python3
"""Pipeline Stage 1: Ingestion.

This module provides the run_stage_1 async function, which parses raw CSV rows
into structured, tokenized, and language-detected TicketState dictionaries.
"""

import json
import logging
from typing import Any, Dict, List

import langdetect

# Resilient imports for PIIVault class
try:
    from utils.pii_vault import PIIVault
except ImportError:
    from ..utils.pii_vault import PIIVault

# Setup logging
logger = logging.getLogger("pipeline_ingestion")


async def run_stage_1(csv_row: Dict[str, Any], pii_vault: PIIVault) -> Dict[str, Any]:
    """Ingests a raw support ticket CSV row and initializes the TicketState.

    Args:
        csv_row: A dictionary representing a row from support_tickets.csv.
        pii_vault: An instance of PIIVault for tokenizing sensitive fields.

    Returns:
        A TicketState dictionary populated with ingestion stage results.
    """
    logger.debug("Running Stage 1 Ingestion for ticket...")

    # 1. Parse 'issue' JSON string to chat turns list
    # Support both capitalized (CSV header) and lowercase key variants
    issue_raw_str = (csv_row.get("Issue") or csv_row.get("issue") or "[]").strip()
    try:
        issue_raw = json.loads(issue_raw_str)
        if not isinstance(issue_raw, list):
            logger.warning("Parsed 'issue' field is not a list. Fallback to empty list.")
            issue_raw = []
    except Exception as e:
        logger.error("Failed to parse JSON issue turns: %s", e)
        issue_raw = []

    # 2. Format conversation into a single readable string
    formatted_turns: List[str] = []
    for turn in issue_raw:
        role = str(turn.get("role", "User")).strip().capitalize()
        # Fallback to "content" or check "text" key if content is missing
        content = str(turn.get("content", turn.get("text", ""))).strip()
        formatted_turns.append(f"{role}: {content}")

    combined_text = "\n".join(formatted_turns)

    # 3. Detect primary language with langdetect (fallback to 'en')
    if combined_text.strip():
        try:
            langs = langdetect.detect_langs(combined_text)
            if langs and langs[0].prob >= 0.80:
                lang = langs[0].lang.strip().lower()
            else:
                lang = "en"
        except Exception as e:
            logger.debug("langdetect failed, falling back to 'en'. Error: %s", e)
            lang = "en"
    else:
        lang = "en"

    # 4. Tokenize PII in the combined text and check for edits
    tokenized_text = pii_vault.tokenize(combined_text)
    pii_detected = tokenized_text != combined_text

    # 5. Initialize the TicketState dictionary
    state: Dict[str, Any] = {
        "issue_raw": issue_raw,
        "issue_tokenized": tokenized_text,
        "subject": str(csv_row.get("Subject") or csv_row.get("subject") or "").strip(),
        "company_csv": str(csv_row.get("Company") or csv_row.get("company") or "Unknown").strip(),
        "language": lang,
        "pii_detected": pii_detected,
        
        # Initialize subsequent pipeline fields
        "is_adversarial": None,
        "request_type": None,
        "product_area": None,
        "risk_level": None,
        "company_inferred": None,
        "retrieved_chunks": [],
        "confidence_score": None,
        "status": None,
        "actions_taken": [],
        "response": None,
        "justification": None,
        "source_documents": None,
    }

    logger.debug(
        "Stage 1 complete: lang=%s, pii_detected=%s",
        lang,
        pii_detected,
    )
    return state
