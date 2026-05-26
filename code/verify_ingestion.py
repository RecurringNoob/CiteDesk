#!/usr/bin/env python3
"""Verification script for Pipeline Stage 1 Ingestion.

This script loads the PIIVault and Ingestion run_stage_1 function, executes
ingestion on a mock CSV row containing mixed French text and an email address,
and validates that subject, company_csv, language detection, PII vaulting,
and raw turns parsing all behave correctly.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path

# Add 'code' directory to python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from pipeline.ingestion import run_stage_1
from utils.pii_vault import PIIVault

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("verify_ingestion")


async def test_ingestion() -> None:
    """Awaits run_stage_1 and asserts correct output format and logic."""
    logger.info("Initializing PIIVault...")
    vault = PIIVault()

    # Create mock CSV row
    # Note: Content matches the requested example but adds extra French text
    # so that langdetect reliably identifies the primary language as 'fr'.
    fake_content = (
        "My email is jane@test.com and I need a refund in French: "
        "je voudrais un remboursement. s'il vous plaît veuillez me rembourser "
        "rapidement car je ne suis pas satisfait."
    )
    csv_row = {
        "ticket_id": "TKT-12345",
        "customer_name": "Jane Doe",
        "company": "DevPlatform",
        "issue": json.dumps([{"role": "user", "content": fake_content}]),
    }

    logger.info("Awaiting run_stage_1 Ingestion stage...")
    state = await run_stage_1(csv_row, vault)
    logger.info("Ingestion result: %s", state)

    # 1. Assertions on metadata
    assert state["subject"] == "", f"Expected empty subject, got '{state['subject']}'"
    assert (
        state["company_csv"] == "DevPlatform"
    ), f"Expected 'DevPlatform', got '{state['company_csv']}'"
    assert (
        state["language"] == "fr"
    ), f"Expected detected language to be 'fr', got '{state['language']}'"
    assert (
        state["pii_detected"] is True
    ), "Expected pii_detected to be True due to email!"

    # 2. Assertions on text content and PII tokenization
    assert (
        "jane@test.com" not in state["issue_tokenized"]
    ), "Email was not redacted from issue_tokenized!"
    assert (
        "<EMAIL_" in state["issue_tokenized"]
    ), "Email token is missing in issue_tokenized!"

    # 3. Assertions on raw issue list
    assert isinstance(
        state["issue_raw"], list
    ), f"Expected issue_raw to be list, got {type(state['issue_raw'])}"
    assert (
        len(state["issue_raw"]) == 1
    ), f"Expected issue_raw length to be 1, got {len(state['issue_raw'])}"

    logger.info("[OK] Ingestion pipeline logic assertions passed.")

    success_banner = """
================================================================================
* * * SUCCESS: PIPELINE STAGE 1 (INGESTION) VERIFICATION PASSED! * * *
================================================================================
    """
    print(success_banner)


if __name__ == "__main__":
    asyncio.run(test_ingestion())
