#!/usr/bin/env python3
"""Verification script for the PII Vault.

This script imports the PIIVault class, tokenizes a test string containing
fake sensitive fields (email, phone, credit card, and SSN), validates token
redaction, runs devaulting checks on a nested structure, and prints a success report.
"""

import logging
import sys
from pathlib import Path

# Add 'code' directory to python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from utils.pii_vault import PIIVault

# Setup logging with UTF-8 safe symbols
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("verify_pii")


def main() -> None:
    """Runs structural and logic assertions on the PIIVault class."""
    logger.info("Initializing PIIVault for verification...")
    vault = PIIVault()

    # Define fake PII details
    fake_email = "jane.doe@example.com"
    fake_card = "4111-1111-1111-1111"  # Luhn-valid card
    fake_phone = "555-555-1234"
    fake_ssn = "001-29-9000"  # Valid SSN area (666 is invalid)

    raw_text = (
        f"Customer {fake_email} requested a refund. "
        f"Their card is {fake_card}, phone number is {fake_phone}, "
        f"and SSN is {fake_ssn}."
    )

    logger.info("Tokenizing test text...")
    tokenized = vault.tokenize(raw_text)
    logger.info("Tokenized result: '%s'", tokenized)

    # 1. Assert raw values are NOT in the tokenized string
    assert fake_email not in tokenized, "Email was not redacted!"
    assert fake_card not in tokenized, "Credit card was not redacted!"
    assert fake_phone not in tokenized, "Phone number was not redacted!"
    assert fake_ssn not in tokenized, "SSN was not redacted!"
    logger.info("[OK] Raw PII values successfully removed from text.")

    # 2. Assert UUID tokens are in the tokenized string and vault mapping
    tokens = list(vault.vault.keys())
    assert len(tokens) == 4, f"Expected 4 tokens in vault, found {len(tokens)}"

    email_token = next(k for k, v in vault.vault.items() if v == fake_email)
    card_token = next(k for k, v in vault.vault.items() if v == fake_card)
    phone_token = next(k for k, v in vault.vault.items() if v == fake_phone)
    ssn_token = next(k for k, v in vault.vault.items() if v == fake_ssn)

    assert email_token in tokenized, "Email token missing from tokenized text!"
    assert card_token in tokenized, "Credit card token missing from tokenized text!"
    assert phone_token in tokenized, "Phone token missing from tokenized text!"
    assert ssn_token in tokenized, "SSN token missing from tokenized text!"
    logger.info("[OK] UUID-style tokens correctly generated and stored.")

    # 3. Create fake actions_taken dictionary using some tokens
    actions_taken = [
        {
            "action": "refund_transaction",
            "parameters": {
                "card_number": card_token,
                "email_address": email_token,
                "verification": {"ssn": ssn_token},
            },
        }
    ]

    logger.info("Running devault_dict to restore PII...")
    devaulted = vault.devault_dict(actions_taken)
    logger.info("Devaulted actions: %s", devaulted)

    # 4. Assert PII was restored
    params = devaulted[0]["parameters"]
    assert params["card_number"] == fake_card, "Failed to devault card number!"
    assert params["email_address"] == fake_email, "Failed to devault email!"
    assert params["verification"]["ssn"] == fake_ssn, "Failed to devault SSN!"
    logger.info("[OK] All PII correctly restored in dictionary.")

    success_banner = """
================================================================================
* * * SUCCESS: PII VAULT INTEGRITY AND LOGIC VERIFICATION PASSED! * * *
================================================================================
    """
    print(success_banner)


if __name__ == "__main__":
    main()
