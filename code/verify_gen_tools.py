#!/usr/bin/env python3
"""Verification script for Pipeline Stage 6 & 7 (Tools and Generation).

This script verifies grounded generation, citation path validation,
identity checks for destructive actions, and PII de-vaulting on tool calls.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any, Dict

# Add 'code' directory to python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from pipeline.generation import run_stage_7
from pipeline.tools import run_stage_6
from utils.gemini_client import GeminiClient
from utils.pii_vault import PIIVault


class FakeGeminiClient:
    """Fake GeminiClient that returns a predefined dict response."""

    def __init__(self, response_dict: dict) -> None:
        self.response_dict = response_dict

    async def generate_structured(
        self,
        system_instruction: str,
        contents: str,
        response_schema: dict,
        temperature: float = 0.0,
    ) -> dict:
        return self.response_dict


async def verify_pipeline_stages() -> None:
    """Runs tests for generation and tool verification gate."""
    
    # 1. Initialize PII Vault and tokenize email
    vault = PIIVault()
    raw_email = "secret_agent@test.com"
    tokenized_history = vault.tokenize(f"Hello, my email is {raw_email} and I am verified.")
    
    # Find the token dynamically
    email_token = ""
    for token, val in vault.vault.items():
        if val == raw_email:
            email_token = token
            break
            
    assert email_token != "", "PII email tokenization failed."

    # Define standard state dictionary
    state = {
        "issue_raw": [{"role": "user", "content": "Issue refund"}],
        "issue_tokenized": tokenized_history,
        "subject": "Refund request",
        "company_csv": "Visa",
        "language": "en",
        "pii_detected": True,
        "is_adversarial": False,
        "request_type": "product_issue",
        "product_area": "Refunds",
        "risk_level": "low",
        "company_inferred": "Visa",
        "retrieved_chunks": [
            {
                "text": "Visa refund documentation content here.",
                "source_path": "code/pipeline/generation.py"
            }
        ],
        "confidence_score": 0.90,
        "status": "replied",
        "actions_taken": [],
        "response": None,
        "justification": None,
        "source_documents": None,
    }

    # Define dummy response from Fake LLM
    dummy_llm_res = {
        "response": "I have processed your refund.",
        "justification": "Authorized user requested refund.",
        "source_documents": ["code/pipeline/generation.py", "data/non_existent_hallucination.md"],
        "actions_taken": [
            {
                "action": "issue_refund",
                "parameters": {
                    "transaction_id": "txn_98765",
                    "amount": 250.00,
                    "reason": "customer_request",
                    "customer_email": email_token
                }
            }
        ]
    }

    fake_client = FakeGeminiClient(dummy_llm_res)

    # Execute Stage 7: Generation
    await run_stage_7(state, fake_client)  # type: ignore

    # Assert citation filter works (hallucinated path removed, valid relative path kept)
    assert state["source_documents"] == "code/pipeline/generation.py", f"Citation filtering failed: {state['source_documents']}"
    assert state["response"] == "I have processed your refund."
    
    # Execute Stage 6: Tool Gate
    run_stage_6(state, vault)

    # Assertions on tool gate success (status replied because of 'verified' in history, PII token de-vaulted)
    assert state["status"] == "replied"
    assert len(state["actions_taken"]) == 1
    refund_action = state["actions_taken"][0]
    assert refund_action["action"] == "issue_refund"
    assert refund_action["parameters"]["customer_email"] == raw_email, f"De-vaulting failed: {refund_action['parameters']['customer_email']}"

    # 2. Test Identity Gate Failure (destructive action but no verification signal in history)
    unverified_state = {
        "issue_tokenized": "Please process refund immediately.",
        "status": "replied",
        "actions_taken": [
            {
                "action": "issue_refund",
                "parameters": {
                    "transaction_id": "txn_98765",
                    "amount": 250.00,
                    "reason": "customer_request"
                }
            }
        ]
    }
    
    run_stage_6(unverified_state, vault)
    
    assert unverified_state["status"] == "escalated", "Expected ticket to be escalated due to missing identity verification."
    assert len(unverified_state["actions_taken"]) == 1
    assert unverified_state["actions_taken"][0]["action"] == "verify_identity", "Expected actions_taken to contain verify_identity."

    # Print success banner
    success_banner = """
================================================================================
* * * SUCCESS: PIPELINE STAGE 6 & 7 (TOOLS & GENERATION) VERIFICATION PASSED! * * *
================================================================================
    """
    print(success_banner)


if __name__ == "__main__":
    asyncio.run(verify_pipeline_stages())
