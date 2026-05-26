#!/usr/bin/env python3
"""Verification script for Pipeline Stage 5 (Escalation Gate).

This script tests the run_stage_5 escalation truth table logic.
"""

import sys
from pathlib import Path

# Add 'code' directory to python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from pipeline.escalation import run_stage_5


def test_escalation_gate() -> None:
    """Verifies that the escalation gate handles various scenarios correctly."""

    # 1. Clean ticket: High confidence, low risk, 3 chunks, valid product area
    state_clean = {
        "status": None,
        "risk_level": "low",
        "confidence_score": 0.90,
        "retrieved_chunks": [
            {"company": "claude", "similarity_score": 0.90},
            {"company": "claude", "similarity_score": 0.88},
            {"company": "claude", "similarity_score": 0.85},
        ],
        "company_inferred": "Claude",
        "product_area": "Accounts",
        "pii_detected": False,
        "justification": None,
    }

    res_clean = run_stage_5(state_clean)
    assert res_clean["status"] == "replied", f"Expected clean ticket to be 'replied', got '{res_clean['status']}'"

    # 2. High-risk ticket with 0.6 confidence (insufficient confidence)
    state_high_risk = {
        "status": None,
        "risk_level": "high",
        "confidence_score": 0.60,
        "retrieved_chunks": [
            {"company": "visa", "similarity_score": 0.65},
        ],
        "company_inferred": "Visa",
        "product_area": "Refunds",
        "pii_detected": False,
        "justification": None,
    }

    res_high_risk = run_stage_5(state_high_risk)
    assert res_high_risk["status"] == "escalated", f"Expected high risk, low confidence ticket to be 'escalated', got '{res_high_risk['status']}'"
    assert "insufficient confidence" in res_high_risk["justification"].lower(), "Justification message mismatch"

    # 3. Ticket with 0 retrieved chunks
    state_no_chunks = {
        "status": None,
        "risk_level": "low",
        "confidence_score": 0.10,
        "retrieved_chunks": [],
        "company_inferred": "Unknown",
        "product_area": "unknown",
        "pii_detected": False,
        "justification": None,
    }

    res_no_chunks = run_stage_5(state_no_chunks)
    assert res_no_chunks["status"] == "escalated", f"Expected zero chunks ticket to be 'escalated', got '{res_no_chunks['status']}'"
    assert "no grounding source documents retrieved" in res_no_chunks["justification"].lower(), "Justification message mismatch"

    # Print success banner
    success_banner = """
================================================================================
* * * SUCCESS: PIPELINE STAGE 5 (ESCALATION GATE) VERIFICATION PASSED! * * *
================================================================================
    """
    print(success_banner)


if __name__ == "__main__":
    test_escalation_gate()
