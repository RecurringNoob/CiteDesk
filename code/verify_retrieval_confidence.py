#!/usr/bin/env python3
"""Verification script for Pipeline Stage 4 & 4b (Retrieval & Confidence).

This script tests the run_stage_4 and calculate_confidence functions
using the actual pre-built FAISS index and mock ticket states.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Dict

# Add 'code' directory to python path for imports
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from pipeline.confidence import calculate_confidence
from pipeline.retrieval import run_stage_4

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("verify_retrieval_confidence")


async def test_retrieval_and_confidence() -> None:
    """Runs verification tests for Retrieval and Confidence stages."""
    
    # Check index and metadata files exist
    repo_root = Path(__file__).resolve().parent.parent
    index_path = repo_root / "data/index/index.faiss"
    metadata_path = repo_root / "data/index/metadata.json"
    if not index_path.exists() or not metadata_path.exists():
        logger.error("FAISS index or metadata files missing. Please run ingest.py first.")
        sys.exit(1)

    # 1. Test Retrieval for a Visa ticket
    state = {
        "issue_tokenized": "User: I need help with my Visa API key verification and refunds.",
        "company_inferred": "Visa",
        "risk_level": "low",
        "retrieved_chunks": [],
        "confidence_score": None,
    }

    logger.info("Running run_stage_4 for Visa ticket...")
    updated_state = await run_stage_4(state, top_k=3)
    
    # Assertions on retrieval
    chunks = updated_state["retrieved_chunks"]
    assert isinstance(chunks, list), f"Expected retrieved_chunks to be list, got {type(chunks)}"
    assert len(chunks) <= 3, f"Expected at most 3 chunks, got {len(chunks)}"
    
    for chunk in chunks:
        assert chunk["company"] == "visa", f"Expected filtered company to be 'visa', got '{chunk['company']}'"
        assert "similarity_score" in chunk, "Expected 'similarity_score' in chunk metadata"
        assert "specificity_depth" in chunk, "Expected 'specificity_depth' in chunk metadata"
        assert "timestamp" in chunk, "Expected 'timestamp' in chunk metadata"
        assert "source_path" in chunk, "Expected 'source_path' in chunk"
        assert "header_breadcrumb" in chunk, "Expected 'header_breadcrumb' in chunk"

    # 2. Test Conflict Resolution Sort Order
    # Validate that retrieved chunks are sorted descending by (similarity_score, specificity_depth, timestamp)
    scores = [c["similarity_score"] for c in chunks]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), f"Similarity scores not sorted descending: {scores}"

    logger.info("[OK] Retrieval stage results match metadata filters and sorting.")

    # 3. Test Confidence Score Calculation - Normal Path
    logger.info("Running calculate_confidence on normal ticket...")
    state_conf = calculate_confidence(updated_state)
    conf = state_conf["confidence_score"]
    assert 0.05 <= conf <= 0.97, f"Confidence score {conf} out of bounds"
    logger.info("[OK] Normal ticket confidence score calculated: %.2f", conf)

    # 4. Test Confidence Score Calculations - No Chunks (Escalated/Empty case)
    state_empty = {
        "issue_tokenized": "This is a long ticket with no chunks matching any records in our database.",
        "company_inferred": "Unknown",
        "risk_level": "low",
        "retrieved_chunks": [],
        "confidence_score": None,
    }
    state_empty = calculate_confidence(state_empty)
    assert state_empty["confidence_score"] == 0.10, f"Expected 0.10 for no chunks, got {state_empty['confidence_score']}"
    logger.info("[OK] Empty ticket confidence score resolved to 0.10.")

    # 5. Test Cross-domain Penalty (Unknown company, retrieved spanning multiple company domains)
    state_cross = {
        "issue_tokenized": "User: help me with refunds.",
        "company_inferred": "Unknown",
        "risk_level": "low",
        "retrieved_chunks": [
            {"company": "visa", "similarity_score": 0.80},
            {"company": "claude", "similarity_score": 0.70},
        ],
        "confidence_score": None,
    }
    state_cross = calculate_confidence(state_cross)
    # Expected: mean = 0.75. Penalty *= 0.40 -> 0.30
    assert state_cross["confidence_score"] == 0.30, f"Expected 0.30 cross-domain confidence, got {state_cross['confidence_score']}"
    logger.info("[OK] Cross-domain penalty (0.4x multiplier) verified.")

    # 6. Test Risk scaling (Critical risk level should be scaled by 0.6x)
    state_critical = {
        "issue_tokenized": "User: Emergency account password stolen.",
        "company_inferred": "DevPlatform",
        "risk_level": "critical",
        "retrieved_chunks": [
            {"company": "devplatform", "similarity_score": 0.90},
        ],
        "confidence_score": None,
    }
    state_critical = calculate_confidence(state_critical)
    # Expected: base = 0.90. Risk penalty *= 0.60 -> 0.54
    assert state_critical["confidence_score"] == 0.54, f"Expected 0.54 critical risk confidence, got {state_critical['confidence_score']}"
    logger.info("[OK] Critical risk scaling (0.6x multiplier) verified.")

    success_banner = """
================================================================================
* * * SUCCESS: PIPELINE STAGE 4 & 4B (RETRIEVAL & CONFIDENCE) VERIFICATION PASSED! * * *
================================================================================
    """
    print(success_banner)


if __name__ == "__main__":
    asyncio.run(test_retrieval_and_confidence())
