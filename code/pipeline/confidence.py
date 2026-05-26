#!/usr/bin/env python3
"""Pipeline Stage 4b: Confidence Scoring.

This module provides the calculate_confidence function, which determines a
deterministic confidence score for a support ticket based on similarity scores,
risk levels, domain matches, and query specificity.
"""

import logging
from typing import Any, Dict

# Setup logging
logger = logging.getLogger("pipeline_confidence")


def calculate_confidence(state: Dict[str, Any]) -> Dict[str, Any]:
    """Calculates a deterministic confidence score for the ticket classification and grounding.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState dictionary with the confidence_score field populated.
    """
    logger.debug("Running Stage 4b Confidence Scoring...")

    chunks = state.get("retrieved_chunks", [])

    # 1. Base Score calculation: mean of similarity scores of retrieved chunks
    if not chunks:
        base = 0.10
        logger.debug("No retrieved chunks. Setting base confidence to 0.10.")
    else:
        scores = [c.get("similarity_score", 0.0) for c in chunks]
        base = sum(scores) / len(scores)
        logger.debug("Base confidence score (mean similarity): %.4f", base)

    # 2. Cross-domain penalty: if company_inferred was Unknown and chunks span multiple companies
    if state.get("company_inferred") == "Unknown" and len(chunks) > 0:
        companies = {c.get("company") for c in chunks if c.get("company")}
        if len(companies) > 1:
            base *= 0.40
            logger.debug("Cross-domain penalty applied (Unknown company & multiple corpora). New base: %.4f", base)

    # 3. Contradictory chunks check: if variance / absolute difference between top 2 scores > 0.15
    if len(chunks) >= 2:
        s1 = chunks[0].get("similarity_score", 0.0)
        s2 = chunks[1].get("similarity_score", 0.0)
        
        diff = abs(s1 - s2)
        mean_s = (s1 + s2) / 2.0
        var_s = ((s1 - mean_s) ** 2 + (s2 - mean_s) ** 2) / 2.0
        
        # If absolute difference or statistical variance exceeds 0.15
        if diff > 0.15 or var_s > 0.15:
            base *= 0.75
            logger.debug("Contradiction penalty applied (score difference/variance > 0.15). New base: %.4f", base)

    # 4. Short prompt penalty: if tokenized issue length < 20 characters
    issue_tokenized = state.get("issue_tokenized", "")
    if len(issue_tokenized) < 20:
        base *= 0.70
        logger.debug("Short prompt penalty applied (length < 20). New base: %.4f", base)

    # 5. Risk-based scaling
    risk_level = state.get("risk_level", "low")
    if risk_level == "high":
        base *= 0.85
        logger.debug("High risk scaling applied. New base: %.4f", base)
    elif risk_level == "critical":
        base *= 0.60
        logger.debug("Critical risk scaling applied. New base: %.4f", base)

    # 6. Cap (0.97) and floor (0.05) and round to 2 decimal places
    confidence_score = round(min(max(base, 0.05), 0.97), 2)
    state["confidence_score"] = float(confidence_score)

    logger.debug("Stage 4b complete. Final confidence_score: %.2f", state["confidence_score"])
    return state
