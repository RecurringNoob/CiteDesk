#!/usr/bin/env python3
"""Pipeline Stage 4b: Confidence Scoring — V2.

Determines a deterministic confidence score for a support ticket based on
retrieval quality, risk level, domain match, and query specificity.

V2 changes vs V1
----------------
FIX-1  RRF score normalization.
       The V2 retrieval stage replaced per-chunk ``similarity_score`` (cosine,
       range 0.0–1.0) with ``rrf_score`` (Reciprocal Rank Fusion, range
       ~0.006–0.033).  Using raw RRF scores as a confidence base would collapse
       every ticket to the floor (0.05) because even a perfect retrieval result
       scores only ~0.033.

       V2 normalizes rrf_score to [0, 1] before use, using the theoretical
       min/max bounds of the RRF formula with k=60 and a 100-candidate prefetch:
         RRF_MAX = 2 / (60 + 1)   ≈ 0.0328  (rank-1 in both retrievers)
         RRF_MIN = 1 / (60 + 100) = 0.00625 (rank-100 in one retriever)

       After normalization the score range is identical to the old cosine range,
       so all downstream thresholds (short-prompt ×0.70, risk ×0.85/×0.60, etc.)
       are preserved without modification.

FIX-2  Backward compatibility with old index (pre-rebuild).
       If a chunk carries ``similarity_score`` instead of ``rrf_score``
       (i.e. the index was built with the old indexer), the raw cosine value is
       used directly — no normalization — because it is already on [0, 1].
       This prevents a crash between deploying V2 retrieval and re-running the
       indexer.

FIX-3  Contradiction thresholds preserved at 0.15 / 0.15.
       Because normalization maps RRF scores back to [0, 1], the original
       thresholds remain numerically valid and semantically equivalent.
       With raw RRF scores the 0.15 threshold would never fire (max score diff
       is ~0.026); normalization restores the intended behavior.
"""

import logging
from typing import Any, Dict

logger = logging.getLogger("pipeline_confidence_v2")

# ---------------------------------------------------------------------------
# RRF normalization constants  (FIX-1)
# ---------------------------------------------------------------------------
# These match the V2 retrieval stage configuration exactly:
#   k = 60        (RRF constant)
#   prefetch = top_k * 20 = 100 candidates from each retriever
_RRF_K        = 60
_RRF_PREFETCH = 100
_RRF_MAX      = 2.0 / (_RRF_K + 1)           # ≈ 0.032787 — rank-1 in both
_RRF_MIN      = 1.0 / (_RRF_K + _RRF_PREFETCH)  # = 0.006250 — rank-100 in one


def _normalize_rrf(rrf_score: float) -> float:
    """FIX-1: Map an RRF score from [RRF_MIN, RRF_MAX] to [0.0, 1.0].

    A chunk that ranked #1 in both FAISS and BM25 maps to 1.0.
    A chunk that only appeared at rank-100 in one retriever maps to 0.0.
    Clamped so out-of-range values don't propagate.
    """
    if _RRF_MAX <= _RRF_MIN:
        return 0.5  # degenerate — should never happen in practice
    normalized = (rrf_score - _RRF_MIN) / (_RRF_MAX - _RRF_MIN)
    return max(0.0, min(1.0, normalized))


def _get_chunk_score(chunk: Dict[str, Any]) -> float:
    """FIX-1 + FIX-2: Extract a [0, 1] confidence score from a retrieved chunk.

    Priority:
      1. ``rrf_score`` present → normalize with _normalize_rrf()   (V2 index)
      2. ``similarity_score`` present → use raw value               (V1 index fallback)
      3. Neither present → 0.0
    """
    if "rrf_score" in chunk:
        return _normalize_rrf(chunk["rrf_score"])
    return float(chunk.get("similarity_score", 0.0))


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def calculate_confidence(state: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate a deterministic confidence score for the ticket.

    Scoring pipeline:
      1. Base  = mean normalized score of retrieved chunks (0.10 if none).
      2. Cross-domain penalty  ×0.40 when company is Unknown and chunks span
         multiple corpora (retrieval is guessing across domains).
      3. Contradiction penalty ×0.75 when the top-2 chunk scores diverge by
         more than 0.15 or have variance > 0.15 (one chunk is much stronger
         than the next, suggesting uncertain retrieval).
      4. Short-prompt penalty  ×0.70 when the tokenized issue is < 20 chars
         (too little text for reliable classification or retrieval).
      5. Risk scaling:  high → ×0.85,  critical → ×0.60.
      6. Clamp to [0.05, 0.97] and round to 2 decimal places.

    Args:
        state: The current TicketState dictionary.

    Returns:
        The updated TicketState with ``confidence_score`` populated.
    """
    logger.debug("Stage 4b Confidence Scoring V2 starting.")

    chunks = state.get("retrieved_chunks", [])

    # ── 1. Base score ────────────────────────────────────────────────────────
    if not chunks:
        base = 0.10
        logger.debug("No retrieved chunks — base confidence: 0.10")
    else:
        # FIX-1: normalize rrf_score before averaging; FIX-2: cosine fallback
        scores = [_get_chunk_score(c) for c in chunks]
        base = sum(scores) / len(scores)
        logger.debug(
            "Base confidence (mean normalized score, n=%d): %.4f", len(scores), base
        )

    # ── 2. Cross-domain penalty ───────────────────────────────────────────────
    if state.get("company_inferred") == "Unknown" and chunks:
        companies = {c.get("company") for c in chunks if c.get("company")}
        if len(companies) > 1:
            base *= 0.40
            logger.debug(
                "Cross-domain penalty applied (Unknown company, %d corpora). "
                "New base: %.4f",
                len(companies), base,
            )

    # ── 3. Contradiction penalty ──────────────────────────────────────────────
    # FIX-3: thresholds (0.15 diff, 0.15 variance) are unchanged because
    # normalization maps scores back to [0, 1] — same range as old cosine scores.
    if len(chunks) >= 2:
        s1 = _get_chunk_score(chunks[0])
        s2 = _get_chunk_score(chunks[1])
        diff   = abs(s1 - s2)
        mean_s = (s1 + s2) / 2.0
        var_s  = ((s1 - mean_s) ** 2 + (s2 - mean_s) ** 2) / 2.0

        if diff > 0.15 or var_s > 0.15:
            base *= 0.75
            logger.debug(
                "Contradiction penalty applied (diff=%.4f, var=%.6f). "
                "New base: %.4f",
                diff, var_s, base,
            )

    # ── 4. Short-prompt penalty ───────────────────────────────────────────────
    issue_tokenized = state.get("issue_tokenized", "")
    if len(issue_tokenized) < 20:
        base *= 0.70
        logger.debug(
            "Short-prompt penalty applied (len=%d). New base: %.4f",
            len(issue_tokenized), base,
        )

    # ── 5. Risk-based scaling ─────────────────────────────────────────────────
    risk_level = state.get("risk_level", "low")
    if risk_level == "high":
        base *= 0.85
        logger.debug("High-risk scaling applied. New base: %.4f", base)
    elif risk_level == "critical":
        base *= 0.60
        logger.debug("Critical-risk scaling applied. New base: %.4f", base)

    # ── 6. Clamp and round ───────────────────────────────────────────────────
    confidence_score = round(min(max(base, 0.05), 0.97), 2)
    state["confidence_score"] = float(confidence_score)

    logger.debug("Stage 4b complete. confidence_score=%.2f", confidence_score)
    return state