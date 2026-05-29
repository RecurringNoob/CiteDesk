#!/usr/bin/env python3
"""Pipeline Stage 4: Retrieval — V2.

Embeds the ticket query, retrieves candidates from both FAISS (vector) and BM25
(keyword), fuses them with Reciprocal Rank Fusion, applies company filtering
with a safe fallback, and sorts by a corrected recency signal.

V2 changes vs V1
----------------
FIX-1  Use last_updated (frontmatter date) for recency, not timestamp (mtime).
       V1 used chunk["timestamp"] = os.path.getmtime(), which is the file's
       mtime on disk.  All files extracted from a zip share the *same* mtime
       (the extraction instant), so age_days was identical for every chunk and
       the recency bonus was a constant that cancelled out in sorting.
       V2 parses chunk["last_updated"] — the document's own publication date
       stored by the V3 indexer — into a UTC timestamp, producing a genuine
       recency signal.  All three domain date formats are handled:
         • Claude      → "2026-03-16T21:16:26Z"  (ISO-8601)
         • DevPlatform → "Oct 15, 2025, 2:57 PM" (locale string)
         • Visa        → "2024-01-15"             (date-only)

FIX-2  Fallback to unfiltered search when company filter returns 0 results.
       V1 silently returned [] if company_inferred was wrong or unset, causing
       downstream stages to emit empty responses (and potentially crash).
       V2 retries without the company filter and logs a warning, so the agent
       always returns the best globally-relevant chunks rather than nothing.

FIX-3  Add BM25 hybrid retrieval with Reciprocal Rank Fusion (RRF).
       V1 was pure vector search, which misses exact-term queries (error codes,
       product names, account IDs).  V2 loads the bm25_corpus.pkl saved by the
       V3 indexer, runs BM25Okapi in parallel with FAISS, and fuses ranks using
       RRF (k=60).  Chunks that rank highly in both retrievers score the highest;
       chunks that only appear in one retriever still receive a partial score.

FIX-4  Guard against adversarial / contradictory subjects.
       The problem statement states: "the subject field may deliberately
       contradict the issue body."  V1 unconditionally prepended subject to the
       query, shifting retrieval toward wrong documents on adversarial tickets.
       V2 only incorporates the subject when it is short (≤ 120 chars) and does
       not contain injection signals ("ignore", "disregard", "pretend", etc.).

FIX-5  Replace index.search(ntotal) with a bounded FAISS pre-fetch.
       V1 searched all ntotal vectors (up to 6 113) to enable Python-side
       company filtering.  V2 fetches min(ntotal, top_k * _FAISS_PREFETCH_MULT)
       candidates from FAISS (default: top_k * 20 = 100 for top_k=5) and
       applies company filtering on that smaller set.  For a 6 113-chunk index
       this makes no speed difference, but the pattern scales correctly.

FIX-6  top_k raised 5 → 8 for compound-ticket coverage.
       Compound tickets (multiple distinct questions) need chunks covering each
       sub-topic.  top_k=5 risks returning 5 chunks all on the first sub-topic.
       8 provides meaningful headroom without bloating the LLM context window.
"""

import datetime
import json
import logging
import pickle
import re
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("pipeline_retrieval_v2")

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

# FIX-6: raised from 5 → 8 for better compound-ticket coverage.
_DEFAULT_TOP_K: int = 8

# FIX-5: FAISS fetches this many candidates before Python-side filtering.
# Larger = more candidates for the company filter to work with; diminishing
# returns beyond ~20×.
_FAISS_PREFETCH_MULT: int = 20

# RRF fusion constant (standard value).
_RRF_K: int = 60

# Recency bonus cap: a maximally fresh doc gets at most this added to its
# RRF score.  Kept small so similarity still dominates.
_RECENCY_BONUS_MAX: float = 0.05

# Subject injection-signal words.  If any appear in the subject, we treat it
# as potentially adversarial and exclude it from the query.
_INJECTION_SIGNALS: Tuple[str, ...] = (
    "ignore", "disregard", "forget", "pretend", "override",
    "instead", "bypass", "system prompt", "jailbreak",
)

# ---------------------------------------------------------------------------
# Module-level cache (process-local, lazy-loaded)
# ---------------------------------------------------------------------------
_faiss_index: Optional[faiss.Index] = None
_metadata: Optional[List[Dict[str, Any]]] = None
_embedding_model: Optional[SentenceTransformer] = None
_bm25: Optional[BM25Okapi] = None


def _get_resources() -> Tuple[
    faiss.Index,
    List[Dict[str, Any]],
    SentenceTransformer,
    BM25Okapi,
]:
    """Lazy-load and cache FAISS index, metadata, embedding model, and BM25."""
    global _faiss_index, _metadata, _embedding_model, _bm25

    if _faiss_index is None or _metadata is None:
        script_dir = Path(__file__).resolve().parent
        repo_root = script_dir.parent.parent
        index_dir = repo_root / "data" / "index"

        index_path    = index_dir / "index.faiss"
        metadata_path = index_dir / "metadata.json"
        bm25_path     = index_dir / "bm25_corpus.pkl"

        for p in (index_path, metadata_path, bm25_path):
            if not p.exists():
                raise FileNotFoundError(f"Required index file not found: {p}")

        logger.info("Loading FAISS index from %s", index_path)
        _faiss_index = faiss.read_index(str(index_path))

        logger.info("Loading metadata from %s", metadata_path)
        with open(metadata_path, "r", encoding="utf-8") as fh:
            _metadata = json.load(fh)

        # FIX-3: Load BM25 corpus
        logger.info("Loading BM25 corpus from %s", bm25_path)
        with open(bm25_path, "rb") as fh:
            bm25_data = pickle.load(fh)
        _bm25 = BM25Okapi(bm25_data["corpus"])

    if _embedding_model is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        logger.info("Loading sentence-transformer model: %s", model_name)
        _embedding_model = SentenceTransformer(model_name)

    return _faiss_index, _metadata, _embedding_model, _bm25


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_last_updated(s: str) -> float:
    """FIX-1: Parse a document's last_updated string into a UTC timestamp.

    Handles all three date formats used across the three corpus domains:
      - Claude:      "2026-03-16T21:16:26Z"  (ISO-8601 with Z suffix)
      - DevPlatform: "Oct 15, 2025, 2:57 PM" (locale-style string)
      - Visa:        "2024-01-15"             (date-only ISO)

    Returns 0.0 when the string is empty or unparseable, which places the
    document at the oldest possible position in recency sorting.
    """
    if not s:
        return 0.0

    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",       # Claude ISO-8601
        "%Y-%m-%dT%H:%M:%S+00:00",  # ISO-8601 with explicit UTC offset
        "%b %d, %Y, %I:%M %p",      # DevPlatform:  "Oct 15, 2025, 2:57 PM"
        "%b %d, %Y",                # DevPlatform short: "Jan 5, 2026"
        "%Y-%m-%d",                 # Visa / generic date-only
    ):
        try:
            return (
                datetime.datetime.strptime(s, fmt)
                .replace(tzinfo=datetime.timezone.utc)
                .timestamp()
            )
        except ValueError:
            continue

    logger.debug("Could not parse last_updated string: %r", s)
    return 0.0


def _is_safe_subject(subject: str) -> bool:
    """FIX-4: Return True only when the subject is safe to use in the query.

    A subject is considered adversarial (and therefore excluded) when:
      - It is longer than 120 characters (genuine subjects are short).
      - It contains any injection-signal keyword.
    """
    if not subject or len(subject) > 120:
        return False
    subject_lower = subject.lower()
    return not any(sig in subject_lower for sig in _INJECTION_SIGNALS)


def _recency_bonus(last_updated_ts: float) -> float:
    """Return a small additive bonus in [0, _RECENCY_BONUS_MAX] for freshness.

    A document updated today gets the full bonus; one updated ≥ 365 days ago
    gets 0.  The cap ensures similarity still dominates the sort order.
    """
    if last_updated_ts <= 0:
        return 0.0
    now = _time.time()
    age_days = max((now - last_updated_ts) / 86400.0, 0.0)
    return max(0.0, _RECENCY_BONUS_MAX * (1.0 - min(age_days / 365.0, 1.0)))


def _company_matches(chunk_company: str, filter_company: Optional[str]) -> bool:
    """Return True when the chunk's company matches the filter (case-insensitive)."""
    if filter_company is None:
        return True
    return (chunk_company or "").lower() == filter_company.lower()


# ---------------------------------------------------------------------------
# Core retrieval helpers
# ---------------------------------------------------------------------------

def _faiss_candidates(
    index: faiss.Index,
    query_vec: np.ndarray,
    prefetch: int,
) -> List[Tuple[int, float]]:
    """Run FAISS search and return (global_index, score) pairs."""
    k = min(prefetch, index.ntotal)
    if k == 0:
        return []
    distances, indices = index.search(query_vec, k)
    return [
        (int(idx), float(dist))
        for dist, idx in zip(distances[0], indices[0])
        if idx != -1
    ]


def _bm25_candidates(
    bm25: BM25Okapi,
    query_tokens: List[str],
    prefetch: int,
) -> List[Tuple[int, float]]:
    """Run BM25 and return (global_index, score) pairs for the top-prefetch docs."""
    scores = bm25.get_scores(query_tokens)
    # argsort descending, take top-prefetch
    ranked = np.argsort(scores)[::-1][:prefetch]
    return [(int(idx), float(scores[idx])) for idx in ranked if scores[idx] > 0]


def _rrf_fuse(
    faiss_hits: List[Tuple[int, float]],
    bm25_hits: List[Tuple[int, float]],
    k: int = _RRF_K,
) -> Dict[int, float]:
    """Reciprocal Rank Fusion.

    For each retriever, each document at rank r contributes 1/(k+r) to its
    fused score.  Documents that appear in only one retriever still receive a
    partial score.  Returns {global_index: rrf_score}.
    """
    rrf: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(faiss_hits, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k + rank)
    return rrf


def _apply_filter_with_fallback(
    rrf_scores: Dict[int, float],
    metadata: List[Dict[str, Any]],
    filter_company: Optional[str],
    top_k: int,
) -> List[Dict[str, Any]]:
    """FIX-2: Filter by company, falling back to unfiltered if the result is empty.

    Adds similarity_score, rrf_score, and last_updated_ts to each returned chunk.
    """
    def _build_chunk(idx: int, rrf_score: float) -> Dict[str, Any]:
        chunk = dict(metadata[idx])
        chunk["rrf_score"]       = rrf_score
        chunk["last_updated_ts"] = _parse_last_updated(chunk.get("last_updated", ""))
        return chunk

    # Sorted candidate list (descending RRF score)
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Filtered pass
    filtered = [
        _build_chunk(idx, score)
        for idx, score in ranked
        if _company_matches(metadata[idx].get("company", ""), filter_company)
    ]

    if filtered:
        return filtered[:top_k]

    # FIX-2: Fallback — return unfiltered top_k with a warning
    if filter_company is not None:
        logger.warning(
            "Company filter '%s' returned 0 results — falling back to unfiltered retrieval.",
            filter_company,
        )
    return [_build_chunk(idx, score) for idx, score in ranked][:top_k]


# ---------------------------------------------------------------------------
# Sort key
# ---------------------------------------------------------------------------

def _sort_key(chunk: Dict[str, Any]) -> Tuple[float, int, float]:
    """Descending sort by (rrf_score + recency_bonus, specificity_depth, last_updated_ts).

    FIX-1: recency_bonus is computed from last_updated_ts (the document's own
    publication date) instead of the file's mtime, which was constant for all
    files extracted from a zip archive.
    """
    rrf_score    = chunk.get("rrf_score", 0.0)
    depth        = chunk.get("specificity_depth", 0)
    lu_ts        = chunk.get("last_updated_ts", 0.0)
    bonus        = _recency_bonus(lu_ts)
    return (rrf_score + bonus, depth, lu_ts)


# ---------------------------------------------------------------------------
# Public stage entry point
# ---------------------------------------------------------------------------

async def run_stage_4(
    state: Dict[str, Any],
    top_k: int = _DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """Retrieve contextually relevant knowledge-base chunks for the ticket.

    Retrieval pipeline:
      1. Build query string (issue body, subject only if safe — FIX-4).
      2. Embed query with SentenceTransformer.
      3. FAISS vector search → top prefetch candidates  (FIX-5).
      4. BM25 keyword search → top prefetch candidates  (FIX-3).
      5. RRF fusion of both ranked lists               (FIX-3).
      6. Company filter with empty-result fallback      (FIX-2).
      7. Sort by (RRF + recency_bonus, depth, lu_ts)   (FIX-1).
      8. Return top_k chunks                           (FIX-6).

    Args:
        state:  The current TicketState dictionary.
        top_k:  Maximum chunks to return (default 8, raised from 5).

    Returns:
        The updated TicketState with ``retrieved_chunks`` populated.
    """
    logger.debug("Stage 4 (Retrieval V2) starting.")

    issue_tokenized: str = state.get("issue_tokenized", "")
    if not issue_tokenized.strip():
        logger.warning("Empty tokenized issue — skipping retrieval.")
        state["retrieved_chunks"] = []
        return state

    # Load resources (lazy, process-cached)
    try:
        index, metadata, model, bm25 = _get_resources()
    except Exception as exc:
        logger.error("Failed to load retrieval resources: %s", exc)
        state["retrieved_chunks"] = []
        return state

    if index.ntotal == 0:
        logger.warning("FAISS index is empty.")
        state["retrieved_chunks"] = []
        return state

    # -- Build query string --------------------------------------------------
    subject = state.get("subject", "")
    if _is_safe_subject(subject):                                # FIX-4
        query_text = f"{subject}\n{issue_tokenized}"
        logger.debug("Subject included in query (deemed safe, %d chars).", len(subject))
    else:
        query_text = issue_tokenized
        if subject:
            logger.debug(
                "Subject excluded from query (adversarial signal or too long: %d chars).",
                len(subject),
            )

    # -- Embed ---------------------------------------------------------------
    query_vec = np.array(
        model.encode([query_text], normalize_embeddings=True),
        dtype="float32",
    )

    # -- Retrieve candidates -------------------------------------------------
    prefetch = min(index.ntotal, top_k * _FAISS_PREFETCH_MULT)   # FIX-5

    faiss_hits = _faiss_candidates(index, query_vec, prefetch)
    bm25_hits  = _bm25_candidates(bm25, query_text.lower().split(), prefetch)

    # -- Fuse with RRF -------------------------------------------------------
    rrf_scores = _rrf_fuse(faiss_hits, bm25_hits)                # FIX-3

    # -- Filter + fallback + sort --------------------------------------------
    company_inferred = state.get("company_inferred", "Unknown")
    filter_company   = company_inferred if company_inferred != "Unknown" else None

    chunks = _apply_filter_with_fallback(                        # FIX-2
        rrf_scores, metadata, filter_company, top_k * 2,        # over-fetch before sort
    )

    chunks.sort(key=_sort_key, reverse=True)                     # FIX-1
    state["retrieved_chunks"] = chunks[:top_k]                   # FIX-6

    logger.debug(
        "Stage 4 complete: %d chunks returned (top_k=%d, company_filter=%r).",
        len(state["retrieved_chunks"]),
        top_k,
        filter_company,
    )
    return state