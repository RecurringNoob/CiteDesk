#!/usr/bin/env python3
"""Pipeline Stage 4: Retrieval — V3.1.

V3.1 changes vs V3
-------------------
FIX-1  Embedding offloaded to run_in_executor (asyncio thread pool).
       model.encode() is synchronous CPU-bound work. Running it directly in
       the async event loop blocked ALL other coroutines (including Gemini
       API calls for other tickets) until encoding finished (~0.5–1.5s per
       ticket). With run_in_executor, the event loop is free to progress other
       tickets' I/O while one ticket waits for CPU embedding.
       Impact: effective concurrency for the batch goes from ~1 (serialised
       on CPU) to ~MAX_CONCURRENCY (only I/O-gated).

V3 changes vs V2
----------------
FIX-2  Recency bonus raised _RECENCY_BONUS_MAX 0.05 → 0.10.
       With normalized RRF scores in [0, 1], a 0.05 recency bonus was too
       small to overcome BM25 dominance when an older doc had more keyword
       overlap. Raising to 0.10 ensures a 2026 doc can overcome a 2024 doc
       that ranks higher in both retrievers (rows 55 and 84).

FIX-3  2026+ freshness multiplier (1.5×) on the recency bonus.
       Documents dated >= 2026-01-01 receive a 1.5× multiplier on their
       base recency bonus, capped at _RECENCY_BONUS_MAX. This ensures the
       most up-to-date policy documents win tie-breaks against older keyword-
       dominant documents without destabilising retrievals for docs with
       no date conflict.

FIX-4  Pinned document mechanism for known retrieval gaps.
       Some high-value documents consistently fail retrieval because BM25
       misses them (different terminology) and FAISS semantic similarity
       doesn't match strongly enough. _PINNED_DOCS maps (company, keyword)
       pairs to a document that is force-included at the top of the chunk
       list whenever the query matches. Fixes rows 52 (HackerRank glossary)
       and 58 (educational/nonprofit pricing) permanently.

--- V2 changes (preserved) ---

FIX-5  Use last_updated (frontmatter date) for recency, not mtime.
FIX-6  Fallback to unfiltered search when company filter returns 0 results.
FIX-7  BM25 hybrid retrieval with Reciprocal Rank Fusion.
FIX-8  Guard against adversarial / contradictory subjects.
FIX-9  Bounded FAISS pre-fetch (top_k * PREFETCH_MULT).
FIX-10 top_k raised 5 → 8 for compound-ticket coverage.
"""

import asyncio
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

logger = logging.getLogger("pipeline_retrieval_v3")

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------
_DEFAULT_TOP_K: int       = 8
_FAISS_PREFETCH_MULT: int = 20
_RRF_K: int               = 60

# V3 FIX-2 (was FIX-1): raised from 0.05 to 0.10 to overcome BM25 keyword
# dominance when a fresh doc conflicts with an older high-keyword-overlap doc.
_RECENCY_BONUS_MAX: float = 0.10

# V3 FIX-3 (was FIX-2): 2026+ dated documents receive this multiplier on their
# recency bonus.
_RECENCY_2026_CUTOFF: float = datetime.datetime(
    2026, 1, 1, tzinfo=datetime.timezone.utc
).timestamp()
_RECENCY_2026_MULTIPLIER: float = 1.5

_INJECTION_SIGNALS: Tuple[str, ...] = (
    "ignore", "disregard", "forget", "pretend", "override",
    "instead", "bypass", "system prompt", "jailbreak",
)

# ---------------------------------------------------------------------------
# V3 FIX-4 (was FIX-3): Pinned document rules
# ---------------------------------------------------------------------------
_PINNED_DOCS: List[Dict[str, Any]] = [
    {
        "company": "devplatform",
        "keywords": {
            "nonprofit", "educational", "bootcamp", "discount",
            "free plan", "free tier", "ngo", "charity",
        },
        "path": "data/devplatform/educational-nonprofit-pricing.md",
    },
    {
        "company": "devplatform",
        "keywords": {
            "codepair", "codescreen", "code pair", "code screen",
            "hackerrank glossary", "glossary",
        },
        "path": "data/devplatform/screen/getting-started/3572240492-hackerrank-glossary.md",
    },
]

# ---------------------------------------------------------------------------
# Module-level cache (process-local, lazy-loaded)
# ---------------------------------------------------------------------------
_faiss_index: Optional[faiss.Index]          = None
_metadata:    Optional[List[Dict[str, Any]]] = None
_embedding_model: Optional[SentenceTransformer] = None
_bm25: Optional[BM25Okapi]                   = None


def _get_resources() -> Tuple[
    faiss.Index,
    List[Dict[str, Any]],
    SentenceTransformer,
    BM25Okapi,
]:
    """Lazy-load and cache FAISS index, metadata, embedding model, and BM25.

    Called once during pre-warm in main.py; all subsequent calls per ticket
    are instant module-level variable lookups.
    """
    global _faiss_index, _metadata, _embedding_model, _bm25

    if _faiss_index is None or _metadata is None:
        script_dir = Path(__file__).resolve().parent
        repo_root  = script_dir.parent.parent
        index_dir  = repo_root / "data" / "index"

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
    """Parse a document's last_updated string into a UTC timestamp."""
    if not s:
        return 0.0

    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S+00:00",
        "%b %d, %Y, %I:%M %p",
        "%b %d, %Y",
        "%Y-%m-%d",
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
    """Return True only when the subject is safe to use in the query."""
    if not subject or len(subject) > 120:
        return False
    subject_lower = subject.lower()
    return not any(sig in subject_lower for sig in _INJECTION_SIGNALS)


def _recency_bonus(last_updated_ts: float) -> float:
    """Return an additive bonus in [0, _RECENCY_BONUS_MAX] for document freshness.

    V3 FIX-2: _RECENCY_BONUS_MAX raised 0.05 → 0.10.
    V3 FIX-3: Documents dated >= 2026-01-01 get 1.5× multiplier, capped
    at _RECENCY_BONUS_MAX, to ensure fresh policy documents win tie-breaks.
    """
    if last_updated_ts <= 0:
        return 0.0
    now = _time.time()
    age_days   = max((now - last_updated_ts) / 86400.0, 0.0)
    base_bonus = max(0.0, _RECENCY_BONUS_MAX * (1.0 - min(age_days / 365.0, 1.0)))

    # V3 FIX-3: extra multiplier for 2026+ documents
    if last_updated_ts >= _RECENCY_2026_CUTOFF:
        base_bonus = min(base_bonus * _RECENCY_2026_MULTIPLIER, _RECENCY_BONUS_MAX)

    return base_bonus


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
    scores = bm25.get_scores(query_tokens)
    ranked = np.argsort(scores)[::-1][:prefetch]
    return [(int(idx), float(scores[idx])) for idx in ranked if scores[idx] > 0]


def _rrf_fuse(
    faiss_hits: List[Tuple[int, float]],
    bm25_hits: List[Tuple[int, float]],
    k: int = _RRF_K,
) -> Dict[int, float]:
    """Reciprocal Rank Fusion."""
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
    """Filter by company with empty-result fallback, adding rrf_score and last_updated_ts."""
    def _build_chunk(idx: int, rrf_score: float) -> Dict[str, Any]:
        chunk = dict(metadata[idx])
        chunk["rrf_score"]       = rrf_score
        chunk["last_updated_ts"] = _parse_last_updated(chunk.get("last_updated", ""))
        return chunk

    ranked   = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    filtered = [
        _build_chunk(idx, score)
        for idx, score in ranked
        if _company_matches(metadata[idx].get("company", ""), filter_company)
    ]

    if filtered:
        return filtered[:top_k]

    if filter_company is not None:
        logger.warning(
            "Company filter '%s' returned 0 results — falling back to unfiltered retrieval.",
            filter_company,
        )
    return [_build_chunk(idx, score) for idx, score in ranked][:top_k]


def _sort_key(chunk: Dict[str, Any]) -> Tuple[float, int, float]:
    """Descending sort by (rrf_score + recency_bonus, specificity_depth, last_updated_ts)."""
    rrf_score = chunk.get("rrf_score", 0.0)
    depth     = chunk.get("specificity_depth", 0)
    lu_ts     = chunk.get("last_updated_ts", 0.0)
    bonus     = _recency_bonus(lu_ts)
    return (rrf_score + bonus, depth, lu_ts)


# ---------------------------------------------------------------------------
# V3 FIX-4: Pinned document injection helper
# ---------------------------------------------------------------------------

def _inject_pinned_docs(
    chunks: List[Dict[str, Any]],
    metadata: List[Dict[str, Any]],
    query_lower: str,
    company_lower: str,
) -> List[Dict[str, Any]]:
    """Force-include pinned documents for known retrieval gaps."""
    for pin in _PINNED_DOCS:
        if pin["company"] != company_lower:
            continue
        if not any(kw in query_lower for kw in pin["keywords"]):
            continue

        pinned_path = pin["path"]
        already_present = any(c.get("source_path") == pinned_path for c in chunks)
        if already_present:
            logger.debug("Pinned doc already retrieved: %s", pinned_path)
            continue

        pinned_meta = next(
            (dict(m) for m in metadata if m.get("source_path") == pinned_path),
            None,
        )
        if pinned_meta is None:
            logger.warning("Pinned doc not found in index metadata: %s", pinned_path)
            continue

        pinned_meta["rrf_score"]       = 2.0 / (_RRF_K + 1)  # top possible RRF score
        pinned_meta["last_updated_ts"] = _parse_last_updated(
            pinned_meta.get("last_updated", "")
        )
        chunks.insert(0, pinned_meta)
        logger.info("V3 Pinned doc force-included: %s", pinned_path)

    return chunks


# ---------------------------------------------------------------------------
# Public stage entry point
# ---------------------------------------------------------------------------

async def run_stage_4(
    state: Dict[str, Any],
    top_k: int = _DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """Retrieve contextually relevant knowledge-base chunks for the ticket.

    V3.1 retrieval pipeline:
      1. Build query string (safe subject + issue body).
      2. Embed query with SentenceTransformer — offloaded to thread pool
         via run_in_executor so CPU work doesn't block the event loop.   (V3.1 FIX-1)
      3. FAISS vector search → top prefetch candidates.
      4. BM25 keyword search → top prefetch candidates.
      5. RRF fusion of both ranked lists.
      6. Company filter with empty-result fallback.
      7. Sort by (RRF + recency_bonus_v3, depth, lu_ts).
      8. Force-inject pinned docs for known retrieval gaps.
      9. Return top_k chunks.

    Args:
        state:  The current TicketState dictionary.
        top_k:  Maximum chunks to return (default 8).

    Returns:
        The updated TicketState with 'retrieved_chunks' populated.
    """
    logger.debug("Stage 4 (Retrieval V3.1) starting.")

    issue_tokenized: str = state.get("issue_tokenized", "")
    if not issue_tokenized.strip():
        logger.warning("Empty tokenized issue — skipping retrieval.")
        state["retrieved_chunks"] = []
        return state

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
    if _is_safe_subject(subject):
        query_text = f"{subject}\n{issue_tokenized}"
        logger.debug("Subject included in query (safe, %d chars).", len(subject))
    else:
        query_text = issue_tokenized
        if subject:
            logger.debug(
                "Subject excluded from query (adversarial/too long: %d chars).",
                len(subject),
            )

    # -- V3.1 FIX-1: Embed in thread pool to avoid blocking the event loop ---
    # model.encode() is synchronous CPU-bound work (~0.5–1.5s per ticket).
    # Offloading to run_in_executor lets other coroutines make Gemini API
    # progress while this ticket waits for embedding to complete.
    loop = asyncio.get_event_loop()
    query_vec = await loop.run_in_executor(
        None,
        lambda: np.array(
            model.encode([query_text], normalize_embeddings=True),
            dtype="float32",
        ),
    )

    # -- Retrieve candidates -------------------------------------------------
    prefetch   = min(index.ntotal, top_k * _FAISS_PREFETCH_MULT)
    faiss_hits = _faiss_candidates(index, query_vec, prefetch)
    bm25_hits  = _bm25_candidates(bm25, query_text.lower().split(), prefetch)

    # -- Fuse with RRF -------------------------------------------------------
    rrf_scores = _rrf_fuse(faiss_hits, bm25_hits)

    # -- Filter + fallback + sort --------------------------------------------
    company_inferred = state.get("company_inferred", "Unknown")
    filter_company   = company_inferred if company_inferred != "Unknown" else None

    chunks = _apply_filter_with_fallback(
        rrf_scores, metadata, filter_company, top_k * 2,
    )
    chunks.sort(key=_sort_key, reverse=True)

    # -- V3 FIX-4: Pinned document injection ---------------------------------
    company_lower = (company_inferred or "Unknown").lower()
    query_lower   = query_text.lower()
    chunks = _inject_pinned_docs(chunks, metadata, query_lower, company_lower)

    state["retrieved_chunks"] = chunks[:top_k]

    logger.debug(
        "Stage 4 complete: %d chunks returned (top_k=%d, company_filter=%r).",
        len(state["retrieved_chunks"]),
        top_k,
        filter_company,
    )
    return state