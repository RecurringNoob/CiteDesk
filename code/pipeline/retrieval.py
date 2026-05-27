#!/usr/bin/env python3
"""Pipeline Stage 4: Retrieval.

This module provides the run_stage_4 async function, which embeds the tokenized
ticket, performs a similarity search against the pre-built FAISS index, filters
by the inferred company if known, and applies conflict resolution sorting.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Setup logging
logger = logging.getLogger("pipeline_retrieval")

# Module-level resource cache to avoid multiple disk reads per worker
_faiss_index: Any = None
_metadata: Any = None
_embedding_model: Any = None


def _get_resources() -> Tuple[faiss.Index, List[Dict[str, Any]], SentenceTransformer]:
    """Loads and caches the FAISS index, metadata, and embeddings model from disk."""
    global _faiss_index, _metadata, _embedding_model

    if _faiss_index is None or _metadata is None:
        # Resolve paths dynamically relative to this file
        script_dir = Path(__file__).resolve().parent
        repo_root = script_dir.parent.parent
        index_path = repo_root / "data/index/index.faiss"
        metadata_path = repo_root / "data/index/metadata.json"

        logger.info("Loading FAISS resources. Index path: %s", index_path)
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found at {metadata_path}")

        _faiss_index = faiss.read_index(str(index_path))
        with open(metadata_path, "r", encoding="utf-8") as f:
            _metadata = json.load(f)

    if _embedding_model is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        logger.info("Loading sentence transformer model: %s", model_name)
        _embedding_model = SentenceTransformer(model_name)

    return _faiss_index, _metadata, _embedding_model


async def run_stage_4(state: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
    """Retrieves contextually relevant knowledge base chunks for the ticket.

    Args:
        state: The current TicketState dictionary.
        top_k: Number of sorted chunks to return. Default: 3.

    Returns:
        The updated TicketState dictionary with retrieved chunks stored.
    """
    logger.debug("Running Stage 4 Retrieval...")

    issue_tokenized = state.get("issue_tokenized", "")
    if not issue_tokenized.strip():
        logger.warning("Empty tokenized issue text. Skipping retrieval.")
        state["retrieved_chunks"] = []
        return state

    # Load FAISS resources (cached)
    try:
        index, metadata, model = _get_resources()
    except Exception as e:
        logger.error("Failed to load FAISS resources: %s", e)
        state["retrieved_chunks"] = []
        return state

    # Generate query embedding
    query_vector = model.encode([issue_tokenized], normalize_embeddings=True)
    query_vector_np = np.array(query_vector).astype("float32")

    # Search all vectors to filter in memory dynamically
    # search parameter k must be <= number of vectors in index
    ntotal = index.ntotal
    if ntotal == 0:
        logger.warning("FAISS index is empty.")
        state["retrieved_chunks"] = []
        return state

    distances, indices = index.search(query_vector_np, ntotal)

    # Inferred company filtering (lowercase matching metadata)
    company_inferred = state.get("company_inferred", "Unknown")
    filter_company = company_inferred.lower() if company_inferred != "Unknown" else None

    filtered_chunks: List[Dict[str, Any]] = []

    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue

        chunk_info = dict(metadata[idx])
        chunk_info["similarity_score"] = float(dist)

        # Apply company metadata filter
        chunk_company = (chunk_info.get("company") or "").lower()
        if filter_company is not None and chunk_company != filter_company.lower():
            continue

        filtered_chunks.append(chunk_info)

    # Apply Conflict Resolution Sort Order (Architecture Sec 3, Stage 4):
    # Sort descending by:
    # 1. Similarity Score
    # 2. Specificity Depth (deeper folder is more specific)
    # 3. Timestamp (recency)
    # Since all fields sort in descending order, we can sort with reverse=True using a key function.
    def sort_key(chunk: Dict[str, Any]) -> Tuple[float, int, float]:
        score = chunk.get("similarity_score", 0.0)
        depth = chunk.get("specificity_depth", 0)
        ts = chunk.get("timestamp", 0.0)
        return (score, depth, ts)

    filtered_chunks.sort(key=sort_key, reverse=True)

    # Slice to top_k elements
    state["retrieved_chunks"] = filtered_chunks[:top_k]
    logger.debug(
        "Stage 4 complete: Retrieved %d chunks",
        len(state["retrieved_chunks"]),
    )

    return state
