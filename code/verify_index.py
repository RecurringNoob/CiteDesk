#!/usr/bin/env python3
"""Verification script for the offline vector database index and metadata.

This script loads the FAISS index and JSON metadata list, performs structural
checks (e.g., shape matching, company value constraints, metadata key existence),
runs a live retrieval test using sentence-transformers, and prints a success report.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List
from typing import Tuple, List, Dict, Any
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("verify_index")


def load_index_and_metadata(
    index_path: Path, metadata_path: Path
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """Loads the FAISS index and JSON metadata from disk.

    Args:
        index_path: Path to the FAISS index file.
        metadata_path: Path to the metadata JSON file.

    Returns:
        A tuple of (loaded_faiss_index, list_of_metadata_dicts).
    """
    logger.info("Loading FAISS index from: %s", index_path)
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    index = faiss.read_index(str(index_path))

    logger.info("Loading metadata from: %s", metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found at {metadata_path}")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata


def verify_structure(index: faiss.Index, metadata: List[Dict[str, Any]]) -> None:
    """Performs structural assertions on the FAISS index and metadata.

    Args:
        index: The loaded FAISS index.
        metadata: The list of metadata dicts corresponding to the index.

    Raises:
        ValueError: If any validation rule is violated.
    """
    logger.info("Verifying index shape and metadata alignment...")

    # 1. Assert size matching
    ntotal = index.ntotal
    metadata_len = len(metadata)
    assert ntotal == metadata_len, (
        f"Mismatch: Index has {ntotal} vectors, "
        f"but metadata has {metadata_len} items."
    )
    logger.info("[OK] Total items match: %d", ntotal)

    # 2. Check each metadata dictionary
    valid_companies = {"devplatform", "claude", "visa"}
    required_keys = {"header_breadcrumb", "timestamp", "source_path"}

    for idx, item in enumerate(metadata):
        # Validate company field
        company = item.get("company")
        if company not in valid_companies:
            raise ValueError(
                f"Invalid company '{company}' at index {idx} in file "
                f"'{item.get('source_path', 'unknown')}'. "
                f"Must be one of {list(valid_companies)}."
            )

        # Validate required metadata keys
        for key in required_keys:
            if key not in item:
                raise ValueError(
                    f"Missing required metadata key '{key}' at index {idx} "
                    f"for file '{item.get('source_path', 'unknown')}'."
                )

    logger.info("[OK] Company routing labels are valid.")
    logger.info("[OK] Required metadata fields exist.")


def run_live_search(
    index: faiss.Index,
    metadata: List[Dict[str, Any]],
    query: str,
    top_k: int = 3,
) -> None:
    """Performs a search query against the FAISS index and prints top results.

    Args:
        index: The loaded FAISS index.
        metadata: The list of metadata dicts.
        query: The search query string.
        top_k: The number of top results to retrieve.
    """
    logger.info("Initializing SentenceTransformer for live search test...")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)

    logger.info("Running search for test query: '%s'", query)
    query_vector = model.encode([query], normalize_embeddings=True)
    query_vector_np = np.array(query_vector).astype("float32")

    distances, indices = index.search(query_vector_np, top_k)

    logger.info("Search results:")
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx == -1:
            logger.warning("Rank %d: No document matched.", rank)
            continue
        item = metadata[idx]
        logger.info(
            "Rank %d: [Similarity: %.4f] [Path: %s] breadcrumb: '%s'",
            rank,
            dist,
            item["source_path"],
            item["header_breadcrumb"].strip(),
        )


def main() -> None:
    """Main function executing all checks."""
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    index_path = repo_root / "data/index/index.faiss"
    metadata_path = repo_root / "data/index/metadata.json"

    try:
        index, metadata = load_index_and_metadata(index_path, metadata_path)
        verify_structure(index, metadata)

        test_query = "How do I reset my password?"
        run_live_search(index, metadata, test_query, top_k=3)

        success_banner = """
================================================================================
* * * SUCCESS: FAISS INDEX AND METADATA INTEGRITY VERIFICATION PASSED! * * *
================================================================================
        """
        print(success_banner)

    except Exception as e:
        logger.error("Verification failed: %s", e)
        raise e


if __name__ == "__main__":
    import sys
    from typing import Tuple

    # Add system check imports fallback just in case
    main()
