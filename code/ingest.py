#!/usr/bin/env python3
"""Offline Vector Database Indexer.

This script parses multi-domain markdown files from the data directory,
chunks them recursively using markdown headers and token limits, generates
embeddings using a local sentence-transformers model, and builds a FAISS index
along with associated metadata stored in a JSON file.

V2 changes vs V1:
- YAML frontmatter split fixed: use regex \n---(\n|$) to find the closing
  delimiter on its own line, so URLs containing '---' in their path are never
  truncated mid-value (root cause of the YAML parse error on the engage file).
- Embedding chunk_size capped at 256 tokens (half of the model's 512-token
  limit) so the breadcrumb + content never silently exceeds the model window
  and causes the "token indices > 512" warning / embedding truncation.
- source_url falls back to relative_path when frontmatter provides none.
- chunk_overlap raised from chunk_size // 10 to chunk_size // 5 (10% → 20%).
- BM25 corpus saved alongside the FAISS index for hybrid retrieval.
"""

import json
import logging
import os
import pickle
import re
import yaml
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("offline_indexer")

# The sentence-transformers/all-MiniLM-L6-v2 model has a hard 512-token limit.
# Breadcrumb + content must fit within this window or embeddings are silently
# truncated. Cap at 256 so even a long breadcrumb leaves enough room for content.
MODEL_MAX_TOKENS = 256

COMPANY_DISPLAY_MAP: Dict[str, str] = {
    "devplatform": "DevPlatform",
    "claude":      "Claude",
    "visa":        "Visa",
    "unknown":     "Unknown",
}

# Regex that matches the YAML frontmatter closing delimiter on its own line.
# Using \n---(\n|$) instead of str.find("---") prevents false matches when
# the URL field contains "---" in its path segment (e.g. the HackerRank Engage
# article whose source_url ends with "...7196095057-devplatform-engage---marketing-best-practices").
_FRONTMATTER_CLOSE_RE = re.compile(r'\n---(\n|$)')


def get_company_from_path(file_path: Path) -> str:
    """Extracts the company name from the directory immediately after 'data/'."""
    abs_parts = file_path.resolve().parts
    try:
        data_index = abs_parts.index("data")
        if data_index + 1 < len(abs_parts):
            return abs_parts[data_index + 1].lower()
    except ValueError:
        pass
    return "unknown"


def build_breadcrumb(
    company: str,
    header_metadata: Dict[str, str],
    frontmatter: Dict[str, Any],
) -> str:
    """Builds a hierarchical breadcrumb string for prepending to the text chunk."""
    company_display = COMPANY_DISPLAY_MAP.get(company, company.capitalize())
    parts = [company_display]

    fm_breadcrumbs = frontmatter.get("breadcrumbs", [])
    if fm_breadcrumbs and isinstance(fm_breadcrumbs, list):
        parts.extend(str(b) for b in fm_breadcrumbs if b)
    else:
        for header_key in ("Header 1", "Header 2", "Header 3"):
            if header_key in header_metadata:
                parts.append(header_metadata[header_key])

    fm_title = frontmatter.get("title", "").strip()
    if fm_title and (not parts or parts[-1] != fm_title):
        parts.append(fm_title)

    return " > ".join(parts) + ": "


def _parse_frontmatter(content: str, relative_path: str) -> Tuple[Dict[str, Any], str]:
    """Extracts and parses YAML frontmatter from markdown content.

    Uses a line-anchored regex to find the closing '---' delimiter so that
    URLs containing '---' in their path are never mistaken for the delimiter.

    Args:
        content:       Full file content as a string.
        relative_path: File path string used only for warning messages.

    Returns:
        A tuple of (frontmatter_dict, body_content).
    """
    frontmatter: Dict[str, Any] = {}

    if not content.startswith("---"):
        return frontmatter, content

    # Find the closing delimiter on its own line (not inside a URL or value)
    match = _FRONTMATTER_CLOSE_RE.search(content, 3)
    if not match:
        # No closing delimiter found — treat entire file as body
        logger.warning("No closing '---' found in frontmatter of %s. Treating as body.", relative_path)
        return frontmatter, content

    raw_yaml = content[3:match.start()].strip()
    body     = content[match.end():].strip()

    try:
        frontmatter = yaml.safe_load(raw_yaml) or {}
    except yaml.YAMLError as e:
        logger.warning(
            "YAML parse error in %s, falling back to regex. Error: %s",
            relative_path, e,
        )
        # Regex fallback — extracts the three key fields from malformed YAML
        title_m = re.search(r'title:\s*"?([^"\n]+)"?', raw_yaml)
        if title_m:
            frontmatter["title"] = title_m.group(1).strip()

        iso_m = re.search(r'last_updated_iso:\s*"?([^"\n]+)"?', raw_yaml)
        if iso_m:
            frontmatter["last_updated_iso"] = iso_m.group(1).strip()

        url_m = re.search(r'source_url:\s*"?([^"\n]+)"?', raw_yaml)
        if url_m:
            frontmatter["source_url"] = url_m.group(1).strip()

    return frontmatter, body


def process_markdown_file(
    file_path: Path,
    repo_root: Path,
    tokenizer: AutoTokenizer,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Reads a markdown file, splits by headers and tokens, returns chunks + metadata."""
    chunks:    List[str]            = []
    metadatas: List[Dict[str, Any]] = []

    timestamp         = os.path.getmtime(file_path)
    relative_path     = file_path.relative_to(repo_root).as_posix()
    specificity_depth = len(file_path.relative_to(repo_root).parent.parts)
    company           = get_company_from_path(file_path)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error("Failed to read file %s: %s", file_path, e)
        return chunks, metadatas

    frontmatter, content = _parse_frontmatter(content, relative_path)

    # ── Header-based splitting ────────────────────────────────────────────────
    headers_to_split_on = [
        ("#",   "Header 1"),
        ("##",  "Header 2"),
        ("###", "Header 3"),
    ]
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )
    header_splits = header_splitter.split_text(content)

    for doc in header_splits:
        breadcrumb        = build_breadcrumb(company, doc.metadata, frontmatter)
        breadcrumb_tokens = len(tokenizer.encode(breadcrumb))

        # FIX: cap chunk_size so breadcrumb + content fits inside the model's
        # 512-token window. MODEL_MAX_TOKENS=256 gives generous room for the
        # breadcrumb while keeping every final chunk well under the hard limit.
        chunk_size = max(50, MODEL_MAX_TOKENS - breadcrumb_tokens)

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=min(40, chunk_size // 5),  # 20% overlap
        )

        sub_chunks = text_splitter.split_text(doc.page_content)

        for sub_chunk in sub_chunks:
            cleaned = sub_chunk.strip()
            if not cleaned:
                continue

            final_text = f"{breadcrumb}{cleaned}"
            num_tokens = len(tokenizer.encode(final_text))

            if num_tokens > 512:
                logger.warning(
                    "Chunk still exceeds 512-token model limit (%d tokens) in %s — "
                    "will be truncated during embedding.",
                    num_tokens, relative_path,
                )

            chunks.append(final_text)
            metadatas.append({
                "text":              final_text,
                "company":           company,
                "specificity_depth": specificity_depth,
                "timestamp":         timestamp,
                "source_path":       relative_path,
                "header_breadcrumb": breadcrumb,
                "last_updated_iso":  frontmatter.get("last_updated_iso", ""),
                # V2: fall back to relative_path so source_documents is never empty
                "source_url":        frontmatter.get("source_url", "") or relative_path,
                "title":             frontmatter.get("title", ""),
            })

    return chunks, metadatas


def main() -> None:
    """Main execution function for building the FAISS index."""
    logger.info("Initializing offline indexer...")

    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parent

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    logger.info("Loading tokenizer and model: %s", model_name)
    tokenizer       = AutoTokenizer.from_pretrained(model_name)
    embedding_model = SentenceTransformer(model_name)

    all_chunks:   List[str]            = []
    all_metadata: List[Dict[str, Any]] = []

    data_dirs = ["data/devplatform", "data/claude", "data/visa"]

    for d_str in data_dirs:
        dir_path = repo_root / d_str
        if not dir_path.exists():
            logger.warning("Directory does not exist: %s. Skipping.", dir_path)
            continue

        logger.info("Scanning directory: %s", dir_path)
        file_count = 0
        for md_file in dir_path.rglob("*.md"):
            file_count += 1
            c, m = process_markdown_file(md_file, repo_root, tokenizer)
            all_chunks.extend(c)
            all_metadata.extend(m)

        logger.info("Found %d markdown files in %s", file_count, d_str)

    if not all_chunks:
        logger.error("No text chunks extracted from any markdown files.")
        return

    logger.info("Extracted %d chunks. Generating embeddings...", len(all_chunks))

    embeddings = embedding_model.encode(
        all_chunks,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # ── Build and save FAISS index ────────────────────────────────────────────
    logger.info("Building FAISS index...")
    dimension     = embeddings.shape[1]
    index         = faiss.IndexFlatIP(dimension)
    embeddings_np = np.array(embeddings).astype("float32")
    index.add(embeddings_np)

    output_dir = repo_root / "data/index"
    output_dir.mkdir(parents=True, exist_ok=True)

    faiss_path    = output_dir / "index.faiss"
    metadata_path = output_dir / "metadata.json"

    logger.info("Saving FAISS index to %s", faiss_path)
    faiss.write_index(index, str(faiss_path))

    logger.info("Saving metadata to %s", metadata_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    # ── Save BM25 corpus for hybrid retrieval ─────────────────────────────────
    logger.info("Saving BM25 corpus for hybrid retrieval...")
    bm25_corpus_path = output_dir / "bm25_corpus.pkl"
    bm25_corpus      = [chunk.lower().split() for chunk in all_chunks]
    with open(bm25_corpus_path, "wb") as f:
        pickle.dump(
            {"corpus": bm25_corpus, "indices": list(range(len(all_chunks)))},
            f,
        )
    logger.info(
        "BM25 corpus saved to %s (%d documents)", bm25_corpus_path, len(bm25_corpus)
    )

    logger.info("Offline indexing completed successfully.")


if __name__ == "__main__":
    main()