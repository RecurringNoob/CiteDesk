#!/usr/bin/env python3
"""Offline Vector Database Indexer.

This script parses multi-domain markdown files from the data directory,
chunks them recursively using markdown headers and token limits, generates
embeddings using a local sentence-transformers model, and builds a FAISS index
along with associated metadata stored in a JSON file.
"""

import json
import logging
import os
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

# Constants
COMPANY_DISPLAY_MAP: Dict[str, str] = {
    "devplatform": "DevPlatform",
    "claude": "Claude",
    "visa": "Visa",
    "unknown": "Unknown",
}


def get_company_from_path(file_path: Path) -> str:
    """Extracts the company name from the file path.

    The company name is strictly parsed as the directory immediately following
    the 'data/' folder in the absolute path.

    Args:
        file_path: The Path object of the markdown file.

    Returns:
        The company name as a lowercase string (e.g., 'claude').
    """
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
    """Builds a hierarchical breadcrumb string for prepending to the text chunk.

    Uses frontmatter 'breadcrumbs' list and 'title' when present to produce a
    richer context string; falls back to markdown header hierarchy otherwise.

    Args:
        company: The company name (e.g., 'claude').
        header_metadata: The metadata dictionary returned by the
          MarkdownHeaderTextSplitter.
        frontmatter: Parsed YAML frontmatter dict for this file.

    Returns:
        A breadcrumb string like "Claude > Category > Topic: ".
    """
    company_display = COMPANY_DISPLAY_MAP.get(company, company.capitalize())
    parts = [company_display]

    # Prefer explicit breadcrumbs list from YAML frontmatter
    fm_breadcrumbs = frontmatter.get("breadcrumbs", [])
    if fm_breadcrumbs and isinstance(fm_breadcrumbs, list):
        parts.extend(str(b) for b in fm_breadcrumbs if b)
    else:
        # Fall back to markdown header hierarchy
        if "Header 1" in header_metadata:
            parts.append(header_metadata["Header 1"])
        if "Header 2" in header_metadata:
            parts.append(header_metadata["Header 2"])
        if "Header 3" in header_metadata:
            parts.append(header_metadata["Header 3"])

    # Append page title from frontmatter if it adds context beyond the last crumb
    fm_title = frontmatter.get("title", "").strip()
    if fm_title and (not parts or parts[-1] != fm_title):
        parts.append(fm_title)

    return " > ".join(parts) + ": "


def process_markdown_file(
    file_path: Path,
    repo_root: Path,
    tokenizer: AutoTokenizer,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Reads a markdown file, splits it by headers and tokens, and returns chunks.

    Args:
        file_path: Path to the markdown file.
        repo_root: Path to the repository root directory.
        tokenizer: Tokenizer to compute token lengths for splitting.

    Returns:
        A tuple containing:
            - A list of processed chunk texts (including prepended breadcrumb).
            - A list of metadata dictionaries corresponding to each chunk.
    """
    chunks: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    # Get file modification time and relative path
    timestamp = os.path.getmtime(file_path)
    relative_path = file_path.relative_to(repo_root).as_posix()
    specificity_depth = len(file_path.relative_to(repo_root).parent.parts)
    company = get_company_from_path(file_path)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error(f"Failed to read file {file_path}: {e}")
        return chunks, metadatas

    frontmatter: Dict[str, Any] = {}
    if content.startswith("---"):
        # Temporarily replace '---' with '___' inside quoted YAML string values
        # so the split doesn't prematurely truncate the frontmatter block.
        def _escape_yaml_dashes(match):
            return match.group(0).replace("---", "___")
            
        content = re.sub(r'^\w+:\s*"[^"]*---[^"]*"', _escape_yaml_dashes, content, flags=re.MULTILINE)

        parts = content.split("---", 2)
        if len(parts) >= 3:
            raw_yaml = parts[1]
            try:
                frontmatter = yaml.safe_load(raw_yaml) or {}
                # Restore '___' back to '---' in parsed string values
                for k, v in frontmatter.items():
                    if isinstance(v, str) and "___" in v:
                        frontmatter[k] = v.replace("___", "---")
            except yaml.YAMLError as e:
                logger.warning(
                    f"YAML parse error in {relative_path}, falling back to regex. Error: {e}"
                )
                # Regex fallback for malformed YAML — extracts the three key fields
                title_match = re.search(r'title:\s*"?([^"\n]+)"?', raw_yaml)
                if title_match:
                    frontmatter["title"] = title_match.group(1).strip()

                iso_match = re.search(r'last_updated_iso:\s*"?([^"\n]+)"?', raw_yaml)
                if iso_match:
                    frontmatter["last_updated_iso"] = iso_match.group(1).strip()

                url_match = re.search(r'source_url:\s*"?([^"\n]+)"?', raw_yaml)
                if url_match:
                    frontmatter["source_url"] = url_match.group(1).strip()

            # Always strip frontmatter block from body, regardless of parse outcome
            content = parts[2].strip()


    # First pass: split by markdown headers H1, H2, and H3
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )
    header_splits = header_splitter.split_text(content)

    for doc in header_splits:
        breadcrumb = build_breadcrumb(company, doc.metadata, frontmatter)
        breadcrumb_tokens = len(tokenizer.encode(breadcrumb))

        # Enforce strict 500-token chunk limit including the breadcrumb
        # Initialize text splitter dynamically to adjust chunk size for the content
        chunk_size = max(100, 500 - breadcrumb_tokens)
        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=min(50, chunk_size // 10),
        )

        sub_chunks = text_splitter.split_text(doc.page_content)

        for sub_chunk in sub_chunks:
            cleaned_sub_chunk = sub_chunk.strip()
            if not cleaned_sub_chunk:
                continue

            final_text = f"{breadcrumb}{cleaned_sub_chunk}"
            num_tokens = len(tokenizer.encode(final_text))

            if num_tokens > 500:
                logger.warning(
                    "Chunk exceeds 500 tokens limit (%d tokens) in %s",
                    num_tokens,
                    relative_path,
                )

            chunks.append(final_text)
            metadatas.append(
                {
                    "text": final_text,
                    "company": company,
                    "specificity_depth": specificity_depth,
                    "timestamp": timestamp,
                    "source_path": relative_path,
                    "header_breadcrumb": breadcrumb,
                    "last_updated_iso": frontmatter.get("last_updated_iso", ""),
                    "source_url": frontmatter.get("source_url", ""),
                    "title": frontmatter.get("title", ""),
                }
            )

    return chunks, metadatas


def main() -> None:
    """Main execution function for building the FAISS index."""
    logger.info("Initializing offline indexer...")

    # Resolve paths relative to this script
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    # Instantiate Tokenizer and Embeddings model
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    logger.info("Loading tokenizer and model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    embedding_model = SentenceTransformer(model_name)

    all_chunks: List[str] = []
    all_metadata: List[Dict[str, Any]] = []

    # Directories to scan
    data_dirs = ["data/devplatform", "data/claude", "data/visa"]

    for d_str in data_dirs:
        dir_path = repo_root / d_str
        if not dir_path.exists():
            logger.warning(
                "Configured directory does not exist: %s. Skipping.", dir_path
            )
            continue

        logger.info("Scanning directory: %s", dir_path)
        file_count = 0
        for md_file in dir_path.rglob("*.md"):
            file_count += 1
            chunks, metadatas = process_markdown_file(
                md_file, repo_root, tokenizer
            )
            all_chunks.extend(chunks)
            all_metadata.extend(metadatas)

        logger.info("Found %d markdown files in %s", file_count, d_str)

    if not all_chunks:
        logger.error("No text chunks extracted from any markdown files.")
        return

    logger.info(
        "Extracted %d chunks in total. Generating embeddings...",
        len(all_chunks),
    )

    # Generate normalized embeddings
    embeddings = embedding_model.encode(
        all_chunks,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Build FAISS Index (IndexFlatIP)
    logger.info("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    embeddings_np = np.array(embeddings).astype("float32")
    index.add(embeddings_np)

    # Save output files
    output_dir = repo_root / "data/index"
    output_dir.mkdir(parents=True, exist_ok=True)

    faiss_path = output_dir / "index.faiss"
    metadata_path = output_dir / "metadata.json"

    logger.info("Saving FAISS index to %s", faiss_path)
    faiss.write_index(index, str(faiss_path))

    logger.info("Saving metadata to %s", metadata_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    logger.info("Offline indexing completed successfully.")


if __name__ == "__main__":
    main()
