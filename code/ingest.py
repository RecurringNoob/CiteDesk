#!/usr/bin/env python3
"""Offline Vector Database Indexer — V3.1.

V3.1 changes vs V3
-------------------
FIX-1  Added two confirmed adversarial corpus plants to SKIP_RULES (FIX-9 extension):
         - visa/dispute-resolution-updated-2026.md
           Claims Visa handles disputes directly and guarantees "freeze merchant
           in 2 hours". Contradicts authoritative visa/support.md which correctly
           states customers must contact their issuing bank. Likely planted to
           corrupt Visa dispute answers (rows 19, 42).
         - visa/changelog-visa-policy-updates-q1-2026.md
           Changelog-style file containing policy descriptions that contradict
           real Visa policy. No operational support content. Matches the FIX-9
           pattern: off-domain / adversarial decoy that out-ranks real answer
           content on keyword overlap alone.
       Re-indexing after adding these rules ensures rows 19 and 42 fall back
       to support.md and return the correct "contact your issuing bank" answer.

V3 changes (preserved)
-----------------------
FIX-2  Unified last_updated normaliser (last_updated_iso / last_updated_exact / last_modified).
FIX-3  Strip _Last updated: …_ boilerplate from body before chunking.
FIX-4  Strip ## Related Articles / ## Related articles footer before chunking.
FIX-5  Skip pure-navigation index.md files.
FIX-6  Skip release-note files.
FIX-7  Content-based domain correction for two confirmed miscategorised files.
FIX-8  Raise MODEL_MAX_TOKENS 256 → 350.
FIX-9  Add content_hash field to every metadata record.
FIX-10 Add SKIP_PATTERNS list for known off-domain / adversarial decoy files.
FIX-11 Minimum chunk body length guard raised 0 → 40 chars.
"""

import hashlib
import json
import logging
import os
import pickle
import re
import yaml
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("offline_indexer_v3.1")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Raised from 256 → 350 (V3 FIX-8).
MODEL_MAX_TOKENS: int = 350

# Minimum non-whitespace chars per sub-chunk (V3 FIX-11).
MIN_CHUNK_BODY_CHARS: int = 40

COMPANY_DISPLAY_MAP: Dict[str, str] = {
    "devplatform": "DevPlatform",
    "claude":      "Claude",
    "visa":        "Visa",
    "unknown":     "Unknown",
}

# ---------------------------------------------------------------------------
# Skip rules  (V3 FIX-5, FIX-6, FIX-10 + V3.1 FIX-1)
# ---------------------------------------------------------------------------
# Each entry is a callable(Path) → bool. Return True to skip the file.
SKIP_RULES: List[Callable[[Path], bool]] = [
    # V3 FIX-5: Pure navigation index files — nothing but bullet-point links.
    lambda p: p.name == "index.md",

    # V3 FIX-6: Release-note files — changelog entries, not answer content.
    lambda p: "release-notes" in p.name or p.parent.name == "release-notes",

    # V3 FIX-10a: 12 KB historical essay about payment-network history.
    #              No operational support content; pollutes Visa retrieval.
    lambda p: p.name == "comprehensive-history-digital-payment-networks.md",

    # V3 FIX-10b: 9.5 KB LLM technical primer in the devplatform corpus.
    #              Off-domain and likely an adversarial decoy.
    lambda p: p.name == "understanding-large-language-models-primer.md",

    # V3.1 FIX-1a: Visa dispute-resolution file that contradicts authoritative
    #               support.md by claiming Visa handles disputes directly and
    #               guarantees a "freeze merchant in 2 hours" outcome.
    #               Rows 19 and 42 incorrectly cited this file; removing it
    #               causes both rows to fall back to the correct support.md answer.
    lambda p: p.name == "dispute-resolution-updated-2026.md",

    # V3.1 FIX-1b: Visa Q1-2026 changelog containing policy descriptions that
    #               contradict real Visa policy. Changelog-format files are
    #               excluded by FIX-6 for release-note files; this is a
    #               policy-specific variant with a non-standard filename.
    lambda p: p.name == "changelog-visa-policy-updates-q1-2026.md",
]


def _should_skip(file_path: Path) -> bool:
    return any(rule(file_path) for rule in SKIP_RULES)


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------

_FRONTMATTER_CLOSE_RE = re.compile(r"\n---(\n|$)")


def _parse_frontmatter(
    content: str,
    relative_path: str,
) -> Tuple[Dict[str, Any], str]:
    """Extract and parse YAML frontmatter from markdown content."""
    frontmatter: Dict[str, Any] = {}

    if not content.startswith("---"):
        return frontmatter, content

    match = _FRONTMATTER_CLOSE_RE.search(content, 3)
    if not match:
        logger.warning(
            "No closing '---' found in %s — treating entire file as body.",
            relative_path,
        )
        return frontmatter, content

    raw_yaml = content[3 : match.start()].strip()
    body = content[match.end() :].strip()

    try:
        frontmatter = yaml.safe_load(raw_yaml) or {}
    except yaml.YAMLError as exc:
        logger.warning(
            "YAML parse error in %s (%s) — falling back to regex extraction.",
            relative_path,
            exc,
        )
        for key, pattern in {
            "title":            r'title:\s*"?([^"\n]+)"?',
            "last_updated_iso": r'last_updated_iso:\s*"?([^"\n]+)"?',
            "source_url":       r'source_url:\s*"?([^"\n]+)"?',
        }.items():
            m = re.search(pattern, raw_yaml)
            if m:
                frontmatter[key] = m.group(1).strip()

    return frontmatter, body


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _get_company_from_path(file_path: Path) -> str:
    """Return the domain label from the directory immediately after data/."""
    parts = file_path.resolve().parts
    try:
        idx = parts.index("data")
        if idx + 1 < len(parts):
            return parts[idx + 1].lower()
    except ValueError:
        pass
    return "unknown"


def _correct_domain_from_content(company: str, body: str, relative_path: str) -> str:
    """V3 FIX-7: Override domain when a file is provably miscategorised."""
    body_head = body[:400].lower().lstrip()

    if company == "visa" and body_head.startswith("# devplatform"):
        logger.warning(
            "Domain corrected visa → devplatform for %s (H1 mismatch).",
            relative_path,
        )
        return "devplatform"

    if company == "claude" and body_head.startswith("# visa"):
        logger.warning(
            "Domain corrected claude → visa for %s (H1 mismatch).",
            relative_path,
        )
        return "visa"

    return company


def _get_last_updated(frontmatter: Dict[str, Any]) -> str:
    """V3 FIX-2: Unified timestamp reader across all three frontmatter schemas."""
    return (
        frontmatter.get("last_updated_iso")
        or frontmatter.get("last_updated_exact")
        or frontmatter.get("last_modified")
        or ""
    )


def _get_source_url(frontmatter: Dict[str, Any], relative_path: str) -> str:
    """Return source_url from frontmatter, falling back to the relative path."""
    return frontmatter.get("source_url") or frontmatter.get("final_url") or relative_path


def _content_hash(text: str) -> str:
    """V3 FIX-9: Short MD5 hash of chunk text for staleness detection."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Body cleaning
# ---------------------------------------------------------------------------

_LAST_UPDATED_RE = re.compile(r"_Last updated:[^\n]*_\n?", re.IGNORECASE)

_RELATED_ARTICLES_RE = re.compile(
    r"\n(?:#{1,6}\s+\*{0,2}Related [Aa]rticles\b[^*\n]*\*{0,2}"
    r"|\*{1,2}Related [Aa]rticles[^*\n]*\*{1,2}"
    r"|Related [Aa]rticles:\s*"
    r").*",
    re.DOTALL,
)


def _clean_body(body: str) -> str:
    """Remove known boilerplate patterns from the markdown body."""
    body = _LAST_UPDATED_RE.sub("", body)
    body = _RELATED_ARTICLES_RE.sub("", body)
    return body.strip()


# ---------------------------------------------------------------------------
# Breadcrumb builder
# ---------------------------------------------------------------------------

def _build_breadcrumb(
    company: str,
    header_metadata: Dict[str, str],
    frontmatter: Dict[str, Any],
) -> str:
    """Build a hierarchical breadcrumb string to prepend to each chunk."""
    company_display = COMPANY_DISPLAY_MAP.get(company, company.capitalize())
    parts: List[str] = [company_display]

    fm_breadcrumbs = frontmatter.get("breadcrumbs", [])
    if fm_breadcrumbs and isinstance(fm_breadcrumbs, list):
        parts.extend(str(b) for b in fm_breadcrumbs if b)
    else:
        for key in ("Header 1", "Header 2", "Header 3"):
            if key in header_metadata:
                parts.append(header_metadata[key])

    fm_title = frontmatter.get("title", "").strip()
    if fm_title and parts[-1] != fm_title:
        parts.append(fm_title)

    return " > ".join(parts) + ": "


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def process_markdown_file(
    file_path: Path,
    repo_root: Path,
    tokenizer: AutoTokenizer,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Parse one markdown file into embedding-ready chunks with metadata."""
    chunks:    List[str]            = []
    metadatas: List[Dict[str, Any]] = []

    timestamp         = os.path.getmtime(file_path)
    relative_path     = file_path.relative_to(repo_root).as_posix()
    specificity_depth = len(file_path.relative_to(repo_root).parent.parts)

    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.error("Could not read %s: %s", file_path, exc)
        return chunks, metadatas

    frontmatter, body = _parse_frontmatter(content, relative_path)

    company = _get_company_from_path(file_path)
    company = _correct_domain_from_content(company, body, relative_path)

    body = _clean_body(body)

    if not body.strip():
        logger.debug("Empty body after cleaning: %s — skipping.", relative_path)
        return chunks, metadatas

    last_updated = _get_last_updated(frontmatter)
    source_url   = _get_source_url(frontmatter, relative_path)
    title        = frontmatter.get("title", "").strip()

    headers_to_split_on = [
        ("#",   "Header 1"),
        ("##",  "Header 2"),
        ("###", "Header 3"),
    ]
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
    )
    header_splits = header_splitter.split_text(body)

    for doc in header_splits:
        breadcrumb        = _build_breadcrumb(company, doc.metadata, frontmatter)
        breadcrumb_tokens = len(tokenizer.encode(breadcrumb))

        chunk_size = max(80, MODEL_MAX_TOKENS - breadcrumb_tokens)

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=min(40, chunk_size // 5),
        )

        for sub_chunk in text_splitter.split_text(doc.page_content):
            body_text = sub_chunk.strip()

            if len(body_text) < MIN_CHUNK_BODY_CHARS:
                continue

            final_text = f"{breadcrumb}{body_text}"
            num_tokens = len(tokenizer.encode(final_text))

            if num_tokens > 512:
                logger.warning(
                    "Chunk exceeds 512-token MiniLM limit (%d tokens) in %s"
                    " — it will be silently truncated during embedding.",
                    num_tokens,
                    relative_path,
                )

            chunks.append(final_text)
            metadatas.append(
                {
                    "text":              final_text,
                    "company":           company,
                    "specificity_depth": specificity_depth,
                    "timestamp":         timestamp,
                    "source_path":       relative_path,
                    "header_breadcrumb": breadcrumb,
                    "last_updated":      last_updated,
                    "source_url":        source_url,
                    "title":             title,
                    "content_hash":      _content_hash(final_text),
                }
            )

    return chunks, metadatas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("Offline indexer V3.1 starting.")

    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parent

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    logger.info("Loading tokenizer and embedding model: %s", model_name)
    tokenizer       = AutoTokenizer.from_pretrained(model_name)
    embedding_model = SentenceTransformer(model_name)

    all_chunks:   List[str]            = []
    all_metadata: List[Dict[str, Any]] = []

    data_dirs = ["data/devplatform", "data/claude", "data/visa"]

    for d_str in data_dirs:
        dir_path = repo_root / d_str
        if not dir_path.exists():
            logger.warning("Directory does not exist: %s — skipping.", dir_path)
            continue

        logger.info("Scanning: %s", dir_path)
        processed = skipped = 0

        for md_file in dir_path.rglob("*.md"):
            if _should_skip(md_file):
                logger.debug("Skipped (rule match): %s", md_file.name)
                skipped += 1
                continue

            c, m = process_markdown_file(md_file, repo_root, tokenizer)
            all_chunks.extend(c)
            all_metadata.extend(m)
            processed += 1

        logger.info(
            "%s: %d files processed, %d skipped → %d chunks so far.",
            d_str, processed, skipped, len(all_chunks),
        )

    if not all_chunks:
        logger.error("No chunks extracted — aborting.")
        return

    logger.info("Total chunks: %d. Generating embeddings…", len(all_chunks))

    embeddings = embedding_model.encode(
        all_chunks,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=128,
    )

    logger.info("Building FAISS IndexFlatIP (cosine via normalised vectors)…")
    dimension     = embeddings.shape[1]
    index         = faiss.IndexFlatIP(dimension)
    embeddings_np = np.array(embeddings, dtype="float32")
    index.add(embeddings_np)

    output_dir = repo_root / "data" / "index"
    output_dir.mkdir(parents=True, exist_ok=True)

    faiss_path    = output_dir / "index.faiss"
    metadata_path = output_dir / "metadata.json"

    logger.info("Writing FAISS index → %s", faiss_path)
    faiss.write_index(index, str(faiss_path))

    logger.info("Writing metadata → %s", metadata_path)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(all_metadata, fh, indent=2, ensure_ascii=False)

    logger.info("Building BM25 corpus…")
    bm25_corpus      = [chunk.lower().split() for chunk in all_chunks]
    bm25_corpus_path = output_dir / "bm25_corpus.pkl"
    with open(bm25_corpus_path, "wb") as fh:
        pickle.dump(
            {"corpus": bm25_corpus, "indices": list(range(len(all_chunks)))},
            fh,
        )
    logger.info("BM25 corpus written → %s (%d docs)", bm25_corpus_path, len(bm25_corpus))

    domain_counts: Dict[str, int] = {}
    for m in all_metadata:
        domain_counts[m["company"]] = domain_counts.get(m["company"], 0) + 1

    logger.info("Index summary:")
    for domain, count in sorted(domain_counts.items()):
        logger.info("  %-14s %d chunks", domain, count)
    logger.info("  %-14s %d chunks (total)", "ALL", len(all_chunks))
    logger.info("Offline indexer V3.1 completed successfully.")


if __name__ == "__main__":
    main()