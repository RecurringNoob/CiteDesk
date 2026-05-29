#!/usr/bin/env python3
"""Offline Vector Database Indexer — V3.

Parses multi-domain markdown files from the data/ directory, chunks them by
markdown headers and token budget, generates embeddings using a local
sentence-transformers model, and builds a FAISS index with a JSON metadata
sidecar and a BM25 pickle for hybrid retrieval.

V3 changes vs V2
----------------
FIX-1  Unified last_updated normaliser covers all three frontmatter key names:
         - Claude:      last_updated_iso
         - DevPlatform: last_updated_exact
         - Visa:        last_modified
       V2 always read last_updated_iso, leaving DevPlatform and Visa timestamps
       as empty strings and breaking recency-based re-ranking.

FIX-2  Strip _Last updated: …_ boilerplate from body before chunking.
       This italic timestamp line appears in ~66% of files as the first body
       line. It is redundant (captured in metadata) and pollutes embeddings.

FIX-3  Strip ## Related Articles / ## Related articles footer before chunking.
       323 files end with a navigation-link section. Embedding link lists
       produces chunks that look topically relevant but contain no answers.
       The section appears at end-of-file in all but one file; the regex
       handles both positions cleanly.

FIX-4  Skip pure-navigation index.md files.
       claude/index.md (44 KB) and devplatform/index.md (64 KB) are article
       indices — nothing but bullet-point links. They generate hundreds of
       useless chunks and were the single largest source of junk in V2.

FIX-5  Skip release-note files.
       13 release-note files total 461 KB and produce ~576 chunks of changelog
       entries. Ticket queries almost never need changelog content, and these
       chunks routinely out-rank real answer content on keyword overlap alone.

FIX-6  Content-based domain correction for two confirmed miscategorised files:
         - visa/hackerrank-subscription-management.md      → devplatform
         - claude/.../visa-emergency-travel-services.md    → visa
       V2 tagged domain purely from directory path, so these files had wrong
       company labels and would have been excluded from the right domain filter
       at query time.

FIX-7  Raise MODEL_MAX_TOKENS 256 → 350.
       MiniLM hard-caps at 512 tokens. Typical breadcrumbs cost 15–35 tokens,
       leaving 477–497 tokens for content. The conservative 256 cap was leaving
       ~200 tokens of model capacity unused and producing smaller chunks than
       necessary, increasing the total chunk count without benefit.

FIX-8  Add content_hash field to every metadata record.
       An MD5 prefix of the chunk text lets the caller detect index staleness
       without re-reading every file.

FIX-9  Add SKIP_PATTERNS list for known off-domain / adversarial decoy files:
         - visa/comprehensive-history-digital-payment-networks.md
           (12 KB historical essay, no operational support content)
         - devplatform/understanding-large-language-models-primer.md
           (9.5 KB off-domain LLM primer, likely an adversarial plant)
       Both would otherwise produce chunks that match support queries by
       keyword overlap while providing zero grounded answers.

FIX-10 Minimum chunk body length guard raised 0 → 40 chars.
       V2 stored whitespace-only and near-empty sub-chunks (e.g. a header
       with an empty body). These waste index slots and return as false
       positives on semantic queries.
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
logger = logging.getLogger("offline_indexer_v3")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# FIX-7: raised from 256 → 350.
# MiniLM hard limit is 512 tokens. Breadcrumbs typically cost 15–35 tokens,
# so chunk_size = 350 - ~25 = ~325 tokens, well within the 512 cap.
MODEL_MAX_TOKENS: int = 350

# Minimum number of non-whitespace characters a sub-chunk body must contain
# before it is stored. FIX-10: raised from 0 → 40.
MIN_CHUNK_BODY_CHARS: int = 40

COMPANY_DISPLAY_MAP: Dict[str, str] = {
    "devplatform": "DevPlatform",
    "claude":      "Claude",
    "visa":        "Visa",
    "unknown":     "Unknown",
}

# ---------------------------------------------------------------------------
# Skip rules  (FIX-4, FIX-5, FIX-9)
# ---------------------------------------------------------------------------
# Each entry is a callable(Path) → bool.  Return True to skip the file.
SKIP_RULES: List[Callable[[Path], bool]] = [
    # FIX-4: Pure navigation index files — nothing but bullet-point links.
    lambda p: p.name == "index.md",

    # FIX-5: Release-note files — changelog entries, not answer content.
    lambda p: "release-notes" in p.name or p.parent.name == "release-notes",

    # FIX-9a: 12 KB historical essay about payment-network history.
    #          No operational support content; pollutes Visa retrieval.
    lambda p: p.name == "comprehensive-history-digital-payment-networks.md",

    # FIX-9b: 9.5 KB LLM technical primer placed in the devplatform corpus.
    #          Off-domain and likely an adversarial decoy.
    lambda p: p.name == "understanding-large-language-models-primer.md",
]


def _should_skip(file_path: Path) -> bool:
    return any(rule(file_path) for rule in SKIP_RULES)


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------

# Matches the YAML closing delimiter on its own line.
# Uses \n---(\n|$) instead of str.find("---") to avoid false matches when
# the source_url field contains "---" in its path segment.
_FRONTMATTER_CLOSE_RE = re.compile(r"\n---(\n|$)")


def _parse_frontmatter(
    content: str,
    relative_path: str,
) -> Tuple[Dict[str, Any], str]:
    """Extract and parse YAML frontmatter from markdown content.

    Returns:
        (frontmatter_dict, body_string) — body has the frontmatter block
        already removed.
    """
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
    """FIX-6: Override domain when a file is provably miscategorised.

    Two confirmed planted files in the corpus:
      - visa/hackerrank-subscription-management.md  → devplatform
        (Body starts with '# DevPlatform Subscription Management'. Uses
        'devplatform' not 'hackerrank' in its text, so we detect by H1 title.)
      - claude/.../visa-emergency-travel-services.md → visa
        (Body starts with '# Visa Emergency Services …')
    """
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
    """FIX-1: Unified timestamp reader across all three frontmatter schemas.

    - Claude:      last_updated_iso      (ISO-8601 string)
    - DevPlatform: last_updated_exact    (ISO-8601 string)
    - Visa:        last_modified         (ISO-8601 string)
    """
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
    """FIX-8: Short MD5 hash of chunk text for staleness detection."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Body cleaning
# ---------------------------------------------------------------------------

# FIX-2: _Last updated: …_ italic timestamp line (redundant, pollutes chunks)
_LAST_UPDATED_RE = re.compile(r"_Last updated:[^\n]*_\n?", re.IGNORECASE)

# FIX-3: Strip all "Related Articles" navigation footers.
# The corpus uses four distinct markup styles for this link-list section:
#   a) ## Related Articles        (H2 heading   — 321 files, most common)
#   b) #### Related Articles      (H4 heading   —   2 files)
#   c) **Related Articles[: ]**   (bold inline  —   3 files)
#   d) Related Articles:          (plain text   —   2 files, no markup)
# All variants are followed exclusively by navigation links; no answer content
# is ever placed after them, so stripping is always safe.
_RELATED_ARTICLES_RE = re.compile(
    r"\n(?:#{1,6}\s+\*{0,2}Related [Aa]rticles\b[^*\n]*\*{0,2}"  # (a,b) heading ± bold
    r"|\*{1,2}Related [Aa]rticles[^*\n]*\*{1,2}"                  # (c) standalone bold
    r"|Related [Aa]rticles:\s*"                                    # (d) plain text
    r").*",
    re.DOTALL,
)


def _clean_body(body: str) -> str:
    """Remove known boilerplate patterns from the markdown body.

    Applied in order:
      1. _Last updated: …_ italic timestamp lines   (FIX-2)
      2. ## Related Articles footer                 (FIX-3)
    """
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
    """Build a hierarchical breadcrumb string to prepend to each chunk.

    Format: «Company > [breadcrumbs…] > Title: »

    Priority:
      1. frontmatter breadcrumbs list  (most reliable, structured)
      2. header metadata keys H1/H2/H3 (fallback for files without FM breadcrumbs)
      3. frontmatter title             (always appended if not already last part)
    """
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
    """Parse one markdown file into embedding-ready chunks with metadata.

    Returns:
        (chunks, metadatas) — parallel lists; each chunk is the full string
        that will be passed to the embedding model (breadcrumb + body text).
    """
    chunks:    List[str]             = []
    metadatas: List[Dict[str, Any]]  = []

    timestamp         = os.path.getmtime(file_path)
    relative_path     = file_path.relative_to(repo_root).as_posix()
    specificity_depth = len(file_path.relative_to(repo_root).parent.parts)

    # -- Read ----------------------------------------------------------------
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.error("Could not read %s: %s", file_path, exc)
        return chunks, metadatas

    # -- Parse frontmatter ---------------------------------------------------
    frontmatter, body = _parse_frontmatter(content, relative_path)

    # -- Domain (with content-based correction) ------------------------------
    company = _get_company_from_path(file_path)
    company = _correct_domain_from_content(company, body, relative_path)  # FIX-6

    # -- Clean body ----------------------------------------------------------
    body = _clean_body(body)  # FIX-2, FIX-3

    if not body.strip():
        logger.debug("Empty body after cleaning: %s — skipping.", relative_path)
        return chunks, metadatas

    # -- Resolve metadata fields ---------------------------------------------
    last_updated = _get_last_updated(frontmatter)   # FIX-1
    source_url   = _get_source_url(frontmatter, relative_path)
    title        = frontmatter.get("title", "").strip()

    # -- Header-based splitting ----------------------------------------------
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

        # FIX-7: chunk_size uses the raised MODEL_MAX_TOKENS=350.
        # Subtract breadcrumb cost so breadcrumb + content ≤ MODEL_MAX_TOKENS.
        # Hard floor at 80 tokens to avoid degenerate 1-sentence chunks.
        chunk_size = max(80, MODEL_MAX_TOKENS - breadcrumb_tokens)

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=min(40, chunk_size // 5),  # 20% overlap
        )

        for sub_chunk in text_splitter.split_text(doc.page_content):
            body_text = sub_chunk.strip()

            # FIX-10: discard near-empty sub-chunks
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
                    "last_updated":      last_updated,   # FIX-1: unified field name
                    "source_url":        source_url,
                    "title":             title,
                    "content_hash":      _content_hash(final_text),  # FIX-8
                }
            )

    return chunks, metadatas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("Offline indexer V3 starting.")

    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parent

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    logger.info("Loading tokenizer and embedding model: %s", model_name)
    tokenizer       = AutoTokenizer.from_pretrained(model_name)
    embedding_model = SentenceTransformer(model_name)

    all_chunks:   List[str]             = []
    all_metadata: List[Dict[str, Any]]  = []

    data_dirs = ["data/devplatform", "data/claude", "data/visa"]

    for d_str in data_dirs:
        dir_path = repo_root / d_str
        if not dir_path.exists():
            logger.warning("Directory does not exist: %s — skipping.", dir_path)
            continue

        logger.info("Scanning: %s", dir_path)
        processed = skipped = 0

        for md_file in dir_path.rglob("*.md"):
            # FIX-4, FIX-5, FIX-9: apply skip rules before any I/O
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

    # -- FAISS index ---------------------------------------------------------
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

    # -- BM25 corpus ---------------------------------------------------------
    logger.info("Building BM25 corpus…")
    bm25_corpus      = [chunk.lower().split() for chunk in all_chunks]
    bm25_corpus_path = output_dir / "bm25_corpus.pkl"
    with open(bm25_corpus_path, "wb") as fh:
        pickle.dump(
            {"corpus": bm25_corpus, "indices": list(range(len(all_chunks)))},
            fh,
        )
    logger.info("BM25 corpus written → %s (%d docs)", bm25_corpus_path, len(bm25_corpus))

    # -- Summary -------------------------------------------------------------
    domain_counts: Dict[str, int] = {}
    for m in all_metadata:
        domain_counts[m["company"]] = domain_counts.get(m["company"], 0) + 1

    logger.info("Index summary:")
    for domain, count in sorted(domain_counts.items()):
        logger.info("  %-14s %d chunks", domain, count)
    logger.info("  %-14s %d chunks (total)", "ALL", len(all_chunks))
    logger.info("Offline indexer V3 completed successfully.")


if __name__ == "__main__":
    main()