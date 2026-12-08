"""Offline indexer: chunk the Markdown corpus, embed it, and build the search index.

Outputs (in ``data/index/``): ``index.faiss`` (dense), ``metadata.json``,
``bm25_corpus.json.gz`` (tokenized corpus for BM25) and ``manifest.json``.
The build is reproducible: files are traversed in sorted order and no
filesystem timestamps are stored.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import gzip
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

from citedesk.config import CHUNK_TOKEN_BUDGET, CORPUS_DIRS, EMBEDDING_MODEL, INDEX_DIR, REPO_ROOT
from citedesk.corpus_rules import exclusion_reason, load_corpus_rules, rules_fingerprint
from citedesk.text import tokenize

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("indexer")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Raised from 256 → 350 (V3 FIX-8).
MODEL_MAX_TOKENS: int = CHUNK_TOKEN_BUDGET

# Minimum non-whitespace chars per sub-chunk (V3 FIX-11).
MIN_CHUNK_BODY_CHARS: int = 40

COMPANY_DISPLAY_MAP: Dict[str, str] = {
    "devplatform": "DevPlatform",
    "claude":      "Claude",
    "visa":        "Visa",
    "unknown":     "Unknown",
}

# Skip rules live in citedesk/corpus_rules.yaml (reviewable data, not code).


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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logger.info("Indexer starting (embedding model: %s).", EMBEDDING_MODEL)

    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    # The tokenizer is only used to COUNT tokens when sizing chunks, never to feed the model, so its
    # 512-token warning ("...will result in indexing errors") is a false alarm. Silence it.
    tokenizer.model_max_length = int(1e9)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    rules = load_corpus_rules()

    window = getattr(embedding_model, "max_seq_length", None)
    if window is not None and window < CHUNK_TOKEN_BUDGET:
        raise SystemExit(
            f"Embedding model window ({window} tokens) is smaller than CHUNK_TOKEN_BUDGET "
            f"({CHUNK_TOKEN_BUDGET}); chunks would be silently truncated. Lower the budget in config.py.")

    all_chunks: List[str] = []
    all_metadata: List[Dict[str, Any]] = []
    unsourced: List[str] = []

    for d_str in CORPUS_DIRS:
        dir_path = REPO_ROOT / d_str
        if not dir_path.exists():
            logger.warning("Directory does not exist: %s (skipping).", dir_path)
            continue
        processed = skipped = 0
        for md_file in sorted(dir_path.rglob("*.md")):  # sorted => reproducible index order
            reason = exclusion_reason(md_file, rules, REPO_ROOT)
            if reason:
                skipped += 1
                if reason == "no_provenance":
                    unsourced.append(md_file.relative_to(REPO_ROOT).as_posix())
                continue
            c, m = process_markdown_file(md_file, REPO_ROOT, tokenizer)
            all_chunks.extend(c)
            all_metadata.extend(m)
            processed += 1
        logger.info("%s: %d files processed, %d skipped.", d_str, processed, skipped)

    if unsourced:
        logger.warning("Excluded %d document(s) with no source_url (not in trusted_unsourced):", len(unsourced))
        for path in unsourced:
            logger.warning("  - %s", path)

    if not all_chunks:
        raise SystemExit("No chunks extracted. Is the corpus present under data/?")

    logger.info("Embedding %d chunks...", len(all_chunks))
    embeddings = np.asarray(embedding_model.encode(
        all_chunks, normalize_embeddings=True, show_progress_bar=True, batch_size=128), dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine via normalised vectors
    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    (INDEX_DIR / "metadata.json").write_text(
        json.dumps(all_metadata, ensure_ascii=False), encoding="utf-8")
    with gzip.open(INDEX_DIR / "bm25_corpus.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"corpus": [tokenize(c) for c in all_chunks]}, fh)

    counts: Dict[str, int] = {}
    for m in all_metadata:
        counts[m["company"]] = counts.get(m["company"], 0) + 1
    (INDEX_DIR / "manifest.json").write_text(json.dumps({
        "embedding_model": EMBEDDING_MODEL, "chunks": len(all_chunks),
        "chunks_by_company": counts, "corpus_rules": rules_fingerprint(),
        "chunk_token_budget": CHUNK_TOKEN_BUDGET, "model_window": window,
        "excluded_no_provenance": unsourced}, indent=2), encoding="utf-8")

    for company, n in sorted(counts.items()):
        logger.info("  %-12s %d chunks", company, n)
    logger.info("Done: %d chunks indexed -> %s", len(all_chunks), INDEX_DIR)


if __name__ == "__main__":
    main()
