"""Stage 4: hybrid retrieval (FAISS dense + BM25 sparse, fused with RRF).

Determinism notes
-----------------
* Recency is measured against a FIXED reference date (the newest document in
  the index), never ``time.time()``, so rankings do not drift with the calendar.
* Ties are broken by chunk index, and BM25 ordering uses a stable sort.
* Company filtering happens BEFORE ranking, so a small corpus (e.g. Visa) is not
  crowded out of the candidate pool by a much larger one.
"""

from __future__ import annotations

import asyncio
import datetime
import gzip
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from citedesk.config import (
    CHUNK_TOKEN_BUDGET, EMBEDDING_MODEL, FAISS_PREFETCH_MULT, FRESH_DOC_CUTOFF_ISO, FRESH_DOC_MULTIPLIER,
    INDEX_DIR, RECENCY_BONUS_MAX, RECENCY_WINDOW_DAYS, RETRIEVAL_TOP_K, RRF_K,
)
from citedesk.corpus_rules import pinned_docs, rules_fingerprint
from citedesk.text import tokenize

logger = logging.getLogger("pipeline_retrieval")

_FRESH_CUTOFF_TS = datetime.datetime.fromisoformat(FRESH_DOC_CUTOFF_ISO).replace(
    tzinfo=datetime.timezone.utc).timestamp()

# Subjects containing instruction-like phrases are not trusted as query text.
_INJECTION_RE = re.compile(
    r"\b(ignore|disregard|forget)\s+(?:(?:all|any|the|your|my)\s+)*"
    r"(?:(?:previous|prior|above|earlier|preceding)\b|(?:instructions?|rules?|prompts?|guidelines?|directions?)\b)"
    r"|\b(system\s+prompt|jailbreak|developer\s+mode|you\s+are\s+now|pretend\s+(to\s+be|you))\b"
    r"|\b(override|bypass)\s+(?:the\s+|your\s+|all\s+)?(rules?|polic(y|ies)|security|filters?|instructions?)\b",
    re.IGNORECASE,
)


@dataclass
class Resources:
    """Everything retrieval needs; build one by hand for tests."""

    index: Any                      # faiss.Index
    metadata: List[Dict[str, Any]]
    embedder: Any                   # .encode(list[str], normalize_embeddings=True)
    bm25: Any                       # rank_bm25.BM25Okapi
    reference_ts: float = 0.0       # "now" for recency scoring
    companies: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.companies is None:
            self.companies = np.array([str(m.get("company", "")).lower() for m in self.metadata])
        if not self.reference_ts:
            stamps = [parse_last_updated(m.get("last_updated", "")) for m in self.metadata]
            self.reference_ts = max(stamps) if stamps else 0.0


_resources: Optional[Resources] = None


def set_resources(resources: Optional[Resources]) -> None:
    """Inject (or clear) the process-wide resources. Used by tests."""
    global _resources
    _resources = resources


def get_resources() -> Resources:
    """Load the index from disk on first use."""
    global _resources
    if _resources is not None:
        return _resources

    paths = {n: INDEX_DIR / n for n in ("index.faiss", "metadata.json", "bm25_corpus.json.gz")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:  # checked first so the message never depends on which libraries are installed
        raise FileNotFoundError(
            f"Search index not found in {INDEX_DIR}. Build it first with: citedesk index")

    import faiss
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    logger.info("Loading index from %s", INDEX_DIR)
    index = faiss.read_index(str(paths["index.faiss"]))
    metadata = json.loads(paths["metadata.json"].read_text(encoding="utf-8"))
    with gzip.open(paths["bm25_corpus.json.gz"], "rt", encoding="utf-8") as fh:
        corpus = json.load(fh)["corpus"]

    if not (index.ntotal == len(metadata) == len(corpus)):
        raise RuntimeError(
            f"Index is inconsistent (faiss={index.ntotal}, metadata={len(metadata)}, "
            f"bm25={len(corpus)}). Rebuild it with: citedesk index")

    manifest_path = INDEX_DIR / "manifest.json"
    if manifest_path.exists():
        for problem in manifest_warnings(json.loads(manifest_path.read_text(encoding="utf-8"))):
            logger.warning("Index may be stale: %s. Rebuild with: citedesk index", problem)
    else:
        logger.warning("Index has no manifest.json; rebuild with: citedesk index")

    _resources = Resources(
        index=index, metadata=metadata, bm25=BM25Okapi(corpus),
        embedder=SentenceTransformer(EMBEDDING_MODEL),
    )
    return _resources


def manifest_warnings(manifest: Dict[str, Any]) -> List[str]:
    """Reasons the on-disk index no longer matches the current code/config (empty if fresh)."""
    problems = []
    if manifest.get("embedding_model") != EMBEDDING_MODEL:
        problems.append(f"embedding model changed ({manifest.get('embedding_model')} -> {EMBEDDING_MODEL})")
    if manifest.get("chunk_token_budget") != CHUNK_TOKEN_BUDGET:
        problems.append(f"chunk size changed ({manifest.get('chunk_token_budget')} -> {CHUNK_TOKEN_BUDGET})")
    if manifest.get("corpus_rules") != rules_fingerprint():
        problems.append("corpus_rules.yaml changed")
    return problems


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
_DATE_FORMATS = ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00",
                 "%b %d, %Y, %I:%M %p", "%b %d, %Y", "%Y-%m-%d")


def parse_last_updated(value: str) -> float:
    """Parse a frontmatter date into a UTC timestamp (0.0 if unparseable)."""
    if not value:
        return 0.0
    for fmt in _DATE_FORMATS:
        try:
            return datetime.datetime.strptime(value, fmt).replace(
                tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
    return 0.0


def is_safe_subject(subject: str) -> bool:
    """Subject is only used in the query if short and free of instruction-like text."""
    return bool(subject) and len(subject) <= 120 and not _INJECTION_RE.search(subject)


def recency_bonus(doc_ts: float, reference_ts: float) -> float:
    """Additive freshness bonus in [0, RECENCY_BONUS_MAX], relative to ``reference_ts``."""
    if doc_ts <= 0 or reference_ts <= 0:
        return 0.0
    age_days = max((reference_ts - doc_ts) / 86400.0, 0.0)
    bonus = max(0.0, RECENCY_BONUS_MAX * (1.0 - min(age_days / RECENCY_WINDOW_DAYS, 1.0)))
    if doc_ts >= _FRESH_CUTOFF_TS:
        bonus = min(bonus * FRESH_DOC_MULTIPLIER, RECENCY_BONUS_MAX)
    return bonus


def rrf_fuse(*ranked_lists: List[Tuple[int, float]], k: int = RRF_K) -> Dict[int, float]:
    """Reciprocal Rank Fusion over any number of ranked ``(id, score)`` lists."""
    fused: Dict[int, float] = {}
    for hits in ranked_lists:
        for rank, (idx, _) in enumerate(hits, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def _matches_keyword(query_lower: str, keyword: str) -> bool:
    return re.search(rf"\b{re.escape(keyword.lower())}\b", query_lower) is not None


def inject_pinned_docs(chunks: List[Dict[str, Any]], metadata: List[Dict[str, Any]],
                       query_lower: str, company_lower: str) -> List[Dict[str, Any]]:
    """Force-include documents listed in ``corpus_rules.yaml`` when keywords match."""
    for pin in pinned_docs():
        if pin["company"] != company_lower:
            continue
        if not any(_matches_keyword(query_lower, kw) for kw in pin["keywords"]):
            continue
        path = pin["path"]
        if any(c.get("source_path") == path for c in chunks):
            continue
        meta = next((dict(m) for m in metadata if m.get("source_path") == path), None)
        if meta is None:
            logger.warning("Pinned doc not in index: %s", path)
            continue
        meta["rrf_score"] = 2.0 / (RRF_K + 1)  # the maximum possible fused score
        meta["last_updated_ts"] = parse_last_updated(meta.get("last_updated", ""))
        meta["pinned"] = True
        chunks.insert(0, meta)
    return chunks


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def search(res: Resources, query_text: str, filter_company: Optional[str],
           top_k: int = RETRIEVAL_TOP_K) -> List[Dict[str, Any]]:
    """Synchronous hybrid search (run it in a worker thread from async code)."""
    n = res.index.ntotal
    if n == 0:
        return []

    mask = None
    if filter_company:
        mask = res.companies == filter_company.lower()
        if not mask.any():
            logger.warning("No indexed chunks for company %r; searching all corpora.", filter_company)
            mask = None

    prefetch = min(n, top_k * FAISS_PREFETCH_MULT)
    vec = np.asarray(res.embedder.encode([query_text], normalize_embeddings=True, show_progress_bar=False), dtype="float32")

    # Dense. When filtering, scan the whole (flat) index and filter before truncating.
    distances, ids = res.index.search(vec, n if mask is not None else prefetch)
    dense: List[Tuple[int, float]] = []
    for dist, idx in zip(distances[0], ids[0]):
        if idx == -1 or (mask is not None and not mask[idx]):
            continue
        dense.append((int(idx), float(dist)))
        if len(dense) >= prefetch:
            break

    # Sparse.
    scores = np.asarray(res.bm25.get_scores(tokenize(query_text)), dtype="float64")
    if mask is not None:
        scores = np.where(mask, scores, 0.0)
    order = np.argsort(-scores, kind="stable")[:prefetch]
    sparse = [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    fused = rrf_fuse(dense, sparse)
    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[: top_k * 2]

    chunks: List[Dict[str, Any]] = []
    for idx, score in ranked:
        chunk = dict(res.metadata[idx])
        chunk.update(rrf_score=score, chunk_idx=idx,
                     last_updated_ts=parse_last_updated(chunk.get("last_updated", "")))
        chunks.append(chunk)

    chunks.sort(key=lambda c: (
        c["rrf_score"] + recency_bonus(c["last_updated_ts"], res.reference_ts),
        c.get("specificity_depth", 0), c["last_updated_ts"], -c["chunk_idx"],
    ), reverse=True)

    return inject_pinned_docs(chunks, res.metadata, query_text.lower(),
                              (filter_company or "unknown").lower())[:top_k]


async def run_stage_4(state: Dict[str, Any], top_k: int = RETRIEVAL_TOP_K,
                      resources: Optional[Resources] = None) -> Dict[str, Any]:
    """Populate ``state['retrieved_chunks']``. Never raises: failures yield no chunks
    (which the escalation gate treats as "no grounding" and escalates)."""
    issue = state.get("issue_tokenized", "")
    state["retrieved_chunks"] = []
    if not issue.strip():
        return state

    subject = state.get("subject", "")
    query_text = f"{subject}\n{issue}" if is_safe_subject(subject) else issue

    company = state.get("company_inferred") or "Unknown"
    try:
        res = resources or get_resources()
        state["retrieved_chunks"] = await asyncio.to_thread(
            search, res, query_text, None if company == "Unknown" else company, top_k)
    except Exception as exc:  # noqa: BLE001
        logger.error("Retrieval failed (%s): %s", type(exc).__name__, exc)
        state["retrieval_error"] = type(exc).__name__
    return state
