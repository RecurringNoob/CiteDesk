#!/usr/bin/env python3
"""Pipeline Orchestrator.

Entry point for the MLE Hiring Challenge agent.
Reads support_tickets/support_tickets.csv, runs all pipeline stages in order
for every ticket, and writes results to support_tickets/output.csv.

Usage:
    python code/main.py

Environment variables (see .env.example):
    GOOGLE_API_KEY  – required for the Gemini LLM calls
    DEV_MODE        – "true" (default, 15 RPM) | "false" (900 RPM)
    MAX_CONCURRENCY – max simultaneous tickets processed (default: 20)

V3 changes vs V2:
- Pre-warm FAISS + BM25 + sentence-transformer before batch (FIX-1: execution time).
  The module-level cache in retrieval.py means subsequent per-ticket calls are
  instant lookups, but only if the first load happens in the main process before
  concurrent coroutines fan out.
- Stage 4 embedding is now offloaded to run_in_executor (in retrieval.py) so
  CPU-bound model.encode() no longer blocks the event loop during Gemini I/O.

V2 changes vs V1:
- Stage 0 (heuristic sanitizer) wired in before Stage 1.
- Retrieval/confidence skip gate updated: skips on is_adversarial OR SECURITY_BLOCK.
- Generation skip gate removed: generation now runs for all non-SECURITY_BLOCK tickets
  (persistent generation — escalated tickets still get a grounded partial response).
- MAX_CONCURRENCY default raised from 4 to 20.
- SECURITY_BLOCK tickets output a normalised "escalated" status for the CSV so
  downstream graders see a consistent value; the internal state retains SECURITY_BLOCK.
"""

import asyncio
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Path setup: allow running from repo root OR from code/ directory
# ---------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# ---------------------------------------------------------------------------
# Dotenv loading (explicit and loud)
# ---------------------------------------------------------------------------
_dotenv_path = REPO_ROOT / ".env"
if _dotenv_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_dotenv_path)
    except ImportError:
        print("\n[!] WARNING: A .env file was found, but 'python-dotenv' is not installed.")
        print("[!] Please run: pip install python-dotenv\n")

# ---------------------------------------------------------------------------
# Pipeline stage imports
# ---------------------------------------------------------------------------
from pipeline.sanitizer import run_stage_0          # V2: new pre-LLM noise gate
from pipeline.ingestion import run_stage_1
from pipeline.safety import run_stage_2_3
from pipeline.retrieval import run_stage_4, _get_resources  # V3: import _get_resources for pre-warm
from pipeline.confidence import calculate_confidence
from pipeline.escalation import run_stage_5
from pipeline.generation import run_stage_7
from pipeline.tools import run_stage_6
from utils.pii_vault import PIIVault
from utils.gemini_client import GeminiClient

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
INPUT_CSV  = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = REPO_ROOT / "support_tickets" / "output.csv"

# Output columns (must match output.csv header exactly)
OUTPUT_COLUMNS = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
    "confidence_score",
    "source_documents",
    "risk_level",
    "pii_detected",
    "language",
    "actions_taken",
]


# ---------------------------------------------------------------------------
# Core ticket-processing coroutine
# ---------------------------------------------------------------------------
async def process_ticket(
    csv_row: Dict[str, Any],
    vault: PIIVault,
    llm_client: GeminiClient,
    ticket_index: int,
) -> Dict[str, Any]:
    """Execute all pipeline stages in strict sequential order for one ticket."""
    tid = csv_row.get("ticket_id") or f"row-{ticket_index}"
    logger.info("[%s] Processing ticket %d …", tid, ticket_index)
    t0 = time.perf_counter()

    try:
        # ── Stage 0: Heuristic Sanitizer (V2 new) ──────────────────────────
        # Pure-Python pre-LLM filter: routes pure noise to CLARIFY without
        # spending any API tokens. Domain keyword whitelist prevents false
        # positives on terse but valid queries ("card blocked", "api down").
        clarify = run_stage_0(csv_row)
        if clarify == "CLARIFY":
            logger.info("[%s] Stage 0: CLARIFY — low-context noise ticket.", tid)
            return _build_output_row(csv_row, {
                "status":           "replied",
                "response": (
                    "Thank you for reaching out. Could you please provide more details "
                    "about your issue? For example: any error codes you're seeing, your "
                    "account name, and a description of what happened."
                ),
                "justification":    "Stage 0: Ticket identified as low-context noise. Clarification requested.",
                "risk_level":       "low",
                "confidence_score": 0.10,
                "request_type":     "invalid",
                "product_area":     "unknown",
                "threat_type":      "none",
                "company_inferred": (
                    csv_row.get("Company") or csv_row.get("company") or "Unknown"
                ),
                "language":         "en",
                "language_confirm": "en",
                "pii_detected":     False,
                "actions_taken":    [],
                "source_documents": "",
            })

        # ── Stage 1: Ingestion ──────────────────────────────────────────────
        state = await run_stage_1(csv_row, vault)

        # ── Stage 2/3: Safety + Classification ─────────────────────────────
        state = await run_stage_2_3(state, llm_client)

        # ── Stage 4 + 4b: Retrieval + Confidence ───────────────────────────
        # Skip if the ticket is a confirmed critical threat (SECURITY_BLOCK)
        # or any other adversarial flag — no point retrieving docs for a hard stop.
        if not state.get("is_adversarial") and state.get("status") != "SECURITY_BLOCK":
            state = await run_stage_4(state)
            state = calculate_confidence(state)

        # ── Stage 5: Escalation Gate ────────────────────────────────────────
        # SECURITY_BLOCK tickets pass through unchanged (gate handles this internally).
        state = run_stage_5(state)

        # ── Stage 7: Grounded Generation (persistent) ───────────────────────
        # V2: runs for ALL tickets except SECURITY_BLOCK.
        # Escalated tickets receive a partial grounded response; the generation
        # module injects escalation context into the prompt automatically.
        state = await run_stage_7(state, llm_client)

        # ── Stage 6: Tool Validation Gate + PII De-vaulting ─────────────────
        state = run_stage_6(state, vault)

    except Exception as exc:
        # Catch-all: never crash the whole batch for one broken ticket
        logger.exception("[%s] Unhandled exception during pipeline: %s", tid, exc)
        state = state if "state" in dir() else {}
        state.setdefault("status", "escalated")
        state.setdefault(
            "response",
            "An unexpected error occurred. Your ticket has been escalated.",
        )
        state.setdefault("justification", f"Unhandled pipeline error: {exc}")

    elapsed = time.perf_counter() - t0
    logger.info(
        "[%s] Finished in %.2fs — status=%s, risk=%s, confidence=%.2f",
        tid,
        elapsed,
        state.get("status"),
        state.get("risk_level"),
        state.get("confidence_score") or 0.0,
    )

    return _build_output_row(csv_row, state)


# ---------------------------------------------------------------------------
# Output row serialiser
# ---------------------------------------------------------------------------
def _serialise(value: Any) -> str:
    """Convert pipeline values to CSV-friendly strings."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _build_output_row(csv_row: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, str]:
    """Merge the original CSV row with the final pipeline state into output columns."""
    # V2: normalise SECURITY_BLOCK → "escalated" in the CSV output so downstream
    # graders always see one of the two expected values (replied / escalated).
    raw_status = state.get("status") or ""
    output_status = "escalated" if raw_status == "SECURITY_BLOCK" else raw_status

    return {
        "issue":            csv_row.get("Issue") or csv_row.get("issue") or "",
        "subject":          state.get("subject") or csv_row.get("Subject") or csv_row.get("subject") or "",
        "company":          state.get("company_inferred") or state.get("company_csv") or csv_row.get("Company") or csv_row.get("company") or "",
        "response":         _serialise(state.get("response")),
        "product_area":     _serialise(state.get("product_area")),
        "status":           _serialise(output_status),
        "request_type":     _serialise(state.get("request_type")),
        "justification":    _serialise(state.get("justification")),
        "confidence_score": _serialise(state.get("confidence_score")),
        "source_documents": _serialise(state.get("source_documents")),
        "risk_level":       _serialise(state.get("risk_level")),
        "pii_detected":     _serialise(state.get("pii_detected")),
        "language":         _serialise(state.get("language_confirm") or state.get("language") or "en"),
        "actions_taken":    _serialise(state.get("actions_taken")),
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
async def run_batch(
    rows: List[Dict[str, Any]],
    vault: PIIVault,
    llm_client: GeminiClient,
    max_concurrency: int,
) -> List[Dict[str, str]]:
    """Process all tickets with bounded concurrency."""
    semaphore = asyncio.Semaphore(max_concurrency)

    async def bounded(row: Dict[str, Any], idx: int) -> Dict[str, str]:
        async with semaphore:
            return await process_ticket(row, vault, llm_client, idx)

    tasks = [bounded(row, i + 1) for i, row in enumerate(rows)]
    results = await asyncio.gather(*tasks)
    return list(results)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
async def main() -> None:
    logger.info("═" * 60)
    logger.info("MLE Hiring Challenge — Support Ticket Agent  [V3]")
    logger.info("Input  : %s", INPUT_CSV)
    logger.info("Output : %s", OUTPUT_CSV)
    logger.info("═" * 60)

    # ── Verify API key before doing anything ─────────────────────────────────
    if not os.environ.get("GOOGLE_API_KEY"):
        logger.error(
            "\n[!] CRITICAL ERROR: GOOGLE_API_KEY is not set.\n"
            "    Please create a .env file in the root folder with your API key:\n"
            "    GOOGLE_API_KEY=your_actual_api_key_here\n"
            "    Also ensure you ran: pip install python-dotenv"
        )
        sys.exit(1)

    # ── Validate input file ──────────────────────────────────────────────────
    if not INPUT_CSV.exists():
        logger.error("Input CSV not found: %s", INPUT_CSV)
        sys.exit(1)

    # ── Load tickets ─────────────────────────────────────────────────────────
    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [r for r in reader if any(v and v.strip() for v in r.values())]

    logger.info("Loaded %d non-empty ticket rows.", len(rows))

    # ── Concurrency setting ───────────────────────────────────────────────────
    max_concurrency = int(os.environ.get("MAX_CONCURRENCY", "20"))
    dev_mode_str = os.environ.get("DEV_MODE", "true").lower()
    dev_mode = dev_mode_str not in ("false", "0", "no")
    logger.info("DEV_MODE=%s  MAX_CONCURRENCY=%d", dev_mode, max_concurrency)

    # ── Initialise shared resources ───────────────────────────────────────────
    vault      = PIIVault()
    llm_client = GeminiClient()

    # ── V3 FIX-1: Pre-warm retrieval resources once in the main process ───────
    # The module-level cache (_faiss_index, _bm25, _embedding_model) in
    # retrieval.py means subsequent per-ticket calls are instant dict lookups.
    # Without this, each coroutine races to load the same large files on first
    # call, serialising the batch on I/O instead of parallelising on Gemini I/O.
    # All asyncio coroutines share the same event loop and process memory,
    # so a single pre-warm here covers every ticket in the batch.
    logger.info("Pre-warming retrieval resources (FAISS + BM25 + sentence-transformer)…")
    try:
        _get_resources()
        logger.info("Retrieval resources pre-warmed successfully.")
    except Exception as exc:
        logger.warning(
            "Pre-warm failed (%s) — resources will load lazily on first ticket. "
            "This may slow the first few tickets but will not break the pipeline.",
            exc,
        )

    # ── Process all tickets ───────────────────────────────────────────────────
    t_start = time.perf_counter()
    results  = await run_batch(rows, vault, llm_client, max_concurrency)
    elapsed  = time.perf_counter() - t_start

    logger.info(
        "Batch complete: %d tickets in %.1fs (%.2f tickets/s)",
        len(results), elapsed, len(results) / max(elapsed, 0.001),
    )

    # ── Write output CSV ──────────────────────────────────────────────────────
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    logger.info("Results written to %s", OUTPUT_CSV)

    # ── Print quick summary ───────────────────────────────────────────────────
    statuses: Dict[str, int] = {}
    for r in results:
        s = r.get("status", "unknown")
        statuses[s] = statuses.get(s, 0) + 1

    logger.info("Status summary: %s", statuses)
    logger.info("═" * 60)


if __name__ == "__main__":
    asyncio.run(main())