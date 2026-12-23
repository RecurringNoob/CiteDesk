"""Batch orchestration: run every ticket through the pipeline and write the CSV."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from citedesk.config import Settings
from citedesk.pipeline.confidence import calculate_confidence
from citedesk.pipeline.escalation import ensure_escalate_action, run_stage_5
from citedesk.pipeline.generation import run_stage_7
from citedesk.pipeline.ingestion import run_stage_1
from citedesk.pipeline.retrieval import run_stage_4
from citedesk.pipeline.safety import run_stage_2_3
from citedesk.pipeline.sanitizer import run_stage_0
from citedesk.pipeline.tools import run_stage_6
from citedesk.utils.gemini_client import LLMClient
from citedesk.utils.pii_vault import PIIVault

logger = logging.getLogger("runner")

OUTPUT_COLUMNS = [
    "issue", "subject", "company", "response", "product_area", "status", "request_type",
    "justification", "confidence_score", "source_documents", "risk_level", "pii_detected",
    "language", "actions_taken",
]

THANKS_RESPONSE = "You're welcome! If there's anything else we can help with, just let us know."

CLARIFY_RESPONSE = (
    "Thank you for reaching out. Could you please provide more details about your issue? "
    "For example: any error codes you're seeing, your account name, and a description of what happened.")


def _serialise(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _clean_company(raw: Any) -> str:
    value = str(raw or "").strip()
    return value if value.lower() in {"devplatform", "claude", "visa"} else "Unknown"


def _pick_company(state: Dict[str, Any], csv_row: Dict[str, Any]) -> str:
    """Model-inferred company, unless it is 'Unknown'; then the CSV value; then 'Unknown'."""
    for candidate in (state.get("company_inferred"), state.get("company_csv"),
                      csv_row.get("Company") or csv_row.get("company")):
        cleaned = _clean_company(candidate)
        if cleaned != "Unknown":
            return cleaned
    return "Unknown"


def build_output_row(csv_row: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, str]:
    """Merge the input row with final pipeline state into the output schema."""
    raw_status = state.get("status") or ""
    status = "escalated" if raw_status == "SECURITY_BLOCK" else raw_status
    return {
        "issue": csv_row.get("Issue") or csv_row.get("issue") or "",
        "subject": state.get("subject") or csv_row.get("Subject") or csv_row.get("subject") or "",
        "company": _pick_company(state, csv_row),
        "response": _serialise(state.get("response")),
        "product_area": _serialise(state.get("product_area")),
        "status": _serialise(status),
        "request_type": _serialise(state.get("request_type")),
        "justification": _serialise(state.get("justification")),
        "confidence_score": _serialise(state.get("confidence_score")),
        "source_documents": _serialise(state.get("source_documents")),
        "risk_level": _serialise(state.get("risk_level")),
        "pii_detected": _serialise(state.get("pii_detected")),
        "language": _serialise(state.get("language_confirm") or state.get("language") or "en"),
        "actions_taken": _serialise(state.get("actions_taken")),
    }


def _trace(state: Dict[str, Any], idx: int, elapsed: float,
           stage_s: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Per-ticket debug record (never contains raw PII)."""
    return {
        "ticket": idx,
        "status": state.get("status"),
        "escalation_rule": state.get("escalation_rule"),
        "threat_type": state.get("threat_type"),
        "request_type": state.get("request_type"),
        "risk_level": state.get("risk_level"),
        "company_inferred": state.get("company_inferred"),
        "confidence_raw": state.get("confidence_raw"),
        "confidence_score": state.get("confidence_score"),
        "n_chunks": len(state.get("retrieved_chunks") or []),
        "pii_detected": state.get("pii_detected"),
        "truncated": state.get("truncated"),
        "retrieval_error": state.get("retrieval_error"),
        "elapsed_s": round(elapsed, 3),
        # Where the time went (seconds). Separates slow LLM calls (classify/generate) from local
        # CPU work (ingest = PII detection, retrieve = embedding + BM25).
        "stage_s": stage_s or {},
    }


def _failure_state(state: Dict[str, Any], exc: Exception) -> Dict[str, Any]:
    """A complete, safe escalation row for an unexpected pipeline error."""
    state.update(
        status="escalated", escalation_rule="pipeline_error",
        response="An unexpected error occurred. Your ticket has been passed to a support specialist.",
        justification=f"Unhandled pipeline error ({type(exc).__name__}); escalated for human review.",
        risk_level=state.get("risk_level") or "high",
        request_type=state.get("request_type") or "invalid",
        product_area=state.get("product_area") or "unknown",
        confidence_score=state.get("confidence_score") or 0.05,
        pii_detected=bool(state.get("pii_detected")),
        language=state.get("language") or "en",
        source_documents=state.get("source_documents") or "",
    )
    ensure_escalate_action(state, state["justification"])
    return state


async def _timed(name: str, bucket: Dict[str, float], awaitable):
    """Await a stage and record its wall-clock seconds in ``bucket``."""
    t = time.perf_counter()
    try:
        return await awaitable
    finally:
        bucket[name] = round(time.perf_counter() - t, 3)


async def process_ticket(csv_row: Dict[str, Any], llm_client: LLMClient, idx: int,
                         retrieval_resources=None) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Run one ticket through every stage. Never raises."""
    t0 = time.perf_counter()
    state: Dict[str, Any] = {}
    stage_s: Dict[str, float] = {}
    try:
        gate = run_stage_0(csv_row)
        if gate in ("CLARIFY", "THANKS"):
            thanks = gate == "THANKS"
            state = {
                "status": "replied", "risk_level": "low", "confidence_score": 0.10, "confidence_raw": 0.10,
                "request_type": "invalid", "product_area": "unknown", "threat_type": "none",
                "response": THANKS_RESPONSE if thanks else CLARIFY_RESPONSE,
                "justification": ("Heuristic gate: gratitude-only message; no action needed." if thanks else
                                  "Heuristic gate: ticket identified as low-context noise; clarification requested."),
                "escalation_rule": "thanks" if thanks else "clarify",
                "company_inferred": _clean_company(csv_row.get("Company") or csv_row.get("company")),
                "language": "en", "pii_detected": False, "actions_taken": [], "source_documents": "",
            }
        else:
            vault = PIIVault()  # one vault per ticket: no cross-customer PII exposure
            state = await _timed("ingest", stage_s, run_stage_1(csv_row, vault))
            state = await _timed("classify", stage_s, run_stage_2_3(state, llm_client))

            skip_retrieval = (state.get("status") == "SECURITY_BLOCK"
                              or state.get("threat_type") == "HARMFUL_REQUEST"
                              or state.get("classification_failed"))
            if not skip_retrieval:
                state = await _timed("retrieve", stage_s, run_stage_4(state, resources=retrieval_resources))
            state = calculate_confidence(state)
            state = run_stage_5(state)
            state = await _timed("generate", stage_s, run_stage_7(state, llm_client))
            state = run_stage_6(state, vault)
    except Exception as exc:  # noqa: BLE001 - one bad ticket must never kill the batch
        logger.exception("[%d] Unhandled pipeline error", idx)
        state = _failure_state(state, exc)

    elapsed = time.perf_counter() - t0
    logger.info("[%d] %s risk=%s conf=%s rule=%s (%.2fs)", idx, state.get("status"),
                state.get("risk_level"), state.get("confidence_score"), state.get("escalation_rule"), elapsed)
    return build_output_row(csv_row, state), _trace(state, idx, elapsed, stage_s)


async def run_batch(rows: List[Dict[str, Any]], llm_client: LLMClient, max_concurrency: int,
                    retrieval_resources=None) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def bounded(row: Dict[str, Any], i: int):
        async with sem:
            return await process_ticket(row, llm_client, i, retrieval_resources)

    results = await asyncio.gather(*(bounded(r, i + 1) for i, r in enumerate(rows)))
    return [r for r, _ in results], [t for _, t in results]


def read_tickets(path: Path) -> List[Dict[str, Any]]:
    # utf-8-sig: Excel and Windows PowerShell write a byte-order mark that would otherwise turn the
    # first header into "\ufeffIssue" and make every ticket read as empty.
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [r for r in csv.DictReader(fh) if any(v and v.strip() for v in r.values())]


def write_atomic_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_trace(path: Path, traces: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t) + "\n")


async def run(input_csv: Path, output_csv: Path, trace_path: Optional[Path] = None,
              settings: Optional[Settings] = None) -> Dict[str, int]:
    """Entry point used by the CLI."""
    from citedesk.pipeline.retrieval import get_resources
    from citedesk.pipeline.tools import load_tools_spec
    from citedesk.utils.gemini_client import GeminiClient
    from citedesk.utils.pii_vault import _get_analyzer

    settings = settings or Settings.from_env()
    rows = read_tickets(input_csv)
    logger.info("Loaded %d tickets from %s (dev_mode=%s, model=%s)",
                len(rows), input_csv, settings.dev_mode, settings.model_name)

    load_tools_spec()          # fail fast on a broken tool spec
    client = GeminiClient(settings)
    logger.info("Pre-warming retrieval and PII engines...")
    get_resources()
    _get_analyzer()

    t0 = time.perf_counter()
    out_rows, traces = await run_batch(rows, client, settings.max_concurrency)
    logger.info("Processed %d tickets in %.1fs", len(out_rows), time.perf_counter() - t0)

    write_atomic_csv(output_csv, out_rows)
    if trace_path:
        write_trace(trace_path, traces)

    summary: Dict[str, int] = {}
    for r in out_rows:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    logger.info("Status summary: %s -> %s", summary, output_csv)
    return summary
