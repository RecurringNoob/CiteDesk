"""Join pipeline predictions (+ trace) with a labeled CSV into an evaluation table."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from citedesk.calibration import features_from_state


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def issue_snippet(issue_json: str, width: int = 90) -> str:
    """First customer message of a conversation, flattened for display."""
    try:
        turns = json.loads(issue_json)
        users = [str(t.get("content", "")) for t in turns if isinstance(t, dict) and t.get("role") == "user"]
        text = users[0] if users else str(issue_json)
    except (ValueError, TypeError):
        text = str(issue_json)
    return re.sub(r"\s+", " ", text).strip()[:width]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:   # tolerate an Excel/PowerShell BOM
        return [{(k or "").strip().lower().replace(" ", "_"): (v or "") for k, v in row.items()}
                for row in csv.DictReader(fh)]


def _read_trace(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_eval_table(predictions: Path, trace: Path, labels: Path) -> List[Dict[str, Any]]:
    """One record per labeled ticket that was also predicted.

    Labels CSV needs: ``issue``, ``status`` (replied/escalated), optionally ``request_type``.
    Matching is on whitespace-normalised issue text. ``correct`` is 1 when the
    predicted status equals the label (and the request_type too, if labeled).
    """
    preds, traces = _read_csv(predictions), _read_trace(trace)
    if len(preds) != len(traces):
        raise ValueError(f"predictions ({len(preds)}) and trace ({len(traces)}) differ in length")
    by_issue = {_norm(p["issue"]): (p, t) for p, t in zip(preds, traces)}

    table: List[Dict[str, Any]] = []
    for lab in _read_csv(labels):
        hit = by_issue.get(_norm(lab.get("issue", "")))
        if hit is None:
            continue
        pred, tr = hit
        gold_status = lab["status"].strip().lower()
        correct = pred["status"].strip().lower() == gold_status
        if lab.get("request_type", "").strip():
            correct = correct and pred["request_type"].strip().lower() == lab["request_type"].strip().lower()
        pseudo_state = {**tr, "retrieved_chunks": [1] * int(tr.get("n_chunks") or 0)}
        raw = float(tr["confidence_raw"] if tr.get("confidence_raw") is not None else pred["confidence_score"])
        table.append({
            "raw": raw,
            "features": features_from_state(pseudo_state, raw),
            "pred_status": pred["status"].strip().lower(),
            "gold_status": gold_status,
            "correct": int(correct),
            # Display / provenance fields (not used by the metrics)
            "ticket": tr.get("ticket"),
            "subject": pred.get("subject", ""),
            "snippet": issue_snippet(lab.get("issue", "")),
            "rule": tr.get("escalation_rule"),
            "label_confidence": lab.get("label_confidence", ""),
            "note": lab.get("note", ""),
        })
    return table
