"""Output validator: structure plus the cross-field invariants the pipeline promises."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import jsonschema

from citedesk.pipeline.tools import load_tools_spec
from citedesk.utils.pii_vault import TOKEN_RE

EXPECTED_HEADERS = [
    "issue", "subject", "company", "response", "product_area", "status", "request_type",
    "justification", "confidence_score", "source_documents", "risk_level", "pii_detected",
    "language", "actions_taken",
]
VALID_STATUS = {"replied", "escalated"}
VALID_REQUEST_TYPE = {"product_issue", "feature_request", "bug", "invalid"}
VALID_RISK = {"low", "medium", "high", "critical"}
# Stand-ins that once leaked into actions (an executor would act on the literal string).
PLACEHOLDER_IDS = {"unknown", "unknown_user", "n/a", "none", "null"}


def validate_rows(rows: List[Dict[str, str]], headers: List[str], expected_count: int | None = None,
                  check_schemas: bool = True) -> Tuple[List[str], List[str]]:
    """Return ``(errors, warnings)``."""
    errors: List[str] = []
    warnings: List[str] = []

    missing = set(EXPECTED_HEADERS) - set(headers)
    if missing:
        errors.append(f"Missing columns: {', '.join(sorted(missing))}")
    if expected_count is not None and len(rows) != expected_count:
        errors.append(f"Row count mismatch: expected {expected_count}, got {len(rows)}")

    spec = load_tools_spec() if check_schemas else {}

    for i, row in enumerate(rows, start=1):
        status = row.get("status", "").strip().lower()
        if status not in VALID_STATUS:
            errors.append(f"Row {i}: invalid status {status!r}")
        if row.get("request_type", "").strip().lower() not in VALID_REQUEST_TYPE:
            errors.append(f"Row {i}: invalid request_type {row.get('request_type')!r}")
        risk = row.get("risk_level", "").strip().lower()
        if risk not in VALID_RISK:
            errors.append(f"Row {i}: invalid risk_level {risk!r}")
        if row.get("pii_detected", "").strip().lower() not in {"true", "false"}:
            errors.append(f"Row {i}: pii_detected must be 'true' or 'false'")

        conf = row.get("confidence_score", "").strip()
        try:
            if not 0.0 <= float(conf) <= 1.0:
                errors.append(f"Row {i}: confidence_score {conf} out of [0, 1]")
        except ValueError:
            errors.append(f"Row {i}: confidence_score {conf!r} is not a number")

        response = row.get("response", "")
        if not response.strip():
            warnings.append(f"Row {i}: empty response")
        # Placeholder tokens must never reach customer-facing text.
        for field in ("response", "justification"):
            if TOKEN_RE.search(row.get(field, "")):
                errors.append(f"Row {i}: PII placeholder token leaked into '{field}'")

        try:
            actions = json.loads(row.get("actions_taken", "") or "[]")
            if not isinstance(actions, list):
                raise ValueError("not an array")
        except ValueError as exc:
            errors.append(f"Row {i}: actions_taken is not a valid JSON array ({exc})")
            continue

        names = [a.get("action") for a in actions if isinstance(a, dict)]
        if status == "escalated" and "escalate_to_human" not in names:
            errors.append(f"Row {i}: escalated ticket has no escalate_to_human action")
        if status == "replied" and "escalate_to_human" in names:
            errors.append(f"Row {i}: replied ticket carries an escalate_to_human action")
        for act in actions:
            name, params = act.get("action"), act.get("parameters")
            if isinstance(params, dict) and any(isinstance(v, str) and v.strip().lower() in PLACEHOLDER_IDS
                                                for v in params.values()):
                errors.append(f"Row {i}: {name} uses a placeholder identifier instead of a real one")
            if spec and name not in spec:
                errors.append(f"Row {i}: unknown tool {name!r}")
            elif spec:
                try:
                    jsonschema.validate(params, spec[name])
                except jsonschema.ValidationError as exc:
                    errors.append(f"Row {i}: {name} parameters invalid ({exc.message[:60]})")
    return errors, warnings


def validate_files(output_csv: Path, input_csv: Path | None = None) -> bool:
    if not output_csv.exists():
        print(f"FAIL: {output_csv} not found")
        return False
    expected = None
    if input_csv and input_csv.exists():
        with open(input_csv, newline="", encoding="utf-8-sig") as fh:
            expected = sum(1 for r in csv.DictReader(fh) if any(v and v.strip() for v in r.values()))
    with open(output_csv, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        headers = reader.fieldnames or []
    errors, warnings = validate_rows(rows, headers, expected)
    print(f"Rows: {len(rows)}" + (f" (input: {expected})" if expected is not None else ""))
    for w in warnings[:10]:
        print("  warning:", w)
    for e in errors[:30]:
        print("  ERROR:", e)
    print("PASS" if not errors else f"FAIL: {len(errors)} error(s)")
    return not errors
