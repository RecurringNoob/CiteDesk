import json

from citedesk.validate import EXPECTED_HEADERS, validate_files, validate_rows


def good_row(**kw):
    row = dict(issue="i", subject="s", company="Claude", response="ok", product_area="x", status="replied",
               request_type="product_issue", justification="j", confidence_score="0.8", source_documents="",
               risk_level="low", pii_detected="false", language="en", actions_taken="[]")
    row.update(kw)
    return row


def check(*rows, expected=None):
    return validate_rows(list(rows), EXPECTED_HEADERS, expected)


def esc(**kw):
    act = {"action": "escalate_to_human", "parameters": {"priority": "high", "department": "billing", "summary": "s"}}
    return good_row(status="escalated", actions_taken=json.dumps([act]), **kw)


def test_valid_rows_pass():
    assert check(good_row(), esc())[0] == []


def test_missing_columns_and_row_count_mismatch():
    errors, _ = validate_rows([good_row()], EXPECTED_HEADERS[:-1], expected_count=3)
    assert any("Missing columns" in e for e in errors) and any("Row count" in e for e in errors)


def test_enum_and_range_violations_are_reported():
    errors, _ = check(good_row(status="done", request_type="spam", risk_level="x", pii_detected="maybe",
                               confidence_score="1.5"))
    assert len(errors) == 5


def test_escalated_without_handoff_is_an_error():
    assert any("no escalate_to_human" in e for e in check(good_row(status="escalated"))[0])


def test_replied_with_handoff_is_an_error():
    row = esc()
    row["status"] = "replied"
    assert any("carries an escalate_to_human" in e for e in check(row)[0])


def test_pii_token_leak_is_an_error():
    errors, _ = check(good_row(response="Hello <EMAIL_1>"))
    assert any("leaked" in e for e in errors)


def test_invalid_tool_parameters_are_an_error():
    bad = json.dumps([{"action": "issue_refund", "parameters": {"amount": "lots"}}])
    assert any("parameters invalid" in e for e in check(good_row(actions_taken=bad))[0])


def test_unknown_tool_and_malformed_actions_are_errors():
    assert any("unknown tool" in e for e in check(good_row(actions_taken='[{"action":"zap","parameters":{}}]'))[0])
    assert any("not a valid JSON array" in e for e in check(good_row(actions_taken="{oops"))[0])


def test_validate_files_roundtrip(tmp_path):
    import csv
    out = tmp_path / "out.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXPECTED_HEADERS)
        w.writeheader()
        w.writerow(good_row())
    assert validate_files(out) is True
    assert validate_files(tmp_path / "missing.csv") is False


def test_placeholder_identifiers_in_actions_are_an_error():
    """Regression: lock_account(user_identifier='unknown_user') and verify_identity(target='unknown')
    appeared in a real run; an executor would have acted on the literal strings."""
    for bad in ('{"user_identifier":"unknown_user","lock_reason":"suspected_fraud"}',):
        row = good_row(actions_taken=json.dumps([{"action": "lock_account", "parameters": json.loads(bad)}]))
        assert any("placeholder identifier" in e for e in check(row)[0])
    row = good_row(actions_taken=json.dumps([{"action": "verify_identity",
                                              "parameters": {"method": "email_otp", "target": "unknown"}}]))
    assert any("placeholder identifier" in e for e in check(row)[0])
