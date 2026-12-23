import json

from citedesk.cli import build_parser, main


def test_parser_exposes_all_commands():
    p = build_parser()
    for cmd in ("run", "index", "validate"):
        assert p.parse_args([cmd]).command == cmd
    assert p.parse_args(["calibrate", "--labels", "l.csv", "--force"]).force is True


import pytest


@pytest.fixture(autouse=True)
def _ignore_developer_dotenv(monkeypatch):
    """The CLI loads ./.env at startup; tests must not depend on the developer's own key file."""
    monkeypatch.setattr("citedesk.cli._load_env", lambda: None)


def test_run_requires_an_api_key(monkeypatch, capsys):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["run"])
    assert exc.value.code == 1
    assert "GOOGLE_API_KEY" in capsys.readouterr().err


def test_run_without_an_index_gives_a_helpful_message_not_a_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr("citedesk.pipeline.retrieval.INDEX_DIR", tmp_path / "no-index")
    with pytest.raises(SystemExit) as exc:
        main(["run", "--input", "examples/tickets.csv", "--output", str(tmp_path / "out.csv")])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "citedesk index" in err and "Traceback" not in err


def test_validate_reports_missing_file(tmp_path):
    try:
        main(["validate", "--output", str(tmp_path / "none.csv")])
    except SystemExit as exc:
        assert exc.code == 1


def test_evaluate_and_calibrate_end_to_end(tmp_path, capsys):
    """Predictions + trace + labels -> routing report -> fitted calibration file."""
    import csv, random
    random.seed(3)
    out_csv, trace, labels = tmp_path / "output.csv", tmp_path / "output_trace.jsonl", tmp_path / "labels.csv"
    cols = ["issue", "status", "request_type", "confidence_score"]
    with open(out_csv, "w", newline="") as o, open(labels, "w", newline="") as lab, open(trace, "w") as tr:
        wo, wl = csv.DictWriter(o, fieldnames=cols), csv.DictWriter(lab, fieldnames=["issue", "status", "request_type"])
        wo.writeheader(); wl.writeheader()
        for i in range(120):
            raw = random.random()
            ok = random.random() < raw
            status = "replied"
            wo.writerow(dict(issue=f"ticket {i}", status=status, request_type="product_issue", confidence_score=round(raw, 2)))
            wl.writerow(dict(issue=f"ticket {i}", status=status if ok else "escalated", request_type="product_issue"))
            tr.write(json.dumps(dict(ticket=i + 1, status=status, confidence_raw=raw, request_type="product_issue",
                                     risk_level="low", threat_type="none", n_chunks=3)) + "\n")
    try:
        main(["evaluate", "--output", str(out_csv), "--labels", str(labels)])
    except SystemExit as exc:
        assert exc.code == 0
    assert '"status_accuracy"' in capsys.readouterr().out

    save = tmp_path / "calibration.json"
    try:
        main(["calibrate", "--output", str(out_csv), "--labels", str(labels), "--save", str(save)])
    except SystemExit as exc:
        assert exc.code == 0
    saved = json.loads(save.read_text())
    assert saved["version"] == 1 and saved["meta"]["n_train"] == 120


# --- Excel / PowerShell write a byte-order mark; it used to silently blank every ticket -------------------- #
def test_ticket_csv_with_a_bom_is_read_correctly(tmp_path):
    """Regression: the first header became '\\ufeffIssue', so every ticket's Issue read as None."""
    from citedesk.runner import read_tickets
    p = tmp_path / "t.csv"
    p.write_bytes(b"\xef\xbb\xbf" + b'Issue,Subject,Company\n"[{""role"":""user"",""content"":""hi""}]",s,Claude\n')
    rows = read_tickets(p)
    assert list(rows[0]) == ["Issue", "Subject", "Company"] and rows[0]["Issue"].startswith("[{")


def test_labels_csv_saved_by_excel_still_joins(tmp_path):
    """An Excel 'CSV UTF-8' save of labels.csv must still match predictions in `evaluate`."""
    import csv, json
    from citedesk.evaluation.dataset import build_eval_table
    issue = json.dumps([{"role": "user", "content": "hello"}])
    out, trace, labels = tmp_path / "o.csv", tmp_path / "t.jsonl", tmp_path / "l.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["issue", "subject", "status", "request_type", "confidence_score"])
        w.writeheader(); w.writerow(dict(issue=issue, subject="s", status="replied", request_type="invalid", confidence_score=0.5))
    trace.write_text(json.dumps(dict(ticket=1, status="replied", confidence_raw=0.5, request_type="invalid", risk_level="low",
                                     threat_type="none", n_chunks=1, escalation_rule="none")) + "\n")
    with open(labels, "w", newline="", encoding="utf-8-sig") as fh:          # writes the BOM, like Excel
        w = csv.DictWriter(fh, fieldnames=["issue", "status"]); w.writeheader(); w.writerow(dict(issue=issue, status="replied"))
    assert len(build_eval_table(out, trace, labels)) == 1


def _write_eval_fixture(tmp_path, informative: bool):
    import csv, random
    rnd = random.Random(11)
    out_csv, trace, labels = tmp_path / "output.csv", tmp_path / "output_trace.jsonl", tmp_path / "labels.csv"
    with open(out_csv, "w", newline="") as o, open(labels, "w", newline="") as lab, open(trace, "w") as tr:
        wo = csv.DictWriter(o, fieldnames=["issue", "status", "request_type", "confidence_score"])
        wl = csv.DictWriter(lab, fieldnames=["issue", "status"])
        wo.writeheader(); wl.writeheader()
        for i in range(120):
            raw = rnd.random()
            right = rnd.random() < (raw if informative else 0.8)     # informative: correctness tracks the score
            wo.writerow(dict(issue=f"ticket {i}", status="replied", request_type="product_issue", confidence_score=round(raw, 2)))
            wl.writerow(dict(issue=f"ticket {i}", status="replied" if right else "escalated"))
            tr.write(json.dumps(dict(ticket=i + 1, status="replied", confidence_raw=raw, request_type="product_issue",
                                     risk_level="low", threat_type="none", n_chunks=3)) + "\n")
    return out_csv, labels


def test_calibrate_tells_you_when_the_score_is_informative(tmp_path, capsys):
    out_csv, labels = _write_eval_fixture(tmp_path, informative=True)
    with pytest.raises(SystemExit) as exc:
        main(["calibrate", "--output", str(out_csv), "--labels", str(labels), "--save", str(tmp_path / "c.json")])
    assert exc.value.code == 0
    assert "Verdict: informative" in capsys.readouterr().out


def test_calibrate_warns_loudly_when_the_score_adds_nothing(tmp_path, capsys):
    out_csv, labels = _write_eval_fixture(tmp_path, informative=False)
    with pytest.raises(SystemExit) as exc:
        main(["calibrate", "--output", str(out_csv), "--labels", str(labels), "--save", str(tmp_path / "c.json")])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "Verdict: NOT informative" in text and "base rate" in text and "Do not present this score" in text
