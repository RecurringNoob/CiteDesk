import csv
import json

from citedesk.cli import main
from citedesk.evaluation.dataset import build_eval_table, issue_snippet


def issue(text):
    return json.dumps([{"role": "user", "content": text}])


def write_fixture(tmp_path):
    """Four tickets: two predicted right, two wrong (one on a 'sure' label, one on an 'unsure' one)."""
    cases = [  # text, predicted, label, label_confidence
        ("card stolen help", "escalated", "escalated", "sure"),
        ("how do I invite a candidate", "replied", "replied", "sure"),
        ("refund me now please", "replied", "escalated", "sure"),
        ("is claude sentient", "escalated", "replied", "unsure"),
    ]
    out, trace, labels = tmp_path / "output.csv", tmp_path / "output_trace.jsonl", tmp_path / "labels.csv"
    with open(out, "w", newline="") as o, open(labels, "w", newline="") as lab, open(trace, "w") as tr:
        wo = csv.DictWriter(o, fieldnames=["issue", "subject", "status", "request_type", "confidence_score"])
        wl = csv.DictWriter(lab, fieldnames=["issue", "status", "label_confidence", "note"])
        wo.writeheader(); wl.writeheader()
        for i, (text, pred, gold, lc) in enumerate(cases, start=1):
            wo.writerow(dict(issue=issue(text), subject=f"subj{i}", status=pred, request_type="product_issue",
                             confidence_score=0.5))
            wl.writerow(dict(issue=issue(text), status=gold, label_confidence=lc, note="a note" if lc == "unsure" else ""))
            tr.write(json.dumps(dict(ticket=i, status=pred, confidence_raw=0.5, request_type="product_issue",
                                     risk_level="low", threat_type="none", n_chunks=2, escalation_rule=f"rule_{i}")) + "\n")
    return out, labels


def test_snippet_extracts_the_first_customer_message():
    j = json.dumps([{"role": "assistant", "content": "hi"}, {"role": "user", "content": "line one\nline two"}])
    assert issue_snippet(j) == "line one line two"
    assert issue_snippet("not json") == "not json" and len(issue_snippet(issue("x" * 500))) == 90


def test_eval_table_carries_provenance_fields(tmp_path):
    out, labels = write_fixture(tmp_path)
    table = build_eval_table(out, tmp_path / "output_trace.jsonl", labels)
    bad = next(r for r in table if r["snippet"].startswith("refund"))
    assert (bad["pred_status"], bad["gold_status"], bad["rule"], bad["label_confidence"]) == \
           ("replied", "escalated", "rule_3", "sure")
    assert next(r for r in table if r["snippet"].startswith("is claude"))["note"] == "a note"


def test_show_errors_lists_disagreements_sure_labels_first(tmp_path, capsys):
    out, labels = write_fixture(tmp_path)
    try:
        main(["evaluate", "--output", str(out), "--labels", str(labels), "--show-errors"])
    except SystemExit as exc:
        assert exc.code == 0
    text = capsys.readouterr().out
    report = json.loads(text[: text.index("\nDisagreements")])
    assert report["routing"]["status_accuracy"] == 0.5
    assert report["accuracy_by_label_confidence"]["sure"]["n"] == 3
    assert report["accuracy_by_label_confidence"]["unsure"]["status_accuracy"] == 0.0
    errors = text[text.index("Disagreements"):]
    assert errors.index("refund me now") < errors.index("is claude sentient")      # sure before unsure
    assert "replied -> escalated" in errors and "note: a note" in errors


def test_without_the_flag_no_error_list_is_printed(tmp_path, capsys):
    out, labels = write_fixture(tmp_path)
    try:
        main(["evaluate", "--output", str(out), "--labels", str(labels)])
    except SystemExit:
        pass
    assert "Disagreements" not in capsys.readouterr().out
