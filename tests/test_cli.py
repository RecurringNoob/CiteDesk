import json

from citedesk.cli import build_parser, main


def test_parser_exposes_all_commands():
    p = build_parser()
    for cmd in ("run", "index", "validate"):
        assert p.parse_args([cmd]).command == cmd
    assert p.parse_args(["calibrate", "--labels", "l.csv", "--force"]).force is True


def test_run_requires_an_api_key(monkeypatch, capsys):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    try:
        main(["run"])
    except SystemExit as exc:
        assert exc.code == 1
    assert "GOOGLE_API_KEY" in capsys.readouterr().err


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
