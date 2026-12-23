"""Command-line interface: ``citedesk <run|index|validate|evaluate|calibrate>``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from citedesk.config import CALIBRATION_PATH, REPO_ROOT, Settings

DEFAULT_INPUT = REPO_ROOT / "examples" / "tickets.csv"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "output.csv"


def _load_env() -> None:
    env = REPO_ROOT / ".env"
    if env.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env)
        except ImportError:
            print("warning: .env found but python-dotenv is not installed", file=sys.stderr)


def _cmd_run(args: argparse.Namespace) -> int:
    from citedesk.runner import run

    if not os.environ.get("GOOGLE_API_KEY"):
        print("error: GOOGLE_API_KEY is not set (put it in .env or export it).", file=sys.stderr)
        return 1
    if not args.input.exists():
        print(f"error: input CSV not found: {args.input}", file=sys.stderr)
        return 1
    if args.concurrency:
        os.environ["MAX_CONCURRENCY"] = str(args.concurrency)
    trace = args.trace or args.output.with_name("output_trace.jsonl")
    try:
        asyncio.run(run(args.input, args.output, trace, Settings.from_env()))
    except FileNotFoundError as exc:  # e.g. the search index has not been built yet
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_index(_: argparse.Namespace) -> int:
    from citedesk.ingest import main as build_index
    build_index()
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from citedesk.validate import validate_files
    return 0 if validate_files(args.output, args.input) else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from citedesk.evaluation.dataset import build_eval_table
    from citedesk.evaluation.metrics import (brier_score, expected_calibration_error,
                                             reliability_bins, routing_report)
    table = build_eval_table(args.output, args.trace or args.output.with_name("output_trace.jsonl"), args.labels)
    if not table:
        print("error: no labeled tickets matched the predictions.", file=sys.stderr)
        return 1
    y = [r["correct"] for r in table]
    conf = [r["raw"] for r in table]
    report = {
        "routing": routing_report([r["pred_status"] for r in table], [r["gold_status"] for r in table]),
        "calibration_raw": {"brier": brier_score(conf, y), "ece": expected_calibration_error(conf, y),
                            "bins": reliability_bins(conf, y)},
    }
    by_conf: dict = {}
    for r in table:
        if r.get("label_confidence"):
            by_conf.setdefault(r["label_confidence"], []).append(r["correct"])
    if by_conf:   # accuracy on labels you are sure of vs. ones you are not
        report["accuracy_by_label_confidence"] = {k: {"n": len(v), "status_accuracy": sum(v) / len(v)}
                                                  for k, v in sorted(by_conf.items())}
    print(json.dumps(report, indent=2))
    if args.show_errors:
        print("\nDisagreements (predicted -> label). 'sure' labels first: those are more likely pipeline errors;"
              "\n'unsure' ones may just be a label to reconsider.\n")
        wrong = sorted((r for r in table if r["pred_status"] != r["gold_status"]),
                       key=lambda r: (r.get("label_confidence") != "sure", r.get("ticket") or 0))
        for r in wrong:
            print(f'#{r.get("ticket")} [{r.get("label_confidence") or "-"}] {r["pred_status"]} -> {r["gold_status"]}'
                  f' | rule={r.get("rule")} | raw={r["raw"]:.2f} | {r["snippet"]}'
                  + (f'\n      note: {r["note"]}' if r.get("note") else ""))
        if not wrong:
            print("(none)")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from citedesk.evaluation.calibrate import fit_calibrator
    from citedesk.evaluation.dataset import build_eval_table
    table = build_eval_table(args.output, args.trace or args.output.with_name("output_trace.jsonl"), args.labels)
    try:
        cal = fit_calibrator(table, l2=args.l2, force=args.force)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(cal.to_json(), indent=2), encoding="utf-8")
    print(json.dumps(cal.meta, indent=2))
    print(f"Saved calibration to {args.save}")
    m = cal.meta
    if m["informative"]:
        print("\nVerdict: informative. Out of sample it beats a flat base-rate guess and ranks correct above incorrect.")
    else:
        print("\nVerdict: NOT informative. Out of sample the fitted score is no better than always predicting the "
              f"base rate ({m['base_rate_correct']:.0%} correct): Brier {m['brier_fitted_cv']:.3f} vs "
              f"{m['brier_constant_baseline']:.3f}, AUC {m['auc_fitted_cv']:.2f} (0.5 = chance).\n"
              "Calibration only rescaled the number; it did not make it say anything about whether routing is right.\n"
              "Do not present this score as a meaningful confidence. Consider deleting the saved file.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="citedesk", description="Grounded support-ticket triage agent.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Triage a CSV of tickets.")
    r.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    r.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    r.add_argument("--trace", type=Path, default=None, help="Debug trace JSONL (default: next to output).")
    r.add_argument("--concurrency", type=int, default=None)
    r.set_defaults(func=_cmd_run)

    sub.add_parser("index", help="Build the search index from data/.").set_defaults(func=_cmd_index)

    v = sub.add_parser("validate", help="Validate an output CSV.")
    v.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    v.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    v.set_defaults(func=_cmd_validate)

    for name, fn, help_ in (("evaluate", _cmd_evaluate, "Score predictions against labeled tickets."),
                            ("calibrate", _cmd_calibrate, "Fit the confidence calibrator.")):
        e = sub.add_parser(name, help=help_)
        e.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        e.add_argument("--trace", type=Path, default=None)
        e.add_argument("--labels", type=Path, required=True,
                       help="CSV with columns: issue, status[, request_type].")
        if name == "evaluate":
            e.add_argument("--show-errors", action="store_true",
                           help="List every ticket whose predicted status differs from its label.")
        if name == "calibrate":
            e.add_argument("--save", type=Path, default=CALIBRATION_PATH)
            e.add_argument("--l2", type=float, default=1.0)
            e.add_argument("--force", action="store_true", help="Allow fitting on < 50 labeled tickets.")
        e.set_defaults(func=fn)
    return p


def main(argv=None) -> None:
    _load_env()
    logging.basicConfig(level=getattr(logging, Settings.from_env().log_level, logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai", "google.genai", "huggingface_hub",
                  "sentence_transformers", "faiss", "tldextract", "urllib3", "filelock", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)   # one warning per NER label otherwise
    args = build_parser().parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
