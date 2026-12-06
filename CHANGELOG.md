# Changelog

## 0.2.0: portfolio overhaul

Restructured into an installable package (`citedesk`), removed challenge artifacts, fixed the
bugs below, and added a test suite and calibration tooling. Bugs marked ✱ were reproduced against
the original code before being fixed.

### Correctness
- ✱ **Escalation gate skipped rules 5-7** when `company_inferred == "Unknown"` (an `elif` chain).
  A ticket with confidence 0.05 and no product area was marked `replied`. Rules are now an ordered
  list; the company tiebreak resolves and evaluation continues.
- ✱ **Security-blocked tickets never reached a human.** All 15 blocked rows in the original output
  were `escalated` with no `escalate_to_human` action. They now get an urgent `security` handoff.
- ✱ **`HARMFUL_REQUEST` confidence short-circuit was unreachable** (`is_adversarial=True` skipped the
  confidence stage), leaving the score empty. HARMFUL is no longer marked adversarial.
- ✱ **Retrieval was non-deterministic:** recency used `time.time()`. It now uses the newest document
  in the index as a fixed reference. Ties are broken by chunk index; BM25 sorting is stable.
- **Confidence logic contradicted itself:** a "contradiction" penalty and a "clarity" bonus applied to
  the same dominant hit, a variance branch was mathematically unreachable, and normalisation assumed
  a prefetch of 100 while retrieval used 160. Constants are now shared from `config.py`.
- **Company filter ran after ranking**, so the small (~150-chunk) Visa corpus competed with 8k+ chunks for
  candidate slots. Filtering now happens before ranking.
- Failure rows (unexpected exceptions) are now complete and schema-valid.

### Security
- ✱ **Identity gate could be satisfied by the ticket text** (any card/SSN token or the word "verified").
  Destructive tools now require `identity_verified`, which only a trusted upstream may set.
- **PII vault was shared across tickets** and used random tokens. It is now per-ticket with
  deterministic tokens; actions referencing an unknown token are rejected.
- Tokens and raw PII are scrubbed from `response` and `justification`.
- Classifier fails **closed** (the old defaults treated missing fields as `low` risk) and no longer
  writes raw exception text into the output.
- Customer text is delimited as untrusted data in both prompts.
- Citations must come from the chunks retrieved for the ticket, not merely exist on disk.
- A deterministic check escalates replies that state figures absent from the context.
- Upstream safety actions survive generation failures; schema validation is per-action.
- Account locks are decided from customer-authored text with word-boundary, negation- and
  policy-aware matching (`lock_account` used to fire on "Zero Liability" questions).

### Configuration
- `DEV_MODE` defaulted to ON (1 request per 20 s) and was parsed two different ways. All settings now
  live in `config.py`; the default is production-safe.
- Real retry strategy (jittered exponential backoff, request timeout); cache key includes model
  and temperature; cache returns copies.

### Repository
- Removed: challenge brief/rubric, agent-transcript files, committed index (35 MB), zips, dev cache,
  dead `pretrigger.py` (which would auto-issue refunds), pickle-based BM25 corpus (now gzipped JSON).
- Sample-specific fixes moved from code into `corpus_rules.yaml` with a documented reason each.
- Index build is reproducible (sorted traversal, no file mtimes) and writes a manifest.

### Added
- `pytest` suite (~210 tests) and GitHub Actions CI.
- `citedesk` CLI: `run`, `index`, `validate`, `evaluate`, `calibrate`.
- Per-ticket debug trace (`output_trace.jsonl`) recording the rule that fired.
- Confidence calibration pipeline (logistic model over interpretable features, cross-validated).
