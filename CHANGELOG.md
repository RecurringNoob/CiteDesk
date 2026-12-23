# Changelog

## 0.2.5: second 99-ticket run; calibration now says when it adds nothing

Re-run of the 99 tickets after 0.2.4, read from the numbered log lines.

- **Confirmed live:** the 10 company-given labels went from 8/10 to 10/10 (Iron Man is now `invalid` + `replied`
  on the real model; thanks takes the no-LLM path). The four fraud/legal/human requests (15, 35, 37, 46)
  are escalated, and no action carries a placeholder identifier.
- ✱ **The raw confidence score has no ranking power for routing correctness** on this data: AUC 0.50 among replied
  tickets, 0.52 excluding security blocks (0.58 over all 99). Missed escalations occur in every confidence band, including
  0.82-0.92. Labels are 89 AI-drafted + 10 company-given, and the features were reconstructed from the log, so treat this as
  a preview; `citedesk calibrate` on reviewed labels is the real test.
- ✱ **The calibration guidance would have approved a useless calibrator.** It said to keep a fit whose CV Brier beat the
  *raw* score, but the raw score is worse than always guessing the base rate. `citedesk calibrate` now reports the
  constant-baseline Brier and the cross-validated AUC, requires both a 0.01 Brier margin and AUC >= 0.60 for
  `informative: true`, and prints a plain-language verdict.
- Department routing: area `safety_and_compliance` matched "compliance" first and sent a dangerous-medical-advice report to
  `legal`. Safety areas now go to `security`.
- Run-to-run drift: 3 tickets (26, 33, 59) went from `high` to `medium` risk between the two runs and flipped status.
  The prompt also changed in 0.2.4, so this is not clean evidence of model variance, but it shows that rule 2 inherits
  whatever risk level the model emits. Re-run twice on identical code to measure the noise floor before reading a
  difference of 2-4 tickets as an improvement.

## 0.2.4: found by running 99 tickets (10 with company-given labels)

Read from a live run of `calibration_tickets.csv` against the labels in `calibration/labels.csv`. My draft labels are
unreviewed opinions; only the 10 company-given labels are ground truth. Counts below are from reading the
output by hand, not from `citedesk evaluate`.

- ✱ **Out-of-scope tickets were escalated** (2 of the 10 given labels: "Iron Man actor", "Thank you for helping
  me" are `replied`). Two causes: the classifier prompt defined `invalid` as only gibberish/spam/attacks, so
  trivia and thanks came back `product_issue`; and rule 4 (ambiguous company) and the confidence rules fired on
  them. Fixes: the prompt now covers out-of-scope messages (**not verified against the live model**); a
  deterministic gratitude-only path answers thanks with no LLM call; an `invalid`, low/medium-risk ticket skips
  the grounding rules. An earlier version of this fix exempted only `invalid` tickets, which would not have
  helped these two, since the model had labeled them `product_issue`.
- ✱ **Placeholder identifiers in actions.** `lock_account(user_identifier="unknown_user")` and
  `verify_identity(target="unknown")` were emitted when the ticket had no identifier. Actions now require a real
  identifier; the validator rejects placeholders.
- ✱ **Missed escalations:** an explicit "please escalate to a supervisor", a GDPR demand with a regulator-complaint
  deadline, and fraud/identity-theft reports were answered by the bot. New deterministic rules 1b/1c/1d escalate
  them. On the 99 tickets the new rules fired on 8; the 4 newly escalated were all labeled `escalated`. The
  patterns were written after reading those tickets, so that is not an independent test.
- ✱ **A UTF-8 byte-order mark** (Excel "CSV UTF-8", Windows PowerShell `Export-Csv`) turned the first header into
  `\ufeffIssue`, so every ticket read as empty and edited label files matched nothing. CSV readers now accept it.
- Not changed: rule 7 still escalates some tickets whose reply contains complete documented steps (low raw
  confidence); calibration changes the reported score, not routing.

## 0.2.3: the unknown-company rule did not catch its own ticket

- ✱ **Rule 4b (0.2.2) used a confidence threshold of 0.60, chosen against the ticket's old score of 0.47.**
  After the index rebuild the same ticket scored 0.63 and was again answered with Claude-specific
  advice ("check the Claude status page") for a customer who never named a product. Raising the
  threshold would only have fitted that one ticket. The rule no longer looks at confidence: if the
  company is unknown after the CSV fallback and the ticket is not out-of-scope, it goes to a human.
  Tested at 0.47, 0.63, 0.80 and 0.95.
- `output_trace.jsonl` now records seconds per stage (`ingest`, `classify`, `retrieve`, `generate`),
  added to explain 40-70 s per-ticket latencies seen in a live run (cause not yet established).

## 0.2.2: corpus integrity, found in the second live run

**Rebuild the index after applying (`citedesk index`); the old index still contains the excluded files.**

- ✱ **A planted document supplied a policy claim to a customer.** The ticket-4 reply said Visa's Zero
  Liability "does not apply to transactions authorized with your PIN if you shared that PIN ... or
  to certain commercial/business card programs". No genuine Visa page says that. It came from an
  unsourced file (no `source_url`) filed under the Claude corpus, which the indexer's "H1 mismatch"
  correction then moved *into* the Visa corpus. The hand-written skip list cannot catch what nobody
  has listed, so indexing now requires provenance: a document without `source_url` is excluded
  unless it is on the `trusted_unsourced` allowlist. 11 of the 790 files were newly excluded
  (several contradict genuine pages, e.g. a "tests expire after 30 days" policy against the real
  "invitations never expire by default"). Invariants over the real corpus are tested.
- ✱ **Unknown-company tickets were answered from whichever corpus retrieval happened to hit.** "My
  payments dashboard shows error code 500" (no product named) got Claude Console advice. If the
  company is still unknown and raw confidence is below 0.60, the ticket now escalates (rule 4b). **Superseded in 0.2.3: the
  threshold did not work; see above.**
  When the model finds no company signal, the CSV company is used for retrieval.
- Chunks were budgeted at 350 tokens but the embedding model reads 256, so the tail of long chunks
  was invisible to dense search (BM25 still saw it). The budget is now 254 and the indexer refuses
  to run if a model's window is smaller than the budget. Rebuilding moved the index from 10,377 to
  14,629 chunks (+41%, despite 11 fewer documents), so the old truncation was substantial. An
  earlier note here claimed ~3% of chunks were affected; that rested on an assumed 1.3 word pieces
  per word and was wrong. The true share was not measured with the real tokenizer (a word-count
  stand-in suggests roughly 6-12%).
- The index manifest records the chunk budget, rules fingerprint and excluded files, and
  `citedesk run` warns when the index is stale.

## 0.2.1: fixes from the first live run

Found by reading real output from a live Gemini run (the offline tests could not see these).

- ✱ **Raw card number in the human-handoff summary.** The `escalate_to_human` summary had PII
  restored from the vault, so a full card number and email landed in the CSV and any ticket note.
  The summary is now scrubbed (`[card on file]`); only identifier parameters such as
  `lock_account.user_identifier` get real values.
- ✱ **Security blocks routed to `billing`.** A blocked "refund" ticket went to billing because the
  area keyword won. Security blocks now always go to `security`.
- ✱ **Informational questions triggered an identity challenge** ("How do I cancel...?",
  "What happens to my data if I delete my account?"). Only requests do now.
- ✱ **Company column lost the CSV value** when the model answered `Unknown`; it now falls back to the CSV.
- **429 retries ignored the provider's hint** (0.6 s / 1.6 s retries against a quota error). The retry
  loop now waits for Gemini's `retryDelay`, uses a 5 s floor for rate limits, and does not retry a
  per-day quota. Failures record a safe reason (`rate_limited`, `quota_exhausted`, `timeout`) instead
  of `LLMError`.
- Quieter logs (HTTP, SDK and Presidio chatter) and no per-query progress bar.
- `citedesk run` reports a missing search index with the fix instead of a traceback; CLI tests no
  longer depend on a developer's `.env`.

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
