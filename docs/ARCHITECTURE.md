# Architecture

CiteDesk turns a support ticket into a decision (`replied` or `escalated`), a grounded
reply, and a list of validated tool calls. The guiding rule: **the LLM reads and writes;
ordinary code decides.**

## Pipeline

```
CSV row
  │
  ├─ Stage 0  sanitizer   heuristic noise gate (no LLM)         ──► clarification reply
  ├─ Stage 1  ingestion   parse turns · detect language · tokenize PII (per-ticket vault)
  ├─ Stage 2/3 safety     ONE structured LLM call: threat, type, area, risk, company
  │                       └─ injection / exfiltration / social engineering ──► SECURITY_BLOCK
  ├─ Stage 4  retrieval   FAISS + BM25 → RRF (skipped for blocked / harmful tickets)
  ├─ Stage 4b confidence  raw heuristic → calibrator → reported score
  ├─ Stage 5  escalation  ordered rule table → replied | escalated (+ handoff action)
  ├─ Stage 7  generation  grounded draft, then deterministic checks on the draft
  └─ Stage 6  tools       identity gate · per-action JSON Schema · de-vault · scrub text
```

Stages run in that order (the "6/7" numbering is historical: generation runs before the tool gate).
`runner.process_ticket` wires them together and never raises: any unexpected error becomes a
complete, valid `escalated` row.

## State

Each ticket is a plain `dict` that stages enrich. The important keys:

| Key | Set by | Meaning |
|---|---|---|
| `issue_tokenized`, `user_text_tokenized` | ingestion | Conversation with PII replaced by tokens; the second holds customer-authored turns only |
| `identity_verified` | **trusted upstream only** | Never derived from ticket text |
| `threat_type`, `risk_level`, `request_type`, `product_area`, `company_inferred` | safety | Validated against enums; invalid output fails closed |
| `retrieved_chunks` | retrieval | Chunks with `rrf_score`, `last_updated_ts` |
| `confidence_raw` / `confidence_score` | confidence | Routing uses raw; the CSV reports the calibrated value |
| `status`, `escalation_rule` | gate (and later guards) | Which rule made the decision, for the trace |

## Escalation rules

Evaluated in order; the first to fire wins (`pipeline/escalation.py`). Rules marked * apply to every
ticket, including out-of-scope ones.

1. `critical` risk *
1b. the customer threatens legal or regulatory action or demands legally binding confirmation *
1c. the customer explicitly asks for an escalation, a supervisor, or a human *
1d. the customer reports a compromise (fraud, unauthorized access, identity theft) *: a human must verify
    the account. A `lock_account` action is added only when a real account identifier is present
2. `high` risk and raw confidence < 0.55 *

*Out-of-scope exemption:* a ticket classified `invalid` at low or medium risk (trivia, thanks, off-topic) is
answered with a polite reply and skips the remaining rules, which are about whether an answer can be grounded.

3. nothing retrieved
4. company ambiguous across corpora (CSV company may break the tie, then evaluation **continues**)
4b. company still unknown: a human decides which product it is. Deliberately not a confidence threshold:
    retrieval confidence measures how well text matched, not which product the customer uses
5. product area unknown
6. PII present on a `high`/`critical` ticket
7. raw confidence below a risk-scaled threshold (low 0.30, medium 0.45, other 0.50)

Gratitude-only messages ("Thank you for helping me") never reach the gate: stage 0 answers them without an
LLM call. Actions never carry placeholder identifiers: no real identifier, no `lock_account` /
`verify_identity` (the validator rejects `unknown` / `unknown_user`).

Special cases: security-blocked tickets skip the rules but still receive an `escalate_to_human`
handoff (department `security`); classified harmful requests get a refusal and no actions
(`HARMFUL_REQUEST_STATUS` in `config.py` switches this to escalate instead).

## Guards applied after generation

- **Citations** must be among the chunks retrieved for that ticket.
- **Figures** (amounts, percentages, durations, limits) must appear in the retrieved context or the
  customer's own message, otherwise the ticket is escalated (`unverified_figures`).
- **Actions** proposed by the model are kept only if the tool exists and is not already present;
  upstream safety actions are never dropped, even if generation fails.

## The tool gate (`pipeline/tools.py`)

1. **Identity gate.** `issue_refund` and `modify_subscription` are replaced with `verify_identity` plus
   a human handoff unless `identity_verified` was set by a trusted system. Text in the ticket
   ("I'm verified", a pasted card number) can never satisfy it.
2. **Per-action validation** against `data/api_specs/internal_tools.json`; one bad action is dropped
   and noted, the rest survive.
3. **Token hygiene.** Actions referencing a PII token missing from this ticket's vault are rejected.
4. **De-vaulting** restores real values only inside validated identifier parameters. The free-text
   `escalate_to_human.summary` is scrubbed instead, so a card number or SSN never reaches a ticket note.
5. **Scrubbing** removes tokens and raw PII from the free-text response and justification.

## PII handling

`utils/pii_vault.py`: one `PIIVault` per ticket. Tokens are numbered per type in order of
appearance (`<EMAIL_1>`), so the same ticket always produces the same prompt. Presidio covers
email, phone, SSN, credit card and IBAN; regex rules cover partial and masked card references
("ending in 3847", `4532-XXXX-XXXX-8901`). Names and postal addresses are **not** detected.

## Retrieval

- Dense: `all-MiniLM-L6-v2`, flat inner-product FAISS index. Sparse: BM25 over a shared tokenizer.
- Company filtering happens **before** ranking, so a small corpus is not crowded out of the
  candidate pool.
- Reciprocal Rank Fusion merges the two lists; a freshness bonus breaks ties between conflicting
  documents. Freshness is measured against the newest document in the index, never the wall clock.
- **Provenance gating.** Genuine scraped pages carry a `source_url` in their frontmatter. With
  `require_source_url: true` (the default in `corpus_rules.yaml`), a document without one is not
  indexed unless it is on the `trusted_unsourced` allowlist. This exists because a live run showed an
  unsourced file, filed under the wrong corpus, supplying an invented policy exception to a
  customer-facing answer. The check proves a document *claims* a source, not that the claim is true:
  someone who can write to `data/` can forge a `source_url`, so treat the corpus as trusted input.
- `corpus_rules.yaml` also lists explicit skips and force-included documents, each with a reason.
- `citedesk index` writes a manifest (embedding model, chunk budget, rules fingerprint, excluded
  unsourced files); `citedesk run` warns when the index no longer matches the code.

## Confidence and calibration

The raw score is a transparent heuristic over retrieval strength, source agreement, risk and
request type (`pipeline/confidence.py`). It measures *retrieval quality*, not *probability of a
correct outcome*; the two diverge (a correctly refused out-of-scope question has weak retrieval).
`citedesk calibrate` fits a small logistic model over interpretable features and stores it in
`data/calibration.json`. Without that file, scores pass through unchanged.
The fit refuses fewer than 50 labeled tickets and reports a cross-validated Brier score so
over-fitting is visible.

```bash
citedesk run      --input tickets.csv --output output/output.csv
citedesk evaluate --output output/output.csv --labels labeled.csv
citedesk calibrate --output output/output.csv --labels labeled.csv
```

Labels CSV columns: `issue`, `status` (`replied`/`escalated`), optionally `request_type`.

## Failure behavior

| Failure | Result |
|---|---|
| Classifier call fails or returns out-of-schema values | `escalated`, no generation, generic reply |
| Retrieval fails | no chunks, so rule 3 escalates |
| Generation fails | `escalated`, generic reply, upstream actions preserved |
| Unexpected exception | complete `escalated` row; batch continues |
| LLM rate limit / timeout | jittered exponential backoff, then fail as above |

## Testing

`pytest` runs 240+ offline tests: a scripted fake LLM, a tiny **real** FAISS + BM25 index, and the
real PII, gate and validator code. End-to-end tests run the full pipeline over `examples/` and
`tests/fixtures/` and assert determinism, per-ticket PII isolation, injection hard-stops and
graceful degradation. The output validator (`citedesk validate`) checks cross-field invariants such
as "every escalated row carries a handoff".

## Known limitations

- Confidence is uncalibrated until you label data and run `citedesk calibrate`.
- Prompt-injection screening relies on one LLM call plus tag-delimiting; there is no independent
  deterministic pre-screen (encodings, homoglyphs).
- PII detection does not cover names or addresses.
- `lock_account` / `verify_identity` keyword rules are English-only.
- The generation stage trusts the retrieved corpus. Provenance gating blocks unattributed documents,
  but cannot detect a forged `source_url` or a poisoned page that was genuinely scraped.
- Index building (`citedesk index`) needs the embedding model and is not covered by the offline tests.
