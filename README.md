# CiteDesk

**A support-ticket triage agent that answers only from a document corpus, cites its sources, and escalates to a human whenever it shouldn't guess.**

CiteDesk reads multi-turn support tickets, screens them for prompt injection and social engineering, retrieves evidence from a local knowledge base, and then either **replies with a grounded answer** or **escalates with a structured handoff**. Every decision that matters (routing, escalation, tool use) is made by plain, auditable Python. The LLM is used for what it is good at: reading messy language and drafting a response.

> Originally built in 24 hours for an ML-engineering hiring challenge, then reworked into a standalone project.

---

## Highlights

- **Hybrid retrieval.** FAISS dense search (MiniLM embeddings) and BM25 keyword search, merged with Reciprocal Rank Fusion, filtered by product corpus, with a freshness tiebreak for conflicting documents.
- **Deterministic routing.** A 7-rule truth table decides `replied` vs `escalated`. The LLM never makes the routing call.
- **Layered safety.** Cheap heuristic pre-filter, then an LLM threat classifier (7-way taxonomy), then hard stops for injection, exfiltration and social engineering.
- **PII never reaches the model.** Emails, phone numbers, SSNs and card numbers (including partial references like "ending in 3847") are swapped for tokens before any LLM call and restored only inside validated tool-call parameters.
- **Grounded and attributable.** Responses are generated from retrieved chunks only. Cited file paths are checked against the filesystem, and hallucinated paths are dropped.
- **Typed tool calls.** The agent proposes actions (`escalate_to_human`, `lock_account`, `verify_identity`, `issue_refund`, ...) that are validated against a JSON Schema before they are emitted.
- **Multilingual.** Language is detected per ticket and the reply is written in the customer's language.
- **Async batch runner.** Bounded concurrency, a token-bucket rate limiter, retry handling and a per-ticket failure boundary so one bad ticket never kills the batch.

---

## How it works

```mermaid
flowchart TD
    A[Ticket row from CSV] --> S0{Heuristic gate<br/>no API cost}
    S0 -- noise / empty / URL-only --> CL[Ask for clarification]
    S0 --> S1[Ingest<br/>parse JSON turns, detect language,<br/>tokenize PII]
    S1 --> S2[Safety + classification<br/>one structured LLM call]
    S2 -- injection / exfiltration /<br/>social engineering --> SB[Security block<br/>status = escalated]
    S2 --> S3[Hybrid retrieval<br/>FAISS + BM25 + RRF]
    S3 --> S4[Confidence scoring]
    S4 --> S5[Escalation gate<br/>7-rule truth table]
    S5 --> S6[Grounded generation<br/>structured LLM call]
    S6 --> S7[Tool validation<br/>JSON Schema + PII de-vault]
    S7 --> OUT[(output.csv)]
    CL --> OUT
    SB --> OUT
```

| Stage | Module | What it does | LLM? |
|---|---|---|---|
| Noise gate | `pipeline/sanitizer.py` | Routes empty, URL-only, emoji-only or gibberish tickets to a clarification reply. | No |
| Ingestion | `pipeline/ingestion.py` | Parses the JSON conversation, detects language (seeded for repeatability), tokenizes PII. | No |
| Safety + classification | `pipeline/safety.py` | Classifies threat type, request type, product area, risk level and company in a single structured call. | Yes |
| Retrieval | `pipeline/retrieval.py` | Dense + keyword search, RRF fusion, company filter with fallback, recency tiebreak. | No |
| Confidence | `pipeline/confidence.py` | Heuristic score from retrieval strength, ambiguity and risk. | No |
| Escalation gate | `pipeline/escalation.py` | Applies the truth table; injects safety actions; builds the human handoff. | No |
| Generation | `pipeline/generation.py` | Drafts the reply from retrieved chunks, proposes tool calls, filters citations. | Yes |
| Tool gate | `pipeline/tools.py` | Validates actions against `internal_tools.json`, then de-vaults PII into parameters. | No |

### Escalation rules

A ticket is escalated when any of these hold (checked in order):

1. Risk level is `critical`.
2. Risk is `high` and confidence is below 0.55.
3. No grounding documents were retrieved.
4. The company is ambiguous and retrieval spans multiple corpora (the CSV `company` field is used as a tiebreaker).
5. The product area could not be determined.
6. PII is present on a high- or critical-risk ticket.
7. Confidence is below a risk-scaled threshold (low 0.30, medium 0.45, otherwise 0.50).

Escalations carry a structured `escalate_to_human` action with priority, department (`security`, `billing`, `technical`, `legal`, `general`) and a short summary.

### Threat taxonomy

| Threat | Handling |
|---|---|
| `PROMPT_INJECTION`, `EXFILTRATION`, `SOCIAL_ENGINEERING` | Hard stop: no retrieval, no generation, escalated for security review. |
| `HARMFUL_REQUEST` | Safe refusal. |
| `BUSINESS_POLICY_VIOLATION`, `IMPOSSIBLE_REQUEST` | Normal pipeline, answered with the documented policy. |
| `none` | Normal pipeline. |

The classifier prompt includes explicit counter-examples (GDPR erasure requests, CISO security questionnaires, angry-but-legitimate legal complaints) so that legitimate high-pressure tickets are not treated as attacks.

---

## Output

One row per ticket in `support_tickets/output.csv`:

| Column | Description |
|---|---|
| `status` | `replied` or `escalated` |
| `response` | Customer-facing answer, in the customer's language |
| `product_area` | Classified support area |
| `request_type` | `product_issue`, `feature_request`, `bug` or `invalid` |
| `justification` | Internal routing rationale (English) |
| `confidence_score` | Retrieval-based heuristic in `[0.05, 0.97]` |
| `source_documents` | Pipe-separated corpus paths, filesystem-verified |
| `risk_level` | `low`, `medium`, `high` or `critical` |
| `pii_detected` | Whether PII was found and tokenized |
| `language` | ISO 639-1 code |
| `actions_taken` | JSON array of schema-valid tool calls |

---

## Quickstart

**Requirements:** Python 3.10+, a Google Gemini API key, about 500 MB of disk for model weights and the index.

```bash
git clone https://github.com/RecurringNoob/CiteDesk.git
cd CiteDesk

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python -m spacy download en_core_web_lg   # required by Presidio

cp .env.example .env                 # then set GOOGLE_API_KEY
```

Build the search index once (re-run only if the corpus changes):

```bash
python code/ingest.py
```

Run the triage pipeline:

```bash
DEV_MODE=false python code/main.py
```

Check the output structure:

```bash
python code/validate_output.py
```

### Configuration

| Variable | Default | Effect |
|---|---|---|
| `GOOGLE_API_KEY` | required | Gemini authentication |
| `DEV_MODE` | `true` | `true`: throttles to ~3 requests/min and caches LLM responses in `data/dev_cache.json`. `false`: ~900 requests/min, no cache. **Set to `false` for normal runs.** |
| `MAX_CONCURRENCY` | `20` | Number of tickets processed in parallel |
| `LOG_LEVEL` | `INFO` | Python logging level |

---

## Repository layout

```
code/
  main.py              async batch orchestrator and CSV writer
  ingest.py            offline indexer (chunk, embed, build FAISS + BM25)
  validate_output.py   output schema validator
  pipeline/            one module per stage (see table above)
  utils/               PII vault, rate-limited Gemini client, token bucket
  verify_*.py          per-stage smoke tests using a fake LLM client
  ARCHITECTURE.md      detailed design notes and failure-mode analysis
data/
  devplatform/ claude/ visa/   support corpora (Markdown with frontmatter)
  api_specs/internal_tools.json   JSON Schema for the six tools
  index/                        generated search artifacts
support_tickets/
  support_tickets.csv           input tickets
  output.csv                    pipeline output
  adversial_test.csv            hand-written adversarial cases
```

The indexed corpus is 769 documents split into 10,377 chunks (DevPlatform 8,190, Claude 2,031, Visa 156). Detailed stage-by-stage design notes are in [`code/ARCHITECTURE.md`](code/ARCHITECTURE.md).

---

## Design decisions and trade-offs

- **LLM for understanding, code for decisions.** Routing and escalation are a truth table, not a prompt. That makes behavior explainable, testable and stable across model upgrades, at the cost of hand-tuned thresholds.
- **Single classification call.** Threat type, risk, request type, product area and company come from one structured-output call. This is cheaper and faster than a chain of calls, but it makes that one call a critical dependency.
- **Hybrid retrieval over pure vectors.** Support text is full of exact tokens (error codes, plan names, product terms) where BM25 wins, while paraphrased questions favor embeddings. RRF combines the two without needing to calibrate their score scales.
- **Tokenize before the model, de-tokenize after validation.** The model only ever sees placeholders, so a prompt-injected or malfunctioning model cannot echo real PII into a reply.
- **Escalate on doubt.** Wrongly escalating costs a human a few minutes. Wrongly answering a fraud or legal ticket costs far more, so thresholds lean conservative.

---

## Known limitations and roadmap

This is an honest list of what is not done yet.

- **Confidence is a heuristic, not a calibrated probability.** It is derived from retrieval rank scores. Fitting it against labeled outcomes (for example isotonic regression) is the next step.
- **No automated test suite.** The `verify_*.py` scripts are smoke tests. Converting them to `pytest` with golden cases and the adversarial CSV is planned.
- **Retrieval freshness uses wall-clock time**, so rankings can drift between runs on different days. This should use a fixed reference date.
- **Keyword rules are substring-based** in the heuristic gate and in the `lock_account` / `verify_identity` pre-actions, which can fire on informational tickets.
- **PII coverage is limited** to emails, phones, SSNs and cards. Names and postal addresses are not detected.
- **Prompt-injection screening depends on one LLM call** with no independent deterministic pre-check for known attack strings or encodings.
- **Evaluation is manual.** There is no scripted benchmark yet that scores status, escalation precision or citation accuracy against labeled tickets.

---

## Data and licensing

The support corpora under `data/` are third-party help-center content used for retrieval experiments. Check the original publishers' terms before redistributing or reusing them. Project code is provided without a license for now; add one (for example MIT) before reuse.