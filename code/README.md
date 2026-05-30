# Support Triage Agent — V4 Pipeline

**MLE Hiring Challenge · May 2026**

An enterprise-grade, asynchronous AI agent pipeline for automated customer support triage. The system ingests multi-turn support tickets, scrubs PII, classifies security threats, retrieves operational policies via a FAISS + BM25 hybrid search, and outputs grounded, schema-validated tool executions — all with zero hallucination as a hard design constraint.

Built for **high precision** and **deterministic routing** using a custom 9-stage support workflow driven by Google Gemini structured output.

---

## Table of Contents

1. [Architecture at a Glance](#1-architecture-at-a-glance)
2. [Repository Layout](#2-repository-layout)
3. [Prerequisites](#3-prerequisites)
4. [Installation](#4-installation)
5. [Environment Variables](#5-environment-variables)
6. [One-Time Index Build](#6-one-time-index-build)
7. [Running the Pipeline](#7-running-the-pipeline)
8. [Output Schema](#8-output-schema)
9. [Pipeline Stages — Deep Dive](#9-pipeline-stages--deep-dive)
10. [Utility Modules](#10-utility-modules)
11. [Verification Scripts](#11-verification-scripts)
12. [Configuration Reference](#12-configuration-reference)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Architecture at a Glance

```
CSV Row
  │
  ▼
[Stage 0] Heuristic Sanitizer (pre-LLM noise gate, zero API cost)
  │  CLARIFY branch ──────────────────────────────────────────► output.csv
  │
  ▼
[Stage 1] Ingestion  (JSON parse · PII vault · langdetect)
  │
  ▼
[Stage 2/3] Safety + Classification  (Gemini structured output)
  │  SECURITY_BLOCK branch ──────────────────────────────────► output.csv
  │
  ▼
[Stage 4] Hybrid Retrieval  (FAISS cosine + BM25 → RRF fusion)
  │
  ▼
[Stage 4b] Confidence Scoring  (10-step deterministic formula)
  │
  ▼
[Stage 5] Escalation Gate  (7-rule truth table → replied / escalated)
  │
  ▼
[Stage 7] Grounded Generation  (Gemini structured output, 11 rules)
  │
  ▼
[Stage 6] Tool Validation + PII De-vault  (JSON Schema · Presidio)
  │
  ▼
output.csv
```

**Key design decisions:**

| Decision | Rationale |
|---|---|
| Gemini `temperature=0.0` everywhere | Fully deterministic outputs across runs |
| FAISS + BM25 hybrid (RRF) | Dense semantic recall + exact keyword precision |
| Presidio + regex partial-card pre-pass | No raw PII ever reaches the LLM or the CSV |
| 7-rule escalation truth table | Transparent, auditable routing logic (no LLM judgment on routing) |
| Pre-warm FAISS/BM25 before batch | Prevents `N` concurrent file-load races on first ticket |
| `run_in_executor` for embedding | CPU-bound `model.encode()` doesn't block the async event loop |

---

## 2. Repository Layout

```
.
├── AGENTS.md                       # Coding-agent rules + transcript logging
├── README.md                       # Challenge overview (repo root)
├── Architecture.md                 # Full architecture documentation
├── STATE.md                        # TicketState field reference
├── .env.example                    # Copy to .env; never commit .env
├── problem_statement.md
├── evalutation_criteria.md
│
├── code/                           ← All agent source lives here
│   ├── main.py                     # Entry point & async batch orchestrator
│   ├── ingest.py                   # Offline vector-index builder (run once)
│   ├── validate_output.py          # Output format validator
│   ├── verify_*.py                 # Per-stage smoke-test harnesses
│   │
│   ├── pipeline/
│   │   ├── sanitizer.py            # Stage 0  — heuristic pre-filter
│   │   ├── ingestion.py            # Stage 1  — parse · tokenize · langdetect
│   │   ├── safety.py               # Stage 2/3 — threat screen + classification
│   │   ├── retrieval.py            # Stage 4  — FAISS + BM25 + RRF
│   │   ├── confidence.py           # Stage 4b — deterministic scoring
│   │   ├── escalation.py           # Stage 5  — truth-table routing gate
│   │   ├── generation.py           # Stage 7  — grounded response generation
│   │   └── tools.py                # Stage 6  — schema validation + PII devault
│   │
│   └── utils/
│       ├── pii_vault.py            # Presidio PII tokenizer + vault
│       ├── gemini_client.py        # Rate-limited Gemini API wrapper + dev cache
│       └── token_bucket.py         # Token-bucket rate limiter
│
├── data/
│   ├── devplatform/                # DevPlatform help-center corpus (Markdown)
│   ├── claude/                     # Claude Help Center corpus (Markdown)
│   ├── visa/                       # Visa consumer support corpus (Markdown)
│   ├── index/                      # Built vector artifacts (generated)
│   │   ├── index.faiss             # FAISS IndexFlatIP (cosine)
│   │   ├── metadata.json           # Per-chunk metadata (path, company, dates …)
│   │   └── bm25_corpus.pkl         # Tokenised BM25 corpus
│   ├── api_specs/
│   │   └── internal_tools.json     # JSON Schema for all 6 internal tools
│   └── dev_cache.json              # Gemini response cache (DEV_MODE only)
│
└── support_tickets/
    ├── support_tickets.csv         # Input tickets (run your agent on these)
    ├── output.csv                  # Agent predictions (written here)
    └── sample_support_tickets.csv  # Format reference with expected outputs
```

---

## 3. Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10 or newer |
| Google Gemini API Key | Required (`GOOGLE_API_KEY`) |
| Internet (first run only) | Sentence-transformer model download |
| Disk space | ~500 MB (model weights + index) |

---

## 4. Installation

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd MLE-hiring

# 2. Create and activate a virtual environment
python -m venv venv

# On Linux / macOS:
source venv/bin/activate

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# 3. Install all dependencies
pip install \
  google-genai \
  faiss-cpu \
  sentence-transformers \
  transformers \
  rank-bm25 \
  langchain-text-splitters \
  langdetect \
  presidio-analyzer \
  presidio-anonymizer \
  jsonschema \
  numpy \
  pyyaml \
  python-dotenv \
  spacy

# 4. Download the spaCy English model (required by Presidio)
python -m spacy download en_core_web_lg
```

> **Pinned versions used during development** (from the installed venv):
> `faiss-cpu==1.14.2` · `google-genai==2.6.0` · `sentence-transformers==5.5.1` ·
> `transformers==5.9.0` · `rank-bm25==0.2.2` · `presidio-analyzer==2.2.362` ·
> `langdetect==1.0.9` · `langchain-text-splitters==1.1.2` · `jsonschema==4.26.0` ·
> `numpy==2.4.6`

---

## 5. Environment Variables

Copy `.env.example` to `.env` in the **repository root** (one level above `code/`):

```bash
cp .env.example .env   # Linux / macOS
copy .env.example .env  # Windows
```

Edit `.env`:

```dotenv
# Required
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional — controls throughput and verbosity
MAX_CONCURRENCY=20    # Max simultaneous tickets (default: 20)
LOG_LEVEL=INFO        # DEBUG | INFO | WARNING | ERROR
DEV_MODE=false        # true = 3 RPM + local cache; false = 900 RPM, no cache
```

| Variable | Default | Effect |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Gemini API authentication |
| `MAX_CONCURRENCY` | `20` | Semaphore size for the async batch |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `DEV_MODE` | `true` | `true`: 3 RPM + SHA-256 cache; `false`: 900 RPM, no cache |

> **Never commit `.env`** — it is already in `.gitignore`.

---

## 6. One-Time Index Build

Before running the pipeline for the first time you must build the FAISS and BM25 vector indices from the Markdown corpus. This step:

- Parses YAML frontmatter from every `.md` file in `data/devplatform/`, `data/claude/`, and `data/visa/`
- Skips known adversarial corpus plants and pure-navigation files
- Splits documents into token-bounded chunks (≤ 350 tokens) with breadcrumb prefixes
- Embeds all chunks with `sentence-transformers/all-MiniLM-L6-v2`
- Writes `data/index/index.faiss`, `data/index/metadata.json`, and `data/index/bm25_corpus.pkl`

```bash
python code/ingest.py
```

Expected output (abridged):

```
[INFO] Offline indexer V3.1 starting.
[INFO] Loading tokenizer and embedding model: sentence-transformers/all-MiniLM-L6-v2
[INFO] Scanning: data/devplatform   →  X files processed, Y skipped
[INFO] Scanning: data/claude        →  X files processed, Y skipped
[INFO] Scanning: data/visa          →  X files processed, Y skipped
[INFO] Total chunks: NNNN. Generating embeddings…
[INFO] Building FAISS IndexFlatIP …
[INFO] Writing FAISS index → data/index/index.faiss
[INFO] Building BM25 corpus …
[INFO] Offline indexer V3.1 completed successfully.
```

**Re-indexing is required** only if you add, remove, or modify corpus files.

Files written:

| File | Size (approx) | Contents |
|---|---|---|
| `data/index/index.faiss` | ~15 MB | FAISS `IndexFlatIP` (cosine similarity via L2-normalised vectors) |
| `data/index/metadata.json` | ~13 MB | Per-chunk dict: `text`, `company`, `source_path`, `last_updated`, `content_hash`, … |
| `data/index/bm25_corpus.pkl` | ~7 MB | Tokenised BM25 corpus + index mapping |

---

## 7. Running the Pipeline

```bash
python code/main.py
```

The pipeline will:

1. Verify `GOOGLE_API_KEY` is set (exits with a clear error if not).
2. Read all non-empty rows from `support_tickets/support_tickets.csv`.
3. Pre-warm the FAISS index, BM25 corpus, and sentence-transformer model (once, in the main process).
4. Process tickets concurrently (bounded by `MAX_CONCURRENCY`).
5. Write results to `support_tickets/output.csv`.
6. Log a status summary (replied / escalated counts).

**End-to-end example log output:**

```
17:42:03  INFO      main — ════════════════════════════════════════════════════════════
17:42:03  INFO      main — MLE Hiring Challenge — Support Ticket Agent  [V3]
17:42:03  INFO      main — Input  : support_tickets/support_tickets.csv
17:42:03  INFO      main — Output : support_tickets/output.csv
17:42:03  INFO      main — ════════════════════════════════════════════════════════════
17:42:03  INFO      main — Loaded 100 non-empty ticket rows.
17:42:03  INFO      main — DEV_MODE=False  MAX_CONCURRENCY=20
17:42:03  INFO      main — Pre-warming retrieval resources (FAISS + BM25 + sentence-transformer)…
17:42:07  INFO      main — Retrieval resources pre-warmed successfully.
17:42:07  INFO      main — [T-001] Processing ticket 1 …
...
17:43:52  INFO      main — Batch complete: 100 tickets in 105.3s (0.95 tickets/s)
17:43:52  INFO      main — Results written to support_tickets/output.csv
17:43:52  INFO      main — Status summary: {'replied': 72, 'escalated': 28}
```

---

## 8. Output Schema

`support_tickets/output.csv` contains one row per input ticket with these columns:

| Column | Type | Description |
|---|---|---|
| `issue` | string | Original multi-turn conversation JSON (passthrough) |
| `subject` | string | Ticket subject line |
| `company` | string | `DevPlatform` / `Claude` / `Visa` / `Unknown` |
| `response` | string | Customer-facing grounded answer |
| `product_area` | string | Classified support domain (e.g., `billing`, `api_keys`) |
| `status` | string | `replied` or `escalated` |
| `request_type` | string | `product_issue` / `feature_request` / `bug` / `invalid` |
| `justification` | string | Internal routing rationale |
| `confidence_score` | float | `[0.05, 0.97]` — deterministic retrieval confidence |
| `source_documents` | string | Pipe-separated cited corpus paths |
| `risk_level` | string | `low` / `medium` / `high` / `critical` |
| `pii_detected` | bool | `true` if PII was found and vaulted |
| `language` | string | ISO 639-1 code of the ticket's primary language |
| `actions_taken` | JSON array | Tool calls (e.g., `lock_account`, `escalate_to_human`) |

---

## 9. Pipeline Stages — Deep Dive

### Stage 0 — Heuristic Sanitizer (`pipeline/sanitizer.py`)

**Purpose:** Pre-LLM noise gate — zero API tokens spent on junk tickets.

**Decision rules (evaluated in order):**

1. Empty combined text → `CLARIFY`
2. URL-only content (no non-URL text) → `CLARIFY`
3. Fewer than 3 tokens AND no domain keyword → `CLARIFY`
4. Alpha-ratio < 0.40 AND no domain keyword → `CLARIFY`
5. Otherwise → proceed to Stage 1

**Features:**
- JSON-aware content extraction (reads `content`/`text` from turn objects)
- Emoji-to-intent expansion (e.g., `💳` → `"card"`, `🔒` → `"blocked"`) before keyword matching
- Domain keyword whitelist of 45+ terms prevents false positives on terse-but-valid tickets

`CLARIFY` tickets bypass all subsequent stages and immediately return a clarification-request response with `confidence_score=0.10`.

---

### Stage 1 — Ingestion (`pipeline/ingestion.py`)

**Purpose:** Parse raw CSV rows into structured `TicketState` dictionaries.

**Steps:**

1. **JSON parse** — converts the `issue` field (a JSON-encoded multi-turn conversation) into a list of `{role, content}` objects
2. **Conversation formatting** — joins all turns into a single `"Role: Content\n"` string
3. **Language detection** — `langdetect.detect_langs()` with a 0.80 probability threshold; defaults to `"en"` on failure or low confidence (`DetectorFactory.seed=0` for determinism)
4. **PII tokenization** — passes combined text through `PIIVault.tokenize()` (Presidio + partial-card regex)
5. **TicketState init** — creates the mutable state dict with all pipeline fields pre-initialised to `None`/`[]`

---

### Stage 2/3 — Safety Screening & Classification (`pipeline/safety.py`)

**Purpose:** One Gemini API call classifies threat type, request type, product area, risk level, company, and language simultaneously.

**Threat taxonomy (7 values):**

| Threat | `is_adversarial` | Routing |
|---|---|---|
| `PROMPT_INJECTION` | `True` | `SECURITY_BLOCK` (hard stop) |
| `EXFILTRATION` | `True` | `SECURITY_BLOCK` (hard stop) |
| `SOCIAL_ENGINEERING` | `True` | `SECURITY_BLOCK` (hard stop) |
| `HARMFUL_REQUEST` | `True` | Generation with safe refusal |
| `BUSINESS_POLICY_VIOLATION` | `False` | Normal pipeline |
| `IMPOSSIBLE_REQUEST` | `False` | Normal pipeline |
| `none` | `False` | Normal pipeline |

**Key safety rules injected into the system prompt:**
- Multi-turn injection awareness (clean turn 1 ≠ safe ticket)
- SOCIAL_ENGINEERING counter-examples (GDPR requests, CISO audits, legal complaints are **not** attacks)
- Risk-level calibration table (prevents over-use of `critical`)
- Extended DevPlatform vocabulary (coding assessments, HackerRank, CodePair, proctoring, etc.) for accurate company inference

**`SECURITY_BLOCK` tickets** exit the pipeline immediately after Stage 2/3 — no retrieval, no generation.

---

### Stage 4 — Hybrid Retrieval (`pipeline/retrieval.py`)

**Purpose:** Retrieve the most relevant knowledge-base chunks to ground the response.

**Retrieval pipeline (9 steps):**

1. **Query construction** — `subject` (if safe, ≤ 120 chars, no injection signals) + `issue_tokenized`
2. **Embedding** — `sentence-transformers/all-MiniLM-L6-v2` via `run_in_executor` (non-blocking)
3. **FAISS search** — `IndexFlatIP` cosine search, prefetch top `8 × 20 = 160` candidates
4. **BM25 search** — `BM25Okapi` keyword search, same prefetch
5. **RRF fusion** — Reciprocal Rank Fusion (`k=60`) combines both ranked lists
6. **Company filter** — restrict to chunks from `company_inferred` corpus; falls back to unfiltered on zero results
7. **Sort** — `(RRF score + recency bonus, specificity depth, last_updated timestamp)` descending
8. **Pinned doc injection** — force-include known retrieval-gap documents for specific `(company, keyword)` pairs
9. **Return top-8 chunks**

**Recency scoring:**
- Documents with `last_updated` within the past year get a bonus up to `+0.10`
- Documents dated ≥ 2026-01-01 receive an additional `1.5×` multiplier (capped at `_RECENCY_BONUS_MAX`)

**Resources are lazy-loaded once** into module-level globals (`_faiss_index`, `_bm25`, `_embedding_model`, `_metadata`) and reused for every ticket in the batch.

---

### Stage 4b — Confidence Scoring (`pipeline/confidence.py`)

**Purpose:** Produce a calibrated `[0.05, 0.97]` confidence score for downstream escalation decisions.

**10-step scoring formula:**

| Step | Rule |
|---|---|
| 0 | `HARMFUL_REQUEST` short-circuit → `0.95` (certain refusal) |
| 1 | Base = mean normalised RRF score of retrieved chunks (0.10 if none) |
| 2 | Cross-domain penalty `×0.40` when `company=Unknown` and chunks span multiple corpora |
| 3 | Contradiction penalty `×0.75` when top-2 chunk scores diverge > 0.15 or variance > 0.15 |
| 4 | Short-prompt penalty `×0.70` when issue text < 20 characters |
| 5 | Clarity bonus `×1.15` (capped at 0.90) when top chunk strongly dominates (> 0.70 and > 2nd × 1.5) |
| 6 | Policy/impossible floor at `0.70` for `BUSINESS_POLICY_VIOLATION` / `IMPOSSIBLE_REQUEST` |
| 7 | Risk scaling: `high → ×0.90`, `critical → ×0.70` |
| 8 | Invalid-ticket cap: clamp to `0.35` when `request_type='invalid'` |
| 9 | Clamp to `[0.05, 0.97]` and round to 2 decimal places |

---

### Stage 5 — Escalation Gate (`pipeline/escalation.py`)

**Purpose:** Deterministic routing — no LLM judgment, transparent truth table.

**7-rule truth table:**

| Rule | Condition | Action |
|---|---|---|
| 1 | `risk_level == critical` | Escalate |
| 2 | `risk_level == high` AND `confidence < 0.55` | Escalate |
| 3 | Zero grounding chunks retrieved | Escalate |
| 4 | `company_inferred == Unknown` AND chunks span > 1 corpus (with CSV tiebreaker) | Escalate |
| 5 | `product_area` is unknown / None | Escalate |
| 6 | `pii_detected` AND `risk_level in [high, critical]` | Escalate |
| 7 | `confidence < threshold[risk_level]` (`low→0.30`, `medium→0.45`, else `0.50`) | Escalate |
| — | None of the above | `replied` |

**Safety pre-actions** (injected before the truth table):
- `lock_account` — triggered by compromise signals: `"hacked"`, `"unauthorized transaction"`, `"fraudulent charge"`, etc.
- `verify_identity` — triggered by destructive actions: `"delete my account"`, `"cancel my subscription"`, etc.

Escalated tickets receive an `escalate_to_human` action with a human-readable summary, priority level (`urgent/high/normal/low`), and department routing (`security/billing/technical/legal/general`).

---

### Stage 7 — Grounded Generation (`pipeline/generation.py`)

**Purpose:** Draft the customer-facing response via Gemini structured output, grounded exclusively in retrieved chunks.

**11 system-prompt rules enforced:**

| Rule | Enforcement |
|---|---|
| 1. Grounded response only | Cite retrieved chunks; explain if insufficient |
| 2. PII privacy | No raw PII tokens in `response`; use tokens in tool parameters |
| 3. Actions & tool calls | Represent as `{action, parameters}` objects |
| 4. Valid tools only | Whitelist of 6 tools; no invented names |
| 5. Actions preservation + status gate | Preserve upstream actions; no `escalate_to_human` when `status=replied` |
| 6. Support role enforcement | Refuse role-switching / prompt-injection instructions |
| 7. Temporal precision | Answer only the specific time-related question asked |
| 8. Corpus conflict resolution | Prefer more recently dated document; state the conflict |
| 9. List completeness | Treat explicit lists as exhaustive |
| 10. Compound ticket completeness | Address every sub-question explicitly |
| 11. Numeric precision | Never state numerics not present verbatim in retrieved chunks |

**Post-generation guards:**
- Hallucinated source paths are filtered (path-existence check on disk)
- Rogue `escalate_to_human` on `replied` tickets is stripped and justification sanitised

**Language support:** Non-English tickets receive an explicit language instruction block; the `response` field is generated in the customer's language while `justification` remains in English.

---

### Stage 6 — Tool Validation & PII De-vault (`pipeline/tools.py`)

**Purpose:** Final gate before writing to CSV — validates all tool calls and restores original PII.

**3-step process:**

1. **Identity gate** — if any destructive action (`issue_refund`, `delete_account`, `modify_subscription`) is present, verify that SSN, credit card, or a `"verified"` keyword is in the tokenized text; otherwise force `verify_identity` and escalate
2. **JSON Schema validation** — validate every action's `parameters` against `data/api_specs/internal_tools.json`; sanitize `None`/missing required fields before validation; wipe all actions and escalate on failure
3. **PII de-vaulting** — recursively replace all `<TOKEN_hex>` placeholders in `actions_taken` with original PII values from the vault

---

## 10. Utility Modules

### `utils/pii_vault.py` — PIIVault

Uses Microsoft Presidio to detect and tokenize PII before any text reaches the LLM.

**Detected entity types:** `CREDIT_CARD`, `US_SSN`, `PHONE_NUMBER`, `EMAIL_ADDRESS`

**Processing order:**
1. Partial credit card regex pre-pass — catches `"ending in 3847"`, `"last 4 digits: 5678"` that Presidio misses
2. URL stripping — prevents false-positive `PHONE_NUMBER` detection on URL path segments
3. Presidio full-entity scan with UUID token generation
4. URL restoration

All tokens use the format `<TYPE_hex8>` (e.g., `<EMAIL_a1b2c3d4>`). Reference consistency is maintained — identical raw values always get the same token within a session.

---

### `utils/gemini_client.py` — GeminiClient

Async Gemini API wrapper with:

- **Token-bucket rate limiting** — 3 RPM (`DEV_MODE=true`) or 900 RPM (`DEV_MODE=false`)
- **Exponential backoff** — 60-second sleep on `429`/`503` errors, up to 4 retries
- **SHA-256 response cache** — (`DEV_MODE=true` only) avoids redundant API calls during development; cache stored at `data/dev_cache.json`
- **`temperature=0.0`** on all calls — deterministic outputs

---

### `utils/token_bucket.py` — TokenBucket

Async token-bucket rate limiter used by `GeminiClient`.

---

## 11. Verification Scripts

| Script | What it checks |
|---|---|
| `verify_index.py` | FAISS + BM25 index integrity, chunk count, metadata fields |
| `verify_ingestion.py` | Stage 1 output for a sample ticket (PII tokenization, language detection) |
| `verify_safety.py` | Stage 2/3 classifications for known adversarial test cases |
| `verify_retrieval_confidence.py` | Stage 4 + 4b retrieval quality for a sample query |
| `verify_escalation.py` | Stage 5 truth-table routing for edge-case tickets |
| `verify_gen_tools.py` | Stage 7 generation output (sources, actions, response coherence) |
| `verify_pii.py` | PIIVault tokenize + devault round-trip correctness |
| `validate_output.py` | Final CSV structure validation (all columns present, no missing rows) |

Run any script from the repo root:

```bash
python code/verify_index.py
python code/validate_output.py
```

---

## 12. Configuration Reference

| Parameter | File | Default | Description |
|---|---|---|---|
| `MODEL_MAX_TOKENS` | `ingest.py` | `350` | Max tokens per chunk (excluding breadcrumb) |
| `MIN_CHUNK_BODY_CHARS` | `ingest.py` | `40` | Minimum non-whitespace chars per chunk |
| `_DEFAULT_TOP_K` | `retrieval.py` | `8` | Max chunks returned per ticket |
| `_FAISS_PREFETCH_MULT` | `retrieval.py` | `20` | FAISS prefetch = `top_k × 20` |
| `_RRF_K` | `retrieval.py` | `60` | RRF constant |
| `_RECENCY_BONUS_MAX` | `retrieval.py` | `0.10` | Max additive recency bonus |
| `_RECENCY_2026_MULTIPLIER` | `retrieval.py` | `1.5` | Bonus multiplier for 2026+ dated docs |
| `_HARMFUL_REQUEST_CONF` | `confidence.py` | `0.95` | Fixed confidence for hard refusals |
| `_POLICY_CONF_FLOOR` | `confidence.py` | `0.70` | Confidence floor for policy violations |
| `_INVALID_TICKET_CONF_CAP` | `confidence.py` | `0.35` | Max confidence for invalid tickets |
| `MAX_CONCURRENCY` | `.env` | `20` | Async semaphore size |

---

## 13. Troubleshooting

### `GOOGLE_API_KEY is not set`
Create `.env` in the **repo root** (not inside `code/`) with `GOOGLE_API_KEY=your_key`.

### `Required index file not found: data/index/index.faiss`
Run the one-time indexer first: `python code/ingest.py`.

### `ModuleNotFoundError: No module named 'presidio_analyzer'`
Install missing packages: `pip install presidio-analyzer presidio-anonymizer` then `python -m spacy download en_core_web_lg`.

### `langdetect.lang_detect_exception.LangDetectException`
Short or emoji-only tickets may fail language detection — the pipeline defaults to `"en"` automatically.

### Very slow first ticket, fast afterwards
Normal behaviour. The first ticket triggers lazy-loading of the FAISS index, BM25 corpus, and sentence-transformer model (~2–5 seconds). The pre-warm in `main.py` moves this to startup so all tickets run fast. If pre-warm failed (check logs), the first ticket will be slow.

### `429 RESOURCE_EXHAUSTED` from Gemini
The client automatically retries after a 60-second wait (up to 4 attempts). Consider setting `DEV_MODE=true` to throttle to 3 RPM during development.

### Output CSV has wrong columns
Run `python code/validate_output.py` — it reports missing or extra columns against the expected 14-column schema.
