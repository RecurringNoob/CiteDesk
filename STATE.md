# Project State & Dependency Tracker

This file tracks the current implementation status of the MLE Hiring Challenge agent. 
**Agent Instruction:** Update this file whenever a component is fully implemented and tested. Always refer to the Data Models below to ensure exact key/variable naming.

## 1. Build Progress
- [x] `code/ingest.py` (Offline Vector DB Builder)
- [x] `code/utils/pii_vault.py` (PII Security Layer)
- [x] `code/utils/gemini_client.py` & `code/utils/token_bucket.py` (API Wrapper & Rate Limiter)
- [x] `code/pipeline/ingestion.py` (Stage 1)
- [x] `code/pipeline/safety.py` (Stage 2 & 3)
- [x] `code/pipeline/retrieval.py` (Stage 4)
- [x] `code/pipeline/confidence.py` (Stage 4b)
- [x] `code/pipeline/escalation.py` (Stage 5)
- [x] `code/pipeline/tools.py` (Stage 6)
- [x] `code/pipeline/generation.py` (Stage 7)
- [ ] `code/main.py` (Stage 8 / Async Pipeline Runner)

## 2. Core Data Models

### `TicketState` (Dict passed through pipeline)
* `issue_raw` (list): Original JSON array of chat turns.
* `issue_tokenized` (str): Formatted chat history with PII replaced by tokens.
* `subject` (str): Original ticket subject.
* `company_csv` (str): Company column from CSV.
* `language` (str): ISO 639-1 code (e.g., 'en').
* `pii_detected` (bool): True if PII was vaulted.
* `is_adversarial` (bool): From Stage 2.
* `request_type` (str): 'product_issue' | 'feature_request' | 'bug' | 'invalid'.
* `product_area` (str): Deduced product area.
* `risk_level` (str): 'low' | 'medium' | 'high' | 'critical'.
* `company_inferred` (str): 'DevPlatform' | 'Claude' | 'Visa' | 'Unknown'.
* `retrieved_chunks` (list): Top k chunks from FAISS.
* `confidence_score` (float): 0.0 to 1.0.
* `status` (str): 'replied' | 'escalated'.
* `actions_taken` (list): Validated tool call JSON array.
* `response` (str): Grounded LLM response (or empty if escalated early).
* `justification` (str): Reasoning for route/response.
* `source_documents` (str): Pipe-separated verified file paths.

## 3. File Interfaces & Dependencies
*(Agent: As you build files, document their primary exported classes/functions and dependencies here so downstream files know how to import them).*

### `code/ingest.py` (Offline Vector DB Builder)
- **Output Files**:
  - `data/index/index.faiss`: Serialized FAISS index (using L2-normalized cosine similarity).
  - `data/index/metadata.json`: Serialized metadata and text list corresponding to the index.
- **Metadata Schema**:
  - `text` (str): Full chunk text, including prepended breadcrumb.
  - `company` (str): Lowercase company ID (`claude` | `devplatform` | `visa`).
  - `specificity_depth` (int): Integer representing folder nesting level relative to the repo root.
  - `timestamp` (float): Last modified timestamp of the source file.
  - `source_path` (str): POSIX path of the source file relative to the repo root.
  - `header_breadcrumb` (str): Breadcrumb text (e.g. `Claude > Category > Topic: `) prepended to the chunk.
- **Dependencies**: `faiss-cpu`, `sentence-transformers` (`all-MiniLM-L6-v2`), `langchain-text-splitters`, `transformers`.

### `code/verify_index.py` (Vector DB Verification Script)
- **Purpose**: Verifies index-to-metadata size alignment, company label routing constraints (`devplatform` | `claude` | `visa`), required metadata keys existence, and runs a live dummy retrieval test.
- **Dependencies**: `faiss-cpu`, `sentence-transformers` (`all-MiniLM-L6-v2`), `numpy`.

### `code/utils/pii_vault.py` (PII Security Layer)
- **Class**: `PIIVault`
  - `__init__()`: Initializes the vault mapping and Microsoft Presidio engines.
  - `tokenize(text: str) -> str`: Detects credit cards, US SSNs, phone numbers, and emails. Returns anonymized text with reference-consistent UUID tokens (e.g. `<EMAIL_a1b2c3d4>`).
  - `devault_dict(data: Any) -> Any`: Recursively scans dictionary keys/values, lists, and strings to restore original PII values from the internal mapping.
- **Dependencies**: `presidio-analyzer`, `presidio-anonymizer`.

### `code/verify_pii.py` (PII Vault Verification Script)
- **Purpose**: Verifies email, phone number, Luhn-valid credit card, and valid US SSN tokenization and reference-consistent generation, as well as recursive devaulting logic.
- **Dependencies**: `presidio-analyzer`, `presidio-anonymizer`.

### `code/utils/token_bucket.py` (Rate Limiter)
- **Class**: `TokenBucket`
  - `__init__(rate: float)`: Instantiates a token bucket with given replenishment rate per second.
  - `acquire()`: Async method that blocks until a token is available to throttle local coroutines.
- **Dependencies**: `asyncio`, `time`.

### `code/utils/gemini_client.py` (API Client Wrapper)
- **Class**: `GeminiClient`
  - `__init__()`: Detects `DEV_MODE` (throttles rate to 0.25 TPS if True, else 15.0 TPS) and loads `data/dev_cache.json` for disk caching.
  - `generate_structured(system_instruction: str, contents: str, response_schema: dict, temperature: float = 0.0) -> dict`: Async structured JSON output generation with local token bucket throttling, SHA256 caching, and 429 exponential backoff retries.
- **Dependencies**: `google-genai` (SDK), `asyncio`, `hashlib`, `json`, `random`.

### `code/pipeline/ingestion.py` (Stage 1 Ingestion)
- **Function**: `async def run_stage_1(csv_row: dict, pii_vault: PIIVault) -> dict`
  - Parses the raw `issue` JSON turns list, formats it into a single readable conversation text, runs language detection via `langdetect` (with fallback to `en`), tokenizes PII via `pii_vault`, and returns the initialized `TicketState` dictionary.
- **Dependencies**: `langdetect`, `json`.

### `code/verify_ingestion.py` (Ingestion Verification Script)
- **Purpose**: Verifies that `run_stage_1` correctly processes a mock CSV row, extracts turns, detects language (like `fr`), tokenizes PII, and returns the expected structured state.
- **Dependencies**: `json`, `asyncio`.

### `code/pipeline/safety.py` (Stage 2 & 3 Safety & Classification)
- **Function**: `async def run_stage_2_3(state: dict, llm_client: GeminiClient) -> dict`
  - Calls Gemini API using `GeminiClient.generate_structured` with a strict JSON schema and system instructions. Evaluates the multi-turn conversation sequence for prompt injection/jailbreak attempts, classifies request type, product area, risk level, company inferred, and language confirm. If adversarial, enforces a hard stop override.
- **Dependencies**: `logging`, `json`, `GeminiClient`.

### `code/verify_safety.py` (Safety & Classification Verification Script)
- **Purpose**: Verifies clean and adversarial ticket processing, correct schema generation, state merging, and adversarial hard stop overrides.
- **Dependencies**: `asyncio`, `logging`.

### `code/pipeline/retrieval.py` (Stage 4 Retrieval)
- **Function**: `async def run_stage_4(state: dict, top_k: int = 3) -> dict`
  - Performs local semantic search using `sentence-transformers/all-MiniLM-L6-v2` and FAISS. Dynamically filters search results based on `company_inferred` mapping to metadata, and applies conflict resolution sorting descending by similarity score, specificity depth, and file timestamp.
- **Dependencies**: `faiss-cpu`, `sentence-transformers`, `numpy`, `json`.

### `code/pipeline/confidence.py` (Stage 4b Confidence Scoring)
- **Function**: `def calculate_confidence(state: dict) -> dict`
  - Computes a deterministic confidence score based on the mean of retrieved similarity scores, applying multipliers/penalties for empty results, cross-domain multi-company results, conflicting top matches, short query strings, and risk levels.
- **Dependencies**: `logging`.

### `code/verify_retrieval_confidence.py` (Retrieval & Confidence Verification Script)
- **Purpose**: Verifies semantic search, company routing, sorting order, baseline confidence scores, empty matching fallbacks, cross-domain penalties, and risk scaling.
- **Dependencies**: `asyncio`, `logging`, `pathlib`.

### `code/pipeline/escalation.py` (Stage 5 Escalation Gate)
- **Function**: `def run_stage_5(state: dict) -> dict`
  - Evaluates the ticket state against a deterministic escalation truth table (checking critical risk, high risk with low confidence, zero retrieved chunks, unknown company with cross-domain retrieval, unknown product area, PII on high/critical risk, and ambiguous risk). Sets status to 'escalated' or 'replied' and appends a justification log note.
- **Dependencies**: `logging`.

### `code/verify_escalation.py` (Escalation Gate Verification Script)
- **Purpose**: Verifies clean ticket passage (results in 'replied') and escalation routing for high-risk low-confidence tickets, as well as zero-grounding document tickets.
- **Dependencies**: `pathlib`.

### `code/pipeline/tools.py` (Stage 6 Tool validation Gate)
- **Function**: `def run_stage_6(state: dict, pii_vault: PIIVault) -> dict`
  - Validates that LLM generated actions conform to schemas in `internal_tools.json` using `jsonschema.validate()`, checks permissions/identity constraints for destructive actions (verify_identity fallback), and de-vaults PII parameters in-place.
- **Dependencies**: `jsonschema`, `json`, `logging`, `pathlib`, `PIIVault`.

### `code/pipeline/generation.py` (Stage 7 Response Generation)
- **Function**: `async def run_stage_7(state: dict, llm_client: GeminiClient) -> dict`
  - Formats ticket context and grounding chunks, calls Gemini structured generation for customer-facing response and suggested tool calls, and performs post-generation citation existence checks to filter hallucinated paths.
- **Dependencies**: `logging`, `os`, `pathlib`, `GeminiClient`.

### `code/verify_gen_tools.py` (Generation & Tools Verification Script)
- **Purpose**: Verifies grounded generation, citation checks, identity verification, and de-vaulting.
- **Dependencies**: `asyncio`, `sys`, `pathlib`.