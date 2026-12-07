"""Central configuration.

Every tunable constant and every environment variable is parsed here, once, so
the rest of the code never re-reads ``os.environ`` or disagrees about defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths. Override the project root with CITEDESK_HOME when running from an
# installed (non-editable) package.
# --------------------------------------------------------------------------- #
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("CITEDESK_HOME", PACKAGE_DIR.parent)).resolve()
DATA_DIR = REPO_ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
TOOLS_SPEC_PATH = DATA_DIR / "api_specs" / "internal_tools.json"
CALIBRATION_PATH = DATA_DIR / "calibration.json"
DEV_CACHE_PATH = DATA_DIR / "dev_cache.json"
CORPUS_RULES_PATH = PACKAGE_DIR / "corpus_rules.yaml"
CORPUS_DIRS = ("data/devplatform", "data/claude", "data/visa")

# --------------------------------------------------------------------------- #
# Retrieval (shared by the indexer, retrieval and confidence scoring so the
# normalisation constants can never drift apart again).
# --------------------------------------------------------------------------- #
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Max tokens (breadcrumb + body) per chunk. all-MiniLM-L6-v2 silently truncates input beyond its
# 256-token window (254 + [CLS]/[SEP]), so a larger budget makes the tail of a chunk invisible to
# dense search. The indexer refuses to run if the model's window is smaller than this budget.
CHUNK_TOKEN_BUDGET = 254
RETRIEVAL_TOP_K = 8
FAISS_PREFETCH_MULT = 20
RRF_K = 60
RECENCY_BONUS_MAX = 0.10
RECENCY_WINDOW_DAYS = 365.0
# Documents dated on/after this get a 1.5x recency bonus (capped).
FRESH_DOC_CUTOFF_ISO = "2026-01-01"
FRESH_DOC_MULTIPLIER = 1.5

# --------------------------------------------------------------------------- #
# Routing policy
# --------------------------------------------------------------------------- #
HIGH_RISK_MIN_CONFIDENCE = 0.55
CONFIDENCE_THRESHOLDS = {"low": 0.30, "medium": 0.45}  # others fall back below
DEFAULT_CONFIDENCE_THRESHOLD = 0.50

# What to do with a classified HARMFUL_REQUEST: "replied" sends a safe refusal,
# "escalated" also routes it to a human. Flip this one constant to change it.
HARMFUL_REQUEST_STATUS = "replied"

# Confidence bounds / fixed values. Nothing is ever reported as certain.
CONF_MIN = 0.05
CONF_MAX = 0.97
# A ticket whose company cannot be determined (neither the model nor the CSV could say) is only
# answered from retrieval if the evidence is strong; otherwise a human decides which product it is.
UNKNOWN_COMPANY_MIN_CONFIDENCE = 0.60
HARMFUL_REQUEST_CONF = 0.95
SECURITY_BLOCK_CONF = 0.97
POLICY_CONF_FLOOR = 0.70
INVALID_TICKET_CONF_CAP = 0.35
NO_CHUNKS_BASE_CONF = 0.10

MAX_ISSUE_CHARS = 20_000  # tickets longer than this are truncated before any LLM call


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings read from the environment."""

    dev_mode: bool
    max_concurrency: int
    log_level: str
    model_name: str
    requests_per_minute: float
    request_timeout_s: float
    max_retries: int

    @classmethod
    def from_env(cls) -> "Settings":
        # Production-safe default: DEV_MODE must be switched ON explicitly.
        dev_mode = _env_bool("DEV_MODE", False)
        default_rpm = 3.0 if dev_mode else 900.0
        return cls(
            dev_mode=dev_mode,
            max_concurrency=max(1, int(os.environ.get("MAX_CONCURRENCY", "20"))),
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            model_name=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
            requests_per_minute=float(os.environ.get("GEMINI_RPM", default_rpm)),
            request_timeout_s=float(os.environ.get("GEMINI_TIMEOUT_S", "60")),
            max_retries=max(1, int(os.environ.get("GEMINI_MAX_RETRIES", "5"))),
        )
