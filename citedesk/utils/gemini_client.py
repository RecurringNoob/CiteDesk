"""Async Gemini client: rate limiting, retries with jittered backoff, timeouts,
and an optional on-disk response cache for development.

Every stage depends only on the small ``LLMClient`` protocol, so tests (and
other providers) can substitute any object with a ``generate_structured``
coroutine.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from citedesk.config import DEV_CACHE_PATH, Settings
from citedesk.utils.token_bucket import TokenBucket

logger = logging.getLogger("gemini_client")

_RETRYABLE_HINTS = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE")


class LLMClient(Protocol):
    """Minimal interface the pipeline stages rely on."""

    async def generate_structured(
        self,
        system_instruction: str,
        contents: str,
        response_schema: dict,
        temperature: float = 0.0,
        model_name: Optional[str] = None,
    ) -> dict: ...


class LLMError(RuntimeError):
    """Raised when a structured generation fails after all retries.

    ``kind`` is a short, safe-to-log reason: ``rate_limited``, ``quota_exhausted``,
    ``timeout``, ``bad_output`` or ``error``. It never contains provider message text.
    """

    def __init__(self, message: str, kind: str = "error") -> None:
        super().__init__(message)
        self.kind = kind


def failure_reason(exc: BaseException) -> str:
    """Short reason for an LLM failure, suitable for justification text."""
    return exc.kind if isinstance(exc, LLMError) else type(exc).__name__


_RETRY_DELAY_RE = re.compile(
    r"retry[_ ]?(?:delay|in)\W{0,4}(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_MAX_SERVER_HINT_S = 90.0
_RATE_LIMIT_FLOOR_S = 5.0


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Delay suggested by the provider ("retryDelay": "23s" / "retry in 23.4s"), if any."""
    m = _RETRY_DELAY_RE.search(str(exc))
    return min(float(m.group(1)), _MAX_SERVER_HINT_S) if m else None


def is_daily_quota_exhausted(exc: BaseException) -> bool:
    """A per-DAY quota will not clear within a retry window; retrying only wastes time."""
    text = str(exc)
    return "PerDay" in text or "per day" in text.lower()


def classify_failure(exc: BaseException) -> str:
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if isinstance(exc, json.JSONDecodeError):
        return "bad_output"
    if is_daily_quota_exhausted(exc):
        return "quota_exhausted"
    text = str(exc).upper()
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "rate_limited"
    return "error"


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, json.JSONDecodeError)):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    text = str(exc).upper()
    return any(h in text for h in _RETRYABLE_HINTS)


def backoff_delay(attempt: int, base: float = 2.0, cap: float = 60.0) -> float:
    """Exponential backoff with full jitter: U(0, min(cap, base * 2**attempt))."""
    return random.uniform(0, min(cap, base * (2**attempt)))


class GeminiClient:
    """Thin async wrapper around ``google-genai`` with throttling and caching."""

    def __init__(self, settings: Optional[Settings] = None, cache_path: Optional[Path] = None) -> None:
        from google import genai  # imported lazily so tests need no SDK

        self.settings = settings or Settings.from_env()
        self.dev_mode = self.settings.dev_mode
        self.token_bucket = TokenBucket(self.settings.requests_per_minute / 60.0)

        self.cache_path = cache_path or DEV_CACHE_PATH
        self.cache: Dict[str, Any] = {}
        self.cache_lock = asyncio.Lock()
        if self.dev_mode:
            self._load_cache()

        api_key = os.environ.get("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        logger.info(
            "GeminiClient ready: model=%s dev_mode=%s rpm=%.0f",
            self.settings.model_name, self.dev_mode, self.settings.requests_per_minute,
        )

    # -- cache ------------------------------------------------------------ #
    def _load_cache(self) -> None:
        try:
            if self.cache_path.exists():
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                logger.info("Loaded %d cached responses.", len(self.cache))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Ignoring unreadable cache: %s", exc)
            self.cache = {}

    async def _save_cache(self) -> None:
        async with self.cache_lock:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.cache_path)
            except OSError as exc:
                logger.error("Failed to save cache: %s", exc)

    @staticmethod
    def cache_key(model: str, temperature: float, system: str, contents: str, schema: dict) -> str:
        blob = json.dumps(
            {"m": model, "t": temperature, "s": system, "c": contents, "r": schema},
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # -- generation ------------------------------------------------------- #
    async def generate_structured(
        self,
        system_instruction: str,
        contents: str,
        response_schema: dict,
        temperature: float = 0.0,
        model_name: Optional[str] = None,
    ) -> dict:
        from google.genai import types

        model = model_name or self.settings.model_name
        key = ""
        if self.dev_mode:
            key = self.cache_key(model, temperature, system_instruction, contents, response_schema)
            async with self.cache_lock:
                if key in self.cache:
                    return copy.deepcopy(self.cache[key])  # never hand out the shared object

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self.settings.max_retries):
            await self.token_bucket.acquire()
            try:
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(model=model, contents=contents, config=config),
                    timeout=self.settings.request_timeout_s,
                )
                if not response.text:
                    raise ValueError("Empty response text from Gemini.")
                result = json.loads(response.text)
                if self.dev_mode:
                    async with self.cache_lock:
                        self.cache[key] = result
                    await self._save_cache()
                return copy.deepcopy(result)
            except Exception as exc:  # noqa: BLE001 - classified below
                last_exc = exc
                if is_daily_quota_exhausted(exc):
                    logger.error("Daily quota exhausted; not retrying. Wait for the reset, use another "
                                 "key/model, or lower GEMINI_RPM.")
                    break
                if not _is_retryable(exc) or attempt == self.settings.max_retries - 1:
                    break
                delay = backoff_delay(attempt)
                hint = retry_after_seconds(exc)
                if hint is not None:                      # the provider knows better than our guess
                    delay = max(delay, hint + 1.0)
                elif classify_failure(exc) == "rate_limited":
                    delay = max(delay, _RATE_LIMIT_FLOOR_S)
                logger.warning("LLM call failed (%s); retry %d/%d in %.1fs",
                               classify_failure(exc), attempt + 1, self.settings.max_retries - 1, delay)
                await asyncio.sleep(delay)

        kind = classify_failure(last_exc) if last_exc else "error"
        raise LLMError(f"Gemini call failed ({kind})", kind=kind) from last_exc
