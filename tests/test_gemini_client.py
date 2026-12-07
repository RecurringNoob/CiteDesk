import asyncio
import json

import pytest

from citedesk.config import Settings
from citedesk.utils.gemini_client import GeminiClient, _is_retryable, backoff_delay


def test_backoff_is_jittered_exponential_and_capped():
    for attempt in range(8):
        assert 0 <= backoff_delay(attempt) <= min(60.0, 2.0 * 2**attempt)
    assert backoff_delay(20) <= 60.0


@pytest.mark.parametrize("exc,retry", [
    (asyncio.TimeoutError(), True), (json.JSONDecodeError("x", "y", 0), True),
    (RuntimeError("503 UNAVAILABLE"), True), (RuntimeError("429 RESOURCE_EXHAUSTED"), True),
    (RuntimeError("400 invalid argument"), False), (ValueError("bad schema"), False),
])
def test_retry_classification(exc, retry):
    assert _is_retryable(exc) is retry


def test_cache_key_depends_on_model_and_temperature():
    """Regression: the old key ignored model and temperature, serving stale answers after a change."""
    k = lambda **kw: GeminiClient.cache_key(**{"model": "m1", "temperature": 0.0, "system": "s",
                                               "contents": "c", "schema": {"a": 1}, **kw})
    assert k() == k() and k() != k(model="m2") and k() != k(temperature=0.5) and k() != k(contents="d")


def test_settings_defaults_are_production_safe(monkeypatch):
    """Regression: DEV_MODE used to default to ON (1 request per 20 seconds)."""
    for var in ("DEV_MODE", "GEMINI_RPM", "MAX_CONCURRENCY"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.dev_mode is False and s.requests_per_minute == 900.0


@pytest.mark.parametrize("value,expected", [("true", True), ("1", True), ("YES", True),
                                            ("false", False), ("0", False), ("", False)])
def test_dev_mode_is_parsed_consistently(monkeypatch, value, expected):
    """Regression: main.py and the client parsed DEV_MODE differently (DEV_MODE=1 disagreed)."""
    monkeypatch.setenv("DEV_MODE", value)
    assert Settings.from_env().dev_mode is expected


def test_dev_mode_throttles_to_three_requests_per_minute(monkeypatch):
    monkeypatch.setenv("DEV_MODE", "true")
    monkeypatch.delenv("GEMINI_RPM", raising=False)
    assert Settings.from_env().requests_per_minute == 3.0


# --- regressions from the first live run: a 429 was retried after 0.6s and 1.6s ----------------------- #
from citedesk.utils.gemini_client import (LLMError, classify_failure, failure_reason,
                                          is_daily_quota_exhausted, retry_after_seconds)


@pytest.mark.parametrize("message,expected", [
    ("429 RESOURCE_EXHAUSTED ... 'retryDelay': '23s'", 23.0),
    ('429 ... "retryDelay": "7.5s"', 7.5),
    ("Please retry in 41.2s.", 41.2),
    ("retryDelay: '3000s'", 90.0),                    # capped
    ("503 UNAVAILABLE", None),
])
def test_retry_after_parsing(message, expected):
    assert retry_after_seconds(RuntimeError(message)) == expected


def test_daily_quota_is_detected_and_classified():
    e = RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    assert is_daily_quota_exhausted(e) and classify_failure(e) == "quota_exhausted"
    assert classify_failure(RuntimeError("429 RESOURCE_EXHAUSTED per minute")) == "rate_limited"
    assert classify_failure(asyncio.TimeoutError()) == "timeout"


def test_failure_reason_never_exposes_provider_text():
    assert failure_reason(LLMError("secret details", kind="rate_limited")) == "rate_limited"
    assert failure_reason(ValueError("secret details")) == "ValueError"


class _FakeModels:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    async def generate_content(self, **_):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return type("R", (), {"text": '{"ok": true}'})()


def _client(errors, max_retries=5):
    c = object.__new__(GeminiClient)
    c.settings = Settings(dev_mode=False, max_concurrency=1, log_level="INFO", model_name="m",
                          requests_per_minute=900.0, request_timeout_s=5.0, max_retries=max_retries)
    c.dev_mode, c.cache, c.cache_lock = False, {}, asyncio.Lock()
    class _NoWaitBucket:
        async def acquire(self):
            return None
    c.token_bucket = _NoWaitBucket()
    c.models = _FakeModels(errors)
    c.client = type("C", (), {"aio": type("A", (), {"models": c.models})()})()
    return c


async def test_retry_loop_waits_for_the_providers_hinted_delay(monkeypatch):
    sleeps = []
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda d: (sleeps.append(d), real_sleep(0))[1])
    c = _client([RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '23s'")])
    assert await c.generate_structured("s", "c", {}) == {"ok": True}
    assert sleeps and sleeps[0] >= 24.0                       # hint + 1s, not a 0.6s guess


async def test_rate_limits_without_a_hint_still_wait_a_sensible_floor(monkeypatch):
    sleeps = []
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda d: (sleeps.append(d), real_sleep(0))[1])
    await _client([RuntimeError("429 RESOURCE_EXHAUSTED")]).generate_structured("s", "c", {})
    assert sleeps[0] >= 5.0


async def test_daily_quota_fails_fast_without_retrying():
    c = _client([RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")] * 5)
    with pytest.raises(LLMError) as exc:
        await c.generate_structured("s", "c", {})
    assert exc.value.kind == "quota_exhausted" and c.models.calls == 1


async def test_non_retryable_errors_are_not_retried():
    c = _client([ValueError("bad schema")] * 3)
    with pytest.raises(LLMError):
        await c.generate_structured("s", "c", {})
    assert c.models.calls == 1


async def test_exhausted_retries_raise_a_safe_typed_error(monkeypatch):
    monkeypatch.setattr("citedesk.utils.gemini_client.backoff_delay", lambda a: 0.0)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda d: real_sleep(0))
    c = _client([RuntimeError("503 UNAVAILABLE")] * 5, max_retries=3)
    with pytest.raises(LLMError) as exc:
        await c.generate_structured("s", "c", {})
    assert c.models.calls == 3 and "503" not in str(exc.value)
