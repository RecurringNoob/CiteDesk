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
