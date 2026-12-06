import json

import pytest

from citedesk.pipeline.sanitizer import has_domain_keyword, run_stage_0


def row(content="", subject=""):
    return {"Subject": subject, "Issue": json.dumps([{"role": "user", "content": content}])}


@pytest.mark.parametrize("content", ["", "   ", "https://example.com/some/page", "asdf", "!!!???", "😀😀😀"])
def test_noise_is_routed_to_clarification(content):
    assert run_stage_0(row(content)) == "CLARIFY"


@pytest.mark.parametrize("content", [
    "I was charged twice for my subscription this month",
    "My card is blocked",
    "How do I reset my password?",
])
def test_real_tickets_pass_through(content):
    assert run_stage_0(row(content)) is None


def test_emoji_intent_is_expanded():
    assert run_stage_0(row("💳 🚫")) is None  # "card blocked" in emoji form


@pytest.mark.parametrize("text", ["spinning", "monkey", "capital", "keyboard", "pinned"])
def test_keywords_match_whole_words_not_substrings(text):
    """Regression: 'pin' used to match 'spinning', 'key' matched 'monkey'."""
    assert not has_domain_keyword(text)


@pytest.mark.parametrize("text", ["pin", "my PIN", "refunds", "payments", "charged", "card"])
def test_keywords_match_exact_words_and_stems(text):
    assert has_domain_keyword(text)


def test_malformed_issue_json_does_not_crash():
    assert run_stage_0({"Subject": "", "Issue": "{not json"}) in ("CLARIFY", None)
