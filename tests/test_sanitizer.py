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


# --- gratitude-only tickets (company-labeled 'replied'; the live run escalated one) ---------------------- #
from citedesk.pipeline.sanitizer import is_gratitude_only  # noqa: E402


@pytest.mark.parametrize("text", ["Thank you for helping me", "Thanks!", "thx", "Thanks so much", "Hello, thank you very much.",
                                  "Much appreciated", "Thank you again"])
def test_gratitude_only_messages_are_recognised(text):
    assert is_gratitude_only(text) and run_stage_0(row(text)) == "THANKS"


@pytest.mark.parametrize("text", [
    "Thanks, but it's still not working",
    "Thank you. How do I reset my password?",
    "thanks for the refund, can I get another?",
    "Thank you for helping me with the card issue",
    "thanks also I have another problem",
    "Thank you for helping me " * 3,                          # too long to be a bare thank-you
    "",
])
def test_thanks_plus_anything_else_is_not_gratitude_only(text):
    assert not is_gratitude_only(text)


def test_thanks_gate_looks_at_the_whole_conversation_not_one_turn():
    import json as _json
    turns = [{"role": "user", "content": "My card is blocked"}, {"role": "user", "content": "Thanks"}]
    assert run_stage_0({"Subject": "", "Issue": _json.dumps(turns)}) is None
