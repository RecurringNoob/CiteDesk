import json

from citedesk.pipeline.ingestion import run_stage_1
from citedesk.utils.pii_vault import PIIVault


async def ingest(issue, **extra):
    return await run_stage_1({"Issue": issue, "Subject": "S", "Company": "Visa", **extra}, PIIVault())


async def test_basic_parse_and_defaults():
    st = await ingest(json.dumps([{"role": "user", "content": "How do I reset my password?"}]))
    assert st["company_csv"] == "Visa"
    assert st["identity_verified"] is False          # never derived from ticket text
    assert st["status"] is None and st["retrieved_chunks"] == []
    assert "User: How do I reset my password?" in st["issue_tokenized"]


async def test_unknown_company_is_normalised():
    st = await run_stage_1({"Issue": "[]", "Company": "None"}, PIIVault())
    assert st["company_csv"] == "Unknown"


async def test_non_dict_turns_do_not_crash():
    """Regression: a list of bare strings used to raise AttributeError."""
    st = await ingest(json.dumps(["hello there", 42, {"role": "user", "content": "my card is blocked"}]))
    assert "my card is blocked" in st["issue_tokenized"]


async def test_invalid_json_is_treated_as_one_message():
    st = await ingest("this is not json at all")
    assert "this is not json at all" in st["issue_tokenized"]


async def test_user_text_excludes_assistant_turns():
    st = await ingest(json.dumps([{"role": "user", "content": "hello"},
                                  {"role": "assistant", "content": "I have hacked nothing"}]))
    assert "hacked" not in st["user_text_tokenized"]
    assert "hacked" in st["issue_tokenized"]


async def test_pii_is_tokenized_and_flagged():
    st = await ingest(json.dumps([{"role": "user", "content": "mail me at jane.doe@example.com"}]))
    assert st["pii_detected"] is True
    assert "jane.doe@example.com" not in st["issue_tokenized"]
    assert "<EMAIL_1>" in st["issue_tokenized"]


async def test_very_long_tickets_are_truncated():
    st = await ingest(json.dumps([{"role": "user", "content": "word " * 20000}]))
    assert st["truncated"] is True and len(st["issue_tokenized"]) <= 20000
