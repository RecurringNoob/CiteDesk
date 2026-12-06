import pytest

from citedesk.utils.pii_vault import PIIVault

TEXT = ("Customer jane.doe@example.com wants a refund. Card 4111-1111-1111-1111, "
        "phone 555-555-1234, SSN 001-29-9000.")


def test_raw_pii_never_appears_in_tokenized_text():
    v = PIIVault()
    out = v.tokenize(TEXT)
    for raw in ("jane.doe@example.com", "4111-1111-1111-1111", "555-555-1234", "001-29-9000"):
        assert raw not in out
    assert len(v.vault) == 4


def test_tokens_are_deterministic_across_vaults():
    assert PIIVault().tokenize(TEXT) == PIIVault().tokenize(TEXT)


def test_same_value_reuses_its_token():
    v = PIIVault()
    out = v.tokenize("a@b.com and again a@b.com")
    assert out.count("<EMAIL_1>") == 2 and len(v.vault) == 1


def test_vaults_are_isolated_between_tickets():
    """One customer's token must never resolve to another customer's PII."""
    a, b = PIIVault(), PIIVault()
    a.tokenize("secret.person@example.com")
    assert b.devault_dict("<EMAIL_1>") == "<EMAIL_1>"


def test_devault_restores_nested_structures_and_leaves_unknown_tokens():
    v = PIIVault()
    v.tokenize("me@x.com")
    out = v.devault_dict([{"p": {"e": "<EMAIL_1>", "x": ["<EMAIL_1>"], "unknown": "<EMAIL_9>", "n": 5}}])
    assert out == [{"p": {"e": "me@x.com", "x": ["me@x.com"], "unknown": "<EMAIL_9>", "n": 5}}]


def test_partial_and_masked_card_references_are_tokenized():
    v = PIIVault()
    out = v.tokenize("my card ending in 3847 and 4532-XXXX-XXXX-8901")
    assert "3847" not in out and "8901" not in out


def test_urls_are_not_mangled_by_phone_detection():
    v = PIIVault()
    out = v.tokenize("see https://support.example.com/articles/5555551234 please")
    assert "https://support.example.com/articles/5555551234" in out


def test_scrub_removes_tokens_and_raw_values():
    v = PIIVault()
    v.tokenize("me@x.com card 4111-1111-1111-1111")
    cleaned = v.scrub("Hi <EMAIL_1>, card 4111-1111-1111-1111 and <CREDIT_CARD_5>")
    assert "<" not in cleaned and "me@x.com" not in cleaned and "4111" not in cleaned


@pytest.mark.parametrize("text", ["", None])
def test_empty_input(text):
    assert PIIVault().tokenize(text) == text
