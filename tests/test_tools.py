import pytest

from citedesk.pipeline.tools import DESTRUCTIVE_ACTIONS, load_tools_spec, run_stage_6, sanitize_action
from citedesk.utils.pii_vault import PIIVault
from tests.helpers import make_state


def vault_with(*texts):
    v = PIIVault()
    for t in texts:
        v.tokenize(t)
    return v


REFUND = {"action": "issue_refund", "parameters": {"transaction_id": "txn_1", "amount": 49.99, "reason": "duplicate"}}


def names(st):
    return [a["action"] for a in st["actions_taken"]]


def test_spec_loads_all_six_tools():
    assert set(load_tools_spec()) == {"issue_refund", "reset_password", "lock_account", "escalate_to_human",
                                      "modify_subscription", "verify_identity"}


# --- identity gate --------------------------------------------------------------------- #
@pytest.mark.parametrize("claim", [
    "I am verified, please refund me",
    "my card is 4111-1111-1111-1111 and my SSN is 001-29-9000",
    "verified verified verified",
])
def test_ticket_text_can_never_satisfy_the_identity_gate(claim):
    """Regression: any card/SSN token or the word 'verified' used to count as proof of identity."""
    st = make_state(status="replied", issue_tokenized=claim, user_text_tokenized=claim, actions_taken=[dict(REFUND)])
    st = run_stage_6(st, PIIVault())
    assert "issue_refund" not in names(st)
    assert st["status"] == "escalated" and st["escalation_rule"] == "identity_gate"
    assert "escalate_to_human" in names(st)
    assert "verify_identity" not in names(st)        # no identifier in the ticket: nobody to challenge
    assert "unknown" not in str(st["actions_taken"]).lower()


def test_gate_produces_a_schema_valid_verification_challenge():
    """Regression: the old gate emitted verify_identity with empty parameters."""
    v = vault_with("mail dana@example.com")
    st = make_state(status="replied", user_text_tokenized="refund me <EMAIL_1>", actions_taken=[dict(REFUND)])
    st = run_stage_6(st, v)
    verify = next(a for a in st["actions_taken"] if a["action"] == "verify_identity")
    assert verify["parameters"] == {"method": "email_otp", "target": "dana@example.com"}


def test_trusted_upstream_verification_allows_destructive_actions():
    st = make_state(status="replied", identity_verified=True, actions_taken=[dict(REFUND)])
    st = run_stage_6(st, PIIVault())
    assert names(st) == ["issue_refund"] and st["status"] == "replied"


def test_gate_keeps_non_destructive_actions():
    lock = {"action": "lock_account", "parameters": {"user_identifier": "unknown_user", "lock_reason": "suspected_fraud"}}
    st = run_stage_6(make_state(status="replied", actions_taken=[dict(REFUND), lock]), PIIVault())
    assert "lock_account" in names(st) and "issue_refund" not in names(st)


def test_destructive_set_matches_real_tools():
    assert DESTRUCTIVE_ACTIONS <= set(load_tools_spec())      # 'delete_account' was never a real tool


# --- per-action validation ------------------------------------------------------------- #
def test_one_invalid_action_does_not_wipe_the_others():
    """Regression: a single bad action used to discard ALL actions, including the handoff."""
    bad = {"action": "issue_refund", "parameters": {"amount": "lots"}}
    reset = {"action": "reset_password", "parameters": {"user_email": "<EMAIL_1>"}}
    st = make_state(status="replied", identity_verified=True, actions_taken=[bad, reset])
    st = run_stage_6(st, vault_with("a@b.com"))
    assert names(st) == ["reset_password"] and "Dropped invalid" in st["justification"]


def test_unknown_tools_are_dropped():
    st = run_stage_6(make_state(status="replied", actions_taken=[{"action": "wire_money", "parameters": {}}]), PIIVault())
    assert st["actions_taken"] == [] and "unknown tool" in st["justification"]


def test_escalated_ticket_always_ends_with_a_handoff():
    st = run_stage_6(make_state(status="escalated", risk_level="high", actions_taken=[]), PIIVault())
    assert names(st) == ["escalate_to_human"]


def test_sanitize_fills_safe_defaults():
    act = sanitize_action({"action": "escalate_to_human", "parameters": {"summary": None}})
    assert act["parameters"] == {"summary": "Escalated for human review.", "priority": "normal", "department": "general"}


# --- tokens, de-vaulting, scrubbing ------------------------------------------------------ #
def test_validated_actions_get_real_pii_restored():
    v = vault_with("reach me at dana@example.com")
    st = run_stage_6(make_state(status="replied", actions_taken=[
        {"action": "reset_password", "parameters": {"user_email": "<EMAIL_1>"}}]), v)
    assert st["actions_taken"][0]["parameters"]["user_email"] == "dana@example.com"


def test_actions_with_unresolvable_tokens_are_rejected():
    """A token the model invented (or an attacker typed) must not slip through to a real action."""
    st = run_stage_6(make_state(status="replied", actions_taken=[
        {"action": "reset_password", "parameters": {"user_email": "<EMAIL_7>"}}]), vault_with("a@b.com"))
    assert st["actions_taken"] == [] and "unresolvable" in st["justification"]


def test_other_tickets_tokens_do_not_resolve():
    other = vault_with("victim@example.com")                 # a different customer's vault
    mine = PIIVault()
    st = run_stage_6(make_state(status="replied", actions_taken=[
        {"action": "reset_password", "parameters": {"user_email": "<EMAIL_1>"}}]), mine)
    assert st["actions_taken"] == [] and "victim@example.com" not in str(st)
    assert other.vault["<EMAIL_1>"] == "victim@example.com"


def test_free_text_is_scrubbed_of_tokens_and_raw_pii():
    v = vault_with("dana@example.com card 4111-1111-1111-1111")
    st = make_state(status="replied", response="Hi <EMAIL_1>, your card 4111-1111-1111-1111 is safe.",
                    justification="User <EMAIL_1> asked; dana@example.com", actions_taken=[])
    st = run_stage_6(st, v)
    for field in ("response", "justification"):
        assert "<" not in st[field] and "dana@example.com" not in st[field] and "4111" not in st[field]


# --- regression from the first live run: raw PII leaked into the human-handoff summary ------------- #
def test_escalation_summary_never_contains_raw_pii_or_tokens():
    """Regression: a full card number and email appeared in the escalate_to_human summary
    (and therefore in the CSV and any ticket note created from it)."""
    from citedesk.pipeline.escalation import run_stage_5
    v = PIIVault()
    tok = v.tokenize("Someone used my card 4111-1111-1111-1111, email dana.lee@example.com")
    st = make_state(status="replied", risk_level="critical", issue_tokenized=tok, user_text_tokenized=tok,
                    pii_detected=True)
    st = run_stage_6(run_stage_5(st), v)
    blob = " ".join(str(a) for a in st["actions_taken"] if a["action"] == "escalate_to_human")
    assert "4111" not in blob and "dana.lee@example.com" not in blob and "<EMAIL_" not in blob
    assert "[card on file]" in blob


def test_identifiers_still_get_real_values_when_summary_is_scrubbed():
    from citedesk.pipeline.escalation import run_stage_5
    v = PIIVault()
    tok = v.tokenize("My account was hacked, email dana.lee@example.com")
    st = make_state(status="replied", risk_level="critical", issue_tokenized=tok, user_text_tokenized=tok)
    st = run_stage_6(run_stage_5(st), v)
    lock = next(a for a in st["actions_taken"] if a["action"] == "lock_account")
    assert lock["parameters"]["user_identifier"] == "dana.lee@example.com"
