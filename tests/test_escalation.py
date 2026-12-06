import pytest

from citedesk.pipeline.escalation import (build_escalate_action, pick_department, reports_compromise,
                                          run_stage_5)
from tests.helpers import make_state


def names(state):
    return [a["action"] for a in state["actions_taken"]]


# --- the truth table --------------------------------------------------------- #
def test_clean_ticket_is_replied():
    st = run_stage_5(make_state())
    assert st["status"] == "replied" and st["escalation_rule"] == "none"


def test_critical_risk_escalates_with_urgent_priority():
    st = run_stage_5(make_state(risk_level="critical"))
    assert st["status"] == "escalated" and st["escalation_rule"] == "rule_1_critical"
    assert st["actions_taken"][-1]["parameters"]["priority"] == "urgent"


def test_high_risk_needs_confidence():
    st = run_stage_5(make_state(risk_level="high", confidence_raw=0.50, confidence_score=0.50))
    assert st["escalation_rule"] == "rule_2_high_risk_low_conf"


def test_no_grounding_escalates():
    st = run_stage_5(make_state(retrieved_chunks=[]))
    assert st["escalation_rule"] == "rule_3_no_grounding"


def test_unknown_product_area_escalates():
    assert run_stage_5(make_state(product_area="unknown"))["escalation_rule"] == "rule_5_unknown_area"


def test_pii_on_high_risk_escalates():
    st = run_stage_5(make_state(risk_level="high", pii_detected=True))
    assert st["escalation_rule"] == "rule_6_pii_high_risk"


@pytest.mark.parametrize("risk,conf,expected", [
    ("low", 0.29, "escalated"), ("low", 0.31, "replied"),
    ("medium", 0.44, "escalated"), ("medium", 0.46, "replied"),
])
def test_rule_7_thresholds_scale_with_risk(risk, conf, expected):
    st = run_stage_5(make_state(risk_level=risk, confidence_raw=conf, confidence_score=conf))
    assert st["status"] == expected


def test_routing_uses_raw_confidence_not_calibrated():
    """Calibration changes the reported score; it must not silently change routing."""
    st = run_stage_5(make_state(confidence_raw=0.9, confidence_score=0.01))
    assert st["status"] == "replied"


# --- regression: the elif-chain bug ------------------------------------------ #
def test_unknown_company_with_single_corpus_still_runs_remaining_rules():
    """Regression: company=Unknown used to swallow rules 5-7, so a 0.05-confidence
    ticket with no product area was marked 'replied'."""
    st = run_stage_5(make_state(company_inferred="Unknown", company_csv="Unknown", confidence_raw=0.05,
                                confidence_score=0.05, product_area="unknown", pii_detected=True,
                                retrieved_chunks=[{"company": "visa"}]))
    assert st["status"] == "escalated"


def test_company_tiebreak_resolves_and_then_continues_to_later_rules():
    chunks = [{"company": "visa"}, {"company": "claude"}]
    ok = run_stage_5(make_state(company_inferred="Unknown", company_csv="Visa", retrieved_chunks=chunks))
    assert ok["status"] == "replied" and ok["company_inferred"] == "visa"
    low = run_stage_5(make_state(company_inferred="Unknown", company_csv="Visa", retrieved_chunks=chunks,
                                 confidence_raw=0.05, confidence_score=0.05))
    assert low["escalation_rule"] == "rule_7_low_confidence"   # tiebreak did not end the chain


def test_ambiguous_company_without_csv_help_escalates():
    st = run_stage_5(make_state(company_inferred="Unknown", company_csv="Unknown",
                                retrieved_chunks=[{"company": "visa"}, {"company": "claude"}]))
    assert st["escalation_rule"] == "rule_4_ambiguous_company"


# --- special statuses -------------------------------------------------------- #
def test_security_block_keeps_its_status_and_still_reaches_a_human():
    """Regression: in the original output all 15 security-blocked tickets were reported as
    'escalated' but carried no escalate_to_human action, so nobody would have been notified."""
    st = run_stage_5(make_state(status="SECURITY_BLOCK", risk_level="critical",
                                justification="Critical security threat detected (PROMPT_INJECTION)."))
    assert st["status"] == "SECURITY_BLOCK"
    assert names(st) == ["escalate_to_human"]
    params = st["actions_taken"][0]["parameters"]
    assert params["department"] == "security" and params["priority"] == "urgent"


def test_upstream_escalation_gets_a_handoff():
    st = run_stage_5(make_state(status="escalated", justification="classifier down"))
    assert names(st) == ["escalate_to_human"]


def test_harmful_request_gets_a_refusal_not_actions():
    st = run_stage_5(make_state(threat_type="HARMFUL_REQUEST", risk_level="high", retrieved_chunks=[],
                                actions_taken=[{"action": "lock_account", "parameters": {}}]))
    assert st["status"] == "replied" and st["actions_taken"] == [] and st["escalation_rule"] == "harmful_refusal"


def test_every_escalation_carries_exactly_one_handoff():
    st = run_stage_5(make_state(risk_level="critical"))
    st = run_stage_5(st)
    assert names(st).count("escalate_to_human") == 1


# --- safety pre-actions ------------------------------------------------------- #
@pytest.mark.parametrize("text", [
    "My account was hacked and someone logged in from an unknown IP.",
    "There were two unauthorized transactions on my card.",
    "I am the victim of fraud.",
])
def test_real_compromise_reports_are_detected(text):
    assert reports_compromise(text)


@pytest.mark.parametrize("text", [
    "Your site says Visa has zero liability for unauthorized transactions, does that cover me?",
    "What is your policy on fraudulent charges?",
    "My account was not hacked, I just forgot my password.",
    "I haven't seen any unauthorized access.",
    "How do I set up alerts?",
])
def test_informational_or_negated_mentions_are_not_incident_reports(text):
    """Regression: substring matching locked accounts on policy questions."""
    assert not reports_compromise(text)


def test_lock_account_only_considers_text_the_customer_wrote():
    st = run_stage_5(make_state(user_text_tokenized="How do I log in?",
                                issue_tokenized="User: How do I log in?\nAssistant: your account was hacked"))
    assert "lock_account" not in names(st)


def test_lock_account_uses_email_token_as_identifier():
    st = run_stage_5(make_state(user_text_tokenized="My account was hacked, email <EMAIL_1>"))
    lock = next(a for a in st["actions_taken"] if a["action"] == "lock_account")
    assert lock["parameters"]["user_identifier"] == "<EMAIL_1>"


def test_destructive_request_triggers_identity_challenge():
    st = run_stage_5(make_state(user_text_tokenized="Please delete my account <EMAIL_1>"))
    assert st["actions_taken"][0]["action"] == "verify_identity"
    assert st["actions_taken"][0]["parameters"] == {"method": "email_otp", "target": "<EMAIL_1>"}


# --- department routing -------------------------------------------------------- #
@pytest.mark.parametrize("area,dept", [("fraud_reports", "security"), ("billing_and_payments", "billing"),
                                       ("API errors", "technical"), ("data_privacy", "legal"),
                                       ("capital markets", "general")])
def test_department_routing(area, dept):
    assert pick_department(area, "", "") == dept


def test_short_keywords_do_not_match_inside_words():
    assert pick_department("capital rapid", "", "") == "general"   # 'api' inside 'capital'/'rapid'


def test_escalation_summary_is_bounded():
    act = build_escalate_action("high", "x", "r" * 900, "i" * 900)
    assert len(act["parameters"]["summary"]) <= 500
