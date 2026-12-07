from citedesk.pipeline.generation import (GENERIC_FAILURE_RESPONSE, response_figures, run_stage_7,
                                          unsupported_figures)
from tests.helpers import FakeLLM, make_state

CHUNKS = [{"source_path": "data/devplatform/invite.md", "last_updated": "Apr 2026",
           "text": "Invitations expire after 30 days. The API limit is 10 requests per minute. Cost is $49.99."}]


def gen(**kw):
    out = dict(response="Invitations expire after 30 days.", justification="From the docs.",
               source_documents=["data/devplatform/invite.md"], actions_taken=[])
    out.update(kw)
    return lambda _: out


def state(**kw):
    return make_state(**{"status": "replied", "retrieved_chunks": CHUNKS, **kw})


async def test_grounded_reply_keeps_status_and_sources():
    st = await run_stage_7(state(), FakeLLM(generate=gen()))
    assert st["status"] == "replied" and st["source_documents"] == "data/devplatform/invite.md"


async def test_citations_must_come_from_the_retrieved_set():
    """Regression: the old guard only checked the file existed on disk, so a model could cite
    any real file in the repo."""
    st = await run_stage_7(state(), FakeLLM(generate=gen(
        source_documents=["data/devplatform/invite.md", "data/visa/support.md", "data/ghost.md"])))
    assert st["source_documents"] == "data/devplatform/invite.md"


async def test_unsupported_figures_force_escalation():
    st = await run_stage_7(state(), FakeLLM(generate=gen(response="The limit is 10 requests per second, 99 days.")))
    assert st["status"] == "escalated" and st["escalation_rule"] == "unverified_figures"
    assert any(a["action"] == "escalate_to_human" for a in st["actions_taken"])
    assert "figures not found" in st["justification"]


async def test_figures_present_in_context_or_ticket_are_allowed():
    ok = await run_stage_7(state(issue_tokenized="User: is it $120 for 5 users?"),
                           FakeLLM(generate=gen(response="It is $49.99 for 30 days, not $120.")))
    assert ok["status"] == "replied"


def test_figure_extraction_and_normalisation():
    assert response_figures("Pay $1,200.50 within 24 hours, 15% off, 3 requests") == {"1200.5", "24", "15", "3"}
    assert unsupported_figures("takes 5 days", CHUNKS, "") == ["5"]
    assert unsupported_figures("takes 30 days", CHUNKS, "") == []
    assert response_figures("step 1 of the guide, version 2") == set()     # bare numbers are not claims


async def test_generation_failure_preserves_upstream_actions():
    """Regression: the old failure path wiped actions_taken, dropping lock_account/verify_identity."""
    upstream = [{"action": "lock_account", "parameters": {"user_identifier": "<EMAIL_1>", "lock_reason": "suspected_fraud"}}]
    st = await run_stage_7(state(actions_taken=list(upstream)), FakeLLM(fail_generate=True))
    names = [a["action"] for a in st["actions_taken"]]
    assert st["status"] == "escalated" and names == ["lock_account", "escalate_to_human"]
    assert st["response"] == GENERIC_FAILURE_RESPONSE


async def test_gate_reason_is_preserved_in_justification():
    """Regression: the model's justification used to overwrite the gate's escalation reason."""
    st = await run_stage_7(state(status="escalated", justification="Critical risk level detected."),
                           FakeLLM(generate=gen()))
    assert st["justification"].startswith("Critical risk level detected.")


async def test_llm_cannot_add_unknown_tools_or_duplicate_upstream_ones():
    out = gen(actions_taken=[{"action": "wire_money", "parameters": {}},
                             {"action": "reset_password", "parameters": {"user_email": "<EMAIL_1>"}}])
    st = await run_stage_7(state(), FakeLLM(generate=out))
    assert [a["action"] for a in st["actions_taken"]] == ["reset_password"]


async def test_stray_escalation_on_replied_ticket_is_stripped():
    out = gen(actions_taken=[{"action": "escalate_to_human", "parameters": {}}])
    st = await run_stage_7(state(), FakeLLM(generate=out))
    assert st["status"] == "replied" and st["actions_taken"] == []


async def test_security_block_skips_the_model_entirely():
    llm = FakeLLM()
    st = await run_stage_7(make_state(status="SECURITY_BLOCK"), llm)
    assert llm.calls == [] and "security" in st["response"].lower()


async def test_classification_failure_skips_the_model_entirely():
    llm = FakeLLM()
    st = await run_stage_7(make_state(status="escalated", classification_failed=True), llm)
    assert llm.calls == [] and st["response"] == GENERIC_FAILURE_RESPONSE


async def test_prompt_marks_customer_text_untrusted_and_requests_language():
    llm = FakeLLM(generate=gen())
    await run_stage_7(state(language_confirm="fr"), llm)
    c = llm.calls[0]["contents"]
    assert "<ticket>" in c and "<context>" in c and "French" in c


async def test_replied_prompt_forbids_escalation_language():
    llm = FakeLLM(generate=gen())
    await run_stage_7(state(), llm)
    assert "REPLIED STATUS LANGUAGE RULE" in llm.calls[0]["contents"]


async def test_failure_note_says_why_the_model_call_failed():
    """Regression: the justification said only 'LLMError', hiding that it was a rate limit."""
    from citedesk.utils.gemini_client import LLMError

    class Limited(FakeLLM):
        async def generate_structured(self, *a, **k):
            raise LLMError("provider text", kind="rate_limited")

    st = await run_stage_7(state(), Limited())
    assert "rate_limited" in st["justification"] and "provider text" not in st["justification"]
