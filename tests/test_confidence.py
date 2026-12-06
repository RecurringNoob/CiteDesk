import pytest

from citedesk.config import FAISS_PREFETCH_MULT, RETRIEVAL_TOP_K, RRF_K
from citedesk.pipeline import confidence as conf
from citedesk.pipeline.confidence import calculate_confidence, raw_confidence
from tests.helpers import make_state


def chunk(score):
    return {"company": "claude", "rrf_score": score}


def test_normalisation_constants_derive_from_shared_config():
    """Regression: confidence assumed prefetch=100 while retrieval used 160."""
    assert conf._PREFETCH == RETRIEVAL_TOP_K * FAISS_PREFETCH_MULT
    assert conf._RRF_MAX == pytest.approx(2.0 / (RRF_K + 1))


def test_strong_retrieval_beats_weak_retrieval():
    strong = make_state(retrieved_chunks=[chunk(0.032), chunk(0.031)])
    weak = make_state(retrieved_chunks=[chunk(0.007), chunk(0.006)])
    assert raw_confidence(strong) > raw_confidence(weak)


def test_no_chunks_gives_low_base():
    assert raw_confidence(make_state(retrieved_chunks=[])) <= 0.10


def test_harmful_request_gets_high_confidence_even_with_no_chunks():
    """Regression: this short-circuit was unreachable, leaving confidence empty."""
    st = calculate_confidence(make_state(threat_type="HARMFUL_REQUEST", retrieved_chunks=[]))
    assert st["confidence_score"] == 0.95


def test_security_block_is_confident_but_never_certain():
    st = calculate_confidence(make_state(status="SECURITY_BLOCK", retrieved_chunks=[]))
    assert 0.9 <= st["confidence_score"] <= 0.97


def sim(score):
    """Chunk scored directly in [0, 1] (the similarity_score fallback path)."""
    return {"company": "claude", "similarity_score": score}


def test_dominant_top_chunk_gets_the_bonus_without_the_penalty():
    """Regression: the old code applied a x0.75 'contradiction' penalty AND the x1.15
    clarity bonus to the same dominant hit (net x0.86); now they are exclusive."""
    dominant = make_state(retrieved_chunks=[sim(0.9), sim(0.3)])      # mean 0.6, top dominates
    assert raw_confidence(dominant) == pytest.approx(0.6 * 1.15, abs=1e-4)


def test_large_non_dominant_gap_is_penalised():
    mixed = make_state(retrieved_chunks=[sim(0.9), sim(0.7)])         # gap 0.2, not dominant
    assert raw_confidence(mixed) == pytest.approx(0.8 * 0.75, abs=1e-4)


def test_clarity_bonus_never_lowers_a_high_score():
    """Regression: min(base*1.15, 0.90) used to pull a 0.93 base DOWN to 0.90."""
    st = make_state(retrieved_chunks=[sim(0.99), sim(0.5)] + [sim(0.99)] * 10)
    assert raw_confidence(st) > 0.90


def test_cross_domain_penalty_for_unknown_company():
    chunks = [{"company": "visa", "rrf_score": 0.03}, {"company": "claude", "rrf_score": 0.03}]
    mixed = make_state(company_inferred="Unknown", retrieved_chunks=chunks)
    single = make_state(company_inferred="Unknown", retrieved_chunks=[chunks[0], chunks[0]])
    assert raw_confidence(mixed) < raw_confidence(single)


def test_invalid_tickets_are_capped_and_policy_tickets_floored():
    assert raw_confidence(make_state(request_type="invalid", retrieved_chunks=[chunk(0.032)] * 3)) <= 0.35
    assert raw_confidence(make_state(threat_type="IMPOSSIBLE_REQUEST", retrieved_chunks=[])) >= 0.70


def test_risk_scaling_reduces_confidence():
    base = make_state(retrieved_chunks=[chunk(0.02)] * 3)
    assert raw_confidence({**base, "risk_level": "critical"}) < raw_confidence({**base, "risk_level": "high"}) \
        < raw_confidence(base)


def test_score_is_always_within_bounds():
    for chunks in ([], [chunk(0.0)], [chunk(1.0)] * 5):
        assert 0.05 <= raw_confidence(make_state(retrieved_chunks=chunks)) <= 0.97


def test_calculate_confidence_records_raw_and_reported_values():
    st = calculate_confidence(make_state(retrieved_chunks=[chunk(0.02)] * 3))
    assert st["confidence_raw"] is not None and st["confidence_score"] == round(st["confidence_raw"], 2)


def test_escalate_action_forces_escalated_status():
    st = calculate_confidence(make_state(status="replied",
                                         actions_taken=[{"action": "escalate_to_human", "parameters": {}}]))
    assert st["status"] == "escalated"
