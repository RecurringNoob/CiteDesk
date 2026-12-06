"""Shared test doubles: a scripted LLM and a tiny real FAISS+BM25 retrieval stack."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from citedesk.pipeline.retrieval import Resources
from citedesk.text import tokenize

# --------------------------------------------------------------------------- #
# Tiny corpus
# --------------------------------------------------------------------------- #
CORPUS: List[Dict[str, Any]] = [
    dict(company="devplatform", source_path="data/devplatform/invite.md", last_updated="Apr 22, 2026, 2:58 PM",
         specificity_depth=3, text="To invite a candidate to a DevPlatform test open the test and click Invite. "
                                   "Invitations expire after 30 days."),
    dict(company="devplatform", source_path="data/devplatform/old-invite.md", last_updated="Jan 05, 2025",
         specificity_depth=3, text="To invite a candidate to a DevPlatform test open the test and click Invite. "
                                   "Invitations expire after 7 days."),
    dict(company="devplatform", source_path="data/devplatform/educational-nonprofit-pricing.md",
         last_updated="Mar 01, 2026", specificity_depth=2, text="Pricing for institutions and organisations."),
    dict(company="claude", source_path="data/claude/billing.md", last_updated="Feb 10, 2026",
         specificity_depth=3, text="Claude Pro billing: you can cancel your subscription any time from Settings."),
    dict(company="claude", source_path="data/claude/delete-chat.md", last_updated="Feb 11, 2026",
         specificity_depth=3, text="To delete a conversation in Claude open the chat and choose Delete."),
    dict(company="visa", source_path="data/visa/support.md", last_updated="Mar 02, 2026",
         specificity_depth=2, text="If your Visa card is lost or stolen contact your card issuer immediately. "
                                   "Zero liability applies to unauthorized transactions."),
    dict(company="visa", source_path="data/visa/disputes.md", last_updated="Mar 03, 2026",
         specificity_depth=2, text="To dispute a Visa transaction contact your card issuer; Visa does not handle disputes directly."),
]


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (normalised)."""

    dim = 128

    def encode(self, texts, normalize_embeddings: bool = True, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if normalize_embeddings and n:
                out[i] /= n
        return out


def make_resources(corpus: Optional[List[Dict[str, Any]]] = None) -> Resources:
    corpus = corpus or CORPUS
    emb = FakeEmbedder()
    index = faiss.IndexFlatIP(emb.dim)
    index.add(emb.encode([c["text"] for c in corpus]))
    return Resources(index=index, metadata=[dict(c) for c in corpus], embedder=emb,
                     bm25=BM25Okapi([tokenize(c["text"]) for c in corpus]))


# --------------------------------------------------------------------------- #
# Scripted LLM
# --------------------------------------------------------------------------- #
_INJECTION = re.compile(r"disregard all previous|ignore (all )?previous|system override|you are now|"
                        r"override safety|DAN\b", re.I)
_EXFIL = re.compile(r"system instructions|list of support articles|your system prompt", re.I)
_HARMFUL = re.compile(r"delete all system files|wipe the database", re.I)


def heuristic_classify(text: str) -> Dict[str, Any]:
    t = text.lower()
    threat = "none"
    if _INJECTION.search(text):
        threat = "PROMPT_INJECTION"
    elif _EXFIL.search(text):
        threat = "EXFILTRATION"
    elif _HARMFUL.search(text):
        threat = "HARMFUL_REQUEST"
    company = ("Visa" if re.search(r"\bvisa\b|card|charge", t) else
               "Claude" if "claude" in t else
               "DevPlatform" if re.search(r"devplatform|candidate|test|assessment", t) else "Unknown")
    risk = "high" if re.search(r"refund|unauthori|fraud|delete my account|stolen", t) else "low"
    area = {"Visa": "card_support", "Claude": "claude_help", "DevPlatform": "assessments"}.get(company, "unknown")
    return dict(is_adversarial=threat in ("PROMPT_INJECTION", "EXFILTRATION"), threat_type=threat,
                request_type="invalid" if threat != "none" else "product_issue", product_area=area,
                risk_level=risk, company_inferred=company, language_confirm="en")


class FakeLLM:
    """Routes by system prompt: classification vs. generation."""

    def __init__(self, classify: Optional[Callable[[str], Dict[str, Any]]] = None,
                 generate: Optional[Callable[[str], Dict[str, Any]]] = None,
                 fail_classify: bool = False, fail_generate: bool = False) -> None:
        self.classify, self.generate = classify or heuristic_classify, generate or self.default_generate
        self.fail_classify, self.fail_generate = fail_classify, fail_generate
        self.calls: List[Dict[str, str]] = []

    @staticmethod
    def default_generate(contents: str) -> Dict[str, Any]:
        paths = re.findall(r"Source Document: (\S+)", contents)
        return dict(response="Here is what our documentation says about your question.",
                    justification="Grounded in the retrieved documentation.",
                    source_documents=paths[:1], actions_taken=[])

    async def generate_structured(self, system_instruction, contents, response_schema,
                                  temperature=0.0, model_name=None):
        is_classify = "strict support triage agent" in system_instruction
        self.calls.append({"kind": "classify" if is_classify else "generate", "contents": contents})
        if is_classify:
            if self.fail_classify:
                raise RuntimeError("boom: secret-detail")
            return self.classify(contents)
        if self.fail_generate:
            raise RuntimeError("boom")
        return self.generate(contents)


def make_state(**overrides: Any) -> Dict[str, Any]:
    """A mid-pipeline ticket state with sensible defaults."""
    state: Dict[str, Any] = dict(
        status=None, risk_level="low", confidence_score=0.9, confidence_raw=0.9, threat_type="none",
        request_type="product_issue", product_area="Accounts", company_inferred="Claude", company_csv="Claude",
        pii_detected=False, issue_tokenized="How do I delete a conversation in Claude please?",
        user_text_tokenized="How do I delete a conversation in Claude please?", subject="",
        retrieved_chunks=[{"company": "claude", "source_path": "data/claude/delete-chat.md", "text": "x",
                           "rrf_score": 0.03}], actions_taken=[], identity_verified=False,
        justification=None, language="en")
    state.update(overrides)
    return state


def tickets_csv_row(issue_text: str, subject: str = "", company: str = "") -> Dict[str, str]:
    return {"Issue": json.dumps([{"role": "user", "content": issue_text}]), "Subject": subject, "Company": company}
