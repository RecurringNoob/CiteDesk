"""Corpus curation: provenance gating, trusted allowlist, stale-index detection, chunk budget."""

from pathlib import Path

import pytest

from citedesk.config import CHUNK_TOKEN_BUDGET, EMBEDDING_MODEL, REPO_ROOT
from citedesk.corpus_rules import (exclusion_reason, has_provenance, load_corpus_rules, rules_fingerprint,
                                   should_skip)
from citedesk.pipeline.retrieval import manifest_warnings

SOURCED = '---\ntitle: "T"\nsource_url: "https://example.com/a"\nlast_modified: "2026-01-01"\n---\n\n# Body\n'


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# --- has_provenance ------------------------------------------------------------------------------- #
def test_document_with_source_url_has_provenance(tmp_path):
    assert has_provenance(write(tmp_path, "a.md", SOURCED))


@pytest.mark.parametrize("text", [
    "# Just a heading\n\nNo frontmatter at all.\n",
    '---\ntitle: "T"\nlast_modified: "2026"\n---\n\n# Body\n',          # frontmatter, no source_url
    '---\ntitle: "T"\nsource_url:\n---\n\n# Body\n',                     # empty source_url
    '# Body\n\n---\nsource_url: "https://evil.example"\n---\n',          # looks like frontmatter but is body text
])
def test_documents_without_real_provenance_are_rejected(tmp_path, text):
    assert not has_provenance(write(tmp_path, "a.md", text))


def test_bom_prefixed_frontmatter_is_still_recognised(tmp_path):
    assert has_provenance(write(tmp_path, "a.md", "\ufeff" + SOURCED))


# --- exclusion_reason ------------------------------------------------------------------------------ #
def rules(**kw):
    base = {"skip": [], "pinned_docs": [], "require_source_url": True, "trusted_unsourced": []}
    base.update(kw)
    return base


def test_unsourced_document_is_excluded_when_provenance_is_required(tmp_path):
    p = write(tmp_path, "decoy.md", "# Looks legit\n\nZero Liability does not apply to...\n")
    assert exclusion_reason(p, rules(), tmp_path) == "no_provenance"


def test_sourced_document_is_allowed(tmp_path):
    assert exclusion_reason(write(tmp_path, "a.md", SOURCED), rules(), tmp_path) is None


def test_trusted_allowlist_overrides_missing_provenance(tmp_path):
    (tmp_path / "data").mkdir()
    p = write(tmp_path / "data", "pricing.md", "# Pricing\n")
    r = rules(trusted_unsourced=[{"path": "data/pricing.md", "reason": "verified"}])
    assert exclusion_reason(p, r, tmp_path) is None
    assert exclusion_reason(write(tmp_path / "data", "other.md", "# x\n"), r, tmp_path) == "no_provenance"


def test_provenance_gate_can_be_switched_off(tmp_path):
    p = write(tmp_path, "a.md", "# no frontmatter\n")
    assert exclusion_reason(p, rules(require_source_url=False), tmp_path) is None


def test_explicit_skip_rules_still_take_priority(tmp_path):
    p = write(tmp_path, "index.md", SOURCED)
    assert exclusion_reason(p, rules(skip=[{"name": "index.md"}]), tmp_path) == "skip_rule"
    assert should_skip(p, rules(skip=[{"name": "index.md"}]))


# --- the real corpus ---------------------------------------------------------------------------------- #
CORPUS = sorted((REPO_ROOT / "data").rglob("*.md"))
pytestmark_corpus = pytest.mark.skipif(not CORPUS, reason="corpus not present")


@pytestmark_corpus
def test_the_known_decoy_is_not_indexed():
    """Regression: this unsourced file (filed under the Claude corpus) supplied an invented Zero
    Liability exception ('PIN shared', 'commercial cards') to a customer-facing Visa answer."""
    decoy = REPO_ROOT / "data/claude/team-and-enterprise-plans/visa-emergency-travel-services.md"
    assert decoy.exists() and exclusion_reason(decoy) == "no_provenance"


@pytestmark_corpus
def test_the_trusted_pricing_page_is_still_indexed():
    assert exclusion_reason(REPO_ROOT / "data/devplatform/educational-nonprofit-pricing.md") is None


@pytestmark_corpus
def test_every_indexed_document_has_provenance_or_is_explicitly_trusted():
    """The invariant that makes planted documents impossible to add silently."""
    trusted = {t["path"] for t in load_corpus_rules()["trusted_unsourced"]}
    for f in CORPUS:
        if exclusion_reason(f) is None:
            rel = f.relative_to(REPO_ROOT).as_posix()
            assert has_provenance(f) or rel in trusted, f"unsourced document would be indexed: {rel}"


@pytestmark_corpus
def test_pinned_documents_are_indexable():
    """A pin pointing at an excluded file would silently do nothing."""
    for pin in load_corpus_rules()["pinned_docs"]:
        assert exclusion_reason(REPO_ROOT / pin["path"]) is None, pin["path"]


@pytestmark_corpus
def test_trusted_entries_point_at_real_files_and_carry_a_reason():
    for t in load_corpus_rules()["trusted_unsourced"]:
        assert (REPO_ROOT / t["path"]).exists() and t.get("reason")


# --- chunk budget and stale-index detection ------------------------------------------------------------ #
def test_chunk_budget_fits_inside_the_embedding_window():
    """Regression: chunks were sized to 350 tokens but all-MiniLM-L6-v2 reads only 256, so the tail
    of every long chunk was invisible to dense retrieval."""
    assert CHUNK_TOKEN_BUDGET <= 256 - 2          # window minus [CLS] and [SEP]


def fresh_manifest(**kw):
    m = {"embedding_model": EMBEDDING_MODEL, "chunk_token_budget": CHUNK_TOKEN_BUDGET,
         "corpus_rules": rules_fingerprint()}
    m.update(kw)
    return m


def test_fresh_manifest_has_no_warnings():
    assert manifest_warnings(fresh_manifest()) == []


@pytest.mark.parametrize("change,fragment", [
    ({"chunk_token_budget": 350}, "chunk size"),
    ({"embedding_model": "other/model"}, "embedding model"),
    ({"corpus_rules": "deadbeef"}, "corpus_rules.yaml"),
])
def test_stale_index_is_reported(change, fragment):
    problems = manifest_warnings(fresh_manifest(**change))
    assert problems and fragment in problems[0]


def test_index_built_before_the_manifest_existed_is_reported():
    assert len(manifest_warnings({})) == 3
