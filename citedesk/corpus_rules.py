"""Loader for ``corpus_rules.yaml`` (index-time skips and retrieval-time pins)."""

from __future__ import annotations

import functools
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from citedesk.config import CORPUS_RULES_PATH, REPO_ROOT


@functools.lru_cache(maxsize=1)
def load_corpus_rules(path: Path = CORPUS_RULES_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        rules = yaml.safe_load(fh) or {}
    rules.setdefault("skip", [])
    rules.setdefault("pinned_docs", [])
    rules.setdefault("require_source_url", False)
    rules.setdefault("trusted_unsourced", [])
    return rules


def rules_fingerprint(path: Path = CORPUS_RULES_PATH) -> str:
    """Hash of the rules file, stored in the index manifest to detect stale indexes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def should_skip(file_path: Path, rules: Dict[str, Any] | None = None) -> bool:
    """True if any skip rule matches the file."""
    rules = rules if rules is not None else load_corpus_rules()
    name, parent = file_path.name.lower(), file_path.parent.name.lower()
    for rule in rules["skip"]:
        if "name" in rule and name == str(rule["name"]).lower():
            return True
        if "name_contains" in rule and str(rule["name_contains"]).lower() in name:
            return True
        if "parent_dir" in rule and parent == str(rule["parent_dir"]).lower():
            return True
    return False


def pinned_docs() -> List[Dict[str, Any]]:
    return load_corpus_rules()["pinned_docs"]


# --------------------------------------------------------------------------- #
# Provenance gating
# --------------------------------------------------------------------------- #
_FRONTMATTER_RE = re.compile(r"\A\ufeff?---\r?\n(.*?)\r?\n---", re.DOTALL)
_SOURCE_URL_RE = re.compile(r"^source_url:\s*\S", re.MULTILINE)


def has_provenance(file_path: Path) -> bool:
    """True if the document's frontmatter records where it came from (``source_url``)."""
    head = Path(file_path).read_text(encoding="utf-8", errors="ignore")[:4000]
    m = _FRONTMATTER_RE.match(head)
    return bool(m and _SOURCE_URL_RE.search(m.group(1)))


def _relative_posix(file_path: Path, root: Path) -> str:
    try:
        return Path(file_path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(file_path).as_posix()


def exclusion_reason(file_path: Path, rules: Dict[str, Any] | None = None,
                     root: Path = REPO_ROOT) -> Optional[str]:
    """Why a document must not be indexed, or ``None`` if it may be.

    * ``"skip_rule"``: matched an explicit rule in ``corpus_rules.yaml``.
    * ``"no_provenance"``: no ``source_url`` and not on the ``trusted_unsourced`` allowlist.
      A document nobody can attribute is a document anybody could have planted, and a
      confident answer built on it is worse than no answer.
    """
    rules = rules if rules is not None else load_corpus_rules()
    if should_skip(file_path, rules):
        return "skip_rule"
    if rules.get("require_source_url") and not has_provenance(file_path):
        trusted = {t["path"] for t in rules.get("trusted_unsourced", [])}
        if _relative_posix(file_path, root) not in trusted:
            return "no_provenance"
    return None
