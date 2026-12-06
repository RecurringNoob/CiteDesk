"""Loader for ``corpus_rules.yaml`` (index-time skips and retrieval-time pins)."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any, Dict, List

import yaml

from citedesk.config import CORPUS_RULES_PATH


@functools.lru_cache(maxsize=1)
def load_corpus_rules(path: Path = CORPUS_RULES_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        rules = yaml.safe_load(fh) or {}
    rules.setdefault("skip", [])
    rules.setdefault("pinned_docs", [])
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
