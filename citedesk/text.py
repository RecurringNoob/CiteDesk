"""Small text helpers shared by the indexer, retrieval and the sanitizer."""

from __future__ import annotations

import re
from typing import List

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lower-case word tokens with punctuation stripped.

    The indexer and retrieval MUST use this same function so BM25 query terms
    line up with the indexed corpus.
    """
    return _WORD_RE.findall((text or "").lower())
