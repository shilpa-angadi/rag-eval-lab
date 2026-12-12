"""Tokenisation shared by every retriever, so lexical and vector paths see the same terms."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# A deliberately small stop list. Help-desk queries are short, so dropping too much hurts recall;
# these are the function words that never carry topic signal in this corpus.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, split on non-alphanumerics, and (by default) drop stop words.

    Kept intentionally dependency-free and deterministic: the same text always yields the same
    tokens, which is what makes the eval numbers reproducible across machines and CI.
    """
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in _STOPWORDS]
    return tokens
