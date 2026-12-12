"""Turn retrieved documents into a grounded, cited answer — or an honest abstention.

This is deliberately extractive, not generative: it selects the sentence from the top retrieved
document that is closest to the question (by embedding similarity, so paraphrases still match) and
returns it with a citation to its source. An LLM would rewrite that into prose, but the contract that
matters for a help centre is the same and is what this layer enforces: every answer is drawn from a
retrieved document and names it, and when retrieval finds nothing the system says so instead of
inventing an answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from raglab.embeddings import embed
from raglab.eval import SupportsSearch

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")
_ABSTAIN = "I don't have anything in this tenant's help centre that answers that."


@dataclass(frozen=True, slots=True)
class Answer:
    """A grounded answer: its text, the doc ids it cites, and whether retrieval found anything."""

    text: str
    citations: list[str]
    grounded: bool


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]


def answer_query(retriever: SupportsSearch, tenant: str, query: str, *, k: int = 3) -> Answer:
    """Answer ``query`` for ``tenant`` from the top retrieved document, cited; abstain if none."""
    hits = retriever.search(tenant, query, k)
    if not hits:
        return Answer(_ABSTAIN, [], grounded=False)
    top = hits[0].document
    sentences = _sentences(top.text) or _sentences(top.content)
    if not sentences:
        return Answer(f"{top.title} [{top.doc_id}]", [top.doc_id], grounded=True)
    q = embed([query])[0]
    best = int(np.argmax(embed(sentences) @ q))
    return Answer(f"{sentences[best]} [{top.doc_id}]", [top.doc_id], grounded=True)
