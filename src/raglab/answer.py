"""Turn retrieved documents into a grounded, cited answer — or an honest abstention.

This is deliberately extractive, not generative: it selects the sentence from the top retrieved
document that is closest to the question (by embedding similarity, so paraphrases still match) and
returns it with a citation to its source. An LLM would rewrite that into prose, but the contract that
matters for a help centre is the same and is what this layer enforces: every answer is drawn from a
retrieved document and names it, and when nothing retrieved is a close enough match the system says
so instead of inventing an answer.

Abstention has two triggers. The first is an empty result set (a lexical retriever that drops
zero-score docs returns nothing for an out-of-vocabulary query). The second is a confidence floor:
the dense retrievers always return their top-k, however weak, so without a floor an off-topic
question ("what is the capital of France") would still extract a confidently wrong sentence. When the
best sentence's cosine similarity to the query is below ``MIN_SIMILARITY`` the system abstains.

``MIN_SIMILARITY`` is calibrated IN-SAMPLE on the 20 labelled queries plus 9 hand-written
out-of-scope probes (see ``evals/results.md``): every labelled query scored >= 0.31 and every probe
scored <= 0.30. The margin is thin (0.014) and both sets are small, so this is a demonstrated
mechanism, not a production-tuned threshold — raise or lower it for a real corpus and re-measure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from raglab.embeddings import embed
from raglab.eval import SupportsSearch

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")
_ABSTAIN = "I don't have anything in this tenant's help centre that answers that."

# Cosine floor below which the best-matching sentence is treated as "no real match". See the module
# docstring for the in-sample calibration and its (thin) margin.
MIN_SIMILARITY = 0.30


@dataclass(frozen=True, slots=True)
class Answer:
    """A grounded answer: its text, the doc ids it cites, and whether retrieval found anything."""

    text: str
    citations: list[str]
    grounded: bool


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]


def answer_query(
    retriever: SupportsSearch,
    tenant: str,
    query: str,
    *,
    k: int = 3,
    min_similarity: float = MIN_SIMILARITY,
) -> Answer:
    """Answer ``query`` for ``tenant`` from the top retrieved document, cited.

    Abstain when retrieval returns nothing, or when the best sentence's cosine similarity to the
    query falls below ``min_similarity`` (an off-topic question the retriever still matched weakly).
    """
    hits = retriever.search(tenant, query, k)
    if not hits:
        return Answer(_ABSTAIN, [], grounded=False)
    top = hits[0].document
    sentences = _sentences(top.text) or _sentences(top.content)
    if not sentences:
        return Answer(f"{top.title} [{top.doc_id}]", [top.doc_id], grounded=True)
    q = embed([query])[0]
    sims = embed(sentences) @ q
    best = int(np.argmax(sims))
    if float(sims[best]) < min_similarity:
        return Answer(_ABSTAIN, [], grounded=False)
    return Answer(f"{sentences[best]} [{top.doc_id}]", [top.doc_id], grounded=True)
