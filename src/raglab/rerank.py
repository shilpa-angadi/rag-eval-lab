"""Rerank the high-recall hybrid candidate pool with a transparent feature scorer.

This is deliberately *not* a cross-encoder. A cross-encoder reads the query and a document together
and is the production-grade reranker; it also needs a torch model and a download, which this repo
avoids on purpose. Instead this reranker re-scores each hybrid candidate with four cheap, inspectable
signals and keeps the best ``k``:

* cosine similarity of the query and document embeddings (the dense semantic signal),
* query-term coverage in the document body (did the exact words show up at all),
* query-term coverage in the title (a short, high-value field),
* the document's BM25 score, normalised within the candidate set (the lexical signal).

The question it answers is measurable: does reordering the recall-1.0 hybrid pool recover the top-1
precision that equal-weight RRF gives away, without losing recall? The weights below are fixed a
priori, not tuned on the eval set, so the number in ``evals/results.md`` is honest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from raglab.bm25 import BM25Index, ScoredDoc
from raglab.corpus import CORPUS, Document
from raglab.embeddings import embed
from raglab.hybrid import HybridRetriever
from raglab.text import tokenize


@dataclass(frozen=True, slots=True)
class RerankWeights:
    """Weights for the four rerank features. Fixed a priori; never tuned on the eval set."""

    cosine: float = 1.0
    coverage: float = 0.5
    title: float = 0.4
    bm25: float = 0.3


DEFAULT_WEIGHTS = RerankWeights()


@dataclass(frozen=True, slots=True)
class _TenantIndex:
    docs: dict[str, Document]
    bm25: BM25Index
    row: dict[str, int]
    matrix: NDArray[np.float32]  # (n, dim), L2-normalised rows aligned to row[]
    tokens: dict[str, set[str]]
    title_tokens: dict[str, set[str]]


def _coverage(query_terms: set[str], doc_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    return len(query_terms & doc_terms) / len(query_terms)


class RerankRetriever:
    """Hybrid candidate generation, then a feature reranker over the candidate pool.

    Isolation holds for the same structural reason as every other retriever here: candidates come
    from the per-tenant hybrid retriever, and the feature indexes are built per tenant, so a search
    can only ever score that tenant's documents.
    """

    def __init__(
        self,
        documents: list[Document] | None = None,
        *,
        candidate_depth: int = 10,
        weights: RerankWeights = DEFAULT_WEIGHTS,
    ) -> None:
        docs = documents if documents is not None else list(CORPUS)
        self._hybrid = HybridRetriever(docs, depth=candidate_depth)
        self._depth = candidate_depth
        self._w = weights
        by_tenant: dict[str, list[Document]] = {}
        for d in docs:
            by_tenant.setdefault(d.tenant, []).append(d)
        self._tenants: dict[str, _TenantIndex] = {}
        for tenant, ds in by_tenant.items():
            self._tenants[tenant] = _TenantIndex(
                docs={d.doc_id: d for d in ds},
                bm25=BM25Index(ds),
                row={d.doc_id: i for i, d in enumerate(ds)},
                matrix=embed([d.content for d in ds]),
                tokens={d.doc_id: set(tokenize(d.content)) for d in ds},
                title_tokens={d.doc_id: set(tokenize(d.title)) for d in ds},
            )

    @property
    def tenants(self) -> list[str]:
        return sorted(self._tenants)

    def search(self, tenant: str, query: str, k: int = 5) -> list[ScoredDoc]:
        idx = self._tenants.get(tenant)
        if idx is None:
            raise KeyError(f"unknown tenant {tenant!r}")
        candidates = self._hybrid.search(tenant, query, self._depth)
        if not candidates:
            return []
        q = embed([query])[0]
        q_terms = set(tokenize(query))
        bm = idx.bm25.score_map(query)
        bm_max = max((bm[sd.document.doc_id] for sd in candidates), default=0.0) or 1.0
        rescored: list[ScoredDoc] = []
        for sd in candidates:
            did = sd.document.doc_id
            cosine = float(idx.matrix[idx.row[did]] @ q)
            score = (
                self._w.cosine * cosine
                + self._w.coverage * _coverage(q_terms, idx.tokens[did])
                + self._w.title * _coverage(q_terms, idx.title_tokens[did])
                + self._w.bm25 * (bm[did] / bm_max)
            )
            rescored.append(ScoredDoc(sd.document, score))
        rescored.sort(key=lambda s: (-s.score, s.document.doc_id))
        return rescored[:k]
