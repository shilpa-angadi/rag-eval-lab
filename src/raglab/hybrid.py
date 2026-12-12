"""Hybrid retrieval: fuse the BM25 and vector rankings with reciprocal rank fusion.

RRF needs no score calibration between the two very different scales (BM25 is unbounded, cosine is
[-1, 1]); it only uses each document's *rank* in each list, which is what makes it robust.
"""

from __future__ import annotations

from raglab.bm25 import Retriever, ScoredDoc
from raglab.corpus import Document
from raglab.vector import VectorRetriever

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[str]], *, rrf_k: int = RRF_K) -> dict[str, float]:
    """Combine ranked id lists into one score per id: sum of 1 / (rrf_k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return scores


class HybridRetriever:
    """BM25 and dense retrieval fused with RRF, scoped per tenant."""

    def __init__(self, documents: list[Document] | None = None, *, depth: int = 10) -> None:
        self._bm25 = Retriever(documents)
        self._vector = VectorRetriever(documents)
        self._depth = depth

    @property
    def tenants(self) -> list[str]:
        return self._bm25.tenants

    def search(self, tenant: str, query: str, k: int = 5) -> list[ScoredDoc]:
        bm = self._bm25.search(tenant, query, self._depth)
        ve = self._vector.search(tenant, query, self._depth)
        docs: dict[str, Document] = {sd.document.doc_id: sd.document for sd in bm}
        docs.update({sd.document.doc_id: sd.document for sd in ve})
        fused = reciprocal_rank_fusion([[sd.document.doc_id for sd in bm], [sd.document.doc_id for sd in ve]])
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        return [ScoredDoc(docs[doc_id], score) for doc_id, score in ordered[:k]]
