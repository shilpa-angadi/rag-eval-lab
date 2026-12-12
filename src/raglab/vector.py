"""Dense retrieval: cosine nearest neighbours over model2vec embeddings, scoped per tenant.

Like the BM25 retriever, one matrix per tenant means a search can only ever return that tenant's
documents, so the same isolation guarantee holds for the vector path.
"""

from __future__ import annotations

import numpy as np

from raglab.bm25 import ScoredDoc
from raglab.corpus import CORPUS, Document
from raglab.embeddings import embed


class VectorIndex:
    """Embeddings for one set of documents, searched by cosine similarity."""

    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("VectorIndex needs at least one document")
        self._documents = documents
        self._matrix = embed([d.content for d in documents])  # (n, dim), rows L2-normalised

    def search(self, query: str, k: int = 5) -> list[ScoredDoc]:
        q = embed([query])[0]
        sims = self._matrix @ q
        order = np.argsort(-sims)[:k]
        return [ScoredDoc(self._documents[int(i)], float(sims[int(i)])) for i in order]


class VectorRetriever:
    """Per-tenant dense retrieval with the same interface as the BM25 ``Retriever``."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        docs = documents if documents is not None else list(CORPUS)
        by_tenant: dict[str, list[Document]] = {}
        for d in docs:
            by_tenant.setdefault(d.tenant, []).append(d)
        self._indexes: dict[str, VectorIndex] = {t: VectorIndex(ds) for t, ds in by_tenant.items()}

    @property
    def tenants(self) -> list[str]:
        return sorted(self._indexes)

    def search(self, tenant: str, query: str, k: int = 5) -> list[ScoredDoc]:
        index = self._indexes.get(tenant)
        if index is None:
            raise KeyError(f"unknown tenant {tenant!r}")
        return index.search(query, k)
