"""Okapi BM25, written out rather than imported, so the ranking is inspectable and dependency-free.

The ``Retriever`` builds one index per tenant. Isolation is therefore structural: a tenant's index
only ever contains that tenant's documents, so a search can never return another tenant's text. The
isolation test proves the property; this design is what makes it hold by construction.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from raglab.corpus import CORPUS, Document
from raglab.text import tokenize

K1 = 1.5
B = 0.75


@dataclass(frozen=True, slots=True)
class ScoredDoc:
    """A document and the score a retriever gave it, highest first in a result list."""

    document: Document
    score: float


class BM25Index:
    """An Okapi BM25 index over a fixed set of documents."""

    def __init__(self, documents: list[Document], *, k1: float = K1, b: float = B) -> None:
        if not documents:
            raise ValueError("BM25Index needs at least one document")
        self._k1 = k1
        self._b = b
        self._documents = documents
        self._tokens: list[list[str]] = [tokenize(d.content) for d in documents]
        self._len: list[int] = [len(t) for t in self._tokens]
        self._avgdl: float = sum(self._len) / len(self._len)
        self._freqs: list[Counter[str]] = [Counter(t) for t in self._tokens]
        self._df: Counter[str] = Counter()
        for toks in self._tokens:
            self._df.update(set(toks))
        self._n = len(documents)

    def _idf(self, term: str) -> float:
        # BM25 probabilistic idf with the +1 shift that keeps it non-negative for common terms.
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def _score(self, query_terms: list[str], doc_idx: int) -> float:
        freqs = self._freqs[doc_idx]
        norm = self._k1 * (1 - self._b + self._b * self._len[doc_idx] / self._avgdl)
        total = 0.0
        for term in query_terms:
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            total += self._idf(term) * (tf * (self._k1 + 1)) / (tf + norm)
        return total

    def search(self, query: str, k: int = 5) -> list[ScoredDoc]:
        """Return the top ``k`` documents for ``query``, scored by BM25, ties broken by doc id."""
        terms = tokenize(query)
        scored = [ScoredDoc(self._documents[i], self._score(terms, i)) for i in range(self._n)]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: (-s.score, s.document.doc_id))
        return scored[:k]

    def score_map(self, query: str) -> dict[str, float]:
        """Raw BM25 score for every document, keyed by doc id. Used by the reranker as one feature."""
        terms = tokenize(query)
        return {d.doc_id: self._score(terms, i) for i, d in enumerate(self._documents)}


class Retriever:
    """Per-tenant BM25 retrieval. ``search`` is scoped to one tenant and cannot cross tenants."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        docs = documents if documents is not None else list(CORPUS)
        by_tenant: dict[str, list[Document]] = {}
        for d in docs:
            by_tenant.setdefault(d.tenant, []).append(d)
        self._indexes: dict[str, BM25Index] = {t: BM25Index(ds) for t, ds in by_tenant.items()}

    @property
    def tenants(self) -> list[str]:
        return sorted(self._indexes)

    def search(self, tenant: str, query: str, k: int = 5) -> list[ScoredDoc]:
        index = self._indexes.get(tenant)
        if index is None:
            raise KeyError(f"unknown tenant {tenant!r}")
        return index.search(query, k)
