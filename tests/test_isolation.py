"""The headline property: a tenant's search never returns another tenant's documents.

Checked on every retrieval path — lexical, dense and hybrid — because isolation that only holds for
one of them is not isolation.
"""

from collections.abc import Callable

import pytest

from raglab.bm25 import BM25Index, Retriever
from raglab.corpus import load_corpus
from raglab.eval import SupportsSearch
from raglab.evalset import EVAL_QUERIES
from raglab.hybrid import HybridRetriever
from raglab.rerank import RerankRetriever
from raglab.vector import VectorRetriever

RETRIEVERS: dict[str, Callable[[], SupportsSearch]] = {
    "bm25": Retriever,
    "vector": VectorRetriever,
    "hybrid": HybridRetriever,
    "rerank": RerankRetriever,
}


@pytest.mark.parametrize("name", list(RETRIEVERS))
def test_retriever_never_leaks_across_tenants(name: str) -> None:
    retriever = RETRIEVERS[name]()
    leaks = 0
    for q in EVAL_QUERIES:
        for sd in retriever.search(q.tenant, q.query, 5):
            if sd.document.tenant != q.tenant:
                leaks += 1
    assert leaks == 0, f"{name} leaked {leaks} cross-tenant documents"


def test_a_shared_query_stays_within_its_tenant() -> None:
    # "reset password" exists in BOTH tenants; each tenant must only see its own article.
    retriever = Retriever()
    acme = {sd.document.doc_id for sd in retriever.search("acme", "I forgot my password", k=5)}
    globex = {sd.document.doc_id for sd in retriever.search("globex", "I forgot my password", k=5)}
    assert "acme-account-password" in acme
    assert "globex-account-password" in globex
    assert acme.isdisjoint(globex)


def test_an_unscoped_index_would_leak() -> None:
    # Proof the isolation is doing real work: one index over the whole corpus returns both tenants'
    # password articles for the same query. The per-tenant retrievers prevent this by construction.
    everything = BM25Index(load_corpus())
    tenants = {sd.document.tenant for sd in everything.search("I forgot my password", k=5)}
    assert tenants == {"acme", "globex"}
