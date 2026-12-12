import pytest

from raglab.eval import run_eval
from raglab.rerank import RerankRetriever, RerankWeights


def test_unknown_tenant_raises() -> None:
    with pytest.raises(KeyError):
        RerankRetriever().search("initech", "anything", k=5)


def test_keeps_the_hybrid_pool_recall() -> None:
    # Reranking only reorders; it must not drop a relevant document the hybrid pool already found.
    report = run_eval(RerankRetriever(), k=5)
    assert report.recall_at_k == pytest.approx(1.0)


def test_default_reranker_is_pinned() -> None:
    # The honest, documented result: balanced lexical features underperform the dense ranking on
    # this paraphrased corpus. Pinned so a change that moves it is a deliberate, visible decision.
    report = run_eval(RerankRetriever(), k=5)
    assert report.mrr == pytest.approx(0.764, abs=0.03)


def test_cosine_only_rerank_recovers_dense_precision() -> None:
    # Proof of where the loss comes from: reorder the same recall-1.0 pool by the dense score alone
    # and precision climbs back to vector level. So the lexical features, not the reranking idea,
    # are what hurt here.
    cosine_only = RerankRetriever(weights=RerankWeights(cosine=1.0, coverage=0.0, title=0.0, bm25=0.0))
    report = run_eval(cosine_only, k=5)
    assert report.recall_at_k == pytest.approx(1.0)
    assert report.mrr >= 0.88
