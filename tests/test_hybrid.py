import pytest

from raglab.hybrid import HybridRetriever, reciprocal_rank_fusion


def test_rrf_rewards_documents_both_lists_agree_on() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["a", "c", "b"]])
    assert fused["a"] > fused["c"]
    assert fused["a"] > fused["b"]


def test_ranks_the_right_doc_first_for_a_clear_query() -> None:
    results = HybridRetriever().search("acme", "create and rotate an api key", k=5)
    assert results[0].document.doc_id == "acme-api-keys"


def test_unknown_tenant_raises() -> None:
    with pytest.raises(KeyError):
        HybridRetriever().search("initech", "anything", k=5)
