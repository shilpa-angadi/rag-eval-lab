import pytest

from raglab.vector import VectorIndex, VectorRetriever


def test_bridges_a_vocabulary_gap_that_bm25_misses() -> None:
    # "voucher" never appears in the gift-card article; dense retrieval still ranks it first.
    results = VectorRetriever().search("globex", "spend the voucher I was given", k=3)
    assert results[0].document.doc_id == "globex-account-giftcard"


def test_scores_are_descending() -> None:
    results = VectorRetriever().search("acme", "I forgot my login", k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_unknown_tenant_raises() -> None:
    with pytest.raises(KeyError):
        VectorRetriever().search("initech", "anything", k=3)


def test_empty_index_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one document"):
        VectorIndex([])
