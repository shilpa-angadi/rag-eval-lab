import pytest

from raglab.bm25 import BM25Index, Retriever
from raglab.corpus import documents_for


def test_relevant_document_ranks_first_for_a_clear_query() -> None:
    retriever = Retriever()
    results = retriever.search("acme", "create and rotate an api key", k=5)
    assert results[0].document.doc_id == "acme-api-keys"
    assert results[0].score > 0


def test_scores_are_descending() -> None:
    results = Retriever().search("globex", "track my parcel delivery", k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_unknown_tenant_raises() -> None:
    with pytest.raises(KeyError):
        Retriever().search("initech", "anything", k=5)


def test_empty_index_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one document"):
        BM25Index([])


def test_zero_score_documents_are_not_returned() -> None:
    # A query with no overlapping terms should return nothing, never a padded list of noise.
    results = BM25Index(documents_for("acme")).search("xyzzy quux nonsense", k=5)
    assert results == []
