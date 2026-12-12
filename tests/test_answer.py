from raglab.answer import answer_query
from raglab.bm25 import Retriever
from raglab.hybrid import HybridRetriever


def test_grounded_answer_cites_the_source_document() -> None:
    result = answer_query(HybridRetriever(), "acme", "I forgot my password", k=3)
    assert result.grounded
    assert result.citations == ["acme-account-password"]
    assert "[acme-account-password]" in result.text


def test_abstains_when_retrieval_finds_nothing() -> None:
    # BM25 excludes zero-score docs, so an out-of-vocabulary query returns no candidates. The answer
    # layer must refuse rather than invent one — the property a grounded help centre depends on.
    result = answer_query(Retriever(), "acme", "zzzqqq xyzzy wibble", k=3)
    assert not result.grounded
    assert result.citations == []
    assert result.text.endswith("answers that.")


def test_answer_never_cites_another_tenant() -> None:
    result = answer_query(HybridRetriever(), "globex", "how do I send an item back", k=3)
    assert result.grounded
    assert all(c.startswith("globex-") for c in result.citations)
