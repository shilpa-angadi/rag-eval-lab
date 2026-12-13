from raglab.answer import answer_query
from raglab.bm25 import Retriever
from raglab.hybrid import HybridRetriever
from raglab.vector import VectorRetriever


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


def test_abstains_on_out_of_scope_query_the_retriever_still_matches() -> None:
    # A real, on-vocabulary but off-topic query. The semantic retriever has no zero-score cutoff,
    # so it still returns its top-k (the least-bad article). Without a confidence floor the answer
    # layer would extract a confidently wrong sentence from it; with the floor it must abstain.
    result = answer_query(VectorRetriever(), "acme", "what is the capital of France", k=3)
    assert not result.grounded
    assert result.citations == []
    assert result.text.endswith("answers that.")


def test_answers_a_real_query_above_the_floor() -> None:
    # A genuine question whose best-sentence similarity clears the floor must still be answered.
    result = answer_query(VectorRetriever(), "acme", "can I get my money back for the year I did not use", k=3)
    assert result.grounded
    assert result.citations == ["acme-billing-refund"]


def test_answer_never_cites_another_tenant() -> None:
    result = answer_query(HybridRetriever(), "globex", "how do I send an item back", k=3)
    assert result.grounded
    assert all(c.startswith("globex-") for c in result.citations)
