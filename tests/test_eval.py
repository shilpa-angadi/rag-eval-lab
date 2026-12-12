import pytest

from raglab.bm25 import Retriever
from raglab.cli import GATES
from raglab.eval import GateThresholds, check_gate, run_eval
from raglab.hybrid import HybridRetriever
from raglab.rerank import RerankRetriever
from raglab.vector import VectorRetriever


def test_bm25_baseline_is_pinned() -> None:
    # A change that moves these is a real change in retrieval quality: update the number on purpose
    # (and evals/results.md with it), never let it drift silently.
    report = run_eval(Retriever(), k=5)
    assert report.n == 20
    assert report.recall_at_k == pytest.approx(0.700, abs=0.001)
    assert report.mrr == pytest.approx(0.633, abs=0.002)
    assert report.ndcg_at_k == pytest.approx(0.650, abs=0.002)


def test_vector_beats_bm25_on_ranking() -> None:
    # The central claim of the repo: dense retrieval fixes the vocabulary-mismatch misses.
    bm25 = run_eval(Retriever(), k=5)
    vector = run_eval(VectorRetriever(), k=5)
    assert vector.recall_at_k >= bm25.recall_at_k
    assert vector.mrr > bm25.mrr


def test_vector_and_hybrid_are_pinned() -> None:
    vector = run_eval(VectorRetriever(), k=5)
    hybrid = run_eval(HybridRetriever(), k=5)
    assert vector.recall_at_k == pytest.approx(1.0)
    assert vector.mrr == pytest.approx(0.910, abs=0.03)
    assert hybrid.recall_at_k == pytest.approx(1.0)
    # The honest finding: equal-weight RRF with a weak BM25 ranks below vectors alone here.
    assert hybrid.mrr < vector.mrr


def test_each_gate_passes_at_its_committed_floor() -> None:
    assert check_gate(run_eval(Retriever(), k=5), GATES["bm25"]) == []
    assert check_gate(run_eval(VectorRetriever(), k=5), GATES["vector"]) == []
    assert check_gate(run_eval(HybridRetriever(), k=5), GATES["hybrid"]) == []
    assert check_gate(run_eval(RerankRetriever(), k=5), GATES["rerank"]) == []


def test_gate_can_fail() -> None:
    # A gate that cannot fail is decoration.
    report = run_eval(Retriever(), k=5)
    impossible = GateThresholds(recall_at_k=0.99, mrr=0.99, ndcg_at_k=0.99)
    assert len(check_gate(report, impossible)) == 3
