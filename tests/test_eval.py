import pytest

from raglab.bm25 import Retriever
from raglab.cli import BASELINE_GATE
from raglab.eval import GateThresholds, check_gate, run_eval


def test_bm25_baseline_is_pinned() -> None:
    # If a change moves these, it is a real change in retrieval quality and the number must be updated
    # on purpose (and evals/baseline.md with it), never drift silently.
    report = run_eval(Retriever(), k=5)
    assert report.n == 20
    assert report.recall_at_k == pytest.approx(0.700, abs=0.001)
    assert report.mrr == pytest.approx(0.633, abs=0.002)
    assert report.ndcg_at_k == pytest.approx(0.650, abs=0.002)


def test_gate_passes_at_the_committed_floor() -> None:
    report = run_eval(Retriever(), k=5)
    assert check_gate(report, BASELINE_GATE) == []


def test_gate_fails_when_the_floor_is_above_the_baseline() -> None:
    # The gate must be able to fail, or it is decoration.
    report = run_eval(Retriever(), k=5)
    impossible = GateThresholds(recall_at_k=0.99, mrr=0.99, ndcg_at_k=0.99)
    failures = check_gate(report, impossible)
    assert len(failures) == 3
