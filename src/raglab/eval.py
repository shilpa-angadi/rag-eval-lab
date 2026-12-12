"""Run a retriever over the labelled set and reduce it to a few numbers CI can gate on.

Any object with ``search(tenant, query, k) -> list[ScoredDoc]`` can be scored, so the same harness
grades the BM25 baseline today and the hybrid and reranked retrievers added later.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from raglab.bm25 import ScoredDoc
from raglab.evalset import EVAL_QUERIES, EvalQuery
from raglab.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


class SupportsSearch(Protocol):
    """Anything the harness can grade: it returns scored docs for a tenant-scoped query."""

    def search(self, tenant: str, query: str, k: int = ...) -> list[ScoredDoc]: ...


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregate retrieval quality over the labelled set, plus the ``k`` and ``n`` behind it."""

    n: int
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float

    def as_row(self) -> str:
        return (
            f"recall@{self.k} {self.recall_at_k:.3f}  mrr {self.mrr:.3f}  "
            f"ndcg@{self.k} {self.ndcg_at_k:.3f}  (n={self.n})"
        )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_eval(
    retriever: SupportsSearch,
    queries: Sequence[EvalQuery] = EVAL_QUERIES,
    *,
    k: int = 5,
) -> EvalReport:
    """Score ``retriever`` on ``queries`` and return the mean recall@k, MRR and nDCG@k."""
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    for q in queries:
        ranked = [sd.document.doc_id for sd in retriever.search(q.tenant, q.query, k)]
        relevant = set(q.relevant)
        recalls.append(recall_at_k(ranked, relevant, k))
        rrs.append(reciprocal_rank(ranked, relevant))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))
    return EvalReport(
        n=len(queries),
        k=k,
        recall_at_k=_mean(recalls),
        mrr=_mean(rrs),
        ndcg_at_k=_mean(ndcgs),
    )


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """The floor each metric must clear for the eval gate to pass."""

    recall_at_k: float
    mrr: float
    ndcg_at_k: float


def check_gate(report: EvalReport, thresholds: GateThresholds) -> list[str]:
    """Return a list of human-readable failures; an empty list means the gate passes."""
    failures: list[str] = []
    if report.recall_at_k < thresholds.recall_at_k:
        failures.append(f"recall@{report.k} {report.recall_at_k:.3f} < {thresholds.recall_at_k:.3f}")
    if report.mrr < thresholds.mrr:
        failures.append(f"mrr {report.mrr:.3f} < {thresholds.mrr:.3f}")
    if report.ndcg_at_k < thresholds.ndcg_at_k:
        failures.append(f"ndcg@{report.k} {report.ndcg_at_k:.3f} < {thresholds.ndcg_at_k:.3f}")
    return failures
