"""Command line: search a tenant, or run the eval gate, with a selectable retriever.

``raglab eval --check`` is the CI gate — it exits non-zero when retrieval quality falls below the
committed floor, so a change that quietly makes search worse fails the build.
"""

from __future__ import annotations

import typer

from raglab.answer import answer_query
from raglab.bm25 import Retriever
from raglab.eval import GateThresholds, SupportsSearch, check_gate, run_eval
from raglab.hybrid import HybridRetriever
from raglab.rerank import RerankRetriever
from raglab.vector import VectorRetriever

app = typer.Typer(add_completion=False, help="Hybrid-search RAG eval lab.")

# Floors per retriever, set just below the measured numbers (see evals/results.md). They catch
# regressions, not perfection: a real improvement raises them in the same commit.
GATES: dict[str, GateThresholds] = {
    "bm25": GateThresholds(recall_at_k=0.65, mrr=0.58, ndcg_at_k=0.60),
    "vector": GateThresholds(recall_at_k=0.95, mrr=0.85, ndcg_at_k=0.88),
    "hybrid": GateThresholds(recall_at_k=0.95, mrr=0.75, ndcg_at_k=0.80),
    "rerank": GateThresholds(recall_at_k=0.95, mrr=0.70, ndcg_at_k=0.78),
}


def build(retriever: str) -> SupportsSearch:
    if retriever == "bm25":
        return Retriever()
    if retriever == "vector":
        return VectorRetriever()
    if retriever == "hybrid":
        return HybridRetriever()
    if retriever == "rerank":
        return RerankRetriever()
    raise typer.BadParameter(f"unknown retriever {retriever!r}; use bm25, vector, hybrid or rerank")


@app.command()
def search(tenant: str, query: str, k: int = 5, retriever: str = "hybrid") -> None:
    """Show the top ``k`` results for QUERY within TENANT."""
    results = build(retriever).search(tenant, query, k)
    if not results:
        typer.echo("no matches")
        raise typer.Exit(code=0)
    for rank, sd in enumerate(results, start=1):
        typer.echo(f"{rank:>2}. {sd.score:7.3f}  {sd.document.doc_id}  {sd.document.title}")


@app.command()
def answer(tenant: str, query: str, retriever: str = "vector", k: int = 3) -> None:
    """Answer QUERY for TENANT from the retrieved docs, with a citation (or abstain).

    Defaults to the ``vector`` retriever: on the labelled set it has the best top-1 (MRR 0.910),
    and the answer layer extracts from the top-1 doc, so the retriever the evals rank highest is the
    right one here — not ``rerank``, which the same evals show is worse (see evals/results.md).
    """
    result = answer_query(build(retriever), tenant, query, k=k)
    typer.echo(result.text)
    if result.grounded:
        typer.echo(f"   sources: {', '.join(result.citations)}")


@app.command(name="eval")
def run(k: int = 5, retriever: str = "hybrid", check: bool = False) -> None:
    """Score a retriever on the labelled set; with --check, gate on its committed floor."""
    report = run_eval(build(retriever), k=k)
    typer.echo(f"{retriever:>6}  {report.as_row()}")
    if check:
        failures = check_gate(report, GATES[retriever])
        if failures:
            for f in failures:
                typer.echo(f"FAIL  {f}")
            raise typer.Exit(code=1)
        typer.echo("gate passed")


if __name__ == "__main__":
    app()
