"""Command line: search a tenant, or run the eval gate.

``raglab eval --check`` is the seed of the CI gate — it exits non-zero when retrieval quality falls
below the committed floor, so a change that quietly makes search worse fails the build.
"""

from __future__ import annotations

import typer

from raglab.bm25 import Retriever
from raglab.eval import GateThresholds, check_gate, run_eval

app = typer.Typer(add_completion=False, help="Hybrid-search RAG eval lab.")

# Floors for the BM25 baseline, set just below the measured numbers (see evals/baseline.md). They are
# meant to catch regressions, not to be tight: a real improvement raises them in the same commit.
BASELINE_GATE = GateThresholds(recall_at_k=0.65, mrr=0.58, ndcg_at_k=0.60)


@app.command()
def search(tenant: str, query: str, k: int = 5) -> None:
    """Show the top ``k`` results for QUERY within TENANT."""
    retriever = Retriever()
    results = retriever.search(tenant, query, k)
    if not results:
        typer.echo("no matches")
        raise typer.Exit(code=0)
    for rank, sd in enumerate(results, start=1):
        typer.echo(f"{rank:>2}. {sd.score:6.2f}  {sd.document.doc_id}  {sd.document.title}")


@app.command(name="eval")
def run(k: int = 5, check: bool = False) -> None:
    """Score the BM25 baseline on the labelled set; with --check, gate on the committed floor."""
    report = run_eval(Retriever(), k=k)
    typer.echo(report.as_row())
    if check:
        failures = check_gate(report, BASELINE_GATE)
        if failures:
            for f in failures:
                typer.echo(f"FAIL  {f}")
            raise typer.Exit(code=1)
        typer.echo("gate passed")


if __name__ == "__main__":
    app()
