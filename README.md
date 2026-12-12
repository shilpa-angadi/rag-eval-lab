# rag-eval-lab

Retrieval for a two-tenant help centre, built to be **measured**. Every retriever is scored on a
labelled query set with the same harness, and a CI gate fails the build when retrieval quality drops.

The point of the repo is the evaluation, not a demo: you can see exactly how much each step — BM25,
then dense vectors, then hybrid fusion, then a reranker — actually moves recall, MRR and nDCG on the
same questions, and tenants never see each other's documents.

## Status

Built in the open, one layer at a time. Done so far:

- **BM25 baseline** — Okapi BM25, written out, dependency-free. recall@5 0.700.
- **Dense vectors** — model2vec static embeddings (no torch, no API key). recall@5 1.000, MRR 0.910.
- **Hybrid (RRF)** — reciprocal rank fusion of the two. Perfect recall, but *lower* MRR than vectors
  alone on this corpus — a real result, written up in `evals/results.md`.
- **Per-tenant isolation** — one index per tenant on every path, so a search cannot return another
  tenant's text. Proven by a test.
- **Eval harness + gate** — recall@k, MRR, nDCG@k on a labelled set; `raglab eval --check` exits
  non-zero below the committed floor, per retriever.

Next: a cross-encoder reranker over the high-recall hybrid candidates, cited answers, and a browser
demo. Each lands with its own before/after numbers.

## Run it

No API keys, no network.

```bash
uv sync
uv run raglab search acme "my secret key leaked, make a new one"   # defaults to hybrid
uv run raglab eval --retriever vector --check
```

## Results

Same labelled set (n=20, k=5), reproduced by `uv run raglab eval --retriever <name>`:

<!-- results:start -->
| retriever | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- |
| BM25 | 0.700 | 0.633 | 0.650 |
| vector | 1.000 | 0.910 | 0.932 |
| hybrid (RRF) | 1.000 | 0.814 | 0.861 |

Vectors fix BM25's vocabulary-mismatch misses; the RRF hybrid matches their recall but ranks
slightly worse here, because fusing a strong retriever with a much weaker one by equal rank hurts.
Full write-up and the gate floors are in [`evals/results.md`](evals/results.md).
<!-- results:end -->

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
