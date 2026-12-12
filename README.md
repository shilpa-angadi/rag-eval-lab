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
- **Feature reranker** — re-scores the high-recall hybrid pool with cosine + lexical features. It
  scored *lower* still (MRR 0.764): on this paraphrased corpus the lexical features hurt, and a test
  shows reordering by the dense score alone recovers vector-level precision. Honest finding, not a win.
- **Cited answers** — returns the best-matching sentence from the top retrieved document with a
  citation to it, and **abstains** when retrieval finds nothing rather than inventing an answer.
  Extractive and keyless; a cross-encoder or LLM is the generative upgrade, same grounding contract.
- **Per-tenant isolation** — one index per tenant on every path, so a search cannot return another
  tenant's text. Proven by a test across all four retrievers.
- **Eval harness + gate** — recall@k, MRR, nDCG@k on a labelled set; `raglab eval --check` exits
  non-zero below the committed floor, per retriever.

Next: a true cross-encoder reranker (the upgrade the feature reranker points to), cited answers, and
a browser demo. Each lands with its own before/after numbers.

## Run it

No API keys, no network.

```bash
uv sync
uv run raglab search acme "my secret key leaked, make a new one"   # defaults to hybrid
uv run raglab answer acme "my login stopped working, reset it"     # grounded, cited answer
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
| rerank | 1.000 | 0.764 | 0.824 |

Vectors fix BM25's vocabulary-mismatch misses. The RRF hybrid matches their recall but ranks
slightly worse, and the feature reranker worse still — on this paraphrased corpus the lexical signals
hurt, and the dense score alone is best. The full write-up (and proof of *why* the reranker loses) is
in [`evals/results.md`](evals/results.md).
<!-- results:end -->

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
