# rag-eval-lab

Retrieval for a two-tenant help centre, built to be **measured**. Every retriever is scored on a
labelled query set with the same harness, and a CI gate fails the build when retrieval quality drops.

The point of the repo is the evaluation, not a demo: you can see exactly how much each step — BM25,
then dense vectors, then hybrid fusion, then a reranker — actually moves recall, MRR and nDCG on the
same questions, and tenants never see each other's documents.

## Status

Built in the open, one layer at a time. Done so far:

- **BM25 baseline** — Okapi BM25, written out, dependency-free.
- **Per-tenant isolation** — one index per tenant, so a search cannot return another tenant's text.
- **Eval harness + gate** — recall@k, MRR, nDCG@k on a labelled set; `raglab eval --check` exits
  non-zero below the committed floor.

Next: dense vectors, hybrid (reciprocal rank fusion), a cross-encoder reranker, cited answers, and a
browser demo. Each lands with its own before/after numbers.

## Run it

No API keys, no network.

```bash
uv sync
uv run raglab search acme "my secret key leaked, make a new one"
uv run raglab eval --k 5 --check
```

## Results

BM25 baseline on the labelled set (n=20, k=5) — numbers are reproduced by `uv run raglab eval`:

<!-- results:start -->
See `evals/baseline.md` for the current measured numbers and the gate floor.
<!-- results:end -->

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
