# rag-eval-lab

Retrieval for a two-tenant help centre, built to be measured. Four retrievers (BM25, dense vectors,
an RRF hybrid, a feature reranker) are scored on the same labelled query set with one harness, a CI
gate fails the build when quality drops, and answers are extractive and cited so every claim traces
to a document. No API key, no torch, no network.

[![CI](https://github.com/shilpa-angadi/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shilpa-angadi/rag-eval-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Live demo

![Demo: a cited answer from the vector retriever, an abstention on an off-topic question, and the CI eval gate passing](https://raw.githubusercontent.com/shilpa-angadi/rag-eval-lab/demo-media/demo.gif)

A 25 second terminal run, no keys: a search over the `acme` tenant, a grounded cited answer, the same
answer layer abstaining on an off-topic question instead of inventing one, and `raglab eval --check`
passing the committed floor. The recording is made by the [demo workflow](.github/workflows/demo.yml)
on every change, so it never drifts from the code.

## Results

Same labelled set (n=20, k=5), reproduced by `uv run raglab eval --retriever <name>`. CI fails a pull
request if any retriever drops below its committed floor.

<!-- results:start -->
| retriever | recall@5 | MRR | nDCG@5 | top-1 correct |
| --- | --- | --- | --- | --- |
| BM25 (lexical) | 0.700 | 0.633 | 0.650 | 12 / 20 |
| vector (model2vec) | **1.000** | **0.910** | **0.932** | **17 / 20** |
| hybrid (RRF) | 1.000 | 0.814 | 0.861 | 14 / 20 |
| rerank (features over hybrid) | 1.000 | 0.764 | 0.824 | 12 / 20 |

Vectors fix BM25's vocabulary-mismatch misses. The RRF hybrid matches their recall but ranks worse,
and the feature reranker worse still: on a corpus built around paraphrase, lexical signals are mostly
noise and drag the strong semantic ranking down. The full write-up, including the proof of why the
reranker loses and the in-sample calibration of the abstention floor, is in
[`evals/results.md`](evals/results.md).
<!-- results:end -->

## Why I built it

Most RAG write-ups report a single recall number on a happy-path query set and stop there. The
questions that decide whether retrieval is usable come after that: does the clever step actually beat
the simple one on the same questions, what does the system do when the answer is not in the corpus,
and does one customer's search ever reach another customer's documents. This repo is those questions,
small enough to read in an afternoon, with the numbers measured rather than asserted and the results
that did not go the expected way written down instead of hidden.

## How it works

```mermaid
flowchart LR
  Q[query + tenant] --> B[BM25 index]
  Q --> V[vector index]
  B --> H[RRF hybrid pool]
  V --> H
  H --> R[feature reranker]
  V --> A{answer layer}
  A -->|best sentence >= floor| C[cited sentence + doc id]
  A -->|below floor or no hits| N[abstain]
  B -.scored by.-> E[eval harness: recall, MRR, nDCG]
  V -.-> E
  H -.-> E
  R -.-> E
  E --> G[[CI gate: raglab eval --check]]
```

- **Per-tenant indexes** (`bm25.py`, `vector.py`): one index per tenant on every path, so a search
  can only ever return that tenant's documents. A test checks it across all four retrievers.
- **BM25** (`bm25.py`): Okapi BM25 written out, dependency-free, the lexical baseline.
- **Dense vectors** (`vector.py`, `embeddings.py`): model2vec static embeddings (`potion-base-8M`),
  L2-normalised so a dot product is cosine similarity. No torch, no API key.
- **Hybrid** (`hybrid.py`): reciprocal rank fusion of the BM25 and vector lists.
- **Reranker** (`rerank.py`): re-scores the hybrid pool with cosine plus lexical features, weights
  fixed a priori, not tuned on the eval set.
- **Answer layer** (`answer.py`): extractive. Takes the top-1 document from the vector retriever and
  returns the sentence closest to the question with a citation, or abstains when the best sentence's
  cosine similarity is below a calibrated floor.
- **Eval harness and gate** (`eval.py`, `cli.py`): recall@k, MRR and nDCG@k on the labelled set;
  `raglab eval --check` exits non-zero below the committed floor, per retriever.

## What I tried that didn't work

- **Hybrid did not beat vectors.** Conventional wisdom says RRF hybrid beats either retriever alone.
  Here the hybrid (MRR 0.814) ranked worse than the vector retriever (MRR 0.910) while matching its
  recall. On this corpus the embeddings are strong and BM25 is weak, and equal-weight fusion lets
  BM25's noisier order displace the vector retriever's rank-1 answers. Fusion helps when both inputs
  are decent; it hurts when one is much weaker.
- **The feature reranker made it worse, not better** (MRR 0.764). The test
  `test_cosine_only_rerank_recovers_dense_precision` isolates the cause: re-order the exact same pool
  by the dense score alone and MRR climbs back to vector level. The reranking idea is sound, the
  hand-built lexical features are what cost precision on a paraphrased corpus. The real upgrade is a
  cross-encoder, left out on purpose to stay torch-free and keyless.
- **Abstention was dead code for the dense path.** It originally fired only on an empty result set,
  which the dense retrievers never produce (they always return top-k), so an off-topic question got a
  confident wrong answer. The fix is a cosine floor on the best sentence, calibrated in-sample. The
  margin between answerable and out-of-scope is thin (0.310 vs 0.296), stated plainly in
  `evals/results.md` rather than dressed up as a tuned threshold.
- **The answer layer defaulted to the worst retriever.** It extracted from `rerank`, which the evals
  rank last on top-1 (12/20), so it was wrong about 40% of the time. It now defaults to `vector`
  (17/20). The lesson: for an extractive answer, top-1 accuracy is the number that matters, not
  recall@5, and they come apart.

## Defend the choices

- **model2vec over a sentence-transformer:** static embeddings keep the repo torch-free, keyless and
  fast to start, and they are already enough to beat BM25 to recall 1.000 on this set. A heavier
  encoder is the upgrade path, measured separately, not assumed.
- **An extractive answer over an LLM:** the contract a help centre needs is that every answer comes
  from a named document and the system refuses when it has nothing. Extraction enforces that with no
  model call and no key; an LLM is a drop-in rewrite behind the same grounding contract.
- **A CI gate over a one-off benchmark:** a recall number in a notebook rots. A gate that fails the
  build below a committed floor turns "retrieval quality" into something a pull request cannot quietly
  regress.
- **Keeping the losing numbers:** the hybrid and reranker results are written down because the point
  of the repo is the measurement. A reader learns more from a documented negative result than from a
  retriever chosen because it happened to win.

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). No API key, no network.

<!-- run-it:start -->
```bash
uv sync
uv run raglab search acme "my secret key leaked, make a new one"        # defaults to hybrid
uv run raglab answer acme "can I get my money back for the unused year" # grounded, cited, vector
uv run raglab answer acme "what is the capital of France"               # abstains
uv run raglab eval --retriever vector --check                           # the CI gate
```
<!-- run-it:end -->

`search` takes `--retriever bm25|vector|hybrid|rerank` and `--k`; `answer` takes `--retriever` and
`--k`; `eval` takes `--retriever`, `--k` and `--check`.

## Tradeoffs and known limits

- The corpus is small (two tenants, twenty articles) and seeded, chosen to make the
  vocabulary-mismatch and tenant-isolation problems concrete. The numbers are measured on it, not
  claimed to generalise to a production corpus.
- The abstention floor is calibrated in-sample on a small, hand-written probe set, with a thin margin.
  It is a demonstrated mechanism; a real deployment re-calibrates it on held-out probes.
- The reranker uses fixed, hand-chosen lexical weights, on purpose: the finding is that lexical
  features hurt here, so tuning them would bury the lesson. A cross-encoder is the honest next step.
- Everything is extractive and rule-scored. There is no generative model in the loop, by design.

## Development

```bash
uv sync
uv run pre-commit install
uv run pytest
uv run ruff check src tests && uv run mypy src
uv run raglab eval --retriever vector --check
```

CI runs lint, strict mypy, the test suite and the eval gate. Layout: `src/raglab` (package), `tests`
(unit, isolation and answer tests), `evals` (the labelled-set write-up).

## License

MIT, Copyright (c) 2026 Shilpa Angadi. No bundled third-party datasets, model weights or fonts that
require separate attribution.
