# Results

Same labelled set (n=20, k=5), same queries, four retrievers. Reproduce with
`uv run raglab eval --retriever bm25|vector|hybrid|rerank`.

| retriever | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- |
| BM25 (lexical) | 0.700 | 0.633 | 0.650 |
| vector (model2vec) | **1.000** | **0.910** | **0.932** |
| hybrid (RRF of the two) | 1.000 | 0.814 | 0.861 |
| rerank (features over hybrid) | 1.000 | 0.764 | 0.824 |

Gate floors (`raglab eval --check`), set below the measured numbers to catch regressions:
BM25 0.65 / 0.58 / 0.60 · vector 0.95 / 0.85 / 0.88 · hybrid 0.95 / 0.75 / 0.80 · rerank 0.95 / 0.70 / 0.78.

## Where BM25 fails, and why

Eight of the twenty queries score below a perfect reciprocal rank under BM25. Every one is the same
problem: the user's words don't overlap the article's words, and a lexical scorer has nothing to
match on — "a copy of an old **bill**" vs *invoice*, "spend the **voucher**" vs *gift card*, "the
thing turned up **smashed**" vs *damaged*, "**send something back**" vs *return*. This is the
vocabulary-mismatch problem dense retrieval exists to solve, and the vector numbers above are
measured on exactly these queries.

## The surprise: hybrid did not win

Conventional wisdom is that hybrid search beats either retriever alone. Here it did not — the RRF
hybrid (MRR 0.814) ranked **worse** than the vector retriever alone (MRR 0.910), while matching its
perfect recall.

The reason is scale, not a bug. On this corpus the embeddings are strong and BM25 is comparatively
weak (MRR 0.633). Reciprocal rank fusion weights the two lists equally by rank, so BM25's noisier
ordering pulls some near-misses up and displaces the vector retriever's rank-1 answers. Fusion helps
when both inputs are decent and disagree usefully; it hurts when one input is much weaker.

What hybrid *does* give is recall: 1.000, the same as vector, from a broader candidate pool. That is
its real job here — generate a high-recall candidate set for a **reranker** to re-order for
precision.

## The reranker, and the second time lexical signals hurt

The reranker takes the recall-1.0 hybrid pool and re-scores each candidate with four cheap signals:
cosine similarity, query-term coverage in the body, coverage in the title, and the normalised BM25
score. Weights are fixed a priori (`cosine 1.0, coverage 0.5, title 0.4, bm25 0.3`), **not** tuned on
the eval set.

It scored **MRR 0.764 — worse than hybrid, and well below vector.** Recall stayed at 1.000 (reranking
only reorders), but precision fell. This is not a bug; it is the same lesson as hybrid-vs-vector, now
sharper: on a corpus built around *vocabulary mismatch*, the lexical features are mostly noise, and
mixing them into the score drags the strong semantic ranking down.

The test `test_cosine_only_rerank_recovers_dense_precision` isolates the cause: reorder the exact same
pool by the dense score alone (`cosine 1.0`, the rest `0`) and MRR climbs back to vector level
(≈0.91). So the reranking *idea* is sound — the hand-built lexical features are what cost precision
here. The honest conclusion for this corpus: trust the dense score, and the real reranking upgrade is
a **cross-encoder** (a model that reads query and document together), which this repo leaves out on
purpose to stay torch-free and keyless. The number is written down so the next person does not have to
rediscover that lexical features do not help paraphrased retrieval.
