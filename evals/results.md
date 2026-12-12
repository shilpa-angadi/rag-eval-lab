# Results

Same labelled set (n=20, k=5), same queries, three retrievers. Reproduce with
`uv run raglab eval --retriever bm25|vector|hybrid`.

| retriever | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- |
| BM25 (lexical) | 0.700 | 0.633 | 0.650 |
| vector (model2vec) | **1.000** | **0.910** | **0.932** |
| hybrid (RRF of the two) | 1.000 | 0.814 | 0.861 |

Gate floors (`raglab eval --check`), set below the measured numbers to catch regressions:
BM25 0.65 / 0.58 / 0.60 · vector 0.95 / 0.85 / 0.88 · hybrid 0.95 / 0.75 / 0.80.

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
precision. That is the next layer, and it is measured against these same numbers so the gain (or lack
of one) is attributable rather than assumed.
