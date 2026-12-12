# BM25 baseline

Reproduce with `uv run raglab eval --k 5`.

| metric | value |
| --- | --- |
| recall@5 | **0.700** |
| MRR | **0.633** |
| nDCG@5 | **0.650** |
| queries (n) | 20 |

Gate floor (`raglab eval --check`, in `cli.py`): recall@5 ≥ 0.65, MRR ≥ 0.58, nDCG@5 ≥ 0.60 — set just
below the measured baseline to catch regressions, not to be tight.

## Where BM25 fails, and why

Eight of the twenty queries score below a perfect reciprocal rank. Every one is the same problem:
the user's words don't overlap the article's words, and a lexical scorer has nothing to match on.

| query | wanted | what BM25 did |
| --- | --- | --- |
| "a copy of an old **bill**" | invoice | miss — "bill" ≠ "invoice" |
| "get my **money back**" | refund | miss — no shared content word |
| "I want to **send something back**" | start a return | miss — matched the *faulty* return article |
| "the thing turned up **smashed**" | faulty item | miss — "smashed" ≠ "damaged" |
| "**ship to a different house**" | update address | miss — matched *international shipping* |
| "spend the **voucher**" | gift card | miss — "voucher" ≠ "gift card" |
| "how many days until it arrives" | delivery times | rank 3 |
| "my card keeps getting **rejected**" | declined | rank 3 |

This is the vocabulary-mismatch problem dense retrieval exists to solve. The next layer (sentence
embeddings + reciprocal rank fusion) is measured against exactly these numbers, on exactly these
queries, so the gain is attributable rather than asserted.
