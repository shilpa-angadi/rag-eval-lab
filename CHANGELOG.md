# Changelog

2026-12-12 | cited answers | added grounded, cited answers that abstain honestly when retrieval finds nothing.
2026-12-12 | reranker | added a feature reranker over the hybrid pool. HONEST finding kept in: lexical rerank features HURT on the paraphrased corpus (MRR 0.764 < vector 0.910).
2026-12-12 | retrieval | added dense vector and hybrid retrieval over the same eval set.
2026-12-12 | secrets CI | scan for secrets over full history, not just a commit range.
2026-12-12 | initial build | BM25 baseline with per-tenant isolation + CI eval gate. 37 tests, 4 eval gates. CI: lint / test / eval / attribution / secrets.
