# Changelog

2026-12-13 | demo | added demo/demo.tape and .github/workflows/demo.yml to record a keyless terminal demo (search, cited answer, abstention, eval gate) and publish demo.gif to the demo-media branch; README embeds it.
2026-12-13 | docs | rewrote README to the full standard (live demo, results with top-1 column, why, how-it-works diagram, what-didn't-work, defend, tradeoffs); removed em dashes from README and evals/results.md.
2026-12-13 | answer confidence floor | abstention was dead code on the dense path (retriever always returns top-k, so an off-topic query got a confident wrong answer). Added answer.MIN_SIMILARITY=0.30 cosine floor on the best sentence; calibrated IN-SAMPLE (labelled min 0.310 vs out-of-scope max 0.296, thin margin, documented). Red/green test test_abstains_on_out_of_scope_query_the_retriever_still_matches.
2026-12-13 | answer default retriever | `answer` defaulted to rerank, the worst retriever on top-1 (12/20), so ~40% of cited answers were wrong. Changed default to vector (top-1 17/20). Top-1 measured for all four retrievers and added to README/results.
2026-12-13 | deps | removed six unused runtime deps (fastapi, uvicorn, jinja2, httpx, pydantic, pydantic-settings) and pytest-asyncio + asyncio config and the pydantic.mypy plugin: the repo is CLI-only, those were web-scaffold leftovers. Runtime deps now model2vec, numpy, typer. All checks still green.
2026-12-12 | cited answers | added grounded, cited answers that abstain honestly when retrieval finds nothing.
2026-12-12 | reranker | added a feature reranker over the hybrid pool. HONEST finding kept in: lexical rerank features HURT on the paraphrased corpus (MRR 0.764 < vector 0.910).
2026-12-12 | retrieval | added dense vector and hybrid retrieval over the same eval set.
2026-12-12 | secrets CI | scan for secrets over full history, not just a commit range.
2026-12-12 | initial build | BM25 baseline with per-tenant isolation + CI eval gate. 37 tests, 4 eval gates. CI: lint / test / eval / attribution / secrets.
