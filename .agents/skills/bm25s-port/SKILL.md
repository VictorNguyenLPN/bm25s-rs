---
name: bm25s-port
description: Implement or verify bm25s-rush against xhluca/bm25s. Use for tokenizer, scoring, ranking, CLI, index interoperability, and retrieval benchmarks.
---

# Port BM25S to Rust

1. Pin `bm25s==0.3.17`, NumPy, and the tokenizer settings. Generate fixtures from the four documents in the [upstream quickstart](https://github.com/xhluca/bm25s/blob/0.3.17/README.md#quickstart). Record tokens, vocabulary, per-document scores, top-k, and a saved index. Cover repeated and unknown terms, empty queries, ties at the cutoff, invalid `k`, and a small Unicode case with metadata.
2. Start with Lucene (`k1=1.5`, `b=0.75`, `float32` scores, `int32` indices). Test with shared tokens first to isolate scoring. Then exercise raw text through tokenization, eager CSC indexing, retrieval, save, and reopen through the library and CLI. Keep Python in the fixture generator and comparison harness.
3. Compare scores with `atol=1e-6` and `rtol=1e-5` as initial thresholds. For the normalized ranking check, sort by descending score and ascending document ID before cutting top-k. Record native differences at the tie boundary. Reproduce any score mismatch outside tolerance or rank change outside a tie.
4. Verify both Python-to-Rust and Rust-to-Python index loading. Check the upstream CSC `.npy` arrays, vocabulary, parameters, row-to-document mapping, and optional corpus JSONL. Exercise normal load and `mmap`, including missing and malformed files. See [upstream save and load](https://github.com/xhluca/bm25s/blob/0.3.17/bm25s/__init__.py#L941-L1162).
5. Benchmark Lucene on [NFCorpus](https://github.com/xhluca/bm25-benchmarks#stats) after the small fixture passes. Use the full corpus and test split, fixed text assembly, the same machine and one thread, `k=10`, and a Rust release build. Warm up queries and retain raw results from at least five measured runs. Record tokenize, build, open, and query timings separately, plus p50/p95, QPS, peak RSS, index size, nDCG@10, and Recall@10. Select the NumPy backend explicitly for the first baseline. Measure warmed Numba separately if the paper compares against it.
6. Extend coverage to Robertson, ATIRE, BM25L, BM25+, `idf_method`, `delta`, score shifting, tokenizer options, batch search, `weight_mask`, and upstream corpus formats. Cover Hub and MCP after the core workflow. Treat Python bindings as a separate integration if callers need them.

Run formatting, Clippy, and the relevant tests for Rust changes. Preserve the dataset revision or checksum, exact code revisions, configuration, commands, and raw runs used to regenerate paper tables. Use [bm25s-report](../bm25s-report/SKILL.md) when writing up verified differences.
