# Reproduce the NFCorpus run

Run on Linux from the repository root with Rust, `uv`, and `hf` installed. The commands fetch the BEIR test data at the revisions recorded in the benchmark manifest.

Run the small Python comparison first to verify both index directions and the weighted batch, tokenizer, and input-format cases.

```sh
cargo build --locked
uv run --python 3.12.3 --with-requirements tools/requirements-reference.txt --with PyStemmer==2.2.0.3 python tools/python_extended_reference.py --rust-cli target/debug/bm25s-rs --output target/extended-reference.json
```

```sh
hf download BeIR/nfcorpus corpus/corpus-00000-of-00001.parquet queries/queries-00000-of-00001.parquet --type dataset --revision b5026a0e96e8a7ac4f95f482a596389289d46269 --local-dir target/benchmark-data/nfcorpus
hf download BeIR/nfcorpus-qrels test.tsv --type dataset --revision a451b3b26d3ae1358f259c1a3a4dd61fcea35a65 --local-dir target/benchmark-data/nfcorpus-qrels
cargo build --locked --release --example nfcorpus_bench
uv run --python 3.12.3 --with-requirements tools/requirements-reference.txt --with pyarrow==19.0.1 python tools/benchmark_nfcorpus.py run --output benchmarks/results/nfcorpus-new
```

The runner uses all 3,633 documents and 323 test queries, one CPU, `k=10`, default scoring parameters, and the default English stopwords without stemming. Repeat the command with `--method robertson`, `--method atire`, `--method bm25l`, or `--method bm25+` and distinct output folders to compare all five formulas. Corpus text joins `title` and `text`. Each trial rebuilds each index and starts separate processes for buffered and mapped loading. Each search process completes one full warmup pass before timing single-query calls. Builds and searches use index files without an embedded copy of the corpus. The files are reopened with the OS cache left intact. Rust validates the CSC payload on both load paths, including `mmap`.

- `raw.jsonl.gz` contains each worker's command, phase times, peak RSS, and each measured query's latency, row IDs, and top-10 scores. Records whose `trial` is `null` are cross-implementation checks and excluded from timing aggregates.
- `summary.json` gives the median across measured runs. QPS uses the sum of per-query call times. Peak RSS is the worker's Linux `VmHWM` before writing results or exporting dense scores.
- `parity.json` contains score deltas, ranking differences before and after tie normalization, CSC compatibility, and cross-load results.
- `dense-scores.npz` contains first-trial dense matrices from each open mode and the cross-load checks. Matrices use the document and query order in `evaluation-inputs.json.gz`, which also contains the relevance judgments for recomputing nDCG and recall.
- `manifest.json` records the environment, configuration, input checksums, and source fingerprints. `source.tar.gz` captures the exact benchmark and Rust sources.
