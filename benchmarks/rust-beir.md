# Rust and Python BM25S on BEIR

The benchmark uses the same 15 corpora, splits, document order, and judgments
as the [Python reproduction](bm25s-paper.md). The corpus and qrels revisions
are pinned in [bm25s-paper-snapshots.json](bm25s-paper-snapshots.json).
All engines use Lucene scoring with `k1=1.5`, `b=0.75`, and top 1,000 results.

## Full-query effectiveness

Rust builds its index from `title + " " + text` with its English stopwords
and English Snowball stemmer. The streaming builder packs each document's
term counts while keeping only its current token strings in memory. Rust
runs every judged query with its own tokenizer. The same trec_eval judgments
give nDCG@10 and Recall@1000 for both Rust and the existing Python 0.1.7 runs.
The native Rust quality run records search time including query tokenization.
Its build time includes streaming text from the Parquet reader. MS MARCO and
FEVER partition the judged query list across three workers and restore
the original order before evaluation. A complete NFCorpus run produced
byte-identical ranked hits with one or two workers. Full-query QPS is given
for quality runs with one worker.

Both engines reproduce the published nDCG@10 on all 15 datasets to one decimal
place. Rust averages 39.710523%, and Python BM25S 0.1.7 averages 39.708344%.
Fourteen native Rust nDCG values are identical to the Python reproduction.
Recall@1000 matches Python's JAX rankings on all 15 datasets. The historical
rows pairing NumPy IDs with JAX scores give different Recall@1000 on
NFCorpus, Quora, and MS MARCO.

On NFCorpus, Rust and JAX return the same ranked document IDs for all 323
queries. NumPy selects different documents for 266 queries, always from a
tie at rank 1,000. Recall@1000 is 42.88% for Rust and JAX, and 47.74% for
NumPy. [Raw cutoff check](https://huggingface.co/datasets/loveCiForever/bm25s-rs/blob/main/benchmarks/results/rust-beir/nfcorpus-cutoff-check.json)

On SciFact, the two indexes have the same vocabulary and posting rows.
All 497,492 posting scores meet the numerical tolerance, with a maximum
absolute difference of 9.54e-7. The nDCG difference comes from query 873.
The same difference appears when Python loads both indexes with either
top-k backend. [Raw SciFact check](https://huggingface.co/datasets/loveCiForever/bm25s-rs/blob/main/benchmarks/results/rust-beir/scifact-score-check.json)

## Paired retrieval timing

All engines reopen the same Rust-built, buffered CSC index and use the same
pretokenized queries. Each dataset contributes up to 128 queries sampled
at evenly spaced positions in its judged split. Each backend warms up once
and then records five passes of the sample at `k=1000`. The timed scope is
one call to the public search or retrieval API per query, including scoring,
top-k, and creation of the returned arrays or hits. Query tokenization, ID
mapping, printing, evaluation, and index loading are outside the timed scope.

The comparison records Python BM25S 0.3.17 with NumPy and Python BM25S 0.1.7
with both NumPy and JAX. The latter speed ratio uses the faster median QPS
of the two historical backends. QPS is the median of the five per-pass rates.
p95 pools the individual query latencies. Every paired timing uses a single
logical CPU on the same Core i7-1280P.

Rust has higher QPS on 9 of 15 datasets against BM25S 0.3.17 NumPy, with a
median ratio of 1.82×. It has higher QPS on 8 of 15 against the faster
historical backend, with a median ratio of 1.04×. On MS MARCO, the paired
rates are 8.37 QPS for Rust, 13.96 for BM25S 0.3.17 NumPy, and 24.82 for
BM25S 0.1.7 JAX. [Results for all datasets](https://huggingface.co/datasets/loveCiForever/bm25s-rs/blob/main/benchmarks/results/rust-beir/comparison.csv)

## Reproduce

Use the data and historical Python environment from the
[Python reproduction](bm25s-paper.md).

If you skipped the Python baseline runs, download their archived results
before running this comparison. If you ran the baseline locally, use those
results directly.

```bash
hf download loveCiForever/bm25s-rs --type dataset \
  --include 'benchmarks/results/bm25s-paper/*' --local-dir .
```

```bash
cargo build --locked --release --example beir_bench
uv venv --python 3.12 target/bm25s-paper/comparison-env
uv pip install --python target/bm25s-paper/comparison-env/bin/python \
  -r benchmarks/rust-beir-requirements.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

for dataset in arguana climate-fever cqadupstack dbpedia-entity fever fiqa \
  hotpotqa msmarco nfcorpus nq quora scidocs scifact trec-covid webis-touche2020; do
  taskset -c 4 target/bm25s-paper/comparison-env/bin/python \
    tools/benchmark_beir.py quality "$dataset"
  taskset -c 4 target/bm25s-paper/comparison-env/bin/python \
    tools/benchmark_beir.py measure "$dataset"
  taskset -c 4 target/bm25s-paper/historical-env/bin/python \
    tools/benchmark_beir.py measure-paper "$dataset"
done
target/bm25s-paper/comparison-env/bin/python tools/benchmark_beir.py summary \
  > benchmarks/results/rust-beir/comparison.csv
```

Choose an available logical CPU and use the same CPU throughout the paired runs.
For parallel quality evaluation, pass multiple CPUs to `taskset` and set
`--quality-workers` to the worker count.
The indexes and rankings stay in `target/rust-beir`. Use a fresh `--work`
directory if the Rust binary changes. Raw timings, index sizes, and corpus
metrics are kept in `benchmarks/results/rust-beir`.
