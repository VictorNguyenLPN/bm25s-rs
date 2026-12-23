# Python BM25S reproduction

This reproduction uses the 15 BEIR datasets in Tables 1–3 of the July 2024
[BM25S paper](https://arxiv.org/html/2407.03618v1#S3). The baseline uses
Python Lucene with `k1=1.5`, `b=0.75`, English stopwords, and English
Snowball stemming. BM25S 0.1.7 is the version pinned in the authors'
[benchmark notebook](https://www.kaggle.com/code/xhlulu/benchmark-bm25s-sub-1m).
[The July 2024 benchmark code](https://github.com/xhluca/bm25-benchmarks/tree/5cba05278091d1cf6da410b4eed40378e964df4d)
specifies a retrieval depth of 1,000, the MS MARCO dev split, and the test split
for the other datasets. CQADupStack is a single collection of 12 forums with
prefixed document and query IDs.

The BEIR Parquet and qrels snapshots are recorded in
[`bm25s-paper-snapshots.json`](bm25s-paper-snapshots.json). Corpus texts join the
title and body with one space. The runner packs the corpus token IDs in chunks
and uses BM25S's original indexing and retrieval functions. A check across all
57,638 FiQA documents confirmed that the packed tokens match a single call to
the upstream tokenizer, after remapping the vocabulary IDs. CQADupStack
subsets are loaded in alphabetical order.

Retrieval runs use one CPU and compare the native JAX and NumPy backends. As in
the historical script, the reported nDCG uses NumPy document IDs with the
corresponding JAX scores after checking that the score arrays agree. The runner
also saves the metrics for JAX's own document IDs. The evaluation removes
identical query/document IDs and uses the same trec_eval nDCG calculation as
BEIR. QPS divides the query count by query tokenization time plus the faster of
the two retrieval times for each run. Local runs omit the historical
score-only warm-up pass and reuse the index between retrieval repetitions.

For NQ, a row-by-row check against the [original BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip)
found the same document and query IDs, text, and order, and the same test
judgments. The run counted 148,249,809 tokens, one above the authors' published
count. A scan treating characters added after Unicode 13 as unassigned
removed exactly one token on NQ and exactly two on DBpedia-Entity, accounting
for both count differences. The scan compares the Unicode tables used by
[Python 3.10](https://docs.python.org/3.10/library/unicodedata.html)
and [Python 3.12](https://docs.python.org/3.12/library/unicodedata.html).
Both nDCG@10 values match the paper at its reported precision.

## Results

All 15 datasets reproduced the published Lucene baseline nDCG@10 at the
paper's one-decimal precision. The macro average was 39.708344%, reported
as 39.7% in the paper. All ten Python configurations from Tables 2 and 3
also matched on NFCorpus.

The [comparison CSV](https://huggingface.co/datasets/loveCiForever/bm25s-rs/blob/main/benchmarks/results/bm25s-paper/comparison.csv) gives the paper and
local values, token count differences, and repetition counts. Local QPS was
measured on an Intel Core i7-1280P, while the paper used a Kaggle Intel Xeon
at 2.20 GHz. Each retrieval run used one logical CPU, and several datasets
ran concurrently on different CPUs. The raw JSON records the duration of
each run.

## Reproduce

Run from the repository root on Linux with Python 3.12, `uv`, and `hf`. The
download uses approximately 8.5 GiB. The larger collections may need several
GiB of RAM each during indexing.

```bash
uv venv --python 3.12 target/bm25s-paper/historical-env
uv pip install --python target/bm25s-paper/historical-env/bin/python \
  -r benchmarks/bm25s-paper-requirements.txt
python3 tools/download_bm25s_paper.py --snapshots benchmarks/bm25s-paper-snapshots.json

export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false DISABLE_TQDM=1
export PYTHONHASHSEED=0

for dataset in arguana climate-fever cqadupstack dbpedia-entity fever fiqa \
  hotpotqa msmarco nfcorpus nq quora scidocs scifact trec-covid webis-touche2020; do
  taskset -c 4 target/bm25s-paper/historical-env/bin/python \
    tools/reproduce_bm25s_paper.py "$dataset" --baseline-only --repetitions 1
done
```

Choose a CPU available on the host. Omit `--baseline-only` to run the ten
distinct BM25S configurations from Tables 2 and 3. Use a fresh `--result-dir`
to repeat completed configurations. The runner saves each completed result as
JSON and skips existing results.

The [reference CSV](bm25s-paper-reference.csv) transcribes the BM25S columns
from the paper and the dataset sizes from the
[authors' benchmark](https://github.com/xhluca/bm25-benchmarks/blob/5cba05278091d1cf6da410b4eed40378e964df4d/README.md#stats).
The nDCG values are in percentage points.

```bash
python3 tools/compare_bm25s_paper.py > target/bm25s-paper/comparison.csv
```
