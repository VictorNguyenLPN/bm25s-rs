"""Rerun the Python BM25S baseline from arXiv:2407.03618 on BEIR."""
import argparse
from array import array
import csv
from importlib.metadata import version
from itertools import chain
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import bm25s
import numpy as np
import pyarrow.parquet as pq
import pytrec_eval
import Stemmer

from download_bm25s_paper import DATASETS

BASELINE = ("lucene", 1.5, 0.75, "en", "snowball")
CONFIGURATIONS = (
    BASELINE,
    ("lucene", 1.5, 0.75, "en", None),
    ("lucene", 1.5, 0.75, None, None),
    ("lucene", 1.5, 0.75, None, "snowball"),
    ("lucene", 0.9, 0.4, "en", "snowball"),
    ("lucene", 1.2, 0.75, "en", "snowball"),
    ("atire", 1.2, 0.75, "en", "snowball"),
    ("bm25+", 1.2, 0.75, "en", "snowball"),
    ("bm25l", 1.2, 0.75, "en", "snowball"),
    ("robertson", 1.2, 0.75, "en", "snowball"),
)


def parquet_batches(paths, columns):
    for path in paths:
        yield from pq.ParquetFile(path).iter_batches(
            batch_size=16384, columns=columns, use_threads=False
        )


def dataset_parts(corpus_dir, dataset):
    if dataset == "cqadupstack":
        # Match the upstream benchmark's single merged collection, with namespaced IDs.
        return [(path.name + "_", path) for path in sorted(corpus_dir.iterdir())
                if (path / "corpus").is_dir()]
    return [("", corpus_dir)]


def read_qrels_and_queries(data_dir, dataset, parts):
    split = "dev" if dataset == "msmarco" else "test"
    qrels, queries = {}, {}
    for prefix, part in parts:
        if prefix:
            qrel_path = data_dir / f"{dataset}-qrels" / part.name / f"{split}.tsv"
        else:
            qrel_path = data_dir / f"{dataset}-qrels" / f"{split}.tsv"
        with qrel_path.open(newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                query_id = prefix + row["query-id"]
                doc_id = prefix + row["corpus-id"]
                qrels.setdefault(query_id, {})[doc_id] = int(row["score"])
        for batch in parquet_batches(sorted((part / "queries").glob("*.parquet")), ["_id", "text"]):
            batch = batch.to_pydict()
            queries.update(
                (prefix + query_id, text)
                for query_id, text in zip(batch["_id"], batch["text"], strict=True)
                if prefix + query_id in qrels
            )
    assert queries.keys() == qrels.keys(), f"Missing judged queries in {dataset}"
    return split, qrels, queries


class CorpusTokens:
    """Keep the full corpus in packed int32 IDs while BM25S indexes each document."""
    def __init__(self):
        self.ids = array("i")
        self.offsets = array("Q", [0])

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, row):
        if row >= len(self):
            raise IndexError(row)
        return memoryview(self.ids)[self.offsets[row]:self.offsets[row + 1]]


def tokenize_corpus(parts, stopwords, stemmer):
    docs, vocab, tokens = [], {}, CorpusTokens()
    tokenize_seconds = 0.0
    for prefix, part in parts:
        paths = sorted((part / "corpus").glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(part / "corpus")
        for batch in parquet_batches(paths, ["_id", "title", "text"]):
            batch = batch.to_pydict()
            docs.extend(prefix + row_id for row_id in batch["_id"])
            texts = [title + " " + text for title, text in zip(batch["title"], batch["text"], strict=True)]
            start = perf_counter()
            batch_tokens = bm25s.tokenize(
                texts, stopwords=stopwords, stemmer=stemmer, show_progress=False
            )
            remap = np.fromiter(
                (vocab.setdefault(term, len(vocab)) for term in batch_tokens.vocab),
                dtype=np.int32, count=len(batch_tokens.vocab),
            )
            ends = np.fromiter(map(len, batch_tokens.ids), dtype=np.int64, count=len(texts))
            ends.cumsum(out=ends)
            flat = np.fromiter(chain.from_iterable(batch_tokens.ids), dtype=np.int32, count=ends[-1])
            tokens.offsets.frombytes((ends + len(tokens.ids)).tobytes())
            tokens.ids.frombytes(remap[flat].tobytes())
            tokenize_seconds += perf_counter() - start
            if len(docs) % (16384 * 64) < len(texts):
                print(f"Tokenized {len(docs):,} documents", flush=True)
    assert len(docs) == len(tokens) and len(tokens.ids) == tokens.offsets[-1]
    return docs, vocab, tokens, tokenize_seconds


def evaluate(qrels, query_ids, hits, scores, doc_ids=None):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.1000"})
    metrics = {}
    for start in range(0, len(query_ids), 256):
        end = start + 256
        hit_rows = hits[start:end]
        if doc_ids is not None:
            hit_rows = ([doc_ids[int(row)] for row in hit_row] for hit_row in hit_rows)
        runs = {
            query_id: {
                str(doc_id): float(score)
                for doc_id, score in zip(hit_row, score_row, strict=True)
                if doc_id != query_id
            }
            for query_id, hit_row, score_row in zip(
                query_ids[start:end], hit_rows, scores[start:end], strict=True
            )
        }
        metrics.update(evaluator.evaluate(runs))
    assert metrics.keys() == qrels.keys(), "Evaluation dropped judged queries"
    return {
        key: sum(row[key] for row in metrics.values()) / len(metrics)
        for key in ("ndcg_cut_10", "recall_1000")
    }


def run(dataset, data_dir, result_dir, baseline_only, repetitions):
    corp_dir = data_dir / dataset
    qrels_dir = data_dir / f"{dataset}-qrels"
    snapshots = [json.loads((path / "snapshot.json").read_text()) for path in (corp_dir, qrels_dir)]
    parts = dataset_parts(corp_dir, dataset)
    assert len(parts) == (12 if dataset == "cqadupstack" else 1)
    split, qrels, queries = read_qrels_and_queries(data_dir, dataset, parts)
    query_ids = list(queries)
    configs = (BASELINE,) if baseline_only else CONFIGURATIONS
    for stopwords, stem_name in dict.fromkeys(config[3:] for config in configs):
        pending = [
            (method, k1, b, result_dir / (
                f"{dataset}-{method}-{k1}-{b}-{stopwords or 'none'}-{stem_name or 'none'}.json"
            ))
            for method, k1, b, stop, stem in configs if (stop, stem) == (stopwords, stem_name)
        ]
        pending = [config for config in pending if not config[-1].exists()]
        if not pending:
            continue
        stemmer = Stemmer.Stemmer("english") if stem_name else None
        docs, vocab, tokens, corpus_time = tokenize_corpus(parts, stopwords, stemmer)
        print(f"{dataset} {stopwords}/{stem_name}: {len(docs):,} docs, "
              f"{len(tokens.ids):,} tokens in {corpus_time:.1f}s", flush=True)
        for method, k1, b, path in pending:
            model = bm25s.BM25(method=method, k1=k1, b=b, delta=0.5)
            start = perf_counter()
            model.index(bm25s.tokenization.Tokenized(tokens, vocab), show_progress=False, leave_progress=False)
            index_time = perf_counter() - start
            print(f"{dataset} {method} {k1}/{b}: indexed in {index_time:.1f}s", flush=True)
            timings = []
            for repetition in range(repetitions if (method, k1, b, stopwords, stem_name) == BASELINE else 1):
                start = perf_counter()
                query_tokens = bm25s.tokenize(
                    list(queries.values()), stopwords=stopwords, stemmer=stemmer,
                    return_ids=False, show_progress=False,
                )
                query_token_time = perf_counter() - start
                retrieval = {}
                for backend in ("jax", "numpy"):
                    start = perf_counter()
                    hits, scores = model.retrieve(
                        query_tokens, corpus=docs, k=1000, n_threads=0,
                        backend_selection=backend, show_progress=False,
                    )
                    retrieval[backend] = perf_counter() - start
                    if repetition == 0:
                        if backend == "jax":
                            jax_scores = scores
                            jax_metrics = evaluate(qrels, query_ids, hits, scores)
                        else:
                            np.testing.assert_allclose(jax_scores, scores, atol=1e-6, rtol=1e-5)
                            # The paper's script evaluates NumPy document IDs with JAX scores.
                            metrics = evaluate(qrels, query_ids, hits, jax_scores)
                    del hits, scores
                timings.append({
                    "tokenize_queries_s": query_token_time,
                    "jax_retrieve_s": retrieval["jax"],
                    "numpy_retrieve_s": retrieval["numpy"],
                    "paper_qps": len(queries) / (query_token_time + min(retrieval.values())),
                })
                print(f"{dataset} {method} run {repetition + 1}: {timings[-1]['paper_qps']:.2f} QPS",
                      flush=True)
            result = {
                "dataset": dataset, "split": split, "snapshots": snapshots,
                "python": platform.python_version(), "bm25s": bm25s.__version__,
                "dependencies": {name: version(name) for name in (
                    "numpy", "scipy", "jax", "jaxlib", "PyStemmer", "pytrec-eval-terrier", "pyarrow"
                )},
                "method": method, "k1": k1, "b": b, "delta": 0.5,
                "stopwords": stopwords, "stemmer": stem_name, "top_k": 1000,
                "num_docs": len(docs), "num_queries": len(queries), "num_tokens": len(tokens.ids),
                "tokenize_corpus_s": corpus_time, "index_s": index_time,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "scores": metrics, "jax_scores": jax_metrics, "runs": timings,
            }
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(path)
            print(f"{dataset} {method} {k1}/{b}: nDCG@10 = {100 * metrics['ndcg_cut_10']:.4f}", flush=True)
            del model, jax_scores
        del docs, vocab, tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=Path("target/bm25s-paper/data"))
    parser.add_argument("--result-dir", type=Path, default=Path("benchmarks/results/bm25s-paper"))
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    run(args.dataset, args.data_dir, args.result_dir, args.baseline_only, args.repetitions)
