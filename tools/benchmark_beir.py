"""Build and evaluate Rust on the historical BEIR data, then time paired retrieval."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import bm25s
import numpy as np
from pyarrow.parquet import ParquetFile
import Stemmer

from reproduce_bm25s_paper import DATASETS, dataset_parts, evaluate, parquet_batches, read_qrels_and_queries

K = 1000
RUNS = 5
SAMPLE = 128
BASELINE = "lucene-1.5-0.75-en-snowball"


def write_json(path, row):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def worker(binary, *args):
    return json.loads(subprocess.check_output([str(binary), *map(str, args)]))


def build(binary, parts, work):
    with subprocess.Popen([str(binary), "build", str(work / "index")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        with (work / "doc-ids.jsonl").open("w", encoding="utf-8") as doc_ids:
            for prefix, part in parts:
                paths = sorted((part / "corpus").glob("*.parquet"))
                for batch in parquet_batches(paths, ["_id", "title", "text"]):
                    row = batch.to_pydict()
                    doc_ids.writelines(
                        json.dumps(prefix + doc_id, ensure_ascii=False) + "\n"
                        for doc_id in row["_id"]
                    )
                    process.stdin.writelines(
                        json.dumps(title + " " + text, ensure_ascii=False) + "\n"
                        for title, text in zip(row["title"], row["text"], strict=True)
                    )
        process.stdin.close()
        response = process.stdout.read()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)
    return json.loads(response)


def rust_evaluate(binary, index_dir, work, texts, workers):
    cpus = sorted(os.sched_getaffinity(0))[:min(workers, len(texts))]
    hits_path = work / "hits.bin"

    def evaluate_shard(shard):
        i, cpu = shard
        count = len(cpus)
        rows = texts[i * len(texts) // count:(i + 1) * len(texts) // count]
        queries = work / f"queries-{i}.jsonl"
        hits = hits_path if count == 1 else work / f"hits-{i}.bin"
        queries.write_text("".join(json.dumps(query, ensure_ascii=False) + "\n" for query in rows),
                           encoding="utf-8")
        command = ["taskset", "-c", str(cpu), str(binary), "evaluate",
                   str(index_dir), str(queries), str(hits)]
        report = json.loads(subprocess.check_output(command))
        assert report["queries"] == len(rows)
        assert hits.stat().st_size == len(rows) * K * 8
        return report, hits

    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        shards = list(pool.map(evaluate_shard, enumerate(cpus)))
    if len(cpus) > 1:
        with hits_path.open("wb") as dest:
            for _, path in shards:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, dest)
    return {
        "queries": sum(report["queries"] for report, _ in shards),
        "search_ns": sum(report["search_ns"] for report, _ in shards),
        "peak_worker_rss_kib": max(report["peak_rss_kib"] for report, _ in shards),
        "workers": len(cpus), "worker_cpus": cpus,
    }, hits_path


def quality(args, work, parts, split, qrels, queries, snapshots):
    index_dir = work / "index"
    build_path = work / "build.json"
    if index_dir.is_dir() and build_path.is_file():
        build_stats = json.loads(build_path.read_text())
    else:
        print(f"{args.dataset}: streaming corpus through the Rust tokenizer and indexer", flush=True)
        build_stats = build(args.rust, parts, work)
        build_stats["index_bytes"] = sum(p.stat().st_size for p in index_dir.iterdir())
        build_stats["binary_sha256"] = digest(args.rust)
        write_json(build_path, build_stats)
    if build_stats["binary_sha256"] != digest(args.rust):
        raise ValueError(f"{index_dir} was built by a different Rust binary")
    paths = [p for _, part in parts for p in (part / "corpus").glob("*.parquet")]
    assert build_stats["documents"] == sum(ParquetFile(p).metadata.num_rows for p in paths)
    print(f"{args.dataset}: indexed {build_stats['documents']:,} documents, evaluating {len(queries):,} queries",
          flush=True)
    query, hits_path = rust_evaluate(args.rust, index_dir, work, list(queries.values()),
                                    args.quality_workers)
    assert query["queries"] == len(queries)
    with (work / "doc-ids.jsonl").open(encoding="utf-8") as source:
        ids = [json.loads(line) for line in source]
    assert len(ids) == build_stats["documents"]
    result = np.memmap(hits_path, dtype=[("row", "<u4"), ("score", "<f4")], mode="r",
                       shape=(len(queries), K))
    scores = evaluate(qrels, list(queries), result["row"], result["score"], doc_ids=ids)
    print(f"{args.dataset}: Rust nDCG@10 = {scores['ndcg_cut_10'] * 100:.6f}%", flush=True)
    write_json(args.results / f"{args.dataset}-quality.json", {
        "dataset": args.dataset, "split": split, "snapshots": snapshots,
        "build": build_stats, "query": query, "scores": scores, "k": K,
    })


def python_measure(path, queries, backends):
    historical = bm25s.__version__ == "0.1.7"
    options = {} if historical else {"show_progress": False, "backend": "numpy", "csc_backend": "numpy"}
    start = perf_counter_ns()
    model = bm25s.BM25.load(path, mmap=False, load_corpus=False, **options)
    open_s = (perf_counter_ns() - start) / 1e9

    measurements = {}
    for backend in backends:
        def search(query):
            return model.retrieve([query], k=K, n_threads=0, backend_selection=backend,
                                  show_progress=False)

        for tokens in queries:
            search(tokens)
        runs = []
        for _ in range(RUNS):
            latencies = []
            for tokens in queries:
                start = perf_counter_ns()
                hits = search(tokens)
                latencies.append(perf_counter_ns() - start)
                del hits
            runs.append(latencies)
        measurements[backend] = {"open_s": open_s, "runs_ns": runs,
                                 "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return measurements


def measure(args, work, queries):
    cpu, = os.sched_getaffinity(0)
    index_dir = work / "index"
    count = min(SAMPLE, len(queries))
    sample_indices = np.linspace(0, len(queries) - 1, count, dtype=int).tolist()
    query_ids = list(queries)
    texts = list(queries.values())
    tokens = bm25s.tokenize([texts[i] for i in sample_indices], stopwords="en",
                            stemmer=Stemmer.Stemmer("english"), allow_empty=True,
                            return_ids=False, show_progress=False)
    token_path = work / "paired-tokens.json"
    write_json(token_path, tokens)
    rust = worker(args.rust, "measure", index_dir, token_path, RUNS)
    python = python_measure(index_dir, tokens, ("numpy",))["numpy"]
    assert all(len(run) == count and min(run) > 0 for engine in (rust, python)
               for run in engine["runs_ns"])
    write_json(args.results / f"{args.dataset}-timing.json", {
        "dataset": args.dataset, "k": K, "runs": RUNS, "cpu": cpu,
        "platform": platform.platform(), "python": platform.python_version(),
        "bm25s": bm25s.__version__, "numpy": np.__version__, "scipy": version("scipy"),
        "rust_binary_sha256": digest(args.rust),
        "query_ids": [query_ids[i] for i in sample_indices],
        "tokens_sha256": digest(token_path),
        "rust": rust, "python": python,
    })
    print(f"{args.dataset}: {qps(rust) / qps(python):.2f}x Rust/Python NumPy QPS", flush=True)


def measure_paper(args, work):
    timing = json.loads((args.results / f"{args.dataset}-timing.json").read_text())
    token_path = work / "paired-tokens.json"
    assert timing["tokens_sha256"] == digest(token_path)
    assert os.sched_getaffinity(0) == {timing["cpu"]}
    tokens = json.loads(token_path.read_text())
    python = python_measure(work / "index", tokens, ("jax", "numpy"))
    assert all(len(run) == len(tokens) and min(run) > 0 for engine in python.values()
               for run in engine["runs_ns"])
    write_json(args.results / f"{args.dataset}-paper-timing.json", {
        "dataset": args.dataset, "k": K, "runs": RUNS, "cpu": timing["cpu"],
        "python": platform.python_version(), "bm25s": bm25s.__version__,
        "numpy": np.__version__, "jax": version("jax"), "tokens_sha256": timing["tokens_sha256"],
        "backends": python,
    })
    fastest = max(qps(engine) for engine in python.values())
    print(f"{args.dataset}: {qps(timing['rust']) / fastest:.2f}x Rust/Python 0.1.7 QPS", flush=True)


def qps(engine):
    return median(len(run) * 1e9 / sum(run) for run in engine["runs_ns"])


def summary(args):
    fields = (
        "dataset", "docs", "queries", "paper_ndcg_at_10_pct", "python_017_ndcg_at_10_pct",
        "rust_ndcg_at_10_pct", "rust_minus_python_ndcg_pp", "python_017_jax_ndcg_at_10_pct",
        "python_017_numpy_ids_recall_at_1000", "python_017_jax_recall_at_1000",
        "rust_recall_at_1000", "python_017_historical_local_qps",
        "rust_native_full_qps", "paired_queries", "rust_paired_qps", "python_0317_paired_qps",
        "rust_over_python_qps", "rust_p95_us", "python_0317_p95_us", "rust_index_bytes",
        "python_017_jax_paired_qps", "python_017_numpy_paired_qps", "rust_over_python_017_qps",
    )
    with Path("benchmarks/bm25s-paper-reference.csv").open(newline="") as file:
        reference = {entry["dataset"]: entry for entry in csv.DictReader(file)}
    rows = []
    for dataset in DATASETS:
        quality_path = args.results / f"{dataset}-quality.json"
        timing_path = args.results / f"{dataset}-timing.json"
        if not quality_path.exists():
            continue
        quality = json.loads(quality_path.read_text())
        paper = json.loads((args.python_baseline / f"{dataset}-{BASELINE}.json").read_text())
        assert quality["snapshots"] == paper["snapshots"] and quality["split"] == paper["split"]
        assert quality["build"]["documents"] == paper["num_docs"]
        assert quality["query"]["queries"] == paper["num_queries"]
        score = quality["scores"]
        paper_score = paper["scores"]
        row = {
            "dataset": dataset, "docs": paper["num_docs"], "queries": paper["num_queries"],
            "paper_ndcg_at_10_pct": reference[dataset][BASELINE],
            "python_017_ndcg_at_10_pct": 100 * paper_score["ndcg_cut_10"],
            "rust_ndcg_at_10_pct": 100 * score["ndcg_cut_10"],
            "rust_minus_python_ndcg_pp": 100 * (score["ndcg_cut_10"] - paper_score["ndcg_cut_10"]),
            "python_017_jax_ndcg_at_10_pct": 100 * paper["jax_scores"]["ndcg_cut_10"],
            "python_017_numpy_ids_recall_at_1000": paper_score["recall_1000"],
            "python_017_jax_recall_at_1000": paper["jax_scores"]["recall_1000"],
            "rust_recall_at_1000": score["recall_1000"],
            "python_017_historical_local_qps": float(np.mean([r["paper_qps"] for r in paper["runs"]])),
            "rust_index_bytes": quality["build"]["index_bytes"],
        }
        if quality["query"].get("workers", 1) == 1:
            row["rust_native_full_qps"] = paper["num_queries"] * 1e9 / quality["query"]["search_ns"]
        if timing_path.exists():
            timing = json.loads(timing_path.read_text())
            rust, python = timing["rust"], timing["python"]
            assert timing["rust_binary_sha256"] == quality["build"]["binary_sha256"]
            row.update(
                paired_queries=len(timing["query_ids"]), rust_paired_qps=qps(rust),
                python_0317_paired_qps=qps(python), rust_over_python_qps=qps(rust) / qps(python),
                rust_p95_us=float(np.percentile(rust["runs_ns"], 95)) / 1e3,
                python_0317_p95_us=float(np.percentile(python["runs_ns"], 95)) / 1e3,
            )
            historical_path = args.results / f"{dataset}-paper-timing.json"
            if historical_path.exists():
                historical = json.loads(historical_path.read_text())
                assert historical["tokens_sha256"] == timing["tokens_sha256"]
                python_jax = qps(historical["backends"]["jax"])
                python_numpy = qps(historical["backends"]["numpy"])
                row.update(
                    python_017_jax_paired_qps=python_jax,
                    python_017_numpy_paired_qps=python_numpy,
                    rust_over_python_017_qps=qps(rust) / max(python_jax, python_numpy),
                )
        rows.append({key: f"{value:.8f}" if isinstance(value, float) else value for key, value in row.items()})
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(f"{len(rows)} quality runs, {sum('rust_over_python_qps' in row for row in rows)} paired timings",
          file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quality", "measure", "measure-paper", "summary"))
    parser.add_argument("dataset", choices=DATASETS, nargs="?")
    parser.add_argument("--data", type=Path, default=Path("target/bm25s-paper/data"))
    parser.add_argument("--work", type=Path, default=Path("target/rust-beir"))
    parser.add_argument("--rust", type=Path, default=Path("target/release/examples/beir_bench"))
    parser.add_argument("--quality-workers", type=int, default=1)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results/rust-beir"))
    parser.add_argument("--python-baseline", type=Path, default=Path("benchmarks/results/bm25s-paper"))
    args = parser.parse_args()
    if args.stage == "summary":
        summary(args)
        return
    if args.dataset is None:
        parser.error("quality and timing stages require a dataset")
    if not 1 <= args.quality_workers <= len(os.sched_getaffinity(0)):
        parser.error("quality workers must fit the CPU affinity")
    if args.stage != "quality" and len(os.sched_getaffinity(0)) != 1:
        parser.error("pin paired timing to one logical CPU with taskset -c")
    work = args.work / args.dataset
    work.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    if args.stage == "measure-paper":
        if bm25s.__version__ != "0.1.7":
            parser.error("historical timing requires Python BM25S 0.1.7")
        measure_paper(args, work)
        return
    corpus = args.data / args.dataset
    qrels = args.data / f"{args.dataset}-qrels"
    snapshots = [json.loads((path / "snapshot.json").read_text()) for path in (corpus, qrels)]
    parts = dataset_parts(corpus, args.dataset)
    assert len(parts) == (12 if args.dataset == "cqadupstack" else 1)
    split, judgments, queries = read_qrels_and_queries(args.data, args.dataset, parts)
    if not queries:
        parser.error(f"{args.dataset} has no judged queries")
    if args.stage == "quality":
        quality(args, work, parts, split, judgments, queries, snapshots)
    else:
        if bm25s.__version__ != "0.3.17":
            parser.error("paired measurement requires Python BM25S 0.3.17")
        measure(args, work, queries)


if __name__ == "__main__":
    main()
