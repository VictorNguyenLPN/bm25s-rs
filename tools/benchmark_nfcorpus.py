"""Run and retain a single-core NFCorpus benchmark. See benchmarks/nfcorpus.md."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter_ns

import bm25s
import numpy as np

from python_reference import ATOL, BM25S_VERSION, MODEL, NUMPY_VERSION, RTOL, TOKENIZER


ROOT = Path(__file__).resolve().parents[1]
CORPUS_REVISION = "b5026a0e96e8a7ac4f95f482a596389289d46269"
QRELS_REVISION = "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65"
K = 10
METHODS = ("lucene", "robertson", "atire", "bm25l", "bm25+")


def peak_rss():
    with Path("/proc/self/status").open() as file:
        return next(int(line.split()[1]) for line in file if line.startswith("VmHWM:"))


def tokens_for(path, *, return_ids=False):
    texts = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]
    start = perf_counter_ns()
    tokens = bm25s.tokenize(texts, return_ids=return_ids, **TOKENIZER)
    return tokens, perf_counter_ns() - start


def build_worker(corpus, path, method):
    tokens, tokenize_ns = tokens_for(corpus, return_ids=True)
    model = bm25s.BM25(**{**MODEL, "method": method, "idf_method": method})
    start = perf_counter_ns()
    model.index(tokens, show_progress=False)
    build_ns = perf_counter_ns() - start
    del tokens
    start = perf_counter_ns()
    model.save(path, show_progress=False)
    return {
        "corpus_tokenize_ns": tokenize_ns, "build_ns": build_ns,
        "save_ns": perf_counter_ns() - start, "peak_rss_kib": peak_rss(),
    }


def query_worker(queries, path, mmap, dense):
    tokens, tokenize_ns = tokens_for(queries)
    start = perf_counter_ns()
    index = bm25s.BM25.load(path, mmap=mmap, load_corpus=False, show_progress=False)
    open_ns = perf_counter_ns() - start

    def search(query):
        return index.retrieve([query], k=K, n_threads=0, backend_selection="numpy", show_progress=False)

    start = perf_counter_ns()
    for query in tokens:
        search(query)
    warmup_ns = perf_counter_ns() - start
    measured = []
    for query in tokens:
        start = perf_counter_ns()
        hits = search(query)
        measured.append((perf_counter_ns() - start, hits))
    rss = peak_rss()
    if dense is not None:
        with dense.open("wb") as file:
            for query in tokens:
                scores = index.get_scores_from_ids(index.get_tokens_ids(query))
                file.write(np.asarray(scores, dtype="<f4").tobytes())
    return {
        "query_tokenize_ns": tokenize_ns, "open_ns": open_ns, "warmup_ns": warmup_ns,
        "peak_rss_kib": rss,
        "queries": [
            {"latency_ns": ns, "rows": hits.documents[0].tolist(), "scores": hits.scores[0].tolist()}
            for ns, hits in measured
        ],
    }


def prepare(data, work):
    # Keep the parquet reader out of the timed worker processes.
    import pyarrow
    import pyarrow.parquet as parquet

    files = {
        "corpus": data / "nfcorpus/corpus/corpus-00000-of-00001.parquet",
        "queries": data / "nfcorpus/queries/queries-00000-of-00001.parquet",
        "qrels": data / "nfcorpus-qrels/test.tsv",
    }
    with files["qrels"].open(encoding="utf-8", newline="") as file:
        qrels = defaultdict(dict)
        for row in csv.DictReader(file, delimiter="\t"):
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    corpus = parquet.read_table(files["corpus"]).to_pylist()
    all_queries = parquet.read_table(files["queries"]).to_pylist()
    queries = [row for row in all_queries if row["_id"] in qrels]
    doc_ids = [row["_id"] for row in corpus]
    query_ids = [row["_id"] for row in queries]
    if len(corpus) != 3633 or len(queries) != 323 or set(query_ids) != qrels.keys():
        raise ValueError("unexpected NFCorpus corpus or test split")
    if len(set(doc_ids)) != len(doc_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError("duplicate NFCorpus IDs")
    if {doc for query in qrels.values() for doc in query} - set(doc_ids):
        raise ValueError("test judgments reference missing documents")

    for name, rows in [("corpus", corpus), ("queries", queries)]:
        with (work / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for row in rows:
                text = f"{row['title'] or ''} {row['text']}".strip() if name == "corpus" else row["text"]
                file.write(json.dumps({"id": row["_id"], "text": text}, ensure_ascii=False) + "\n")
    provenance = {
        "corpus_repo": "BeIR/nfcorpus", "corpus_revision": CORPUS_REVISION,
        "qrels_repo": "BeIR/nfcorpus-qrels", "qrels_revision": QRELS_REVISION,
        "input_sha256": {name: digest(path) for name, path in files.items()},
        "prepared_sha256": {name: digest(work / f"{name}.jsonl") for name in ("corpus", "queries")},
        "split": "test", "documents": len(doc_ids), "queries": len(query_ids), "pyarrow": pyarrow.__version__,
    }
    return doc_ids, query_ids, qrels, provenance


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate(rankings, doc_ids, query_ids, qrels):
    ndcg, recall = [], []
    for query_id, ranking in zip(query_ids, rankings, strict=True):
        rel = qrels[query_id]
        retrieved = [rel.get(doc_ids[row], 0) for row in ranking]
        ideal = sorted(rel.values(), reverse=True)[:K]
        dcg = sum(grade / math.log2(rank + 2) for rank, grade in enumerate(retrieved))
        idcg = sum(grade / math.log2(rank + 2) for rank, grade in enumerate(ideal))
        ndcg.append(dcg / idcg if idcg else 0.0)
        total_relevant = sum(grade > 0 for grade in rel.values())
        recall.append(sum(grade > 0 for grade in retrieved) / total_relevant if total_relevant else 0.0)
    return {"ndcg_at_10": float(np.mean(ndcg)), "recall_at_10": float(np.mean(recall))}


def query_metrics(result, doc_ids, query_ids, qrels):
    queries = result["queries"]
    latencies = [query["latency_ns"] for query in queries]
    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        "p50_us": float(p50 / 1000), "p95_us": float(p95 / 1000),
        "qps": len(latencies) * 1e9 / sum(latencies),
        **evaluate([query["rows"] for query in queries], doc_ids, query_ids, qrels),
    }


def dense_check(actual, reference, query_ids):
    delta = np.abs(actual.astype(np.float64) - reference)
    mismatches = ~np.isclose(actual, reference, atol=ATOL, rtol=RTOL)
    return {
        "max_abs_error": float(delta.max()), "scores_outside_tolerance": int(mismatches.sum()),
        "affected_query_ids": [qid for qid, row in zip(query_ids, mismatches, strict=True) if row.any()],
    }


def compare_orders(actual, reference, scores, query_ids):
    ties, other = [], []
    for i, qid in enumerate(query_ids):
        if not np.array_equal(actual[i], reference[i]):
            tied = np.allclose(scores[i, actual[i]], scores[i, reference[i]], atol=ATOL, rtol=RTOL)
            (ties if tied else other).append(qid)
    return {"tolerance_tied_query_ids": ties, "other_query_ids": other}


def compare_saved_arrays(python, rust):
    report = {}
    names = {name: f"{name}.csc.index.npy" for name in ("data", "indices", "indptr")}
    if (python / "nonoccurrence_array.index.npy").exists() or (rust / "nonoccurrence_array.index.npy").exists():
        names["nonoccurrence"] = "nonoccurrence_array.index.npy"
    for name, filename in names.items():
        if not all((path / filename).exists() for path in (python, rust)):
            report[name] = {"same_layout": False, "values_match": False, "missing": [p.name for p in (python, rust) if not (p / filename).exists()]}
            continue
        reference, actual = (np.load(path / filename, allow_pickle=False) for path in (python, rust))
        same_layout = actual.shape == reference.shape and actual.dtype == reference.dtype
        same_values = False
        if same_layout:
            same_values = bool(np.allclose(actual, reference, atol=ATOL, rtol=RTOL)) if name in ("data", "nonoccurrence") else bool(np.array_equal(actual, reference))
        report[name] = {"same_layout": same_layout, "values_match": same_values, "python_dtype": str(reference.dtype), "rust_dtype": str(actual.dtype), "python_count": reference.size, "rust_count": actual.size}
    for name in ("vocab", "params"):
        p, r = (json.loads((path / f"{name}.index.json").read_text()) for path in (python, rust))
        if name == "params":
            for field in ("version", "backend"):
                p.pop(field, None)
                r.pop(field, None)
        report[name] = p == r
    return report


def source_snapshot(output):
    files = [ROOT / file for file in (
        "Cargo.toml", "Cargo.lock", "README.md", "LICENSE.upstream", "examples/nfcorpus_bench.rs",
        "tools/benchmark_nfcorpus.py", "tools/python_reference.py", "tools/requirements-reference.txt",
        "benchmarks/nfcorpus.md", "src/stopwords.json", "tools/python_extended_reference.py",
    )] + sorted((ROOT / "src").glob("*.rs"))
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT))
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args, work):
    output = args.output.resolve()
    output.mkdir(parents=True)
    doc_ids, query_ids, qrels, provenance = prepare(args.data_dir, work)
    allowed_cpus = sorted(os.sched_getaffinity(0))
    cpu = args.cpu if args.cpu is not None else allowed_cpus[0]
    os.sched_setaffinity(0, {cpu})
    environment = os.environ.copy()
    pins = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    pins.update({"PYTHONHASHSEED": "0", "UV_NO_PROGRESS": "1"})
    environment.update(pins)
    rust_binary = args.rust_binary.resolve()
    commands = {
        "python": [sys.executable, str(Path(__file__).resolve())], "rust": [str(rust_binary)],
    }
    cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), None)
    write_json(output / "manifest.json", {
        "utc_started": datetime.now(timezone.utc).isoformat(), "dataset": provenance,
        "platform": platform.platform(), "cpu_model": cpu_model, "cpu_affinity": [cpu],
        "thread_environment": pins, "worker_threads": 1, "runs": args.runs, "warmup_passes": 1, "k": K,
        "index_payload": "CSC + parameters + vocab; no stored corpus", "cache": "no cache eviction; saved index reopened in a fresh process",
        "corpus_text": "(title + single space + text).strip()", "query_text": "test query text only",
        "model": {**MODEL, "method": args.method, "idf_method": args.method}, "tokenizer": TOKENIZER, "python_topk_backend": "numpy",
        "python_version": platform.python_version(), "bm25s": bm25s.__version__, "numpy": np.__version__,
        "rustc": subprocess.check_output(["rustc", "-vV"], text=True).strip(), "rust_profile": "release",
        "rust_binary_sha256": digest(rust_binary), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "source_sha256": source_snapshot(output), "parent_command": sys.argv,
        "python_query_api": "BM25.retrieve on one pretokenized query, n_threads=0",
        "rust_query_api": "Index::search_tokens on one pretokenized query",
        "rss": "Linux VmHWM per worker before output and optional dense capture, in KiB",
        "ndcg_gain": "linear relevance grade", "recall_relevant": "grade > 0",
    })
    with gzip.open(output / "evaluation-inputs.json.gz", "wt", encoding="utf-8") as file:
        json.dump({"doc_ids": doc_ids, "query_ids": query_ids, "test_qrels": qrels}, file)

    runs = defaultdict(list)
    dense, native, cross = {}, {}, {}
    dimensions = (len(query_ids), len(doc_ids))

    with gzip.open(output / "raw.jsonl.gz", "wt", encoding="utf-8") as raw:
        def worker(engine, stage, *params, trial, mode=None):
            argv = commands[engine] + [stage, *map(str, params)]
            child = subprocess.run(argv, env=environment, check=True, stdout=subprocess.PIPE, text=True)
            result = json.loads(child.stdout)
            if stage == "build":
                result["index_bytes"] = sum(file.stat().st_size for file in params[1].iterdir())
            else:
                result.update(query_metrics(result, doc_ids, query_ids, qrels))
            raw.write(json.dumps({"engine": engine, "stage": stage, "trial": trial, "mode": mode, "command": argv, **result}, allow_nan=False) + "\n")
            raw.flush()
            return result

        for trial in range(1, args.runs + 1):
            print(f"NFCorpus {args.method} trial {trial}/{args.runs}", flush=True)
            indexes = {engine: work / f"{engine}-{trial}" for engine in commands}
            engines = ("python", "rust") if trial % 2 else ("rust", "python")
            for engine in engines:
                index = indexes[engine]
                result = worker(engine, "build", work / "corpus.jsonl", index, "--method", args.method, trial=trial)
                runs[f"{engine}_build"].append(result)
                modes = ("owned", "mmap") if trial % 2 else ("mmap", "owned")
                for mode in modes:
                    flags = ["--mmap"] if mode == "mmap" else []
                    capture = work / f"{engine}-{mode}.f32"
                    if trial == 1:
                        flags += ["--dense", capture]
                    result = worker(engine, "query", work / "queries.jsonl", index, *flags, trial=trial, mode=mode)
                    runs[f"{engine}_{mode}"].append({key: value for key, value in result.items() if key != "queries"})
                    if trial == 1:
                        dense[f"{engine}_{mode}"] = np.fromfile(capture, "<f4").reshape(dimensions)
                        native[f"{engine}_{mode}"] = np.array([item["rows"] for item in result["queries"]])

            if trial == 1:
                arrays = compare_saved_arrays(indexes["python"], indexes["rust"])
                for reader, writer in [("rust", "python"), ("python", "rust")]:
                    for mode in ("owned", "mmap"):
                        capture = work / f"{writer}-to-{reader}-{mode}.f32"
                        flags = ["--mmap"] if mode == "mmap" else []
                        label = f"{writer}_to_{reader}_{mode}"
                        result = worker(reader, "query", work / "queries.jsonl", indexes[writer], *flags,
                                        "--dense", capture, trial=None, mode=label)
                        scores = np.fromfile(capture, "<f4").reshape(dimensions)
                        dense[label] = scores
                        cross[label] = {
                            **dense_check(scores, dense[f"{reader}_{mode}"], query_ids),
                            "same_native_top_k": np.array_equal(
                                [item["rows"] for item in result["queries"]], native[f"{reader}_{mode}"]
                            ),
                        }

    primary = {engine: dense[f"{engine}_owned"] for engine in commands}
    normalized = {engine: np.argsort(-scores, axis=1, kind="stable")[:, :K] for engine, scores in primary.items()}
    parity = {
        "atol": ATOL, "rtol": RTOL, "dense": dense_check(primary["rust"], primary["python"], query_ids),
        "same_engine_owned_vs_mmap": {
            engine: {"dense_exact": np.array_equal(primary[engine], dense[f"{engine}_mmap"]),
                     "top_k_exact": np.array_equal(native[f"{engine}_owned"], native[f"{engine}_mmap"])}
            for engine in commands
        },
        "native_orders": compare_orders(native["rust_owned"], native["python_owned"], primary["python"], query_ids),
        "normalized_orders": compare_orders(normalized["rust"], normalized["python"], primary["python"], query_ids),
        "normalized_metrics": {engine: evaluate(rows, doc_ids, query_ids, qrels) for engine, rows in normalized.items()},
        "saved_index_arrays": arrays, "cross_index_loads": cross,
    }
    write_json(output / "parity.json", parity)
    np.savez_compressed(output / "dense-scores.npz", **dense)
    write_json(output / "summary.json", {
        group: {"runs": len(results), **{field: median(run[field] for run in results) for field in results[0]}}
        for group, results in runs.items()
    })
    print(f"Wrote benchmark evidence to {output}", flush=True)


def main():
    if (bm25s.__version__, np.__version__) != (BM25S_VERSION, NUMPY_VERSION):
        raise SystemExit("install tools/requirements-reference.txt for the pinned comparison")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    bench = sub.add_parser("run")
    bench.add_argument("--data-dir", type=Path, default=ROOT / "target/benchmark-data")
    bench.add_argument("--rust-binary", type=Path, default=ROOT / "target/release/examples/nfcorpus_bench")
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--runs", type=int, default=5)
    bench.add_argument("--cpu", type=int)
    bench.add_argument("--method", choices=METHODS, default="lucene")
    build = sub.add_parser("build")
    build.add_argument("corpus", type=Path)
    build.add_argument("index", type=Path)
    build.add_argument("--method", choices=METHODS, default="lucene")
    query = sub.add_parser("query")
    query.add_argument("queries", type=Path)
    query.add_argument("index", type=Path)
    query.add_argument("--mmap", action="store_true")
    query.add_argument("--dense", type=Path)
    args = parser.parse_args()
    if args.stage == "build":
        print(json.dumps(build_worker(args.corpus, args.index, args.method)))
    elif args.stage == "query":
        print(json.dumps(query_worker(args.queries, args.index, args.mmap, args.dense)))
    else:
        if args.runs < 5:
            parser.error("the recorded benchmark requires at least five runs")
        # Stage indexes on the repository filesystem to match the recorded storage setup.
        scratch = ROOT / "target"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="nfcorpus-", dir=scratch) as directory:
            run(args, Path(directory))


if __name__ == "__main__":
    main()
