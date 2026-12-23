"""Compare historical BM25S runs with the published tables."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

BASELINE = "lucene-1.5-0.75-en-snowball"


def compare(reference_path, results_dir):
    with reference_path.open(newline="") as reference_file:
        reference = csv.DictReader(reference_file)
        fields = ("dataset", "configuration", "docs", "queries", "tokens", "baseline_token_delta",
                  "counts_match", "paper_ndcg_at_10_pct", "run_ndcg_at_10_pct",
                  "ndcg_matches_rounding", "paper_qps", "local_mean_qps", "runs")
        output = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
        output.writeheader()
        completed, matched, missing = 0, 0, []
        for expected in reference:
            dataset = expected["dataset"]
            for config in (BASELINE, *reference.fieldnames[6:]):
                path = results_dir / f"{dataset}-{config}.json"
                if not path.is_file():
                    if config == BASELINE:
                        missing.append(dataset)
                    continue
                row = json.loads(path.read_text())
                score = row["scores"]["ndcg_cut_10"]
                round_match = float(f"{100 * round(score, 5):.1f}") == float(expected[config])
                same_counts = (
                    row["num_docs"] == int(expected["num_docs"])
                    and row["num_queries"] == int(expected["num_queries"])
                )
                output.writerow({
                    "dataset": dataset, "configuration": config, "docs": row["num_docs"],
                    "queries": row["num_queries"], "tokens": row["num_tokens"],
                    "baseline_token_delta": (
                        row["num_tokens"] - int(expected["num_tokens"]) if config == BASELINE else ""
                    ),
                    "counts_match": same_counts, "paper_ndcg_at_10_pct": expected[config],
                    "run_ndcg_at_10_pct": f"{100 * score:.6f}",
                    "ndcg_matches_rounding": round_match,
                    "paper_qps": expected["table1_qps"] if config == BASELINE else "",
                    "local_mean_qps": f"{mean(run['paper_qps'] for run in row['runs']):.2f}",
                    "runs": len(row["runs"]),
                })
                if config == BASELINE:
                    completed += 1
                    matched += same_counts and round_match
        print(
            f"Lucene baseline: {completed} completed, {matched} matched nDCG and dataset sizes",
            file=sys.stderr,
        )
        if missing:
            print("Missing: " + ", ".join(missing), file=sys.stderr)
        return not missing and matched == completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("benchmarks/bm25s-paper-reference.csv"))
    parser.add_argument("--result-dir", type=Path, default=Path("benchmarks/results/bm25s-paper"))
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.reference, args.result_dir) else 1)
