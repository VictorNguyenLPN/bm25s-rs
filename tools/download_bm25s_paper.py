"""Fetch the BEIR corpus, queries and judgments used by the BM25S paper."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

DATASETS = (
    "arguana", "climate-fever", "cqadupstack", "dbpedia-entity", "fever",
    "fiqa", "hotpotqa", "msmarco", "nfcorpus", "nq", "quora", "scidocs",
    "scifact", "trec-covid", "webis-touche2020",
)


def download(root, repo, snapshots):
    dest = root / repo
    manifest = dest / "snapshot.json"
    repo_id = f"BeIR/{repo}"
    revision = snapshots.get(repo_id)
    if manifest.is_file():
        cached = json.loads(manifest.read_text())
        if revision and revision != cached["revision"]:
            raise ValueError(f"{dest} contains {cached['revision']}, expected {revision}")
        if all((dest / path).is_file() for path in cached["files"]):
            return
        revision = cached["revision"]
    suffix = f"/revision/{revision}" if revision else ""
    with urlopen(f"https://huggingface.co/api/datasets/{repo_id}{suffix}", timeout=30) as response:
        info = json.load(response)
    revision = info["sha"]
    paths = [sibling["rfilename"] for sibling in info["siblings"]]
    if repo.endswith("-qrels"):
        name = "dev.tsv" if repo == "msmarco-qrels" else "test.tsv"
        paths = [path for path in paths if Path(path).name == name]
    else:
        paths = [path for path in paths if path.endswith(".parquet")]
    if not paths:
        raise ValueError(f"Required files missing from {repo_id}@{revision}")
    print(f"Downloading {repo_id}@{revision}", flush=True)
    with (root / f"{repo}.log").open("a") as log:
        subprocess.run(
            ["hf", "download", repo_id, *paths, "--type", "dataset", "--revision", revision,
             "--local-dir", str(dest), "--max-workers", "2"],
            stdout=log, stderr=subprocess.STDOUT, check=True,
            env={**os.environ, "HF_HUB_DISABLE_XET": "1"},
        )
    draft = manifest.with_suffix(".tmp")
    draft.write_text(json.dumps({"repo": repo_id, "revision": revision, "files": paths}, indent=2) + "\n")
    draft.replace(manifest)
    print(f"Ready {repo_id}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="*", metavar="DATASET")
    parser.add_argument("--data-dir", type=Path, default=Path("target/bm25s-paper/data"))
    parser.add_argument("--snapshots", type=Path, help="JSON mapping of Hub dataset IDs to commits")
    args = parser.parse_args()
    if unknown := set(args.dataset) - set(DATASETS):
        parser.error(f"unknown datasets: {', '.join(sorted(unknown))}")
    snapshots = json.loads(args.snapshots.read_text()) if args.snapshots else {}
    args.data_dir.mkdir(parents=True, exist_ok=True)
    repos = [repo for dataset in args.dataset or DATASETS for repo in (dataset, f"{dataset}-qrels")]
    with ThreadPoolExecutor(max_workers=6) as executor:
        downloads = [executor.submit(download, args.data_dir, repo, snapshots) for repo in repos]
        failures = []
        for repo, job in zip(repos, downloads, strict=True):
            try:
                job.result()
            except Exception as exc:
                failures.append(repo)
                print(f"Failed {repo}: {exc}", flush=True)
        if failures:
            raise SystemExit("Failed downloads: " + ", ".join(failures))
