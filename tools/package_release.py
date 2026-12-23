"""Package a native release binary and verify the extracted quickstart."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = "tests/fixtures/quickstart.jsonl"


def pack(archive, name, files, windows):
    if windows:
        with zipfile.ZipFile(archive, "w") as bundle:
            for src, relative, mode in files:
                entry = zipfile.ZipInfo(f"{name}/{relative}")
                entry.external_attr = mode << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                with src.open("rb") as source, bundle.open(entry, "w") as destination:
                    shutil.copyfileobj(source, destination)
    else:
        with archive.open("wb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as bundle:
                for src, relative, mode in files:
                    entry = tarfile.TarInfo(f"{name}/{relative}")
                    entry.mode = mode
                    entry.size = src.stat().st_size
                    with src.open("rb") as source:
                        bundle.addfile(entry, source)


def verify(archive, name, package_name, binary, windows, version, work):
    if windows:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(work)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(work, filter="data")
    root = work / name
    executable = root / binary
    actual = subprocess.check_output([executable, "--version"], text=True, timeout=15).strip()
    if actual != f"{package_name} {version}":
        raise RuntimeError(f"unexpected packaged version: {actual}")
    subprocess.run([executable, "index", QUICKSTART, "-o", "quickstart-index"], cwd=root, check=True, timeout=15)
    hits = json.loads(subprocess.check_output(
        [executable, "search", "-i", "quickstart-index", "--mmap", "-k", "2", "does the fish purr like a cat?"],
        cwd=root, text=True, timeout=15,
    ))
    if [hit["doc_id"] for hit in hits] != [0, 3]:
        raise RuntimeError("unexpected results from the packaged quickstart")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "target/release-dist")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)+", args.target):
        parser.error("expected a Rust target triple")

    with (ROOT / "Cargo.toml").open("rb") as file:
        package = tomllib.load(file)["package"]
    package_name = package["name"]
    version = package["version"]
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ.get("GITHUB_REF_NAME") != f"v{version}":
        parser.error(f"release tag must match Cargo.toml (v{version})")

    windows = "windows" in args.target.split("-")
    binary = f"{package_name}.exe" if windows else package_name
    executable = ROOT / "target" / args.target / "release" / binary
    name = f"{package_name}-{version}-{args.target}"
    archive_name = name + (".zip" if windows else ".tar.gz")
    files = [(executable, binary, 0o755)] + [
        (ROOT / path, path, 0o644)
        for path in ("README.md", "docs/api.md", "LICENSE", "LICENSE.upstream", QUICKSTART)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as staging:
        work = Path(staging).resolve()
        archive = work / archive_name
        pack(archive, name, files, windows)
        verify(archive, name, package_name, binary, windows, version, work)
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        archive.replace(args.output / archive_name)
        checksum = args.output / f"{archive_name}.sha256"
        checksum.write_text(f"{digest}  {archive_name}\n", encoding="ascii")
    print(f"Verified {args.output / archive_name}")


if __name__ == "__main__":
    main()
