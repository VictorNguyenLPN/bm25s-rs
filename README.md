<h1 align="center">bm25s-rs</h1>

<p align="center">A Rust implementation of <a href="https://github.com/xhluca/bm25s">bm25s</a> eager sparse retrieval</p>

<p align="center">
  <a href="https://crates.io/crates/bm25s-rs"><img src="https://img.shields.io/crates/d/bm25s-rs?color=%232371e8" alt="Crates.io downloads"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust%20edition-2024-cd4b0b" alt="Rust edition 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-008659" alt="MIT license"></a>
  <a href="https://github.com/VictorNguyenLPN/bm25s-rs/issues"><img src="https://img.shields.io/badge/issues-tracker-9745f7" alt="GitHub issue tracker"></a>
</p>

<table align="center">
  <tr>
    <td><a href="https://github.com/VictorNguyenLPN/bm25s-rs">💻 GitHub</a></td>
    <td><a href="https://huggingface.co/datasets/loveCiForever/bm25s-rs">📊 Benchmark Results</a></td>
    <td><a href="https://huggingface.co/datasets/loveCiForever/bm25s-rs/blob/main/benchmarks/results/rust-beir/comparison.csv">🤗 Hugging Face</a></td>
    <td><a href="#install">🛠️ Installation</a></td>
  </tr>
</table>

## Install

Install the CLI from crates.io.

```sh
cargo install bm25s-rs --locked
```

To use the library in a Rust project, run `cargo add bm25s-rs`.

## Index and search

```sh
printf '%s\n' '{"text":"A cat likes to purr."}' '{"text":"A dog likes to play."}' > example.jsonl
bm25s-rs index example.jsonl -o example-index
bm25s-rs search -i example-index -k 2 'cat purr'
```

## Benchmarks

The chart focuses on throughput because mean nDCG@10 differed by only 0.00218 percentage points between Rust and Python BM25S 0.1.7 across all 15 BEIR datasets.

![Rust reaches 3.24×, 2.79×, 1.88×, 0.86×, and 0.60× Python throughput on NFCorpus, FiQA, CQADupStack, HotpotQA, and MS MARCO, respectively.](benchmarks/rust-vs-python.png)

Five BEIR datasets sampled across corpus sizes. Both engines used the same buffered index, one CPU thread, and `k=1000`.

To reproduce the comparison from a fresh clone, use Linux with Rust, Python 3.12, `uv`, and `hf`. Follow the [Python baseline guide](benchmarks/bm25s-paper.md#reproduce), then the [Rust and Python comparison guide](benchmarks/rust-beir.md#reproduce). For a first run, append `nfcorpus` to the data download command and limit both dataset loops to `nfcorpus`.

## Citation

TBA.
