<h1 align="center">bm25s-rs</h1>

<p align="center">A Rust implementation of <a href="https://github.com/xhluca/bm25s">bm25s</a></p>

[![Crates.io downloads](https://img.shields.io/crates/d/bm25s-rs?color=2563eb)](https://crates.io/crates/bm25s-rs)
[![Rust edition 2024](https://img.shields.io/badge/Rust%20edition-2024-a44925)](Cargo.toml)
[![MIT license](https://img.shields.io/badge/license-MIT-15803d)](LICENSE)
[![GitHub issue tracker](https://img.shields.io/badge/issues-tracker-7e22ce)](https://github.com/VictorNguyenLPN/bm25s-rs/issues)

<table>
  <tr>
    <td><a href="https://github.com/VictorNguyenLPN/bm25s-rs">💻 GitHub</a></td>
    <td><a href="https://huggingface.co/datasets/loveCiForever/bm25s-rs">📊 Benchmark Results</a></td>
    <td><a href="#install">🛠️ Installation</a></td>
  </tr>
</table>

The Rust library and CLI read and write BM25S-compatible NumPy indexes.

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

[API and integrations](docs/api.md) ·
[Benchmark results](https://huggingface.co/datasets/loveCiForever/bm25s-rs) ·
[Crate](https://crates.io/crates/bm25s-rs)

## Citation

TBA.
