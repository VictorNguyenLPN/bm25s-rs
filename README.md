# bm25s-rs

A Rust library and CLI for [BM25S](https://github.com/xhluca/bm25s) with
NumPy index interoperability.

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
