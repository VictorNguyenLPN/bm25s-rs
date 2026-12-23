# bm25s-rs API and integrations

`Index` holds a BM25S-compatible NumPy index. The crate and CLI share the same tokenizer, scoring, ranking, and persistence code.

## Rust library

```rust
use bm25s_rs::{Index, Method, Scoring, Tokenizer};
use serde_json::json;

fn main() -> std::io::Result<()> {
    let docs = vec![
        json!({"id": "cat", "text": "A cat likes to purr"}),
        json!({"id": "dog", "text": "A dog likes to play"}),
    ];
    let scoring = Scoring { method: Method::Bm25L, ..Scoring::default() };
    let index = Index::from_documents_in(docs, "text", scoring, Tokenizer::default())?;
    let queries = ["cat purr".to_owned(), "dog play".to_owned()];
    let batches = index.search_batch(&queries, 1, Some(&[1.0, 0.5]))?;
    assert_eq!(batches[0][0].doc_id, 0);
    Ok(())
}
```

- `Index::from_file` reads TXT, CSV, JSON arrays, and JSONL. Supply the text column when it differs from the file's default. Indexed objects are returned as metadata.
- `Index::from_texts` indexes a fallible iterator of text rows and saves the tokenizer settings. Use it when the caller keeps the corpus separately.
- `Index::from_tokens_with` accepts pretokenized rows. `scores_for_tokens` returns all scores in corpus order and `search_tokens` returns ranked hits.
- `search`, `search_batch`, and the CLI use the index's saved tokenizer. `TokenizerConfig` controls lowercase, Rust regex syntax, named or custom stopwords, Snowball stemming, and empty tokens. `--tokenizer-config` accepts this configuration as JSON when building an index.
- `search_batch` uses the same optional weight per corpus row for each query. Weights multiply completed scores, so a zero weight produces a zero score. Results use ascending row IDs to break numeric ties.
- `save` writes a new directory. `load` reads the supported float32/NumPy index format. `load_mmap` maps score arrays and requires the files to remain unchanged for the lifetime of the index.

## Hugging Face Hub

Use a model repository named `owner/name`. The Rust client uses `HF_TOKEN` or the credential saved by `hf auth login` for private reads and writes. Public downloads can run anonymously.

```sh
bm25s-rs hub download owner/index -o downloaded-index --revision main
bm25s-rs hub upload owner/index -i example-index --commit-message 'Update search index'
```

Downloads resolve the branch, tag, or SHA to one commit, verify the files, then move the completed directory into place. Use `--no-corpus` to fetch scores and vocabulary without the documents. The destination must be new and its parent must exist.

Uploads commit only index files and replace any previous index files as one snapshot. Unrelated repository files such as `README.md` are preserved. The upload creates a missing model repository on `main`, private by default. `--public` changes the visibility of a newly created repository. Use `--revision` for an existing branch and keep local index files unchanged during the upload.

Rust applications can use the asynchronous `hub::Hub::download` and `hub::Hub::upload` methods with `hub::UploadOptions`. Custom endpoints can be set using the SDK client supplied to `Hub::with_client` or through `HF_ENDPOINT`.

## MCP

Configure an MCP client to launch `bm25s-rs mcp launch --index-dir /absolute/path/to/index`. This is a local stdio server. Stdout carries only protocol messages.

| Tool | Input | Result |
|---|---|---|
| `retrieve` | `query` and optional `k` | Ranked row IDs, scores, and stored documents when available |
| `get_info` | None | Document count, vocabulary size, backend, and scoring options |

`retrieve` defaults to at most ten results. Use `--mmap` when the index files stay unchanged throughout the session. The Rust entry point is `mcp::serve_stdio`.

## Release packages

GitHub Actions builds archives on Linux x86-64, macOS ARM64 and Intel, and Windows x86-64. The packaging workflow runs on version tags and manual dispatch. It stores the platform archives, per-archive SHA-256 files, and the Cargo source archive as workflow artifacts.

For a local native build, replace `<host-triple>` with the host printed by `rustc -vV`.

```sh
cargo build --locked --release --target <host-triple>
python tools/package_release.py --target <host-triple>
cargo package --locked
```

The package script checks the version and runs the bundled index and search example from the extracted archive. The archive includes the binary, API guide, upstream attribution, and the four-document example.
