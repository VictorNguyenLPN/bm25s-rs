use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

use bm25s_rs::{Index, Scoring, SearchHit, Tokenizer, tokenize};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Reference {
    atol: f32,
    rtol: f32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    documents: Vec<Value>,
    document_tokens: Vec<Vec<String>>,
    vocabulary: HashMap<String, usize>,
    queries: Vec<Query>,
}

#[derive(Deserialize)]
struct Query {
    name: String,
    query: String,
    tokens: Vec<String>,
    k: i32,
    scores: Vec<f32>,
    normalized_ids: Option<Vec<usize>>,
    numpy_ids: Option<Vec<usize>>,
    python_error: Option<String>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("fixtures/python/reference.json")).unwrap()
}

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path)
}

fn assert_scores(reference: &Reference, actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (doc, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = reference.atol + reference.rtol * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "{name}, doc {doc}: expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }
}

fn assert_hits(reference: &Reference, query: &Query, hits: std::io::Result<Vec<SearchHit<'_>>>) {
    let Some(ids) = &query.normalized_ids else {
        assert!(query.python_error.is_some(), "{}", query.name);
        assert_eq!(
            hits.unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "{}",
            query.name
        );
        return;
    };
    let hits = hits.unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.doc_id).collect::<Vec<_>>(),
        *ids,
        "{}",
        query.name
    );
    let actual: Vec<_> = hits.iter().map(|hit| hit.score).collect();
    let expected: Vec<_> = ids.iter().map(|&id| query.scores[id]).collect();
    assert_scores(reference, &actual, &expected, &query.name);

    // NumPy may choose different IDs at a tie, but must return the same scores.
    let native: Vec<_> = query
        .numpy_ids
        .as_ref()
        .unwrap()
        .iter()
        .map(|&id| query.scores[id])
        .collect();
    assert_scores(reference, &actual, &native, &query.name);
}

#[test]
fn shared_tokens_match_python_scores_and_normalized_top_k() {
    let reference = reference();
    for case in &reference.cases {
        let index = Index::from_tokens(&case.document_tokens).unwrap();
        assert_eq!(index.vocabulary(), &case.vocabulary, "{}", case.name);
        assert_eq!(index.num_docs(), case.documents.len());
        for query in &case.queries {
            assert_scores(
                &reference,
                &index.scores_for_tokens(&query.tokens),
                &query.scores,
                &query.name,
            );
            if let Ok(k) = usize::try_from(query.k) {
                assert_hits(&reference, query, index.search_tokens(&query.tokens, k));
            }
        }
    }
}

#[test]
fn streamed_text_matches_the_python_fixture() {
    let reference = reference();
    for case in &reference.cases {
        let texts = case
            .documents
            .iter()
            .map(|row| Ok(row.as_str().or_else(|| row["text"].as_str()).unwrap()));
        let index = Index::from_texts(texts, Scoring::default(), Tokenizer::default()).unwrap();
        assert_eq!(index.vocabulary(), &case.vocabulary);
        for query in &case.queries {
            if let Ok(k) = usize::try_from(query.k) {
                assert_hits(&reference, query, index.search(&query.query, k));
            }
        }
    }
}

#[test]
fn raw_text_and_metadata_survive_rust_save_and_reopen() {
    let reference = reference();
    let temp = tempfile::tempdir().unwrap();
    for (i, case) in reference.cases.iter().enumerate() {
        let index = Index::from_documents(case.documents.clone()).unwrap();
        let path = temp.path().join(i.to_string());
        index.save(&path).unwrap();
        let reopened = Index::load(path).unwrap();
        assert_eq!(reopened.vocabulary(), &case.vocabulary, "{}", case.name);

        for (document, expected) in case.documents.iter().zip(&case.document_tokens) {
            let text = document
                .as_str()
                .or_else(|| document["text"].as_str())
                .unwrap();
            assert_eq!(tokenize(text), *expected);
        }
        for query in &case.queries {
            assert_eq!(tokenize(&query.query), query.tokens, "{}", query.name);
            if let Ok(k) = usize::try_from(query.k) {
                assert_hits(&reference, query, reopened.search(&query.query, k));
            }
        }

        let hits = reopened.search("", case.documents.len()).unwrap();
        for (hit, document) in hits.iter().zip(&case.documents) {
            let expected = match document {
                Value::String(text) => json!({"id": hit.doc_id, "text": text}),
                _ => document.clone(),
            };
            assert_eq!(hit.document, Some(&expected));
        }
    }
}

#[test]
fn opens_the_pinned_python_index() {
    let reference = reference();
    let case = &reference.cases[0];
    let index = Index::load(fixture("python/index")).unwrap();
    assert_eq!(index.vocabulary(), &case.vocabulary);
    for query in &case.queries {
        assert_scores(
            &reference,
            &index.scores_for_tokens(&query.tokens),
            &query.scores,
            &query.name,
        );
        if let Ok(k) = usize::try_from(query.k) {
            let hits = index.search(&query.query, k);
            if let Ok(hits) = &hits {
                for hit in hits {
                    assert_eq!(hit.document.unwrap()["text"], case.documents[hit.doc_id]);
                }
            }
            assert_hits(&reference, query, hits);
        }
    }
}

#[test]
fn opens_legacy_int32_column_pointers_in_both_modes() {
    use npyz::WriterBuilder;

    let root = tempfile::tempdir().unwrap();
    let index_path = root.path().join("legacy");
    Index::load(fixture("python/index"))
        .unwrap()
        .save(&index_path)
        .unwrap();
    let pointers = index_path.join("indptr.csc.index.npy");
    let previous = fs::read(&pointers).unwrap();
    let values = npyz::NpyFile::new(&previous[..])
        .unwrap()
        .into_vec::<i64>()
        .unwrap();
    {
        let mut npy = npyz::WriteOptions::new()
            .default_dtype()
            .shape(&[values.len() as u64])
            .writer(fs::File::create(pointers).unwrap())
            .begin_nd()
            .unwrap();
        for value in values {
            npy.push(&i32::try_from(value).unwrap()).unwrap();
        }
        npy.finish().unwrap();
    }
    let owned = Index::load(&index_path).unwrap();
    // SAFETY: the test does not modify the legacy index after opening the maps.
    let mapped = unsafe { Index::load_mmap(index_path) }.unwrap();
    assert_eq!(
        serde_json::to_value(owned.search("fish purr cat", 4).unwrap()).unwrap(),
        serde_json::to_value(mapped.search("fish purr cat", 4).unwrap()).unwrap(),
    );
    let copy = root.path().join("copy");
    mapped.save(&copy).unwrap();
    let bytes = fs::read(copy.join("indptr.csc.index.npy")).unwrap();
    assert!(
        npyz::NpyFile::new(&bytes[..])
            .unwrap()
            .into_vec::<i32>()
            .is_ok()
    );
}

#[test]
fn mmap_matches_owned_loading_and_rejects_damaged_files() {
    let reference = reference();
    let case = &reference.cases[0];
    let python_path = fixture("python/index");
    // SAFETY: the test fixture is unchanged while it is mapped.
    let mapped = unsafe { Index::load_mmap(&python_path) }.unwrap();
    assert_eq!(mapped.vocabulary(), &case.vocabulary);
    for query in &case.queries {
        assert_scores(
            &reference,
            &mapped.scores_for_tokens(&query.tokens),
            &query.scores,
            &query.name,
        );
        if let Ok(k) = usize::try_from(query.k) {
            let hits = mapped.search(&query.query, k);
            if let Ok(hits) = &hits {
                for hit in hits {
                    assert_eq!(hit.document.unwrap()["text"], case.documents[hit.doc_id]);
                }
            }
            assert_hits(&reference, query, hits);
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("mapped");
    mapped.save(&path).unwrap();
    let cli = env!("CARGO_BIN_EXE_bm25s-rs");
    let owned_output = Command::new(cli)
        .args(["search", "-i"])
        .arg(&path)
        .args(["-k", "2", "purr fish"])
        .output()
        .unwrap();
    let map_output = Command::new(cli)
        .args(["search", "--mmap", "-i"])
        .arg(&path)
        .args(["-k", "2", "purr fish"])
        .output()
        .unwrap();
    assert!(owned_output.status.success());
    assert!(map_output.status.success());
    assert_eq!(owned_output.stdout, map_output.stdout);

    let scores = path.join("data.csc.index.npy");
    let file = fs::OpenOptions::new().write(true).open(&scores).unwrap();
    file.set_len(file.metadata().unwrap().len() - 4).unwrap();
    drop(file);
    // SAFETY: these calls finish before the temporary index files are changed again.
    assert_eq!(
        unsafe { Index::load_mmap(&path) }.unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    fs::write(&scores, b"invalid npy").unwrap();
    // SAFETY: the file remains unchanged through the call.
    assert_eq!(
        unsafe { Index::load_mmap(&path) }.unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    fs::remove_file(scores).unwrap();
    // SAFETY: no other process writes to the temporary directory.
    assert_eq!(
        unsafe { Index::load_mmap(&path) }.unwrap_err().kind(),
        ErrorKind::NotFound
    );

    let without_corpus = temp.path().join("without-corpus");
    Index::from_tokens(&case.document_tokens)
        .unwrap()
        .save(&without_corpus)
        .unwrap();
    // SAFETY: nothing modifies these files after the save finishes.
    let mapped = unsafe { Index::load_mmap(without_corpus) }.unwrap();
    assert!(mapped.search("fish", 1).unwrap()[0].document.is_none());
}

#[test]
fn cli_indexes_searches_and_rejects_invalid_k() {
    let reference = reference();
    let query = &reference.cases[0].queries[0];
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("index");
    let cli = env!("CARGO_BIN_EXE_bm25s-rs");
    let output = Command::new(cli)
        .arg("index")
        .arg(fixture("quickstart.jsonl"))
        .arg("-o")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let search = |k: &str| {
        Command::new(cli)
            .args(["search", "-i"])
            .arg(&path)
            .args(["-k", k, &query.query])
            .output()
            .unwrap()
    };
    let output = search("2");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hits: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    let ids: Vec<_> = hits
        .iter()
        .map(|hit| hit["doc_id"].as_u64().unwrap() as usize)
        .collect();
    assert_eq!(ids, *query.normalized_ids.as_ref().unwrap());
    let actual: Vec<_> = hits
        .iter()
        .map(|hit| hit["score"].as_f64().unwrap() as f32)
        .collect();
    let expected: Vec<_> = ids.iter().map(|&id| query.scores[id]).collect();
    assert_scores(&reference, &actual, &expected, "CLI quickstart");
    for (hit, &doc_id) in hits.iter().zip(&ids) {
        assert_eq!(
            hit["document"]["text"],
            reference.cases[0].documents[doc_id]
        );
    }

    for invalid in ["-1", "5"] {
        let output = search(invalid);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}

#[test]
fn rejects_incomplete_or_malformed_index_and_refuses_overwrite() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("index");
    let case = reference().cases.remove(0);
    let index = Index::from_tokens(&case.document_tokens).unwrap();
    index.save(&path).unwrap();
    assert_eq!(
        index.save(&path).unwrap_err().kind(),
        ErrorKind::AlreadyExists
    );
    assert!(
        Index::load(&path).unwrap().search("fish", 1).unwrap()[0]
            .document
            .is_none()
    );

    let scores = path.join("data.csc.index.npy");
    fs::write(&scores, b"invalid npy").unwrap();
    assert_eq!(
        Index::load(&path).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    fs::remove_file(scores).unwrap();
    assert_eq!(Index::load(&path).unwrap_err().kind(), ErrorKind::NotFound);
}
