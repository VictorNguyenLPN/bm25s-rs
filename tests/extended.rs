use std::fs;
use std::io::ErrorKind;

use bm25s_rs::{Index, Scoring, Tokenizer, TokenizerConfig};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Reference {
    documents: Vec<Value>,
    document_tokens: Vec<Vec<String>>,
    queries: Vec<String>,
    query_tokens: Vec<Vec<String>>,
    weights: Vec<f32>,
    atol: f32,
    rtol: f32,
    cases: Vec<Case>,
    tokenizers: Vec<TokenizerCase>,
}

#[derive(Deserialize)]
struct Case {
    scoring: Scoring,
    scores: Vec<Vec<f32>>,
    weighted: Vec<Vec<f32>>,
    top_k: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct TokenizerCase {
    config: TokenizerConfig,
    texts: Vec<String>,
    tokens: Vec<Vec<String>>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("fixtures/python/extended.json")).unwrap()
}

fn assert_scores(reference: &Reference, actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = reference.atol + reference.rtol * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context}, row {row}: {actual} != {expected}"
        );
    }
}

#[test]
fn variants_and_weighted_batches_match_python() {
    let reference = reference();
    let temp = tempfile::tempdir().unwrap();
    for (i, case) in reference.cases.iter().enumerate() {
        let label = format!("{:?}", case.scoring);
        let index = Index::from_tokens_with(&reference.document_tokens, case.scoring).unwrap();
        for (query_id, query) in reference.query_tokens.iter().enumerate() {
            let context = format!("{label}, query {query_id}");
            assert_scores(
                &reference,
                &index.scores_for_tokens(query),
                &case.scores[query_id],
                &context,
            );
            let weighted = index
                .weighted_scores_for_tokens(query, &reference.weights)
                .unwrap();
            assert_scores(&reference, &weighted, &case.weighted[query_id], &context);
        }

        let docs = Index::from_documents_in(
            reference.documents.clone(),
            "text",
            case.scoring,
            Tokenizer::default(),
        )
        .unwrap();
        let path = temp.path().join(i.to_string());
        docs.save(&path).unwrap();
        // SAFETY: the temp directory belongs to this test and the files remain unchanged.
        let mapped = unsafe { Index::load_mmap(&path) }.unwrap();
        for reopened in [Index::load(&path).unwrap(), mapped] {
            assert_eq!(reopened.scoring(), case.scoring);
            let batch = reopened
                .search_batch(&reference.queries, 3, Some(&reference.weights))
                .unwrap();
            let token_batch = reopened
                .search_token_batch(&reference.query_tokens, 3, Some(&reference.weights))
                .unwrap();
            for (q, hits) in batch.iter().enumerate() {
                let ids: Vec<_> = hits.iter().map(|hit| hit.doc_id).collect();
                let context = format!("{label}, query {q}");
                assert_eq!(ids, case.top_k[q], "{context}");
                assert_eq!(
                    token_batch[q]
                        .iter()
                        .map(|hit| hit.doc_id)
                        .collect::<Vec<_>>(),
                    ids,
                    "{context}"
                );
                let scores: Vec<_> = hits.iter().map(|hit| hit.score).collect();
                let expected: Vec<_> = ids.iter().map(|&doc| case.weighted[q][doc]).collect();
                assert_scores(&reference, &scores, &expected, &context);
                for hit in hits {
                    assert_eq!(hit.document, Some(&reference.documents[hit.doc_id]));
                }
            }
        }
        if case.scoring.method.to_string().starts_with("bm25") {
            fs::remove_file(path.join("nonoccurrence_array.index.npy")).unwrap();
            assert_eq!(Index::load(&path).unwrap_err().kind(), ErrorKind::NotFound);
        }
    }
}

#[test]
fn tokenizer_options_match_python_and_persist() {
    let temp = tempfile::tempdir().unwrap();
    for (i, case) in reference().tokenizers.into_iter().enumerate() {
        let tokenizer = Tokenizer::new(case.config).unwrap();
        let docs: Vec<_> = case.texts.iter().cloned().map(Value::String).collect();
        for (text, expected) in case.texts.iter().zip(&case.tokens) {
            assert_eq!(tokenizer.tokenize(text), *expected, "{text:?}");
        }
        let config = tokenizer.config().clone();
        let index = Index::from_documents_in(docs, "text", Scoring::default(), tokenizer).unwrap();
        let path = temp.path().join(i.to_string());
        index.save(&path).unwrap();
        let reopened = Index::load(path).unwrap();
        assert_eq!(reopened.tokenizer().config(), &config);
        for (text, expected) in case.texts.iter().zip(&case.tokens) {
            assert_eq!(reopened.tokenizer().tokenize(text), *expected);
        }
    }
}

#[test]
fn validates_masks_scoring_and_input_columns() {
    let reference = reference();
    let index = Index::from_tokens(&reference.document_tokens).unwrap();
    for mask in [vec![1.0], vec![f32::NAN; index.num_docs()]] {
        assert_eq!(
            index
                .search_batch(&reference.queries, 3, Some(&mask))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        Index::from_tokens_with(
            &reference.document_tokens,
            Scoring {
                b: 1.5,
                ..Scoring::default()
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("input.csv");
    fs::write(&file, "topic,body\ncat,fish\n").unwrap();
    let default = Index::from_file(&file, None, Scoring::default(), Tokenizer::default()).unwrap();
    assert!(default.vocabulary().contains_key("cat"));
    let body = Index::from_file(
        &file,
        Some("body"),
        Scoring::default(),
        Tokenizer::default(),
    )
    .unwrap();
    assert!(body.vocabulary().contains_key("fish"));
    assert_eq!(
        Index::from_file(
            &file,
            Some("missing"),
            Scoring::default(),
            Tokenizer::default()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}
