//! BM25S eager sparse retrieval with BM25S-compatible NumPy indexes.

mod corpus;
mod scoring;
mod storage;
mod tokenizer;

use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, ErrorKind};

pub use scoring::{Method, Scoring};
use storage::Csc;
pub use storage::read_jsonl;
pub use tokenizer::{Stopwords, Tokenizer, TokenizerConfig, tokenize};

/// An immutable index of precomputed BM25 scores in CSC order.
#[derive(Debug)]
pub struct Index {
    num_docs: usize,
    vocabulary: HashMap<String, usize>,
    csc: Csc,
    scoring: Scoring,
    tokenizer: Tokenizer,
    documents: Option<Vec<Value>>,
}

#[derive(Debug, Serialize)]
pub struct SearchHit<'a> {
    pub doc_id: usize,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<&'a Value>,
}

impl Index {
    /// Index JSON strings or JSON objects with a string `text` field.
    pub fn from_documents(documents: Vec<Value>) -> io::Result<Self> {
        Self::from_documents_in(documents, "text", Scoring::default(), Tokenizer::default())
    }

    /// Index strings or objects, taking the text of each object from `column`.
    pub fn from_documents_in(
        mut documents: Vec<Value>,
        column: &str,
        scoring: Scoring,
        tokenizer: Tokenizer,
    ) -> io::Result<Self> {
        let mut tokenized = Vec::with_capacity(documents.len());
        for (doc_id, document) in documents.iter_mut().enumerate() {
            let text = document.as_str().or_else(|| document.get(column).and_then(Value::as_str)).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("document {doc_id} must be a string or an object with a string field {column:?}"),
                )
            })?;
            tokenized.push(tokenizer.tokenize(text));
            if document.is_string() {
                *document = json!({"id": doc_id, "text": text});
            }
        }

        let mut index = Self::from_tokens_with(&tokenized, scoring)?;
        index.documents = Some(documents);
        index.tokenizer = tokenizer;
        Ok(index)
    }

    /// Index pretokenized documents using BM25S's default Lucene parameters.
    pub fn from_tokens(documents: &[Vec<String>]) -> io::Result<Self> {
        Self::from_tokens_with(documents, Scoring::default())
    }

    pub fn from_tokens_with(documents: &[Vec<String>], scoring: Scoring) -> io::Result<Self> {
        Self::build(documents.iter().map(Ok), scoring, documents.len())
    }

    /// Index a stream of text without retaining the documents or their token strings.
    pub fn from_texts<S: AsRef<str>>(
        documents: impl IntoIterator<Item = io::Result<S>>,
        scoring: Scoring,
        tokenizer: Tokenizer,
    ) -> io::Result<Self> {
        let documents = documents.into_iter();
        let capacity = documents.size_hint().0;
        let mut index = Self::build(
            documents.map(|text| text.map(|text| tokenizer.tokenize(text.as_ref()))),
            scoring,
            capacity,
        )?;
        index.tokenizer = tokenizer;
        Ok(index)
    }

    fn build<T: AsRef<[String]>>(
        documents: impl Iterator<Item = io::Result<T>>,
        scoring: Scoring,
        capacity: usize,
    ) -> io::Result<Self> {
        scoring.validate()?;
        let mut vocabulary = HashMap::new();
        let mut doc_frequencies = Vec::new();
        let mut lengths = Vec::with_capacity(capacity);
        let mut term_counts = Vec::new();
        let mut ids = Vec::new();
        let mut total_tokens = 0;

        for tokens in documents {
            if lengths.len() == i32::MAX as usize {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "too many documents for int32 rows",
                ));
            }
            let tokens = tokens?;
            let tokens = tokens.as_ref();
            let length = u32::try_from(tokens.len()).map_err(|_| {
                io::Error::new(ErrorKind::InvalidInput, "too many tokens in one document")
            })?;
            total_tokens += tokens.len();
            ids.clear();
            for token in tokens {
                let term_id = if let Some(&term_id) = vocabulary.get(token) {
                    term_id
                } else {
                    let term_id = u32::try_from(vocabulary.len()).map_err(|_| {
                        io::Error::new(ErrorKind::InvalidInput, "too many distinct tokens")
                    })?;
                    vocabulary.insert(token.clone(), term_id as usize);
                    doc_frequencies.push(0);
                    term_id as usize
                };
                ids.push(term_id as u32);
            }
            ids.sort_unstable();
            let start = term_counts.len();
            for same_term in ids.chunk_by(|a, b| a == b) {
                let term_id = same_term[0];
                doc_frequencies[term_id as usize] += 1;
                term_counts.push((term_id, same_term.len() as u32));
            }
            lengths.push((length, (term_counts.len() - start) as u32));
        }

        if total_tokens == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "the corpus must contain at least one token",
            ));
        }

        let num_docs = lengths.len();
        let average_length = total_tokens as f64 / num_docs as f64;
        let idf: Vec<f64> = doc_frequencies
            .iter()
            .map(|&frequency| scoring.idf(num_docs as i32, frequency))
            .collect();
        let shifts = scoring.shifts_scores().then(|| {
            let absent_tf = scoring.tf(0.0, 1.0);
            idf.iter()
                .map(|&idf| (idf * absent_tf) as f32)
                .collect::<Vec<_>>()
        });

        let mut indptr = Vec::with_capacity(doc_frequencies.len() + 1);
        indptr.push(0);
        for frequency in doc_frequencies {
            indptr.push(indptr.last().unwrap() + i64::from(frequency));
        }
        let mut next: Vec<_> = indptr[..indptr.len() - 1]
            .iter()
            .map(|&offset| offset as usize)
            .collect();
        let mut data = vec![0.0; term_counts.len()];
        let mut indices = vec![0; term_counts.len()];
        let mut counts = term_counts.into_iter();
        for (doc_id, (length, unique)) in lengths.into_iter().enumerate() {
            let normalization = 1.0 - scoring.b + scoring.b * f64::from(length) / average_length;
            for (term_id, frequency) in counts.by_ref().take(unique as usize) {
                let term_id = term_id as usize;
                let tf = scoring.tf(f64::from(frequency), normalization);
                let score = (f64::from(idf[term_id] as f32) * tf) as f32;
                let score = score - shifts.as_ref().map_or(0.0, |shifts| shifts[term_id]);
                if !score.is_finite() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "scoring parameters produce a nonfinite score",
                    ));
                }
                let offset = &mut next[term_id];
                indices[*offset] = doc_id as i32;
                data[*offset] = score;
                *offset += 1;
            }
        }

        debug_assert!(counts.next().is_none());
        debug_assert!(
            next.iter()
                .copied()
                .eq(indptr[1..].iter().map(|&end| end as usize))
        );
        // The reference vocabulary includes a sentinel without a CSC column.
        let next_id = vocabulary.len();
        vocabulary.entry(String::new()).or_insert(next_id);

        Ok(Self {
            num_docs,
            vocabulary,
            csc: Csc::owned(data, indices, indptr, shifts),
            scoring,
            tokenizer: Tokenizer::default(),
            documents: None,
        })
    }

    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    pub fn vocabulary(&self) -> &HashMap<String, usize> {
        &self.vocabulary
    }

    pub fn scoring(&self) -> Scoring {
        self.scoring
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Return one score per document in corpus order. Unknown terms contribute zero.
    pub fn scores_for_tokens(&self, tokens: &[String]) -> Vec<f32> {
        let mut scores = vec![0.0; self.num_docs];
        let Csc {
            data,
            indices,
            indptr,
            shifts,
        } = &self.csc;
        let (data, indices) = (&data[..], &indices[..]);
        let shifts = shifts.as_deref();
        let mut absent = 0.0;
        for token in tokens {
            if let Some(&term_id) = self.vocabulary.get(token)
                && let Some(range) = indptr.postings(term_id)
            {
                if let Some(shifts) = shifts {
                    absent += shifts[term_id];
                }
                for (&doc_id, &score) in indices[range.clone()].iter().zip(&data[range]) {
                    scores[doc_id as usize] += score;
                }
            }
        }
        // BM25L and BM25+ store the contribution above the absent-term baseline.
        if absent != 0.0 {
            for score in &mut scores {
                *score += absent;
            }
        }
        scores
    }

    /// Multiply the completed per-document scores by the given weights.
    pub fn weighted_scores_for_tokens(
        &self,
        tokens: &[String],
        weight_mask: &[f32],
    ) -> io::Result<Vec<f32>> {
        self.validate_search(0, Some(weight_mask))?;
        self.scores_with_weights(tokens, Some(weight_mask))
    }

    /// Tokenize and rank a query, using ascending document IDs for equal scores.
    pub fn search(&self, query: &str, k: usize) -> io::Result<Vec<SearchHit<'_>>> {
        self.search_with_weights(query, k, None)
    }

    pub fn search_tokens(&self, tokens: &[String], k: usize) -> io::Result<Vec<SearchHit<'_>>> {
        self.validate_search(k, None)?;
        self.rank(tokens, k, None)
    }

    pub fn search_with_weights(
        &self,
        query: &str,
        k: usize,
        weight_mask: Option<&[f32]>,
    ) -> io::Result<Vec<SearchHit<'_>>> {
        self.validate_search(k, weight_mask)?;
        self.rank(&self.tokenizer.tokenize(query), k, weight_mask)
    }

    /// Search multiple queries in input order using one shared document-weight mask.
    pub fn search_batch(
        &self,
        queries: &[String],
        k: usize,
        weight_mask: Option<&[f32]>,
    ) -> io::Result<Vec<Vec<SearchHit<'_>>>> {
        self.validate_search(k, weight_mask)?;
        queries
            .iter()
            .map(|query| self.rank(&self.tokenizer.tokenize(query), k, weight_mask))
            .collect()
    }

    pub fn search_token_batch(
        &self,
        queries: &[Vec<String>],
        k: usize,
        weight_mask: Option<&[f32]>,
    ) -> io::Result<Vec<Vec<SearchHit<'_>>>> {
        self.validate_search(k, weight_mask)?;
        queries
            .iter()
            .map(|query| self.rank(query, k, weight_mask))
            .collect()
    }

    fn validate_search(&self, k: usize, weight_mask: Option<&[f32]>) -> io::Result<()> {
        if k > self.num_docs {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "k ({k}) exceeds the number of documents ({})",
                    self.num_docs
                ),
            ));
        }
        if let Some(mask) = weight_mask
            && (mask.len() != self.num_docs || mask.iter().any(|weight| !weight.is_finite()))
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "weight_mask must contain {} finite document weights",
                    self.num_docs
                ),
            ));
        }
        Ok(())
    }

    fn scores_with_weights(
        &self,
        tokens: &[String],
        weight_mask: Option<&[f32]>,
    ) -> io::Result<Vec<f32>> {
        let mut scores = self.scores_for_tokens(tokens);
        if let Some(mask) = weight_mask {
            for (score, weight) in scores.iter_mut().zip(mask) {
                *score *= weight;
                if !score.is_finite() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        "weighted score is nonfinite",
                    ));
                }
                // Both signed zeros tie with unweighted zeros in BM25S.
                if *score == 0.0 {
                    *score = 0.0;
                }
            }
        }
        Ok(scores)
    }

    fn rank(
        &self,
        tokens: &[String],
        k: usize,
        weight_mask: Option<&[f32]>,
    ) -> io::Result<Vec<SearchHit<'_>>> {
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut ranked: Vec<_> = self
            .scores_with_weights(tokens, weight_mask)?
            .into_iter()
            .enumerate()
            .collect();
        let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if k < ranked.len() {
            ranked.select_nth_unstable_by(k, order);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(order);
        Ok(ranked
            .into_iter()
            .map(|(doc_id, score)| SearchHit {
                doc_id,
                score,
                document: self.documents.as_ref().map(|documents| &documents[doc_id]),
            })
            .collect())
    }
}
