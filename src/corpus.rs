use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind};
use std::path::Path;

use serde_json::{Map, Value};

use crate::{Index, Scoring, Tokenizer, read_jsonl};

impl Index {
    /// Build an index from a TXT, CSV, JSON array, or JSONL corpus.
    /// CSV and JSON objects default to the first field. JSONL prefers `text` when present.
    pub fn from_file(
        path: impl AsRef<Path>,
        column: Option<&str>,
        scoring: Scoring,
        tokenizer: Tokenizer,
    ) -> io::Result<Self> {
        let path = path.as_ref();
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default();
        let documents: Vec<Value> = match extension {
            "txt" => BufReader::new(File::open(path)?)
                .lines()
                .filter_map(|line| match line {
                    Ok(line) if line.trim().is_empty() => None,
                    Ok(line) => Some(Ok(Value::String(line.trim().to_owned()))),
                    Err(error) => Some(Err(error)),
                })
                .collect::<io::Result<_>>()?,
            "jsonl" => read_jsonl(path)?,
            "json" => serde_json::from_reader(BufReader::new(File::open(path)?))?,
            "csv" => read_csv(path)?,
            _ => return Err(invalid("expected a .txt, .csv, .json, or .jsonl corpus")),
        };
        let first = documents.first().and_then(Value::as_object);
        let column = column
            .or_else(|| {
                let first = first?;
                if extension == "jsonl" && first.contains_key("text") {
                    Some("text")
                } else {
                    first.keys().next().map(String::as_str)
                }
            })
            .unwrap_or("text")
            .to_owned();
        Self::from_documents_in(documents, &column, scoring, tokenizer)
    }
}

fn read_csv(path: &Path) -> io::Result<Vec<Value>> {
    let mut reader = csv::Reader::from_path(path).map_err(invalid)?;
    let headers = reader.headers().map_err(invalid)?.clone();
    reader
        .records()
        .map(|record| {
            let record = record.map_err(invalid)?;
            let values: Map<_, _> = headers
                .iter()
                .zip(record.iter())
                .map(|(key, value)| (key.to_owned(), Value::String(value.to_owned())))
                .collect();
            if values.len() != headers.len() {
                return Err(invalid("duplicate CSV header"));
            }
            Ok(Value::Object(values))
        })
        .collect()
}

fn invalid(error: impl ToString) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, error.to_string())
}
