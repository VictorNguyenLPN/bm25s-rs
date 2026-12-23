//! Single-process worker for tools/benchmark_nfcorpus.py on Linux.

use std::fs::{File, read_to_string};
use std::hint::black_box;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use bm25s_rs::{Index, Method, Scoring, read_jsonl, tokenize};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    stage: Stage,
}

#[derive(Subcommand)]
enum Stage {
    Build {
        corpus: PathBuf,
        index: PathBuf,
        #[arg(long, default_value = "lucene")]
        method: Method,
    },
    Query {
        queries: PathBuf,
        index: PathBuf,
        #[arg(long)]
        mmap: bool,
        #[arg(long)]
        dense: Option<PathBuf>,
    },
}

fn texts(path: &Path) -> io::Result<Vec<String>> {
    read_jsonl(path)?
        .into_iter()
        .map(|row| {
            row["text"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing text field"))
        })
        .collect()
}

fn peak_rss_kib() -> io::Result<u64> {
    read_to_string("/proc/self/status")?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "VmHWM missing"))
}

fn build(corpus: &Path, path: &Path, method: Method) -> io::Result<Value> {
    let corpus = texts(corpus)?;
    let start = Instant::now();
    let tokens: Vec<_> = corpus.iter().map(|text| tokenize(text)).collect();
    let tokenize_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let index = Index::from_tokens_with(
        &tokens,
        Scoring {
            method,
            ..Scoring::default()
        },
    )?;
    let build_ns = start.elapsed().as_nanos();
    drop(tokens);
    drop(corpus);
    let start = Instant::now();
    index.save(path)?;
    Ok(json!({
        "corpus_tokenize_ns": tokenize_ns, "build_ns": build_ns,
        "save_ns": start.elapsed().as_nanos(), "peak_rss_kib": peak_rss_kib()?,
    }))
}

fn query(queries: &Path, path: &Path, mmap: bool, dense: Option<PathBuf>) -> io::Result<Value> {
    let queries = texts(queries)?;
    let start = Instant::now();
    let tokens: Vec<_> = queries.iter().map(|text| tokenize(text)).collect();
    let tokenize_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let index = if mmap {
        // SAFETY: the benchmark runner uses private index directories and only reads them.
        unsafe { Index::load_mmap(path)? }
    } else {
        Index::load(path)?
    };
    let open_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    for query in &tokens {
        black_box(index.search_tokens(query, 10)?);
    }
    let warmup_ns = start.elapsed().as_nanos();

    let mut measured = Vec::with_capacity(tokens.len());
    for query in &tokens {
        let start = Instant::now();
        let hits = index.search_tokens(query, 10)?;
        measured.push((start.elapsed().as_nanos(), hits));
    }
    let peak_rss_kib = peak_rss_kib()?;
    if let Some(path) = dense {
        let mut file = BufWriter::new(File::create(path)?);
        for query in &tokens {
            for score in index.scores_for_tokens(query) {
                file.write_all(&score.to_le_bytes())?;
            }
        }
        file.flush()?;
    }
    let results: Vec<_> = measured
        .into_iter()
        .map(|(latency_ns, hits)| {
            let ids: Vec<_> = hits.iter().map(|hit| hit.doc_id).collect();
            let scores: Vec<_> = hits.iter().map(|hit| hit.score).collect();
            json!({"latency_ns": latency_ns, "rows": ids, "scores": scores})
        })
        .collect();
    Ok(json!({
        "query_tokenize_ns": tokenize_ns, "open_ns": open_ns, "warmup_ns": warmup_ns,
        "peak_rss_kib": peak_rss_kib, "queries": results,
    }))
}

fn main() -> io::Result<()> {
    let result = match Args::parse().stage {
        Stage::Build {
            corpus,
            index,
            method,
        } => build(&corpus, &index, method)?,
        Stage::Query {
            queries,
            index,
            mmap,
            dense,
        } => query(&queries, &index, mmap, dense)?,
    };
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}
