//! Streaming index builder and search worker for tools/benchmark_beir.py.

use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use bm25s_rs::{Index, Scoring, Tokenizer, TokenizerConfig};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

const K: usize = 1000;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    stage: Stage,
}

#[derive(Subcommand)]
enum Stage {
    Build {
        index: PathBuf,
    },
    Evaluate {
        index: PathBuf,
        queries: PathBuf,
        hits: PathBuf,
    },
    Measure {
        index: PathBuf,
        tokens: PathBuf,
        runs: usize,
    },
}

fn rss_kib() -> io::Result<u64> {
    fs::read_to_string("/proc/self/status")?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .ok_or_else(|| io::Error::other("VmHWM missing from /proc/self/status"))
}

fn build(path: &Path) -> io::Result<Value> {
    let tokenizer = Tokenizer::new(TokenizerConfig {
        stemmer: Some("english".into()),
        ..TokenizerConfig::default()
    })?;
    let stdin = io::stdin().lock();
    let documents = stdin.lines().map(|line| {
        let line = line?;
        serde_json::from_str::<String>(&line).map_err(io::Error::from)
    });
    let start = Instant::now();
    let index = Index::from_texts(documents, Scoring::default(), tokenizer)?;
    let ingest_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    index.save(path)?;
    let save_s = start.elapsed().as_secs_f64();
    Ok(json!({
        "documents": index.num_docs(),
        "vocabulary": index.vocabulary().len(),
        "stream_tokenize_build_s": ingest_s,
        "save_s": save_s,
        "peak_rss_kib": rss_kib()?,
    }))
}

fn evaluate(path: &Path, queries: &Path, hits: &Path) -> io::Result<Value> {
    let index = Index::load(path)?;
    let mut results = BufWriter::new(File::create(hits)?);
    let mut count = 0;
    let mut search_ns = 0;
    for line in BufReader::new(File::open(queries)?).lines() {
        let query: String = serde_json::from_str(&line?)?;
        let start = Instant::now();
        let hits = index.search(&query, K)?;
        search_ns += start.elapsed().as_nanos();
        for hit in hits {
            results.write_all(&(hit.doc_id as u32).to_le_bytes())?;
            results.write_all(&hit.score.to_le_bytes())?;
        }
        count += 1;
    }
    results.flush()?;
    Ok(json!({"queries": count, "search_ns": search_ns, "peak_rss_kib": rss_kib()?}))
}

fn measure(path: &Path, tokens: &Path, runs: usize) -> io::Result<Value> {
    let queries: Vec<Vec<String>> = serde_json::from_reader(BufReader::new(File::open(tokens)?))?;
    let start = Instant::now();
    let index = Index::load(path)?;
    let open_s = start.elapsed().as_secs_f64();
    for query in &queries {
        black_box(index.search_tokens(query, K)?);
    }
    let mut repetitions = Vec::with_capacity(runs);
    for _ in 0..runs {
        let mut latencies = Vec::with_capacity(queries.len());
        for query in &queries {
            let start = Instant::now();
            let hits = black_box(index.search_tokens(query, K)?);
            latencies.push(start.elapsed().as_nanos());
            drop(hits);
        }
        repetitions.push(latencies);
    }
    Ok(json!({"open_s": open_s, "runs_ns": repetitions, "peak_rss_kib": rss_kib()?}))
}

fn main() -> io::Result<()> {
    let report = match Args::parse().stage {
        Stage::Build { index } => build(&index)?,
        Stage::Evaluate {
            index,
            queries,
            hits,
        } => evaluate(&index, &queries, &hits)?,
        Stage::Measure {
            index,
            tokens,
            runs,
        } => measure(&index, &tokens, runs)?,
    };
    serde_json::to_writer(io::stdout().lock(), &report)?;
    Ok(())
}
