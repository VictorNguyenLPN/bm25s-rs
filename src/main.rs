use std::fs::{self, File};
use std::future::Future;
use std::io::{self, BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bm25s_rs::hub::{Hub, UploadOptions};
use bm25s_rs::{Index, Method, Scoring, Tokenizer, mcp};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build an index from a TXT, CSV, JSON, or JSONL corpus.
    Index {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Scoring formula (lucene, robertson, atire, bm25l, bm25+).
        #[arg(long, default_value = "lucene")]
        method: Method,
        /// Use a different IDF formula from the selected method.
        #[arg(long)]
        idf_method: Option<Method>,
        #[arg(long, default_value_t = 1.5)]
        k1: f64,
        #[arg(long, default_value_t = 0.75)]
        b: f64,
        #[arg(long, default_value_t = 0.5)]
        delta: f64,
        /// Text column or object key to index.
        #[arg(long)]
        document_column: Option<String>,
        /// Tokenizer settings as JSON (lower, pattern, stopwords, stemmer, allow_empty).
        #[arg(long)]
        tokenizer_config: Option<PathBuf>,
    },
    /// Open a saved index and print ranked results as JSON.
    Search {
        #[arg(short, long)]
        index: PathBuf,
        #[arg(short, long, default_value_t = 10)]
        k: usize,
        /// Memory-map CSC files that stay unchanged for the duration of the search.
        #[arg(long)]
        mmap: bool,
        /// Read one query per line and return one result list per query.
        #[arg(long, conflicts_with = "query")]
        queries: Option<PathBuf>,
        /// JSON array containing one weight per corpus row.
        #[arg(long)]
        weight_mask: Option<PathBuf>,
        #[arg(required_unless_present = "queries")]
        query: Option<String>,
    },
    /// Download or publish an index on a Hugging Face model repository.
    Hub {
        #[command(subcommand)]
        command: HubCommand,
    },
    /// Serve the index to a local MCP client.
    Mcp {
        #[command(subcommand)]
        command: McpCommand,
    },
}

#[derive(Subcommand)]
enum HubCommand {
    /// Download a revision into a new local index directory.
    Download {
        repo_id: String,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "main")]
        revision: String,
        /// Download scores and vocabulary without the optional document corpus.
        #[arg(long)]
        no_corpus: bool,
    },
    /// Commit a local index to a model repository. New repositories default to private.
    Upload {
        repo_id: String,
        #[arg(short, long)]
        index: PathBuf,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long, default_value = "Update BM25S index")]
        commit_message: String,
        /// Give a new repository public visibility.
        #[arg(long)]
        public: bool,
    },
}

#[derive(Subcommand)]
enum McpCommand {
    /// Launch the retrieve and get_info tools over stdio.
    Launch {
        #[arg(long)]
        index_dir: PathBuf,
        /// Memory-map files that stay unchanged for the entire server session.
        #[arg(long)]
        mmap: bool,
    },
}

fn run(cli: Cli) -> io::Result<()> {
    match cli.command {
        Command::Index {
            input,
            output,
            method,
            idf_method,
            k1,
            b,
            delta,
            document_column,
            tokenizer_config,
        } => {
            let scoring = Scoring {
                method,
                idf_method,
                k1,
                b,
                delta,
            };
            let tokenizer = if let Some(path) = tokenizer_config {
                Tokenizer::new(serde_json::from_reader(BufReader::new(File::open(path)?))?)?
            } else {
                Tokenizer::default()
            };
            Index::from_file(input, document_column.as_deref(), scoring, tokenizer)?.save(output)
        }
        Command::Search {
            index,
            k,
            mmap,
            query,
            queries,
            weight_mask,
        } => {
            let index = open_index(index, mmap)?;
            let weights: Option<Vec<f32>> = weight_mask
                .map(|path| -> io::Result<_> {
                    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
                })
                .transpose()?;
            let mut stdout = io::stdout().lock();
            if let Some(path) = queries {
                let queries: Vec<_> = fs::read_to_string(path)?
                    .lines()
                    .map(str::to_owned)
                    .collect();
                let hits = index.search_batch(&queries, k, weights.as_deref())?;
                serde_json::to_writer_pretty(&mut stdout, &hits)?;
            } else if let Some(query) = query {
                let hits = index.search_with_weights(&query, k, weights.as_deref())?;
                serde_json::to_writer_pretty(&mut stdout, &hits)?;
            }
            writeln!(stdout)
        }
        Command::Hub { command } => run_async(async {
            let hub = Hub::new()?;
            match command {
                HubCommand::Download {
                    repo_id,
                    output,
                    revision,
                    no_corpus,
                } => {
                    let commit = hub
                        .download(&repo_id, &revision, &output, !no_corpus)
                        .await?;
                    println!("Downloaded {repo_id}@{commit} to {}", output.display());
                }
                HubCommand::Upload {
                    repo_id,
                    index,
                    revision,
                    commit_message,
                    public,
                } => {
                    let options = UploadOptions {
                        revision: &revision,
                        commit_message: &commit_message,
                        private: !public,
                    };
                    let commit = hub.upload(&repo_id, index, options).await?;
                    if let Some(commit) = commit {
                        println!("Committed index to {repo_id} ({commit})");
                    } else {
                        println!("Committed index to {repo_id}");
                    }
                }
            }
            Ok(())
        }),
        Command::Mcp {
            command: McpCommand::Launch { index_dir, mmap },
        } => run_async(mcp::serve_stdio(open_index(index_dir, mmap)?)),
    }
}

fn open_index(path: PathBuf, mmap: bool) -> io::Result<Index> {
    if mmap {
        // SAFETY: --mmap requires the user to keep the files unchanged while the index is open.
        unsafe { Index::load_mmap(path) }
    } else {
        Index::load(path)
    }
}

fn run_async(future: impl Future<Output = io::Result<()>>) -> io::Result<()> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(future)
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
