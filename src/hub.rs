//! Import and publish BM25S index directories on Hugging Face model repositories.

use std::collections::HashSet;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;

use futures_util::StreamExt;
use hf_hub::repository::{CommitOperation, ModelInfo};
use hf_hub::{HFClient, HFError, RepoTypeModel};
use tokio::io::AsyncWriteExt;

use crate::Index;
use crate::storage::{CORPUS, DATA, INDICES, INDPTR, PARAMS, SHIFTS, TOKENIZER, VOCAB};

const REQUIRED: &[&str] = &[PARAMS, VOCAB, DATA, INDICES, INDPTR];
const OFFSETS: &str = "corpus.mmindex.json";
const OPTIONAL: &[&str] = &[SHIFTS, TOKENIZER, CORPUS, OFFSETS];

/// A Hugging Face client for publishing and downloading NumPy index snapshots.
pub struct Hub {
    client: HFClient,
}

/// Options for saving an index in a Hub model repository.
pub struct UploadOptions<'a> {
    /// Existing branch to update. Use `main` for a new repository.
    pub revision: &'a str,
    pub commit_message: &'a str,
    /// New repositories are private by default. Existing visibility is preserved.
    pub private: bool,
}

impl Default for UploadOptions<'_> {
    fn default() -> Self {
        Self {
            revision: "main",
            commit_message: "Update BM25S index",
            private: true,
        }
    }
}

impl Hub {
    /// Use the Hub SDK's environment and cached login (`HF_TOKEN` or `hf auth login`).
    pub fn new() -> io::Result<Self> {
        let client = HFClient::builder()
            .cache_enabled(false)
            .build()
            .map_err(|error| hub_error("configure Hub client", error))?;
        Ok(Self::with_client(client))
    }

    /// Supply a configured client, for example for a dedicated Hub endpoint.
    pub fn with_client(client: HFClient) -> Self {
        Self { client }
    }

    /// Download and validate a single immutable revision. The destination must not exist.
    /// Returns the resolved commit ID so the same snapshot can be fetched later.
    pub async fn download(
        &self,
        repo_id: &str,
        revision: &str,
        directory: impl AsRef<Path>,
        include_corpus: bool,
    ) -> io::Result<String> {
        let (owner, name) = model_id(repo_id)?;
        let directory = directory.as_ref();
        require_absent(directory)?;
        let repo = self.client.model(owner, name);
        let info = repo
            .info()
            .revision(revision)
            .send()
            .await
            .map_err(|error| hub_error("resolve model revision", error))?;
        let files = siblings(&info);
        check_required(&files)?;
        let commit = info
            .sha
            .as_deref()
            .filter(|sha| !sha.is_empty())
            .ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidData,
                    "Hub response did not contain a commit ID",
                )
            })?;

        let parent = directory
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let staging = tempfile::Builder::new()
            .prefix(".bm25s-download-")
            .tempdir_in(parent)?;
        for &filename in REQUIRED.iter().chain(OPTIONAL) {
            if !files.contains(filename)
                || (!include_corpus && matches!(filename, CORPUS | OFFSETS))
            {
                continue;
            }
            let (expected_bytes, mut stream) = repo
                .download_file_stream()
                .filename(filename)
                .revision(commit)
                .send()
                .await
                .map_err(|error| hub_error(&format!("download {filename}"), error))?;
            let mut file = tokio::fs::File::create(staging.path().join(filename)).await?;
            let mut written = 0;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|error| hub_error(&format!("read {filename}"), error))?;
                file.write_all(&chunk).await?;
                written += chunk.len() as u64;
            }
            file.flush().await?;
            if expected_bytes.is_some_and(|length| length != written) {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("incomplete download of {filename}"),
                ));
            }
        }

        validate_snapshot(staging.path())?;
        require_absent(directory)?;
        fs::rename(staging.path(), directory)?;
        Ok(commit.to_owned())
    }

    /// Publish a local index in one commit. Only index files are included.
    /// Existing optional index files absent from the local index are removed in that commit.
    pub async fn upload(
        &self,
        repo_id: &str,
        directory: impl AsRef<Path>,
        options: UploadOptions<'_>,
    ) -> io::Result<Option<String>> {
        let (owner, name) = model_id(repo_id)?;
        let directory = directory.as_ref();
        let staging = tempfile::tempdir()?;
        let mut local = HashSet::new();
        for &filename in REQUIRED.iter().chain(OPTIONAL) {
            let path = directory.join(filename);
            match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_file() => {
                    fs::copy(&path, staging.path().join(filename))?;
                    local.insert(filename);
                }
                Ok(_) => {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        format!("{} is not a regular index file", path.display()),
                    ));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        check_required(&local)?;
        validate_snapshot(staging.path())?;

        let repo = self.client.model(owner, name);
        // The unqualified endpoint distinguishes a missing repo from a missing revision.
        let branch = (options.revision != "main").then(|| options.revision.to_owned());
        let info = match repo.info().maybe_revision(branch).send().await {
            Ok(info) => info,
            Err(HFError::RepoNotFound { .. }) if options.revision == "main" => {
                // An existing repo needs only repo-scoped write access. New repos start on main.
                self.client
                    .create_repository()
                    .repo_type(RepoTypeModel)
                    .repo_id(repo_id)
                    .private(options.private)
                    .exist_ok(true)
                    .send()
                    .await
                    .map_err(|error| hub_error("create model repository", error))?;
                repo.info()
                    .send()
                    .await
                    .map_err(|error| hub_error("read new model branch", error))?
            }
            Err(error) => return Err(hub_error("read model branch", error)),
        };
        let remote = siblings(&info);
        let operations = REQUIRED
            .iter()
            .chain(OPTIONAL)
            .filter_map(|&file| {
                if local.contains(file) {
                    Some(CommitOperation::add_file(file, staging.path().join(file)))
                } else if remote.contains(file) {
                    Some(CommitOperation::delete(file))
                } else {
                    None
                }
            })
            .collect();
        let commit = repo
            .create_commit()
            .operations(operations)
            .commit_message(options.commit_message)
            .revision(options.revision)
            .maybe_parent_commit(info.sha)
            .send()
            .await
            .map_err(|error| hub_error("commit index snapshot", error))?;
        Ok(commit.commit_oid.or(commit.commit_url))
    }
}

fn validate_snapshot(directory: &Path) -> io::Result<()> {
    // SAFETY: snapshots here are created in private temporary directories. All
    // files have been closed and no code writes to them during validation.
    unsafe { Index::load_mmap(directory) }.map(drop)
}

fn model_id(repo_id: &str) -> io::Result<(&str, &str)> {
    let valid = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    };
    repo_id
        .split_once('/')
        .filter(|(owner, name)| valid(owner) && valid(name))
        .ok_or_else(|| {
            io::Error::new(
                ErrorKind::InvalidInput,
                "model repository must be in owner/name form",
            )
        })
}

fn siblings(info: &ModelInfo) -> HashSet<&str> {
    info.siblings
        .iter()
        .flatten()
        .map(|file| file.rfilename.as_str())
        .collect()
}

fn check_required(files: &HashSet<&str>) -> io::Result<()> {
    for file in REQUIRED {
        if !files.contains(file) {
            return Err(io::Error::new(
                ErrorKind::NotFound,
                format!("index is missing {file}"),
            ));
        }
    }
    Ok(())
}

fn require_absent(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!("index directory already exists: {}", path.display()),
        )),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn hub_error(action: &str, error: HFError) -> io::Error {
    // Request URLs may be signed. Report the category without echoing credentials or URLs.
    let (kind, detail) = match error {
        HFError::AuthRequired { .. } => (
            ErrorKind::PermissionDenied,
            "authentication required; use HF_TOKEN or hf auth login".into(),
        ),
        HFError::Forbidden { .. } => (
            ErrorKind::PermissionDenied,
            "insufficient Hub permissions".into(),
        ),
        HFError::RepoNotFound { .. } => (
            ErrorKind::NotFound,
            "repository is missing or inaccessible".into(),
        ),
        HFError::RevisionNotFound { .. } => (
            ErrorKind::NotFound,
            "repository revision does not exist".into(),
        ),
        HFError::EntryNotFound { .. } => (ErrorKind::NotFound, "repository file not found".into()),
        HFError::Conflict { .. } => (
            ErrorKind::AlreadyExists,
            "repository or branch changed during the operation".into(),
        ),
        HFError::RateLimited { .. } => (ErrorKind::Other, "Hub rate limit exceeded".into()),
        HFError::Http { context } => (
            ErrorKind::Other,
            format!("Hub returned HTTP {}", context.status.as_u16()),
        ),
        _ => (ErrorKind::Other, "Hub request failed".into()),
    };
    io::Error::new(kind, format!("{action}: {detail}"))
}
