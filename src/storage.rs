use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Cursor, ErrorKind, Write};
use std::ops::Deref;
use std::ops::Range;
use std::path::Path;

use bytemuck::Pod;
use memmap2::{Mmap, MmapOptions};
use npyz::{NpyFile, WriterBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Index, Scoring, Tokenizer, TokenizerConfig};

pub(crate) const DATA: &str = "data.csc.index.npy";
pub(crate) const INDICES: &str = "indices.csc.index.npy";
pub(crate) const INDPTR: &str = "indptr.csc.index.npy";
pub(crate) const SHIFTS: &str = "nonoccurrence_array.index.npy";
pub(crate) const PARAMS: &str = "params.index.json";
pub(crate) const VOCAB: &str = "vocab.index.json";
pub(crate) const TOKENIZER: &str = "tokenizer.index.json";
pub(crate) const CORPUS: &str = "corpus.jsonl";

#[derive(Debug)]
pub(super) struct Csc {
    pub(super) data: Array<f32>,
    pub(super) indices: Array<i32>,
    pub(super) indptr: ColumnPointers,
    pub(super) shifts: Option<Array<f32>>,
}

impl Csc {
    pub(super) fn owned(
        data: Vec<f32>,
        indices: Vec<i32>,
        indptr: Vec<i64>,
        shifts: Option<Vec<f32>>,
    ) -> Self {
        Self {
            data: Array::Owned(data),
            indices: Array::Owned(indices),
            indptr: ColumnPointers::I64(Array::Owned(indptr)),
            shifts: shifts.map(Array::Owned),
        }
    }
}

#[derive(Debug)]
pub(super) enum ColumnPointers {
    I32(Array<i32>),
    I64(Array<i64>),
}

impl ColumnPointers {
    fn read(path: &Path) -> io::Result<Self> {
        if uses_i32(path)? {
            Ok(Self::I32(Array::Owned(read_array(path)?)))
        } else {
            Ok(Self::I64(Array::Owned(read_array(path)?)))
        }
    }

    unsafe fn map(path: &Path) -> io::Result<Self> {
        // SAFETY: the index loader requires the NumPy files to remain immutable.
        unsafe {
            if uses_i32(path)? {
                Ok(Self::I32(map_array(path)?))
            } else {
                Ok(Self::I64(map_array(path)?))
            }
        }
    }

    fn write(&self, path: &Path) -> io::Result<()> {
        match self {
            Self::I32(values) => write_array(path, values),
            Self::I64(values) => write_array(path, values),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
        }
    }

    fn get(&self, index: usize) -> Option<i64> {
        match self {
            Self::I32(values) => values.get(index).map(|&offset| i64::from(offset)),
            Self::I64(values) => values.get(index).copied(),
        }
    }

    pub(super) fn postings(&self, column: usize) -> Option<Range<usize>> {
        match self {
            Self::I32(values) => values
                .get(column..=column + 1)
                .map(|pair| pair[0] as usize..pair[1] as usize),
            Self::I64(values) => values
                .get(column..=column + 1)
                .map(|pair| pair[0] as usize..pair[1] as usize),
        }
    }

    fn is_valid(&self, entries: usize) -> bool {
        self.get(0) == Some(0)
            && self.get(self.len().saturating_sub(1)) == Some(entries as i64)
            && match self {
                Self::I32(values) => values.is_sorted(),
                Self::I64(values) => values.is_sorted(),
            }
    }
}

fn uses_i32(path: &Path) -> io::Result<bool> {
    let array = NpyFile::new(BufReader::new(open(path)?))
        .map_err(|error| invalid(format!("{}: {error}", path.display())))?;
    // Older Python indexes use int32 pointers; the typed loader checks the signed dtype.
    Ok(array.dtype().num_bytes() == Some(4))
}

#[derive(Debug)]
pub(super) enum Array<T> {
    Owned(Vec<T>),
    Mapped { mapping: Mmap, start: usize },
}

impl<T: Pod> Deref for Array<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Owned(values) => values,
            // The mapping's length, alignment, and dtype were checked before it was stored.
            Self::Mapped { mapping, start } => bytemuck::cast_slice(&mapping[*start..]),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Params {
    #[serde(flatten)]
    scoring: Scoring,
    dtype: String,
    int_dtype: String,
    num_docs: usize,
}

impl Params {
    fn new(num_docs: usize, mut scoring: Scoring) -> Self {
        scoring.idf_method = Some(scoring.idf_method.unwrap_or(scoring.method));
        Self {
            scoring,
            dtype: "float32".into(),
            int_dtype: "int32".into(),
            num_docs,
        }
    }
}

impl Index {
    /// Write a BM25S index into a new directory.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        if path.try_exists()? {
            return Err(io::Error::new(
                ErrorKind::AlreadyExists,
                format!("index directory already exists: {}", path.display()),
            ));
        }
        let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty());
        let staging = tempfile::Builder::new()
            .prefix(".bm25s-rs-")
            .tempdir_in(parent.unwrap_or_else(|| Path::new(".")))?;
        let dir = staging.path();

        write_array(&dir.join(DATA), &self.csc.data)?;
        write_array(&dir.join(INDICES), &self.csc.indices)?;
        self.csc.indptr.write(&dir.join(INDPTR))?;
        if let Some(shifts) = &self.csc.shifts {
            write_array(&dir.join(SHIFTS), shifts)?;
        }
        serde_json::to_writer(File::create(dir.join(VOCAB))?, &self.vocabulary)?;
        serde_json::to_writer(
            File::create(dir.join(PARAMS))?,
            &Params::new(self.num_docs, self.scoring),
        )?;
        if self.tokenizer.config() != &TokenizerConfig::default() {
            serde_json::to_writer(File::create(dir.join(TOKENIZER))?, self.tokenizer.config())?;
        }
        if let Some(documents) = &self.documents {
            let mut file = BufWriter::new(File::create(dir.join(CORPUS))?);
            for document in documents {
                serde_json::to_writer(&mut file, document)?;
                file.write_all(b"\n")?;
            }
            file.flush()?;
        }
        fs::rename(dir, path)
    }

    /// Load a BM25S index built with the float32 NumPy layout.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::load_with(path.as_ref(), |dir, shifts| {
            Ok(Csc {
                data: Array::Owned(read_array(&dir.join(DATA))?),
                indices: Array::Owned(read_array(&dir.join(INDICES))?),
                indptr: ColumnPointers::read(&dir.join(INDPTR))?,
                shifts: shifts
                    .then(|| read_array(&dir.join(SHIFTS)).map(Array::Owned))
                    .transpose()?,
            })
        })
    }

    /// Open the CSC and non-occurrence arrays as read-only, file-backed maps. The vocabulary and
    /// optional JSONL corpus are loaded into memory in both modes.
    ///
    /// # Safety
    /// The mapped files must not be modified or truncated for the lifetime of
    /// this index. Use [`Self::load`] when other processes can write to them.
    pub unsafe fn load_mmap(path: impl AsRef<Path>) -> io::Result<Self> {
        // SAFETY: the caller guarantees the immutability of the mapped files.
        Self::load_with(path.as_ref(), |dir, shifts| unsafe {
            Ok(Csc {
                data: map_array(&dir.join(DATA))?,
                indices: map_array(&dir.join(INDICES))?,
                indptr: ColumnPointers::map(&dir.join(INDPTR))?,
                shifts: shifts.then(|| map_array(&dir.join(SHIFTS))).transpose()?,
            })
        })
    }

    fn load_with(
        path: &Path,
        arrays: impl FnOnce(&Path, bool) -> io::Result<Csc>,
    ) -> io::Result<Self> {
        let params: Params = read_json(&path.join(PARAMS))?;
        if params.dtype != "float32"
            || params.int_dtype != "int32"
            || i32::try_from(params.num_docs).is_err()
        {
            return Err(invalid("expected float32 scores and int32 document rows"));
        }
        params
            .scoring
            .validate()
            .map_err(|error| invalid(error.to_string()))?;
        let tokenizer = match read_json(&path.join(TOKENIZER)) {
            Ok(config) => Tokenizer::new(config).map_err(|error| invalid(error.to_string()))?,
            Err(error) if error.kind() == ErrorKind::NotFound => Tokenizer::default(),
            Err(error) => return Err(error),
        };
        let documents = match read_jsonl(path.join(CORPUS)) {
            Ok(documents) => Some(documents),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let index = Self {
            num_docs: params.num_docs,
            vocabulary: read_json(&path.join(VOCAB))?,
            csc: arrays(path, params.scoring.shifts_scores())?,
            scoring: params.scoring,
            tokenizer,
            documents,
        };
        index.validate()?;
        Ok(index)
    }

    fn validate(&self) -> io::Result<()> {
        if self
            .documents
            .as_ref()
            .is_some_and(|docs| docs.len() != self.num_docs)
        {
            return Err(invalid("corpus length does not match num_docs"));
        }
        let Csc {
            data,
            indices,
            indptr,
            shifts,
        } = &self.csc;
        if !indptr.is_valid(data.len())
            || data.len() != indices.len()
            || data.iter().any(|score| !score.is_finite())
            || indices
                .iter()
                .any(|&row| row < 0 || row as usize >= self.num_docs)
        {
            return Err(invalid("invalid CSC scores, indices, or column pointers"));
        }

        let columns = indptr.len() - 1;
        if shifts.as_ref().is_some_and(|values| {
            values.len() != columns || values.iter().any(|score| !score.is_finite())
        }) {
            return Err(invalid(
                "non-occurrence scores do not match the CSC columns",
            ));
        }
        let vocabulary_size = self.vocabulary.len();
        let has_sentinel = self.vocabulary.get("") == Some(&columns);
        if vocabulary_size != columns + usize::from(has_sentinel) {
            return Err(invalid("vocabulary does not match the CSC columns"));
        }
        let mut seen = vec![false; vocabulary_size];
        for &id in self.vocabulary.values() {
            let entry = seen
                .get_mut(id)
                .ok_or_else(|| invalid("vocabulary ID out of range"))?;
            if *entry {
                return Err(invalid("duplicate vocabulary ID"));
            }
            *entry = true;
        }
        Ok(())
    }
}

/// Read one JSON value per nonempty line, preserving corpus order.
pub fn read_jsonl(path: impl AsRef<Path>) -> io::Result<Vec<Value>> {
    let path = path.as_ref();
    let mut values = Vec::new();
    for (row, line) in BufReader::new(open(path)?).lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            values.push(serde_json::from_str(&line).map_err(|error| {
                invalid(format!("{} on line {}: {error}", path.display(), row + 1))
            })?);
        }
    }
    Ok(values)
}

fn open(path: &Path) -> io::Result<File> {
    File::open(path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> io::Result<T> {
    serde_json::from_reader(BufReader::new(open(path)?))
        .map_err(|error| invalid(format!("{}: {error}", path.display())))
}

fn read_array<T: npyz::Deserialize>(path: &Path) -> io::Result<Vec<T>> {
    let file = open(path)?;
    let file_size = file.metadata()?.len();
    let read = || {
        let array = NpyFile::new(BufReader::new(file))?;
        if array.shape().len() != 1 || array.len() > file_size / size_of::<T>() as u64 {
            return Err(invalid("expected a complete one-dimensional NumPy array"));
        }
        array.into_vec()
    };
    read().map_err(|error| invalid(format!("{}: {error}", path.display())))
}

unsafe fn map_array<T: Pod + npyz::AutoSerialize>(path: &Path) -> io::Result<Array<T>> {
    let file = open(path)?;
    let map = || {
        // SAFETY: the caller keeps the file unchanged for the life of the mapping.
        let mapping = unsafe { MmapOptions::new().map(&file)? };
        let header = NpyFile::new(Cursor::new(&mapping[..]))?;
        if header.shape().len() != 1 || header.dtype() != T::default_dtype() {
            return Err(invalid(
                "mmap requires a one-dimensional array in native byte order with the expected dtype",
            ));
        }
        let len = header.len();
        let start = header.into_inner().position() as usize;
        let bytes = mapping
            .get(start..)
            .ok_or_else(|| invalid("array header exceeds file size"))?;
        let values: &[T] = bytemuck::try_cast_slice(bytes)
            .map_err(|error| invalid(format!("invalid array length or alignment: {error}")))?;
        if values.len() as u64 != len {
            return Err(invalid("array shape does not match the mapped payload"));
        }
        Ok(Array::Mapped { mapping, start })
    };
    map().map_err(|error| invalid(format!("{}: {error}", path.display())))
}

fn write_array<T: npyz::AutoSerialize>(path: &Path, values: &[T]) -> io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let mut writer = npyz::WriteOptions::new()
        .default_dtype()
        .shape(&[values.len() as u64])
        .writer(&mut file)
        .begin_nd()?;
    for value in values {
        writer.push(value)?;
    }
    writer.finish()?;
    file.flush()
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}
