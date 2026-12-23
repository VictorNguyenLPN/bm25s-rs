use std::fmt;
use std::io::{self, ErrorKind};
use std::sync::LazyLock;

use regex::{Captures, Regex};
use rust_stemmers::{Algorithm, Stemmer};
use serde::{Deserialize, Serialize};

// Python's built-in Unicode word rule uses letters, numbers and underscores.
static WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\p{L}\p{N}_]{2,}").unwrap());
// Generated from BM25S 0.3.17's language lists. See LICENSE.upstream.
static STOPWORDS: LazyLock<std::collections::HashMap<String, Vec<String>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("stopwords.json")).expect("valid built-in stopwords")
});
static DEFAULT_TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(Tokenizer::default);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Stopwords {
    Language(String),
    Words(Vec<String>),
}

/// Serializable settings for the default BM25S tokenization flow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TokenizerConfig {
    pub lower: bool,
    /// A Rust regex with at most one capture group. None selects the BM25S word rule.
    pub pattern: Option<String>,
    /// A BM25S language, a custom list, or null to leave stopwords in the text.
    pub stopwords: Option<Stopwords>,
    /// A Snowball language, such as "english".
    pub stemmer: Option<String>,
    /// With false, a text with no regex matches yields a single empty token.
    pub allow_empty: bool,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        Self {
            lower: true,
            pattern: None,
            stopwords: Some(Stopwords::Language("english".into())),
            stemmer: None,
            allow_empty: true,
        }
    }
}

#[derive(Default)]
pub struct Tokenizer {
    config: TokenizerConfig,
    regex: Option<Regex>,
    stemmer: Option<Stemmer>,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("config", &self.config)
            .finish()
    }
}

impl Tokenizer {
    pub fn new(mut config: TokenizerConfig) -> io::Result<Self> {
        let regex = match config.pattern.as_deref() {
            None | Some(r"(?u)\b\w\w+\b") => None,
            Some(pattern) => {
                let regex = Regex::new(pattern).map_err(invalid)?;
                if regex.captures_len() > 2 {
                    return Err(invalid("token patterns support at most one capture group"));
                }
                Some(regex)
            }
        };
        if let Some(stopwords) = &mut config.stopwords {
            match stopwords {
                Stopwords::Language(name) => {
                    let canonical = language(name);
                    if !STOPWORDS.contains_key(canonical) {
                        return Err(invalid(format!("unknown stopword language: {name}")));
                    }
                    *name = canonical.to_owned();
                }
                Stopwords::Words(words) => {
                    words.sort_unstable();
                    words.dedup();
                }
            }
        }
        let stemmer = config.stemmer.as_deref().map(stemmer).transpose()?;
        Ok(Self {
            config,
            regex,
            stemmer,
        })
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let lower;
        let text = if self.config.lower {
            lower = text.to_lowercase();
            &lower
        } else {
            text
        };
        let words = match &self.config.stopwords {
            Some(Stopwords::Language(name)) => &STOPWORDS[name.as_str()],
            Some(Stopwords::Words(words)) => words.as_slice(),
            None => &[],
        };
        let regex = self.regex.as_ref().unwrap_or(&WORDS);
        let mut tokens = Vec::new();
        let mut matched = false;
        let mut push = |token: &str| {
            matched = true;
            if words
                .binary_search_by(|word| word.as_str().cmp(token))
                .is_err()
            {
                tokens.push(match &self.stemmer {
                    Some(stemmer) => stemmer.stem(token).into_owned(),
                    None => token.to_owned(),
                });
            }
        };
        if regex.captures_len() == 2 {
            for captures in regex.captures_iter(text) {
                push(capture(&captures));
            }
        } else {
            for word in regex.find_iter(text) {
                push(word.as_str());
            }
        }
        if !matched
            && !self.config.allow_empty
            && words
                .binary_search_by(|word| word.as_str().cmp(""))
                .is_err()
        {
            tokens.push(String::new());
        }
        tokens
    }
}

/// Tokenize with BM25S's default English stopwords and word pattern, without stemming.
pub fn tokenize(text: &str) -> Vec<String> {
    DEFAULT_TOKENIZER.tokenize(text)
}

fn capture<'a>(captures: &Captures<'a>) -> &'a str {
    captures.get(1).map_or("", |hit| hit.as_str())
}

fn language(name: &str) -> &str {
    match name {
        "en" => "english",
        "en_plus" => "english_plus",
        "de" => "german",
        "nl" => "dutch",
        "fr" => "french",
        "es" => "spanish",
        "pt" => "portuguese",
        "it" => "italian",
        "ru" => "russian",
        "sv" => "swedish",
        "no" => "norwegian",
        "zh" => "chinese",
        "tr" => "turkish",
        "ko" => "korean",
        "da" => "danish",
        _ => name,
    }
}

fn stemmer(name: &str) -> io::Result<Stemmer> {
    let algorithm = match language(name) {
        "arabic" => Algorithm::Arabic,
        "danish" => Algorithm::Danish,
        "dutch" => Algorithm::Dutch,
        "english" => Algorithm::English,
        "finnish" => Algorithm::Finnish,
        "french" => Algorithm::French,
        "german" => Algorithm::German,
        "greek" => Algorithm::Greek,
        "hungarian" => Algorithm::Hungarian,
        "italian" => Algorithm::Italian,
        "norwegian" => Algorithm::Norwegian,
        "portuguese" => Algorithm::Portuguese,
        "romanian" => Algorithm::Romanian,
        "russian" => Algorithm::Russian,
        "spanish" => Algorithm::Spanish,
        "swedish" => Algorithm::Swedish,
        "tamil" => Algorithm::Tamil,
        "turkish" => Algorithm::Turkish,
        _ => return Err(invalid(format!("unsupported Snowball stemmer: {name}"))),
    };
    Ok(Stemmer::create(algorithm))
}

fn invalid(error: impl ToString) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, error.to_string())
}
