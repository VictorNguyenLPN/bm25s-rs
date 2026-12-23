use std::fmt;
use std::io::{self, ErrorKind};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// A scoring or inverse-document-frequency variant supported by BM25S.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    #[default]
    Lucene,
    Robertson,
    Atire,
    Bm25L,
    #[serde(rename = "bm25+")]
    Bm25Plus,
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lucene => "lucene",
            Self::Robertson => "robertson",
            Self::Atire => "atire",
            Self::Bm25L => "bm25l",
            Self::Bm25Plus => "bm25+",
        })
    }
}

impl FromStr for Method {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "lucene" => Ok(Self::Lucene),
            "robertson" => Ok(Self::Robertson),
            "atire" => Ok(Self::Atire),
            "bm25l" => Ok(Self::Bm25L),
            "bm25+" => Ok(Self::Bm25Plus),
            _ => Err("expected lucene, robertson, atire, bm25l, or bm25+"),
        }
    }
}

impl Method {
    fn idf(self, docs: f64, df: f64) -> f64 {
        match self {
            Self::Lucene => (1.0 + (docs - df + 0.5) / (df + 0.5)).ln(),
            Self::Robertson => ((docs - df + 0.5) / (df + 0.5)).max(1.0).ln(),
            Self::Atire => (docs / df).ln(),
            Self::Bm25L => ((docs + 1.0) / (df + 0.5)).ln(),
            Self::Bm25Plus => ((docs + 1.0) / df).ln(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Scoring {
    pub method: Method,
    /// With no override, use the IDF formula associated with `method`.
    pub idf_method: Option<Method>,
    pub k1: f64,
    pub b: f64,
    pub delta: f64,
}

impl Default for Scoring {
    fn default() -> Self {
        Self {
            method: Method::Lucene,
            idf_method: None,
            k1: 1.5,
            b: 0.75,
            delta: 0.5,
        }
    }
}

impl Scoring {
    pub(crate) fn validate(self) -> io::Result<()> {
        if self.k1.is_finite()
            && self.k1 >= 0.0
            && (0.0..=1.0).contains(&self.b)
            && self.delta.is_finite()
            && self.delta >= 0.0
        {
            return Ok(());
        }
        Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected finite k1 and delta >= 0, and b between 0 and 1",
        ))
    }

    pub(crate) fn shifts_scores(self) -> bool {
        matches!(self.method, Method::Bm25L | Method::Bm25Plus)
    }

    pub(crate) fn idf(self, docs: i32, frequency: i32) -> f64 {
        self.idf_method
            .unwrap_or(self.method)
            .idf(f64::from(docs), f64::from(frequency))
    }

    pub(crate) fn tf(self, frequency: f64, length_norm: f64) -> f64 {
        match self.method {
            Method::Lucene | Method::Robertson => frequency / (self.k1 * length_norm + frequency),
            Method::Atire => (frequency * (self.k1 + 1.0)) / (frequency + self.k1 * length_norm),
            Method::Bm25L => {
                let count = frequency / length_norm;
                let denominator = self.k1 + count + self.delta;
                if denominator == 0.0 {
                    0.0
                } else {
                    (self.k1 + 1.0) * (count + self.delta) / denominator
                }
            }
            Method::Bm25Plus if frequency == 0.0 => self.delta,
            Method::Bm25Plus => {
                ((self.k1 + 1.0) * frequency) / (self.k1 * length_norm + frequency) + self.delta
            }
        }
    }
}
