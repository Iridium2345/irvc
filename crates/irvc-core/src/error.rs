//! Workspace-wide error type.

use std::fmt;

/// Error type shared by every Iridium RVC v2 crate.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Io(String),
    Parse(String),
    Shape(String),
    Model(String),
    Backend(String),
    UnsupportedOp(String),
    Params(String),
    Inference(String),
}

impl Error {
    pub fn io(e: impl fmt::Display) -> Self {
        Self::Io(e.to_string())
    }

    pub fn parse(msg: impl Into<String>) -> Self {
        Self::Parse(msg.into())
    }

    pub fn shape(msg: impl Into<String>) -> Self {
        Self::Shape(msg.into())
    }

    pub fn model(msg: impl Into<String>) -> Self {
        Self::Model(msg.into())
    }

    pub fn backend(msg: impl Into<String>) -> Self {
        Self::Backend(msg.into())
    }

    pub fn unsupported(op: &str) -> Self {
        Self::UnsupportedOp(op.to_string())
    }

    pub fn params(msg: impl Into<String>) -> Self {
        Self::Params(msg.into())
    }

    pub fn inference(msg: impl Into<String>) -> Self {
        Self::Inference(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "io: {m}"),
            Self::Parse(m) => write!(f, "parse: {m}"),
            Self::Shape(m) => write!(f, "shape: {m}"),
            Self::Model(m) => write!(f, "model: {m}"),
            Self::Backend(m) => write!(f, "backend: {m}"),
            Self::UnsupportedOp(m) => write!(f, "unsupported op: {m}"),
            Self::Params(m) => write!(f, "params: {m}"),
            Self::Inference(m) => write!(f, "inference: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
