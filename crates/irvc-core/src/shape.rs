//! Stride and broadcast helpers for dense row-major shapes.

use crate::error::{Error, Result};

/// Row-major strides for a dense shape.
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        out[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    out
}

/// ONNX-style right-aligned broadcast shape.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        };
        let db = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(Error::shape(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        };
    }
    Ok(out)
}

/// Strides of `shape` when broadcast to `out_shape` (zero stride on expanded axes).
pub fn broadcast_strides(shape: &[usize], out_shape: &[usize]) -> Result<Vec<usize>> {
    if shape.len() > out_shape.len() {
        return Err(Error::shape(format!(
            "cannot broadcast rank {} to rank {}",
            shape.len(),
            out_shape.len()
        )));
    }
    let own = strides(shape);
    let off = out_shape.len() - shape.len();
    let mut out = vec![0usize; out_shape.len()];
    for i in 0..shape.len() {
        if shape[i] == out_shape[off + i] {
            out[off + i] = own[i];
        } else if shape[i] == 1 {
            out[off + i] = 0;
        } else {
            return Err(Error::shape(format!(
                "cannot broadcast {shape:?} to {out_shape:?}"
            )));
        }
    }
    Ok(out)
}

/// Flat offset from a multi-index.
pub fn flat_index(idx: &[usize], strides: &[usize]) -> usize {
    idx.iter().zip(strides).map(|(i, s)| i * s).sum()
}

/// Iterate all multi-indices of `shape` in row-major order.
pub struct MultiIndex<'a> {
    shape: &'a [usize],
    idx: Vec<usize>,
    done: bool,
}

impl<'a> MultiIndex<'a> {
    pub fn new(shape: &'a [usize]) -> Self {
        let done = shape.contains(&0);
        Self {
            shape,
            idx: vec![0; shape.len()],
            done,
        }
    }
}

impl Iterator for MultiIndex<'_> {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        if self.done {
            return None;
        }
        let out = self.idx.clone();
        let mut carry = true;
        for i in (0..self.idx.len()).rev() {
            if !carry {
                break;
            }
            self.idx[i] += 1;
            if self.idx[i] < self.shape[i] {
                carry = false;
            } else {
                self.idx[i] = 0;
            }
        }
        if carry {
            self.done = true;
        }
        Some(out)
    }
}
