//! Dense host tensor value type.

use crate::error::{Error, Result};

/// Tensor element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    I64,
    I32,
    Bool,
    U8,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::Bool => "bool",
            Self::U8 => "u8",
        }
    }
}

/// Typed dense data storage.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
    U8(Vec<u8>),
}

impl TensorData {
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::I64(_) => DType::I64,
            Self::I32(_) => DType::I32,
            Self::Bool(_) => DType::Bool,
            Self::U8(_) => DType::U8,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::U8(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Dense row-major tensor with a dynamic shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl Tensor {
    fn check(shape: &[usize], len: usize) -> Result<()> {
        let expected: usize = shape.iter().try_fold(1usize, |a, &d| {
            a.checked_mul(d)
                .ok_or_else(|| Error::shape(format!("shape overflow: {shape:?}")))
        })?;
        if expected != len {
            return Err(Error::shape(format!(
                "shape {shape:?} has {expected} elements but data has {len}"
            )));
        }
        Ok(())
    }

    pub fn new_f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        Self::check(&shape, data.len())?;
        Ok(Self {
            shape,
            data: TensorData::F32(data),
        })
    }

    pub fn new_i64(shape: Vec<usize>, data: Vec<i64>) -> Result<Self> {
        Self::check(&shape, data.len())?;
        Ok(Self {
            shape,
            data: TensorData::I64(data),
        })
    }

    pub fn new_i32(shape: Vec<usize>, data: Vec<i32>) -> Result<Self> {
        Self::check(&shape, data.len())?;
        Ok(Self {
            shape,
            data: TensorData::I32(data),
        })
    }

    pub fn new_bool(shape: Vec<usize>, data: Vec<bool>) -> Result<Self> {
        Self::check(&shape, data.len())?;
        Ok(Self {
            shape,
            data: TensorData::Bool(data),
        })
    }

    pub fn new_u8(shape: Vec<usize>, data: Vec<u8>) -> Result<Self> {
        Self::check(&shape, data.len())?;
        Ok(Self {
            shape,
            data: TensorData::U8(data),
        })
    }

    pub fn zeros_f32(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self {
            shape,
            data: TensorData::F32(vec![0.0; n]),
        }
    }

    pub fn scalar_i64(v: i64) -> Self {
        Self {
            shape: vec![],
            data: TensorData::I64(vec![v]),
        }
    }

    pub fn scalar_i32(v: i32) -> Self {
        Self {
            shape: vec![],
            data: TensorData::I32(vec![v]),
        }
    }

    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.shape
            .get(axis)
            .copied()
            .ok_or_else(|| Error::shape(format!("axis {axis} out of range for {:?}", self.shape)))
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            other => Err(Error::shape(format!(
                "expected f32 tensor, got {}",
                other.dtype().name()
            ))),
        }
    }

    pub fn as_f32_mut(&mut self) -> Result<&mut [f32]> {
        match &mut self.data {
            TensorData::F32(v) => Ok(v),
            other => Err(Error::shape(format!(
                "expected f32 tensor, got {}",
                other.dtype().name()
            ))),
        }
    }

    pub fn as_i64(&self) -> Result<&[i64]> {
        match &self.data {
            TensorData::I64(v) => Ok(v),
            other => Err(Error::shape(format!(
                "expected i64 tensor, got {}",
                other.dtype().name()
            ))),
        }
    }

    pub fn as_i32(&self) -> Result<&[i32]> {
        match &self.data {
            TensorData::I32(v) => Ok(v),
            other => Err(Error::shape(format!(
                "expected i32 tensor, got {}",
                other.dtype().name()
            ))),
        }
    }

    pub fn as_bool(&self) -> Result<&[bool]> {
        match &self.data {
            TensorData::Bool(v) => Ok(v),
            other => Err(Error::shape(format!(
                "expected bool tensor, got {}",
                other.dtype().name()
            ))),
        }
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        match &self.data {
            TensorData::I64(v) => Ok(v.clone()),
            TensorData::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            TensorData::Bool(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            TensorData::U8(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            TensorData::F32(_) => Err(Error::shape("cannot read f32 tensor as ints")),
        }
    }

    pub fn to_shape_vec(&self) -> Result<Vec<usize>> {
        let raw = self.to_i64_vec()?;
        raw.into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| Error::shape(format!("negative shape dimension {v}")))
            })
            .collect()
    }

    pub fn with_shape(mut self, shape: Vec<usize>) -> Result<Self> {
        Self::check(&shape, self.numel())?;
        self.shape = shape;
        Ok(self)
    }

    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        Self::check(&shape, self.numel())?;
        Ok(Self {
            shape,
            data: self.data.clone(),
        })
    }
}
