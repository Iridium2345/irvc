//! Core tensor, dtype, broadcast helpers and error type for Iridium RVC v2.

pub mod error;
pub mod shape;
pub mod tensor;

pub use error::{Error, Result};
pub use shape::{MultiIndex, broadcast_shape, broadcast_strides, flat_index, strides};
pub use tensor::{DType, Tensor, TensorData};
