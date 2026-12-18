//! Vulkan matmul/gemm and GRU kernels over device-resident tensors.
//!
//! MatMul and Gemm share the tiled `gemm.comp` shader: batched broadcast
//! strides cover MatMul, and alpha/beta/transpose flags cover Gemm.

mod gemm;
mod gru;

pub(crate) use gemm::{gemm_op, matmul_op};
#[cfg(test)]
pub(crate) use gru::{GRU_DISPATCH_WORK, gru_chunk_steps};
pub(crate) use gru::{GruInputs, gru_op};
