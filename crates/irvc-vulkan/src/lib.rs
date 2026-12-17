//! Vulkan compute backend implementing the shared [`Backend`] trait.
//!
//! Heavy ops dispatch to dedicated SPIR-V compute shaders compiled at build
//! time; all tensors transfer through host-visible coherent buffers.

pub mod ops_math;
pub mod ops_net;
pub mod vk;

use std::sync::Mutex;

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, GruOutput,
    LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Error, Result, Tensor};

use vk::VkCtx;

/// Compute shader identity (one pipeline per shader).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shader {
    Unary,
    Binary,
    Reduce,
    LayerNorm,
    Softmax,
    InstanceNorm,
    AvgPool,
    Conv,
    ConvTranspose,
    MatMul,
    Gemm,
    Resize,
    Gru,
}

impl Shader {
    pub fn local_size(self) -> u32 {
        match self {
            Self::Gru => 256,
            _ => 64,
        }
    }
}

/// Vulkan compute backend; creation fails explicitly when no device is usable.
pub struct VulkanBackend {
    ctx: Mutex<VkCtx>,
}

impl VulkanBackend {
    pub fn new() -> Result<Self> {
        Ok(Self {
            ctx: Mutex::new(VkCtx::new()?),
        })
    }

    pub fn device_name(&self) -> Result<String> {
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| Error::backend("vulkan context mutex poisoned"))?;
        Ok(ctx.device_name.clone())
    }

    pub(crate) fn dispatch(
        &self,
        shader: Shader,
        total_threads: u64,
        inputs: [Option<&[f32]>; 4],
        params: &[u32],
        out_lens: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let mut ctx = self
            .ctx
            .lock()
            .map_err(|_| Error::backend("vulkan context mutex poisoned"))?;
        ctx.dispatch(shader, total_threads, inputs, params, out_lens)
    }

    pub(crate) fn dispatch1(
        &self,
        shader: Shader,
        total_threads: u64,
        inputs: [Option<&[f32]>; 4],
        params: &[u32],
        out_len: usize,
    ) -> Result<Vec<f32>> {
        let mut outs = self.dispatch(shader, total_threads, inputs, params, &[out_len])?;
        outs.pop()
            .ok_or_else(|| Error::backend("vulkan dispatch returned no output"))
    }

    pub(crate) fn dispatch2(
        &self,
        shader: Shader,
        total_threads: u64,
        inputs: [Option<&[f32]>; 4],
        params: &[u32],
        len0: usize,
        len1: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut outs = self.dispatch(shader, total_threads, inputs, params, &[len0, len1])?;
        if outs.len() != 2 {
            return Err(Error::backend(
                "vulkan dispatch returned wrong output count",
            ));
        }
        let second = outs.pop().expect("two outputs");
        let first = outs.pop().expect("two outputs");
        Ok((first, second))
    }
}

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, attr: &ConvAttr) -> Result<Tensor> {
        ops_net::conv_op(self, x, w, b, attr)
    }

    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        ops_net::conv_transpose_op(self, x, w, b, attr)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ops_net::matmul_op(self, a, b)
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        ops_net::gemm_op(self, a, b, c, attr)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        attr: &LayerNormAttr,
    ) -> Result<Tensor> {
        ops_math::layer_norm_op(self, x, scale, bias, attr)
    }

    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        ops_math::softmax_op(self, x, axis)
    }

    fn instance_norm(&self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
        ops_math::instance_norm_op(self, x, scale, bias, eps)
    }

    fn average_pool(&self, x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
        ops_math::average_pool_op(self, x, attr)
    }

    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        attr: &GruAttr,
    ) -> Result<GruOutput> {
        ops_net::gru_op(self, x, w, r, b, attr)
    }

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        ops_math::unary_op(self, op, x)
    }

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ops_math::binary_op(self, op, a, b)
    }

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        ops_math::reduce_op(self, op, x, axes, keepdims)
    }

    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
        ops_math::resize_op(self, x, scales, attr)
    }
}
