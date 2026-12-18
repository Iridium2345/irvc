//! CPU compute backend: AVX-512/AVX2-friendly dense kernels with multi-threading.

pub mod conv;
pub mod elem;
pub mod gemm;
pub mod gru;
pub mod kernels;
pub mod math;
pub mod norm;
pub mod par;
pub mod resize;
pub mod scratch;
pub mod simd;

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, GruOutput,
    LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};

/// CPU backend handle; kernels parallelize across available cores.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, attr: &ConvAttr) -> Result<Tensor> {
        conv::conv(x, w, b, attr)
    }

    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        conv::conv_transpose(x, w, b, attr)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        gemm::matmul(a, b)
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        gemm::gemm(a, b, c, attr)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        attr: &LayerNormAttr,
    ) -> Result<Tensor> {
        norm::layer_norm(x, scale, bias, attr)
    }

    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        norm::softmax(x, axis)
    }

    fn instance_norm(&self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
        norm::instance_norm(x, scale, bias, eps)
    }

    fn average_pool(&self, x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
        norm::average_pool(x, attr)
    }

    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        attr: &GruAttr,
    ) -> Result<GruOutput> {
        gru::gru(x, w, r, b, attr)
    }

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        elem::unary(op, x)
    }

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        elem::binary(op, a, b)
    }

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        elem::reduce(op, x, axes, keepdims)
    }

    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
        resize::resize(x, scales, attr)
    }
}
