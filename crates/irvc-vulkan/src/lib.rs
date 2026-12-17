//! Vulkan compute backend implementing the shared [`Backend`] trait.
//!
//! Tensors are held in device memory through [`DeviceExec`] and keep their
//! residency across graph nodes; the host-facing [`Backend`] methods upload
//! their inputs and download the result for callers that use host tensors.

pub mod batch;
pub mod ops_conv;
pub mod ops_data;
pub mod ops_join;
pub mod ops_math;
pub mod ops_net;
pub mod vk;

use std::sync::Mutex;

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DevGruOutput, DevTensor,
    DeviceExec, GemmAttr, GruAttr, GruOutput, LayerNormAttr, PadSpec, PoolAttr, ReduceOp,
    ResizeAttr, SliceSpec, UnaryOp,
};
use irvc_core::{Error, Result, Tensor};

use vk::{VkCtx, VkStats};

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
    Gemm,
    Resize,
    Gru,
    Pad,
    Slice,
    Transpose,
    Copy,
    Gather,
}

impl Shader {
    /// Workgroup size declared by the shader (`local_size_x/y/z`).
    pub fn workgroup_size(self) -> [u32; 3] {
        match self {
            Self::Conv | Self::ConvTranspose | Self::Gemm => [16, 16, 1],
            Self::Gru => [256, 1, 1],
            _ => [64, 1, 1],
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
        let ctx = self.lock()?;
        Ok(ctx.device_name.clone())
    }

    /// Snapshot of upload/download/dispatch/pool counters.
    pub fn stats(&self) -> Result<VkStats> {
        Ok(self.lock()?.stats)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, VkCtx>> {
        self.ctx
            .lock()
            .map_err(|_| Error::backend("vulkan context mutex poisoned"))
    }

    fn with_ctx<R>(&self, f: impl FnOnce(&mut VkCtx) -> Result<R>) -> Result<R> {
        let mut guard = self.lock()?;
        f(&mut guard)
    }

    /// Upload host inputs, run one device op and download its first output.
    fn host_call<F>(&self, ins: &[Option<&Tensor>], f: F) -> Result<Tensor>
    where
        F: FnOnce(&mut VkCtx, &[Option<DevTensor>]) -> Result<DevTensor>,
    {
        let mut ctx = self.lock()?;
        let mut devs: Vec<Option<DevTensor>> = Vec::with_capacity(ins.len());
        for t in ins {
            match t {
                Some(t) => match ctx.upload(t) {
                    Ok(d) => devs.push(Some(d)),
                    Err(e) => {
                        release_all(&mut ctx, devs);
                        return Err(e);
                    }
                },
                None => devs.push(None),
            }
        }
        let out = f(&mut ctx, &devs);
        release_all(&mut ctx, devs);
        let out = out?;
        let res = ctx.download(&out);
        ctx.release(out);
        res
    }
}

fn release_all(ctx: &mut VkCtx, devs: Vec<Option<DevTensor>>) {
    for d in devs.into_iter().flatten() {
        ctx.release(d);
    }
}

impl DeviceExec for VulkanBackend {
    fn device_id(&self) -> u64 {
        self.lock().map(|c| c.owner).unwrap_or(0)
    }

    fn upload(&self, t: &Tensor) -> Result<DevTensor> {
        self.lock()?.upload(t)
    }

    fn download(&self, t: &DevTensor) -> Result<Tensor> {
        self.lock()?.download(t)
    }

    fn view(&self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor> {
        self.lock()?.view(t, shape)
    }

    fn release(&self, t: DevTensor) {
        if let Ok(mut ctx) = self.lock() {
            ctx.release(t);
        }
    }

    fn flush(&self) -> Result<()> {
        self.lock()?.flush()
    }

    fn conv(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_conv::conv_op(c, x, w, b, attr))
    }

    fn conv_transpose(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_conv::conv_transpose_op(c, x, w, b, attr))
    }

    fn matmul(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_net::matmul_op(c, a, b))
    }

    fn gemm(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        c: Option<&DevTensor>,
        attr: &GemmAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|ctx| ops_net::gemm_op(ctx, a, b, c, attr))
    }

    fn layer_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        attr: &LayerNormAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::layer_norm_op(c, x, scale, bias, attr))
    }

    fn softmax(&self, x: &DevTensor, axis: i64) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::softmax_op(c, x, axis))
    }

    fn instance_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        eps: f32,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::instance_norm_op(c, x, scale, bias, eps))
    }

    fn average_pool(&self, x: &DevTensor, attr: &PoolAttr) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::average_pool_op(c, x, attr))
    }

    fn gru(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        r: &DevTensor,
        b: &DevTensor,
        attr: &GruAttr,
    ) -> Result<DevGruOutput> {
        self.with_ctx(|c| ops_net::gru_op(c, x, w, r, b, attr))
    }

    fn unary(&self, op: UnaryOp, x: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::unary_op(c, op, x))
    }

    fn binary(&self, op: BinaryOp, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::binary_op(c, op, a, b))
    }

    fn reduce(
        &self,
        op: ReduceOp,
        x: &DevTensor,
        axes: &[usize],
        keepdims: bool,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::reduce_op(c, op, x, axes, keepdims))
    }

    fn resize(&self, x: &DevTensor, scales: &[f32], attr: &ResizeAttr) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::resize_op(c, x, scales, attr))
    }

    fn pad(&self, x: &DevTensor, spec: &PadSpec) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::pad_op(c, x, spec))
    }

    fn slice(&self, x: &DevTensor, spec: &SliceSpec) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::slice_op(c, x, spec))
    }

    fn transpose(&self, x: &DevTensor, perm: &[usize]) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::transpose_op(c, x, perm))
    }

    fn concat(&self, inputs: &[&DevTensor], axis: usize) -> Result<DevTensor> {
        self.with_ctx(|c| ops_join::concat_op(c, inputs, axis))
    }

    fn gather(
        &self,
        data: &DevTensor,
        indices: &[i64],
        indices_shape: &[usize],
        axis: usize,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_join::gather_op(c, data, indices, indices_shape, axis))
    }
}

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn device_exec(&self) -> Option<&dyn DeviceExec> {
        Some(self)
    }

    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, attr: &ConvAttr) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(w), b], |c, d| {
            ops_conv::conv_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(w), b], |c, d| {
            ops_conv::conv_transpose_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b)], |c, d| {
            ops_net::matmul_op(c, d[0].as_ref().unwrap(), d[1].as_ref().unwrap())
        })
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b), c], |ctx, d| {
            ops_net::gemm_op(
                ctx,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        attr: &LayerNormAttr,
    ) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(scale), Some(bias)], |c, d| {
            ops_math::layer_norm_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref().unwrap(),
                attr,
            )
        })
    }

    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::softmax_op(c, d[0].as_ref().unwrap(), axis)
        })
    }

    fn instance_norm(&self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(scale), Some(bias)], |c, d| {
            ops_math::instance_norm_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref().unwrap(),
                eps,
            )
        })
    }

    fn average_pool(&self, x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::average_pool_op(c, d[0].as_ref().unwrap(), attr)
        })
    }

    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        attr: &GruAttr,
    ) -> Result<GruOutput> {
        let mut ctx = self.lock()?;
        let mut devs = Vec::with_capacity(4);
        for t in [x, w, r, b] {
            match ctx.upload(t) {
                Ok(d) => devs.push(d),
                Err(e) => {
                    release_all(&mut ctx, devs.into_iter().map(Some).collect());
                    return Err(e);
                }
            }
        }
        let out = ops_net::gru_op(&mut ctx, &devs[0], &devs[1], &devs[2], &devs[3], attr);
        release_all(&mut ctx, devs.into_iter().map(Some).collect());
        let out = out?;
        let y = ctx.download(&out.y)?;
        let y_h = ctx.download(&out.y_h)?;
        ctx.release(out.y);
        ctx.release(out.y_h);
        Ok(GruOutput { y, y_h })
    }

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::unary_op(c, op, d[0].as_ref().unwrap())
        })
    }

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b)], |c, d| {
            ops_math::binary_op(c, op, d[0].as_ref().unwrap(), d[1].as_ref().unwrap())
        })
    }

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::reduce_op(c, op, d[0].as_ref().unwrap(), axes, keepdims)
        })
    }

    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::resize_op(c, d[0].as_ref().unwrap(), scales, attr)
        })
    }
}
