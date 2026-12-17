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

mod device_exec;
mod host_backend;

use std::sync::Mutex;

use irvc_backend::DevTensor;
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
