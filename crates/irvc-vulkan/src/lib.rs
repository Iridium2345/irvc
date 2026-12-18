//! Vulkan compute backend implementing the shared [`Backend`] trait.
//!
//! Tensors are held in device memory through [`DeviceExec`] and keep their
//! residency across graph nodes; the host-facing [`Backend`] methods upload
//! their inputs and download the result for callers that use host tensors.
//!
//! The backend keeps one execution context per compute queue. Each calling
//! thread is assigned a context round-robin on first use and locks only that
//! context, so threads record and submit without serialising behind one lock.

pub mod batch;
pub mod ops_conv;
pub mod ops_data;
pub mod ops_join;
pub mod ops_math;
pub mod ops_net;
pub mod vk;

mod device_exec;
mod host_backend;

use std::cell::Cell;
use std::sync::MutexGuard;
use std::sync::atomic::{AtomicUsize, Ordering};

use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

use vk::{VkCtx, VkPool, VkStats};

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
    Cmp,
    Select,
    CumSum,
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

thread_local! {
    /// Context index of this thread per backend owner id; `usize::MAX` marks an
    /// unassigned thread.
    static THREAD_CTX: Cell<(u64, usize)> = const { Cell::new((0, usize::MAX)) };
}

/// Vulkan compute backend; creation fails explicitly when no device is usable.
pub struct VulkanBackend {
    pool: VkPool,
    next_ctx: AtomicUsize,
}

impl VulkanBackend {
    pub fn new() -> Result<Self> {
        Ok(Self {
            pool: VkPool::new()?,
            next_ctx: AtomicUsize::new(0),
        })
    }

    pub fn device_name(&self) -> Result<String> {
        Ok(self.pool.shared.device_name.clone())
    }

    /// Snapshot of upload/download/dispatch/pool counters over all contexts.
    pub fn stats(&self) -> Result<VkStats> {
        Ok(self.pool.shared.stats.snapshot())
    }

    /// Device-wide tensor identity, shared by every execution context.
    pub(crate) fn owner(&self) -> u64 {
        self.pool.shared.owner
    }

    /// Lock the execution context assigned to the calling thread.
    fn exec(&self) -> Result<MutexGuard<'_, VkCtx>> {
        let idx = self.thread_ctx_index();
        self.pool.execs[idx]
            .lock()
            .map_err(|_| Error::backend("vulkan execution context mutex poisoned"))
    }

    /// This thread's context index: assigned round-robin on first call and
    /// reused afterwards, keyed by the backend owner so several backends in one
    /// process never share an assignment.
    fn thread_ctx_index(&self) -> usize {
        let owner = self.pool.shared.owner;
        let count = self.pool.execs.len();
        THREAD_CTX.with(|cell| {
            let (seen_owner, idx) = cell.get();
            if seen_owner == owner && idx < count {
                return idx;
            }
            let idx = self.next_ctx.fetch_add(1, Ordering::Relaxed) % count;
            cell.set((owner, idx));
            idx
        })
    }

    fn with_ctx<R>(&self, f: impl FnOnce(&mut VkCtx) -> Result<R>) -> Result<R> {
        let mut guard = self.exec()?;
        f(&mut guard)
    }

    /// Upload host inputs, run one device op and download its first output.
    fn host_call<F>(&self, ins: &[Option<&Tensor>], f: F) -> Result<Tensor>
    where
        F: FnOnce(&mut VkCtx, &[Option<DevTensor>]) -> Result<DevTensor>,
    {
        let mut ctx = self.exec()?;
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
