//! Vulkan compute device and execution contexts.
//!
//! [`Shared`] owns the device and every device-wide resource: the shared
//! pipeline cache and the tensor slot table. Each [`VkCtx`] owns one compute
//! queue plus its command buffer, fence, descriptor pool, local pipeline map
//! and its own buffer pool, so threads record and submit independently.
//! [`VkPool`] holds the shared state and one context per compute queue of the
//! chosen family.

mod buffers;
mod context;
mod init;
mod io;
mod shared;

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use ash::vk;

use irvc_core::Error;

use crate::Shader;

pub(crate) use shared::{Shared, SharedStats};

/// Device buffer plus its persistently mapped host pointer.
#[derive(Debug, Clone, Copy)]
pub struct Buf {
    pub buffer: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
    pub mapped: *mut u8,
}

/// Observability counters for the residency/pooling behaviour, summed over
/// every execution context. `uploads` counts every host-to-device slot write,
/// including the `u32` index slots uploaded by `Gather`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkStats {
    pub uploads: u64,
    pub downloads: u64,
    pub dispatches: u64,
    pub buffers_created: u64,
    pub buffer_reuses: u64,
    pub batches: u64,
    pub barriers: u64,
}

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

pub(crate) fn verr(what: &str, e: impl std::fmt::Debug) -> Error {
    Error::backend(format!("vulkan {what}: {e:?}"))
}

/// Push-constant words declared by every shader (`uint p[32]`).
pub(crate) const PUSH_WORDS: usize = 32;

/// Maximum descriptor sets a single batch may record before it is submitted.
pub(crate) const MAX_SETS: u32 = 1024;

/// Wall-clock budget for one submitted batch, in milliseconds. A batch is
/// submitted once the recorded dispatch count reaches the adapted limit, which
/// is tuned from measured batch times so no single queue submission runs long
/// enough to trip the driver watchdog (which resets the device and loses the
/// context).
pub(crate) const BATCH_BUDGET_MS: f64 = 250.0;

/// Dispatch limit a fresh context starts with, before any batch time has been
/// measured.
pub(crate) const BATCH_INITIAL_DISPATCHES: u32 = 64;

/// Floor for the adapted dispatch limit: fewer dispatches per batch would make
/// the per-batch fence wait dominate.
pub(crate) const BATCH_MIN_DISPATCHES: u32 = 8;

/// Next batch's dispatch limit, given the measured wall time of a batch that
/// recorded `limit` dispatches. Over budget halves the limit, well under
/// budget doubles it, otherwise it stays.
pub(crate) fn adapt_limit(limit: u32, ms: f64) -> u32 {
    if !ms.is_finite() || ms <= 0.0 {
        return limit;
    }
    if ms > BATCH_BUDGET_MS {
        (limit / 2).max(BATCH_MIN_DISPATCHES)
    } else if ms * 4.0 < BATCH_BUDGET_MS {
        (limit.saturating_mul(2)).min(MAX_SETS)
    } else {
        limit
    }
}

/// Upper bound on execution contexts, whatever the queue family provides.
pub(crate) const MAX_CONTEXTS: usize = 4;

/// One execution context: a dedicated queue with its own command buffer, fence
/// and descriptor pool. It records dispatches into a single batch; recording and
/// submitting hold only per-context state plus the shared locks a slot lookup
/// or a first-time pipeline build needs (slot shards, pipeline map).
pub struct VkCtx {
    pub(crate) dev: Arc<Shared>,
    pub(crate) queue: vk::Queue,
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) cmd: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) desc_pool: vk::DescriptorPool,
    pub(crate) local_pipes: HashMap<Shader, vk::Pipeline>,
    pub(crate) free_bufs: Vec<Buf>,
    pub(crate) pending_free: Vec<Buf>,
    pub(crate) batch_open: bool,
    pub(crate) batch_dispatches: u32,
    pub(crate) sets_used: u32,
    /// Dispatch count at which the open batch is submitted; adapted from
    /// measured batch times by [`adapt_limit`].
    pub(crate) batch_limit: u32,
    /// Buffers read and written by dispatches since the last barrier: a new
    /// dispatch conflicts when it reads a pending write or writes a pending
    /// read/write, and only then is a barrier recorded.
    pub(crate) pending_reads: Vec<vk::Buffer>,
    pub(crate) pending_writes: Vec<vk::Buffer>,
}

unsafe impl Send for VkCtx {}

impl Drop for VkCtx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device.queue_wait_idle(self.queue);
            self.dev
                .device
                .destroy_descriptor_pool(self.desc_pool, None);
            self.dev.device.destroy_command_pool(self.cmd_pool, None);
            self.dev.device.destroy_fence(self.fence, None);
        }
        for b in self.free_bufs.drain(..) {
            self.dev.destroy_buf(b);
        }
        for b in self.pending_free.drain(..) {
            self.dev.destroy_buf(b);
        }
    }
}

/// Device state plus one execution context per compute queue.
pub struct VkPool {
    pub(crate) shared: Arc<Shared>,
    pub(crate) execs: Vec<Mutex<VkCtx>>,
}

pub(crate) fn shader_spv(shader: Shader) -> &'static [u8] {
    match shader {
        Shader::Unary => include_bytes!(concat!(env!("OUT_DIR"), "/unary.spv")),
        Shader::Binary => include_bytes!(concat!(env!("OUT_DIR"), "/binary.spv")),
        Shader::Reduce => include_bytes!(concat!(env!("OUT_DIR"), "/reduce.spv")),
        Shader::LayerNorm => include_bytes!(concat!(env!("OUT_DIR"), "/layernorm.spv")),
        Shader::Softmax => include_bytes!(concat!(env!("OUT_DIR"), "/softmax.spv")),
        Shader::InstanceNorm => include_bytes!(concat!(env!("OUT_DIR"), "/instancenorm.spv")),
        Shader::AvgPool => include_bytes!(concat!(env!("OUT_DIR"), "/avgpool.spv")),
        Shader::Conv => include_bytes!(concat!(env!("OUT_DIR"), "/conv.spv")),
        Shader::ConvTranspose => include_bytes!(concat!(env!("OUT_DIR"), "/convtranspose.spv")),
        Shader::Gemm => include_bytes!(concat!(env!("OUT_DIR"), "/gemm.spv")),
        Shader::Resize => include_bytes!(concat!(env!("OUT_DIR"), "/resize.spv")),
        Shader::Gru => include_bytes!(concat!(env!("OUT_DIR"), "/gru.spv")),
        Shader::Pad => include_bytes!(concat!(env!("OUT_DIR"), "/pad.spv")),
        Shader::Slice => include_bytes!(concat!(env!("OUT_DIR"), "/slice.spv")),
        Shader::Transpose => include_bytes!(concat!(env!("OUT_DIR"), "/transpose.spv")),
        Shader::Copy => include_bytes!(concat!(env!("OUT_DIR"), "/copy.spv")),
        Shader::Gather => include_bytes!(concat!(env!("OUT_DIR"), "/gather.spv")),
        Shader::Cmp => include_bytes!(concat!(env!("OUT_DIR"), "/cmp.spv")),
        Shader::Select => include_bytes!(concat!(env!("OUT_DIR"), "/select.spv")),
        Shader::CumSum => include_bytes!(concat!(env!("OUT_DIR"), "/cumsum.spv")),
    }
}
