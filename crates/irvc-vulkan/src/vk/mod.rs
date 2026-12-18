//! Vulkan compute context: one device, one queue, device-resident tensor
//! handles over a pooled buffer arena and batched compute dispatch.

mod buffers;
mod init;
mod io;

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;

use ash::vk;
use irvc_core::Error;

use crate::Shader;

/// Device buffer plus its persistently mapped host pointer.
#[derive(Debug, Clone, Copy)]
pub struct Buf {
    pub buffer: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
    pub mapped: *mut u8,
}

/// One device-resident tensor buffer with its reference count.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Slot {
    pub buf: Buf,
    pub elems: usize,
    pub refs: u32,
}

/// Observability counters for the residency/pooling behaviour. `uploads` counts
/// every host-to-device slot write, including the `u32` index slots uploaded by
/// `Gather`.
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

pub struct VkCtx {
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) cmd: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) desc_layout: vk::DescriptorSetLayout,
    pub(crate) pipe_layout: vk::PipelineLayout,
    pub(crate) desc_pool: vk::DescriptorPool,
    pub(crate) pipe_cache: vk::PipelineCache,
    pub(crate) pipelines: HashMap<Shader, vk::Pipeline>,
    pub(crate) free_bufs: Vec<Buf>,
    pub(crate) pending_free: Vec<Buf>,
    pub(crate) slots: HashMap<u64, Slot>,
    pub(crate) next_id: u64,
    pub(crate) owner: u64,
    pub(crate) dummy: Buf,
    pub(crate) batch_open: bool,
    pub(crate) batch_dispatches: u32,
    pub(crate) sets_used: u32,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(crate) max_groups: [u32; 3],
    pub(crate) max_invocations: u32,
    pub(crate) max_storage_range: u64,
    pub(crate) max_push: u32,
    pub stats: VkStats,
    instance: ash::Instance,
    pub device_name: String,
    _entry: ash::Entry,
}

unsafe impl Send for VkCtx {}

impl Drop for VkCtx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for p in self.pipelines.values() {
                self.device.destroy_pipeline(*p, None);
            }
            self.device.destroy_pipeline_cache(self.pipe_cache, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_fence(self.fence, None);
            self.destroy_buf(self.dummy);
            for s in self.slots.values() {
                self.destroy_buf(s.buf);
            }
            for b in &self.free_bufs {
                self.destroy_buf(*b);
            }
            for b in &self.pending_free {
                self.destroy_buf(*b);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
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
    }
}
