//! Per-context handle creation: command pool, command buffer, fence and
//! descriptor pool for one compute queue.

use std::sync::Arc;

use ash::vk;

use irvc_core::Result;

use super::shared::Shared;
use super::{BATCH_INITIAL_DISPATCHES, MAX_SETS, VkCtx, verr};

fn create_desc_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(6 * MAX_SETS)];
    let dp_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&sizes)
        .max_sets(MAX_SETS);
    unsafe { device.create_descriptor_pool(&dp_info, None) }
        .map_err(|e| verr("create descriptor pool", e))
}

/// Create one execution context on `queue` of `queue_family`.
pub(super) fn create_ctx(
    shared: &Arc<Shared>,
    queue: vk::Queue,
    queue_family: u32,
) -> Result<VkCtx> {
    let device = &shared.device;
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
        .map_err(|e| verr("create command pool", e))?;
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }
        .map_err(|e| verr("allocate command buffer", e))?[0];
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| verr("create fence", e))?;
    let desc_pool = create_desc_pool(device)?;
    Ok(VkCtx {
        dev: Arc::clone(shared),
        queue,
        cmd_pool,
        cmd,
        fence,
        desc_pool,
        local_pipes: Default::default(),
        free_bufs: Vec::new(),
        pending_free: Vec::new(),
        batch_open: false,
        batch_dispatches: 0,
        sets_used: 0,
        batch_limit: BATCH_INITIAL_DISPATCHES,
        pending_reads: Vec::new(),
        pending_writes: Vec::new(),
    })
}
