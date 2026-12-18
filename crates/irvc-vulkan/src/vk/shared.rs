//! Device-wide Vulkan state shared by every execution context.
//!
//! The device, the shared pipelines and the tensor slot table are device
//! resources: handles created by one context stay valid on any other, and the
//! graph weight cache relies on that when a graph later runs on another
//! thread. Each shared table carries its own mutex (the slot table is sharded
//! to keep concurrent lookups off one lock) and no code holds two of them at
//! once. Buffer pools are per context, not shared.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use irvc_core::Result;

use crate::Shader;

use super::buffers::destroy_buf_raw;
use super::{Buf, VkStats};

/// One device-resident tensor buffer with its reference count.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Slot {
    pub buf: Buf,
    pub elems: usize,
    pub refs: u32,
}

/// Slot-table shards: ids are hashed to a shard so concurrent lookups on
/// different tensors do not serialise on one mutex.
const SLOT_SHARDS: usize = 16;

/// Device tensor id allocator plus the sharded live slot table.
pub(crate) struct SlotTable {
    next_id: AtomicU64,
    shards: Vec<Mutex<HashMap<u64, Slot>>>,
}

impl SlotTable {
    pub(super) fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            shards: (0..SLOT_SHARDS)
                .map(|_| Mutex::new(HashMap::new()))
                .collect(),
        }
    }

    fn shard(&self, id: u64) -> &Mutex<HashMap<u64, Slot>> {
        &self.shards[(id as usize) % SLOT_SHARDS]
    }

    pub(super) fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn get(&self, id: u64) -> Result<Option<Slot>> {
        let shard = self.shard(id).lock().map_err(|_| poisoned_slots())?;
        Ok(shard.get(&id).copied())
    }

    pub(super) fn insert(&self, id: u64, slot: Slot) -> Result<()> {
        let mut shard = self.shard(id).lock().map_err(|_| poisoned_slots())?;
        shard.insert(id, slot);
        Ok(())
    }

    pub(super) fn remove(&self, id: u64) -> Result<Option<Slot>> {
        let mut shard = self.shard(id).lock().map_err(|_| poisoned_slots())?;
        Ok(shard.remove(&id))
    }

    /// Add one reference to an existing slot.
    pub(super) fn add_ref(&self, id: u64) -> Result<()> {
        let mut shard = self.shard(id).lock().map_err(|_| poisoned_slots())?;
        let slot = shard
            .get_mut(&id)
            .ok_or_else(|| irvc_core::Error::backend(format!("unknown device tensor {id}")))?;
        slot.refs += 1;
        Ok(())
    }

    /// Drop one reference; returns the slot when its last reference is gone.
    pub(super) fn release_ref(&self, id: u64) -> Result<Option<Slot>> {
        let mut shard = self.shard(id).lock().map_err(|_| poisoned_slots())?;
        match shard.get_mut(&id) {
            Some(slot) if slot.refs > 1 => {
                slot.refs -= 1;
                Ok(None)
            }
            Some(_) => Ok(shard.remove(&id)),
            None => Ok(None),
        }
    }
}

fn poisoned_slots() -> irvc_core::Error {
    Shared::poisoned("slot table")
}

/// Log-free counters: every context bumps them with a relaxed atomic add.
#[derive(Default)]
pub(crate) struct SharedStats {
    pub uploads: AtomicU64,
    pub downloads: AtomicU64,
    pub dispatches: AtomicU64,
    pub buffers_created: AtomicU64,
    pub buffer_reuses: AtomicU64,
    pub batches: AtomicU64,
    pub barriers: AtomicU64,
}

impl SharedStats {
    pub(crate) fn snapshot(&self) -> VkStats {
        VkStats {
            uploads: self.uploads.load(Ordering::Relaxed),
            downloads: self.downloads.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            buffers_created: self.buffers_created.load(Ordering::Relaxed),
            buffer_reuses: self.buffer_reuses.load(Ordering::Relaxed),
            batches: self.batches.load(Ordering::Relaxed),
            barriers: self.barriers.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// The Vulkan device and every resource shared by the execution contexts.
pub(crate) struct Shared {
    pub device: ash::Device,
    pub instance: ash::Instance,
    pub device_name: String,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub max_groups: [u32; 3],
    pub max_invocations: u32,
    pub max_storage_range: u64,
    pub max_push: u32,
    pub desc_layout: vk::DescriptorSetLayout,
    pub pipe_layout: vk::PipelineLayout,
    pub pipe_cache: vk::PipelineCache,
    pub pipelines: Mutex<HashMap<Shader, vk::Pipeline>>,
    pub slots: SlotTable,
    pub dummy: Buf,
    pub owner: u64,
    pub stats: SharedStats,
    pub(super) _entry: ash::Entry,
}

/// Moving the handle pair between threads moves no memory ownership: the mapped
/// host pointers in [`Buf`] are only read or written through a slot handle or a
/// context's own buffer pool lock, so `Send` on the handle pair needs no further
/// invariant.
unsafe impl Send for Shared {}

/// The mapped host pointers in [`Buf`] are only touched through a slot handle
/// or a context's own buffer pool: slot ownership is decided in `slots`, pool
/// reuse inside one context's lock, and no two live buffers share a mapped
/// range.
unsafe impl Sync for Shared {}

impl Shared {
    pub(crate) fn poisoned(what: &str) -> irvc_core::Error {
        irvc_core::Error::backend(format!("vulkan {what} mutex poisoned"))
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            let pipelines = self
                .pipelines
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner());
            for p in pipelines.values() {
                self.device.destroy_pipeline(*p, None);
            }
            self.device.destroy_pipeline_cache(self.pipe_cache, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            destroy_buf_raw(&self.device, self.dummy);
            for shard in self.slots.shards.iter_mut() {
                let shard = shard.get_mut().unwrap_or_else(|poison| poison.into_inner());
                for s in shard.values() {
                    destroy_buf_raw(&self.device, s.buf);
                }
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
