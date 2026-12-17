//! Device buffer pool, memory-type selection and tensor slot table.

use ash::vk;
use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use super::{Buf, Slot, VkCtx, verr};

fn align16(n: usize) -> u64 {
    (n.max(16).div_ceil(16) * 16) as u64
}

/// Prefer a host-visible, host-cached coherent memory type: the CPU reads
/// mapped memory for graph outputs and host-op boundaries, and uncached
/// coherent reads measure ~0.2 GB/s versus ~16 GB/s cached on the integrated
/// target GPU. Fall back to a host-visible device-local type when no cached
/// one exists.
fn pick_mem(props: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Result<u32> {
    let mut cached: Option<u32> = None;
    let mut fallback: Option<u32> = None;
    for i in 0..props.memory_type_count {
        if bits & (1 << i) == 0 {
            continue;
        }
        let f = props.memory_types[i as usize].property_flags;
        if !f.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            continue;
        }
        if f.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
            cached.get_or_insert(i);
        } else if f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            fallback.get_or_insert(i);
        }
    }
    cached
        .or(fallback)
        .ok_or_else(|| Error::backend("no host-visible coherent Vulkan memory type"))
}

impl VkCtx {
    pub(super) fn create_buf(&mut self, size: u64) -> Result<Buf> {
        if size > self.max_storage_range {
            return Err(Error::backend(format!(
                "vulkan buffer {size} exceeds max_storage_buffer_range {}",
                self.max_storage_range
            )));
        }
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| verr("create buffer", e))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = pick_mem(&self.mem_props, req.memory_type_bits)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let mem = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| verr("allocate memory", e))?;
        unsafe { self.device.bind_buffer_memory(buffer, mem, 0) }
            .map_err(|e| verr("bind buffer memory", e))?;
        let mapped = unsafe {
            self.device
                .map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| verr("map memory", e))? as *mut u8;
        self.stats.buffers_created += 1;
        Ok(Buf {
            buffer,
            mem,
            size: req.size,
            mapped,
        })
    }

    pub(super) fn destroy_buf(&self, b: Buf) {
        unsafe {
            if b.buffer != vk::Buffer::null() {
                self.device.destroy_buffer(b.buffer, None);
            }
            if b.mem != vk::DeviceMemory::null() {
                self.device.free_memory(b.mem, None);
            }
        }
    }

    /// Borrow a buffer of `bytes`, reusing a free pooled buffer when one fits.
    fn alloc_buf(&mut self, bytes: usize) -> Result<Buf> {
        let size = align16(bytes);
        let mut best: Option<usize> = None;
        for (i, b) in self.free_bufs.iter().enumerate() {
            if b.size >= size && best.is_none_or(|bi| b.size < self.free_bufs[bi].size) {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            self.stats.buffer_reuses += 1;
            return Ok(self.free_bufs.swap_remove(i));
        }
        self.create_buf(size)
    }

    pub(crate) fn slot(&self, t: &DevTensor) -> Result<Slot> {
        if t.owner != self.owner {
            return Err(Error::backend(
                "device tensor belongs to a different vulkan context",
            ));
        }
        let s = *self
            .slots
            .get(&t.id)
            .ok_or_else(|| Error::backend(format!("unknown device tensor {}", t.id)))?;
        if s.elems != t.numel() {
            return Err(Error::backend(format!(
                "device tensor {} shape {:?} has {} elems, buffer holds {}",
                t.id,
                t.shape,
                t.numel(),
                s.elems
            )));
        }
        Ok(s)
    }

    pub(crate) fn new_slot(&mut self, elems: usize) -> Result<(u64, Buf)> {
        if elems == 0 {
            return Err(Error::backend("device tensor with zero elements"));
        }
        let buf = self.alloc_buf(elems * 4)?;
        let id = self.next_id;
        self.next_id += 1;
        self.slots.insert(
            id,
            Slot {
                buf,
                elems,
                refs: 1,
            },
        );
        Ok((id, buf))
    }

    pub(crate) fn handle(&self, id: u64, shape: Vec<usize>) -> DevTensor {
        DevTensor {
            owner: self.owner,
            id,
            shape,
        }
    }
}
