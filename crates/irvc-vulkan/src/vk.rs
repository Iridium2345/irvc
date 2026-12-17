//! Vulkan compute context: one device, one queue, device-resident tensor
//! handles over a pooled buffer arena and batched compute dispatch.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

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

fn align16(n: usize) -> u64 {
    (n.max(16).div_ceil(16) * 16) as u64
}

/// Push-constant words declared by every shader (`uint p[32]`).
pub(crate) const PUSH_WORDS: usize = 32;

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
    pub fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| Error::backend(format!("vulkan loader unavailable: {e}")))?;
        let app = CString::new("irvc-vulkan").expect("valid C string");
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(&app)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| verr("create instance", e))?;

        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| verr("enumerate physical devices", e))?;
        let mut picked = None;
        for pd in physicals {
            let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            if let Some((idx, _)) = qf
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                picked = Some((pd, idx as u32));
                break;
            }
        }
        let (physical, qf) = picked.ok_or_else(|| {
            unsafe { instance.destroy_instance(None) };
            Error::backend("no Vulkan physical device with a compute queue")
        })?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let device_name = props
            .device_name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8 as char)
            .collect::<String>();
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };

        let priorities = [1.0f32];
        let q_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf)
            .queue_priorities(&priorities);
        let dev_info =
            vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&q_info));
        let device = unsafe { instance.create_device(physical, &dev_info, None) }
            .map_err(|e| verr("create device", e))?;
        let queue = unsafe { device.get_device_queue(qf, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qf)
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

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..6u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let desc_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| verr("create descriptor set layout", e))?;
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size((PUSH_WORDS * 4) as u32);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&desc_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipe_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| verr("create pipeline layout", e))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(6 * MAX_SETS)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&sizes)
            .max_sets(MAX_SETS);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| verr("create descriptor pool", e))?;
        let pipe_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .map_err(|e| verr("create pipeline cache", e))?;

        let mut ctx = Self {
            device,
            queue,
            cmd_pool,
            cmd,
            fence,
            desc_layout,
            pipe_layout,
            desc_pool,
            pipe_cache,
            pipelines: HashMap::new(),
            free_bufs: Vec::new(),
            pending_free: Vec::new(),
            slots: HashMap::new(),
            next_id: 1,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            dummy: Buf {
                buffer: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                size: 0,
                mapped: std::ptr::null_mut(),
            },
            batch_open: false,
            batch_dispatches: 0,
            sets_used: 0,
            mem_props,
            max_groups: props.limits.max_compute_work_group_count,
            max_invocations: props.limits.max_compute_work_group_invocations,
            max_storage_range: u64::from(props.limits.max_storage_buffer_range),
            max_push: props.limits.max_push_constants_size,
            stats: VkStats::default(),
            instance,
            device_name,
            _entry: entry,
        };
        if ctx.max_push < (PUSH_WORDS * 4) as u32 {
            return Err(Error::backend(format!(
                "vulkan maxPushConstantsSize {} < required {}",
                ctx.max_push,
                PUSH_WORDS * 4
            )));
        }
        ctx.dummy = ctx.create_buf(16)?;
        Ok(ctx)
    }

    fn create_buf(&mut self, size: u64) -> Result<Buf> {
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

    fn destroy_buf(&self, b: Buf) {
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

    pub fn upload(&mut self, t: &Tensor) -> Result<DevTensor> {
        let data = t.as_f32()?;
        let (id, buf) = self.new_slot(data.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, buf.mapped, data.len() * 4);
        }
        self.stats.uploads += 1;
        Ok(self.handle(id, t.shape.clone()))
    }

    /// Upload `words` into a device slot, one `u32` word per slot element.
    ///
    /// Invariant: a word slot holds raw integers, never floats, so it may only
    /// be bound to a shader's integer-index binding; `download` on such a slot
    /// would reinterpret words as `f32`. Gather indices use this slot and their
    /// handle is released right after the dispatch is recorded.
    pub(crate) fn upload_words(&mut self, words: &[u32]) -> Result<DevTensor> {
        let (id, buf) = self.new_slot(words.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, buf.mapped, words.len() * 4);
        }
        self.stats.uploads += 1;
        Ok(self.handle(id, vec![words.len()]))
    }

    /// Copy a device tensor to host memory. Flushes the open batch first so the
    /// buffer holds the results of all recorded dispatches.
    pub fn download(&mut self, t: &DevTensor) -> Result<Tensor> {
        let s = self.slot(t)?;
        self.flush()?;
        let mut v = vec![0f32; s.elems];
        unsafe {
            std::ptr::copy_nonoverlapping(s.buf.mapped as *const f32, v.as_mut_ptr(), s.elems);
        }
        self.stats.downloads += 1;
        Tensor::new_f32(t.shape.clone(), v)
    }

    /// New owning handle for the same buffer under `shape` (no data copy).
    pub fn view(&mut self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor> {
        let elems: usize = shape.iter().product();
        let s = self.slot(t)?;
        if elems != s.elems {
            return Err(Error::backend(format!(
                "view shape {shape:?} has {elems} elems, tensor {} has {}",
                t.id, s.elems
            )));
        }
        let slot = self.slots.get_mut(&t.id).expect("slot checked");
        slot.refs += 1;
        Ok(self.handle(t.id, shape))
    }

    /// Remove a slot unconditionally (rollback of a partially created launch).
    pub(crate) fn drop_slot(&mut self, id: u64) {
        if let Some(slot) = self.slots.remove(&id) {
            if self.batch_open {
                self.pending_free.push(slot.buf);
            } else {
                self.free_bufs.push(slot.buf);
            }
        }
    }

    /// Drop one owning reference; the buffer returns to the pool at zero.
    pub fn release(&mut self, t: DevTensor) {
        if t.owner != self.owner {
            return;
        }
        let Some(slot) = self.slots.get_mut(&t.id) else {
            return;
        };
        if slot.refs > 1 {
            slot.refs -= 1;
            return;
        }
        let slot = self.slots.remove(&t.id).expect("slot present");
        if self.batch_open {
            self.pending_free.push(slot.buf);
        } else {
            self.free_bufs.push(slot.buf);
        }
    }
}

/// Maximum descriptor sets a single batch may record before it is submitted.
pub(crate) const MAX_SETS: u32 = 64;
