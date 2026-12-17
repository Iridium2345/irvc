//! Minimal Vulkan compute context: one device, one queue, fixed 7-binding layout.

use std::collections::HashMap;
use std::ffi::CString;

use ash::vk;
use irvc_core::{Error, Result};

use crate::Shader;

/// Device buffer handle plus its persistently mapped host pointer.
#[derive(Debug, Clone, Copy)]
pub struct Buf {
    pub buffer: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
    pub mapped: *mut u8,
}

fn verr(what: &str, e: impl std::fmt::Debug) -> Error {
    Error::backend(format!("vulkan {what}: {e:?}"))
}

fn align16(n: usize) -> u64 {
    (n.max(16).div_ceil(16) * 16) as u64
}

pub struct VkCtx {
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    desc_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipelines: HashMap<Shader, vk::Pipeline>,
    free_bufs: Vec<Buf>,
    dummy: Buf,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    max_groups_x: u32,
    max_invocations: u32,
    max_storage_range: u64,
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
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_fence(self.fence, None);
            self.destroy_buf(self.dummy);
            for b in &self.free_bufs {
                self.destroy_buf(*b);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn spv(shader: Shader) -> &'static [u8] {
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
        Shader::MatMul => include_bytes!(concat!(env!("OUT_DIR"), "/matmul.spv")),
        Shader::Gemm => include_bytes!(concat!(env!("OUT_DIR"), "/gemm.spv")),
        Shader::Resize => include_bytes!(concat!(env!("OUT_DIR"), "/resize.spv")),
        Shader::Gru => include_bytes!(concat!(env!("OUT_DIR"), "/gru.spv")),
    }
}

fn pick_mem(props: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Result<u32> {
    let mut fallback: Option<u32> = None;
    for i in 0..props.memory_type_count {
        if bits & (1 << i) == 0 {
            continue;
        }
        let f = props.memory_types[i as usize].property_flags;
        if f.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            if f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                return Ok(i);
            }
            fallback.get_or_insert(i);
        }
    }
    fallback.ok_or_else(|| Error::backend("no host-visible coherent Vulkan memory type"))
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

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..7u32)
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
        let pl_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&desc_layout));
        let pipe_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| verr("create pipeline layout", e))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(7)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&sizes)
            .max_sets(1);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| verr("create descriptor pool", e))?;
        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(std::slice::from_ref(&desc_layout));
        let desc_set = unsafe { device.allocate_descriptor_sets(&set_alloc) }
            .map_err(|e| verr("allocate descriptor set", e))?[0];

        let mut ctx = Self {
            device,
            queue,
            cmd_pool,
            cmd,
            fence,
            desc_layout,
            pipe_layout,
            desc_pool,
            desc_set,
            pipelines: HashMap::new(),
            free_bufs: Vec::new(),
            dummy: Buf {
                buffer: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                size: 0,
                mapped: std::ptr::null_mut(),
            },
            mem_props,
            max_groups_x: props.limits.max_compute_work_group_count[0],
            max_invocations: props.limits.max_compute_work_group_invocations,
            max_storage_range: u64::from(props.limits.max_storage_buffer_range),
            instance,
            device_name,
            _entry: entry,
        };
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

    pub fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        let size = align16(bytes);
        let mut best: Option<usize> = None;
        for (i, b) in self.free_bufs.iter().enumerate() {
            if b.size >= size && best.is_none_or(|bi| b.size < self.free_bufs[bi].size) {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            return Ok(self.free_bufs.swap_remove(i));
        }
        self.create_buf(size)
    }

    fn pipeline(&mut self, shader: Shader) -> Result<vk::Pipeline> {
        if let Some(p) = self.pipelines.get(&shader) {
            return Ok(*p);
        }
        let bytes = spv(shader);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("spirv word is 4 bytes")))
            .collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| verr("create shader module", e))?;
        let entry = CString::new("main").expect("valid C string");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipe_layout);
        let res = unsafe {
            self.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            )
        };
        unsafe { self.device.destroy_shader_module(module, None) };
        let pipeline = res
            .map_err(|(_, e)| verr("create compute pipeline", e))?
            .into_iter()
            .next()
            .ok_or_else(|| Error::backend("compute pipeline creation returned none"))?;
        self.pipelines.insert(shader, pipeline);
        Ok(pipeline)
    }

    /// Run one compute dispatch and return output tensors as flat f32 vectors.
    pub fn dispatch(
        &mut self,
        shader: Shader,
        total_threads: u64,
        inputs: [Option<&[f32]>; 4],
        params: &[u32],
        out_lens: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let mut owned: Vec<Buf> = Vec::new();
        let res = self.dispatch_owned(&mut owned, shader, total_threads, inputs, params, out_lens);
        for b in owned {
            self.free_bufs.push(b);
        }
        res
    }

    fn dispatch_owned(
        &mut self,
        owned: &mut Vec<Buf>,
        shader: Shader,
        total_threads: u64,
        inputs: [Option<&[f32]>; 4],
        params: &[u32],
        out_lens: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        if out_lens.is_empty() || out_lens.len() > 2 {
            return Err(Error::backend("dispatch expects 1 or 2 output tensors"));
        }
        let local = u64::from(shader.local_size());
        if local > u64::from(self.max_invocations) {
            return Err(Error::backend(format!(
                "shader local size {local} exceeds device limit {}",
                self.max_invocations
            )));
        }
        let groups = total_threads.div_ceil(local);
        if groups == 0 || groups > u64::from(self.max_groups_x) {
            return Err(Error::backend(format!(
                "dispatch group count {groups} invalid (limit {})",
                self.max_groups_x
            )));
        }
        let pipeline = self.pipeline(shader)?;
        let mut out_bufs = [self.dummy; 2];
        for (i, &n) in out_lens.iter().enumerate() {
            if n == 0 {
                return Err(Error::backend("dispatch with empty output"));
            }
            let b = self.alloc(n * 4)?;
            owned.push(b);
            out_bufs[i] = b;
        }
        let mut in_handles = [self.dummy.buffer; 4];
        for (i, slot) in inputs.iter().enumerate() {
            if let Some(data) = slot {
                if data.is_empty() {
                    return Err(Error::backend("dispatch with empty input"));
                }
                let b = self.alloc(data.len() * 4)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr() as *const u8,
                        b.mapped,
                        data.len() * 4,
                    );
                }
                owned.push(b);
                in_handles[i] = b.buffer;
            }
        }
        let pbuf = self.alloc(params.len().max(1) * 4)?;
        owned.push(pbuf);
        if !params.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    params.as_ptr() as *const u8,
                    pbuf.mapped,
                    params.len() * 4,
                );
            }
        }
        let handles = [
            out_bufs[0].buffer,
            out_bufs[1].buffer,
            in_handles[0],
            in_handles[1],
            in_handles[2],
            in_handles[3],
            pbuf.buffer,
        ];
        let infos: Vec<vk::DescriptorBufferInfo> = handles
            .iter()
            .map(|&buffer| vk::DescriptorBufferInfo {
                buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0..7u32)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .buffer_info(std::slice::from_ref(&infos[i as usize]))
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        unsafe {
            self.device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| verr("reset command buffer", e))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.cmd, &begin)
                .map_err(|e| verr("begin command buffer", e))?;
            self.device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            self.device.cmd_dispatch(self.cmd, groups as u32, 1, 1);
            self.device
                .end_command_buffer(self.cmd)
                .map_err(|e| verr("end command buffer", e))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| verr("queue submit", e))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| verr("wait for fence", e))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| verr("reset fence", e))?;
        }
        let mut result = Vec::with_capacity(out_lens.len());
        for (i, &n) in out_lens.iter().enumerate() {
            let mut v = vec![0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(out_bufs[i].mapped as *const f32, v.as_mut_ptr(), n);
            }
            result.push(v);
        }
        Ok(result)
    }
}
