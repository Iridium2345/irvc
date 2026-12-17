//! Context construction: loader/instance/device selection and handle creation.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::Ordering;

use ash::vk;

use irvc_core::{Error, Result};

use super::{Buf, MAX_SETS, NEXT_OWNER, PUSH_WORDS, VkCtx, VkStats, verr};

struct DeviceProps {
    device_name: String,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
}

struct DeviceHandles {
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

struct LayoutHandles {
    desc_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    pipe_cache: vk::PipelineCache,
}

struct CtxParts {
    entry: ash::Entry,
    instance: ash::Instance,
    device_name: String,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    handles: DeviceHandles,
    layouts: LayoutHandles,
}

fn load_entry() -> Result<ash::Entry> {
    unsafe { ash::Entry::load() }
        .map_err(|e| Error::backend(format!("vulkan loader unavailable: {e}")))
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    let app = CString::new("irvc-vulkan").expect("valid C string");
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app)
        .application_version(vk::make_api_version(0, 1, 0, 0))
        .engine_name(&app)
        .engine_version(vk::make_api_version(0, 1, 0, 0))
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    unsafe { entry.create_instance(&inst_info, None) }.map_err(|e| verr("create instance", e))
}

fn pick_device(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32)> {
    let physicals = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| verr("enumerate physical devices", e))?;
    for pd in physicals {
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        if let Some((idx, _)) = qf
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        {
            return Ok((pd, idx as u32));
        }
    }
    unsafe { instance.destroy_instance(None) };
    Err(Error::backend(
        "no Vulkan physical device with a compute queue",
    ))
}

fn query_props(instance: &ash::Instance, physical: vk::PhysicalDevice) -> DeviceProps {
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let device_name = props
        .device_name
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8 as char)
        .collect::<String>();
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
    DeviceProps {
        device_name,
        mem_props,
        limits: props.limits,
    }
}

fn create_device_handles(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    qf: u32,
) -> Result<DeviceHandles> {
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
    Ok(DeviceHandles {
        device,
        queue,
        cmd_pool,
        cmd,
        fence,
    })
}

fn create_descriptor_layout(
    device: &ash::Device,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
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
    Ok((desc_layout, pipe_layout))
}

fn create_pools(device: &ash::Device) -> Result<(vk::DescriptorPool, vk::PipelineCache)> {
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
    Ok((desc_pool, pipe_cache))
}

fn assemble(p: CtxParts) -> VkCtx {
    VkCtx {
        device: p.handles.device,
        queue: p.handles.queue,
        cmd_pool: p.handles.cmd_pool,
        cmd: p.handles.cmd,
        fence: p.handles.fence,
        desc_layout: p.layouts.desc_layout,
        pipe_layout: p.layouts.pipe_layout,
        desc_pool: p.layouts.desc_pool,
        pipe_cache: p.layouts.pipe_cache,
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
        mem_props: p.mem_props,
        max_groups: p.limits.max_compute_work_group_count,
        max_invocations: p.limits.max_compute_work_group_invocations,
        max_storage_range: u64::from(p.limits.max_storage_buffer_range),
        max_push: p.limits.max_push_constants_size,
        stats: VkStats::default(),
        instance: p.instance,
        device_name: p.device_name,
        _entry: p.entry,
    }
}

impl VkCtx {
    pub fn new() -> Result<Self> {
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;
        let (physical, qf) = pick_device(&instance)?;
        let props = query_props(&instance, physical);
        let handles = create_device_handles(&instance, physical, qf)?;
        let (desc_layout, pipe_layout) = create_descriptor_layout(&handles.device)?;
        let (desc_pool, pipe_cache) = create_pools(&handles.device)?;
        let parts = CtxParts {
            entry,
            instance,
            device_name: props.device_name,
            mem_props: props.mem_props,
            limits: props.limits,
            handles,
            layouts: LayoutHandles {
                desc_layout,
                pipe_layout,
                desc_pool,
                pipe_cache,
            },
        };
        let mut ctx = assemble(parts);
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
}
