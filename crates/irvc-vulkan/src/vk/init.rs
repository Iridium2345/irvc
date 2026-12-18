//! Device bring-up: loader/instance/device selection and context creation.
//!
//! The compute queue family with the most queues is chosen so every execution
//! context submits on its own queue; the queue count is capped by
//! [`MAX_CONTEXTS`].

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use ash::vk;

use irvc_core::{Error, Result};

use super::buffers::alloc_buf_raw;
use super::context::create_ctx;
use super::shared::{Shared, SharedStats, SlotTable};
use super::{Buf, MAX_CONTEXTS, NEXT_OWNER, PUSH_WORDS, VkPool, verr};

struct DeviceProps {
    device_name: String,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
}

/// Compute queue family and the queues created from it.
struct ComputeFamily {
    physical: vk::PhysicalDevice,
    index: u32,
    queues: u32,
}

impl ComputeFamily {
    /// Execution contexts created on this family: one per queue, capped.
    fn ctx_count(&self) -> usize {
        (self.queues as usize).clamp(1, MAX_CONTEXTS)
    }
}

/// Everything needed to assemble the shared device state.
struct PoolParts {
    entry: ash::Entry,
    instance: ash::Instance,
    device_name: String,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    device: ash::Device,
    dummy: Buf,
    desc_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipe_cache: vk::PipelineCache,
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

/// Pick the compute queue family with the most queues on the first physical
/// device that has one.
fn pick_device(instance: &ash::Instance) -> Result<ComputeFamily> {
    let physicals = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| verr("enumerate physical devices", e))?;
    for pd in physicals {
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let best = qf
            .iter()
            .enumerate()
            .filter(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .max_by_key(|(_, q)| q.queue_count);
        if let Some((idx, q)) = best {
            return Ok(ComputeFamily {
                physical: pd,
                index: idx as u32,
                queues: q.queue_count,
            });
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

/// Create the logical device with one queue per execution context.
fn create_device(instance: &ash::Instance, fam: &ComputeFamily) -> Result<ash::Device> {
    let priorities = vec![1.0f32; fam.ctx_count()];
    let q_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(fam.index)
        .queue_priorities(&priorities);
    let dev_info =
        vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&q_info));
    unsafe { instance.create_device(fam.physical, &dev_info, None) }
        .map_err(|e| verr("create device", e))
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

fn create_pipeline_cache(device: &ash::Device) -> Result<vk::PipelineCache> {
    unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
        .map_err(|e| verr("create pipeline cache", e))
}

fn assemble(p: PoolParts) -> Shared {
    Shared {
        device: p.device,
        instance: p.instance,
        device_name: p.device_name,
        mem_props: p.mem_props,
        max_groups: p.limits.max_compute_work_group_count,
        max_invocations: p.limits.max_compute_work_group_invocations,
        max_storage_range: u64::from(p.limits.max_storage_buffer_range),
        max_push: p.limits.max_push_constants_size,
        desc_layout: p.desc_layout,
        pipe_layout: p.pipe_layout,
        pipe_cache: p.pipe_cache,
        pipelines: Mutex::new(HashMap::new()),
        slots: SlotTable::new(),
        dummy: p.dummy,
        owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
        stats: SharedStats::default(),
        _entry: p.entry,
    }
}

impl VkPool {
    pub fn new() -> Result<Self> {
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;
        let fam = pick_device(&instance)?;
        let props = query_props(&instance, fam.physical);
        let device = create_device(&instance, &fam)?;
        let (desc_layout, pipe_layout) = create_descriptor_layout(&device)?;
        let pipe_cache = create_pipeline_cache(&device)?;
        let dummy = alloc_buf_raw(&device, &props.mem_props, 16)?;
        let shared = Arc::new(assemble(PoolParts {
            entry,
            instance,
            device_name: props.device_name,
            mem_props: props.mem_props,
            limits: props.limits,
            device,
            dummy,
            desc_layout,
            pipe_layout,
            pipe_cache,
        }));
        if shared.max_push < (PUSH_WORDS * 4) as u32 {
            return Err(Error::backend(format!(
                "vulkan maxPushConstantsSize {} < required {}",
                shared.max_push,
                PUSH_WORDS * 4
            )));
        }
        let count = fam.ctx_count();
        let mut execs = Vec::with_capacity(count);
        for i in 0..count as u32 {
            let queue = unsafe { shared.device.get_device_queue(fam.index, i) };
            execs.push(Mutex::new(create_ctx(&shared, queue, fam.index)?));
        }
        Ok(Self { shared, execs })
    }
}
