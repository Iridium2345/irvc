//! Batched compute dispatch on device-resident tensors: pipelines are cached,
//! descriptors are allocated per dispatch, and all dispatches recorded between
//! two flushes are submitted as one command buffer.

use ash::vk;
use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use crate::Shader;
use crate::vk::{MAX_SETS, PUSH_WORDS, VkCtx, verr};

/// One compute dispatch expressed independently of its output buffer.
pub struct Dispatch<'a> {
    pub shader: Shader,
    pub groups: [u32; 3],
    pub ins: [Option<&'a DevTensor>; 4],
    pub params: &'a [u32],
}

/// One compute dispatch that allocates its output tensors.
pub struct Launch<'a> {
    pub shader: Shader,
    pub groups: [u32; 3],
    pub ins: [Option<&'a DevTensor>; 4],
    pub params: &'a [u32],
    pub out_shapes: &'a [Vec<usize>],
}

/// Grid covering `total` invocations of a 64-wide shader.
pub(crate) fn grid1(total: usize) -> Result<[u32; 3]> {
    if total == 0 {
        return Err(Error::shape("dispatch with zero elements"));
    }
    let groups = u32::try_from(total.div_ceil(64)).map_err(|_| Error::shape("grid overflow"))?;
    Ok([groups, 1, 1])
}

/// The single output of a dispatch whose shape is known to be one tensor.
pub(crate) fn one(mut outs: Vec<DevTensor>) -> Result<DevTensor> {
    outs.pop()
        .ok_or_else(|| Error::backend("vulkan dispatch returned no output"))
}

impl VkCtx {
    fn pipeline(&mut self, shader: Shader) -> Result<vk::Pipeline> {
        if let Some(p) = self.pipelines.get(&shader) {
            return Ok(*p);
        }
        let bytes = crate::vk::shader_spv(shader);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("spirv word is 4 bytes")))
            .collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| verr("create shader module", e))?;
        let entry = std::ffi::CString::new("main").expect("valid C string");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipe_layout);
        let res = unsafe {
            self.device
                .create_compute_pipelines(self.pipe_cache, std::slice::from_ref(&info), None)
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

    fn ensure_batch(&mut self) -> Result<()> {
        if self.batch_open {
            return Ok(());
        }
        unsafe {
            self.device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| verr("reset command buffer", e))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.cmd, &begin)
                .map_err(|e| verr("begin command buffer", e))?;
        }
        self.batch_open = true;
        Ok(())
    }

    /// Submit every recorded dispatch and wait for completion. Released
    /// buffers become reusable and the descriptor pool is reset.
    pub fn flush(&mut self) -> Result<()> {
        if !self.batch_open {
            return Ok(());
        }
        unsafe {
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
            self.device
                .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| verr("reset descriptor pool", e))?;
        }
        self.batch_open = false;
        self.batch_dispatches = 0;
        self.sets_used = 0;
        self.stats.batches += 1;
        for b in self.pending_free.drain(..) {
            self.free_bufs.push(b);
        }
        Ok(())
    }

    fn next_desc_set(&mut self) -> Result<vk::DescriptorSet> {
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(std::slice::from_ref(&self.desc_layout));
        let sets = unsafe { self.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| verr("allocate descriptor set", e))?;
        self.sets_used += 1;
        Ok(sets[0])
    }

    fn validate_dispatch(&self, d: &Dispatch<'_>) -> Result<()> {
        if d.params.len() > PUSH_WORDS {
            return Err(Error::backend(format!(
                "dispatch params {} exceed push constant words {PUSH_WORDS}",
                d.params.len()
            )));
        }
        for (i, (g, limit)) in d.groups.iter().zip(self.max_groups.iter()).enumerate() {
            if *g == 0 || g > limit {
                return Err(Error::backend(format!(
                    "dispatch group count {} on dim {i} invalid (limit {limit})",
                    d.groups[i]
                )));
            }
        }
        let wg = d.shader.workgroup_size();
        let invocations = u64::from(wg[0]) * u64::from(wg[1]) * u64::from(wg[2]);
        if invocations > u64::from(self.max_invocations) {
            return Err(Error::backend(format!(
                "shader local size {invocations} exceeds device limit {}",
                self.max_invocations
            )));
        }
        Ok(())
    }

    /// Record one compute dispatch, allocating its output tensors from the
    /// buffer pool. Output handles own one reference each.
    pub fn launch(&mut self, l: &Launch<'_>) -> Result<Vec<DevTensor>> {
        if l.out_shapes.is_empty() || l.out_shapes.len() > 2 {
            return Err(Error::backend("dispatch expects 1 or 2 output tensors"));
        }
        self.validate_dispatch(&Dispatch {
            shader: l.shader,
            groups: l.groups,
            ins: l.ins,
            params: l.params,
        })?;
        let mut out_ids: Vec<(u64, vk::Buffer, Vec<usize>)> = Vec::new();
        let mut out_bufs: Vec<vk::Buffer> = Vec::with_capacity(l.out_shapes.len());
        for shape in l.out_shapes {
            let elems: usize = shape.iter().product();
            match self.new_slot(elems) {
                Ok((id, buf)) => {
                    out_ids.push((id, buf.buffer, shape.clone()));
                    out_bufs.push(buf.buffer);
                }
                Err(e) => {
                    for (id, _, _) in out_ids.iter() {
                        self.drop_slot(*id);
                    }
                    return Err(e);
                }
            }
        }
        let res = self.record(
            &Dispatch {
                shader: l.shader,
                groups: l.groups,
                ins: l.ins,
                params: l.params,
            },
            &out_bufs,
        );
        if let Err(e) = res {
            for (id, _, _) in out_ids.iter() {
                self.drop_slot(*id);
            }
            return Err(e);
        }
        Ok(out_ids
            .into_iter()
            .map(|(id, _, sh)| self.handle(id, sh))
            .collect())
    }

    /// Record one compute dispatch that writes into an already allocated output
    /// tensor (multi-dispatch ops such as Concat).
    pub fn launch_into(&mut self, out: &DevTensor, d: &Dispatch<'_>) -> Result<()> {
        self.validate_dispatch(d)?;
        let buf = self.slot(out)?.buf.buffer;
        self.record(d, &[buf])
    }

    fn record(&mut self, d: &Dispatch<'_>, out_bufs: &[vk::Buffer]) -> Result<()> {
        let pipeline = self.pipeline(d.shader)?;
        if self.sets_used >= MAX_SETS {
            self.flush()?;
        }
        self.ensure_batch()?;
        let set = self.write_descriptors(d, out_bufs)?;
        self.bind_and_dispatch(pipeline, set, d);
        self.batch_dispatches += 1;
        self.stats.dispatches += 1;
        Ok(())
    }

    /// Bind the output and input buffers to a fresh descriptor set.
    fn write_descriptors(
        &mut self,
        d: &Dispatch<'_>,
        out_bufs: &[vk::Buffer],
    ) -> Result<vk::DescriptorSet> {
        let mut handles = [self.dummy.buffer; 6];
        handles[0] = out_bufs[0];
        if let Some(o) = out_bufs.get(1) {
            handles[1] = *o;
        }
        for (i, slot) in d.ins.iter().enumerate() {
            if let Some(t) = slot {
                handles[2 + i] = self.slot(t)?.buf.buffer;
            }
        }
        let set = self.next_desc_set()?;
        let infos: Vec<vk::DescriptorBufferInfo> = handles
            .iter()
            .map(|&buffer| vk::DescriptorBufferInfo {
                buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0..6u32)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .buffer_info(std::slice::from_ref(&infos[i as usize]))
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Insert the inter-dispatch barrier, bind pipeline and descriptor set,
    /// push the parameters and record the dispatch.
    fn bind_and_dispatch(
        &mut self,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        d: &Dispatch<'_>,
    ) {
        let mut params = [0u32; PUSH_WORDS];
        params[..d.params.len()].copy_from_slice(d.params);
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 4) };
        unsafe {
            if self.batch_dispatches > 0 {
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&mb),
                    &[],
                    &[],
                );
                self.stats.barriers += 1;
            }
            self.device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[set],
                &[],
            );
            self.device.cmd_push_constants(
                self.cmd,
                self.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            self.device
                .cmd_dispatch(self.cmd, d.groups[0], d.groups[1], d.groups[2]);
        }
    }
}
