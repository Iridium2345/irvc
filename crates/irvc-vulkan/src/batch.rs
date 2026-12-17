//! Batched compute dispatch on device-resident tensors: pipelines are cached,
//! descriptors are allocated per dispatch, and all dispatches recorded between
//! two flushes are submitted as one command buffer.

use ash::vk;
use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use crate::Shader;
use crate::vk::{MAX_SETS, PUSH_WORDS, VkCtx, verr};

/// One compute dispatch to record.
pub struct Launch<'a> {
    pub shader: Shader,
    pub groups: [u32; 3],
    pub ins: [Option<&'a DevTensor>; 4],
    pub params: &'a [u32],
    pub out_shapes: &'a [Vec<usize>],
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

    fn validate_launch(&self, l: &Launch<'_>) -> Result<()> {
        if l.params.len() > PUSH_WORDS {
            return Err(Error::backend(format!(
                "dispatch params {} exceed push constant words {PUSH_WORDS}",
                l.params.len()
            )));
        }
        if l.out_shapes.is_empty() || l.out_shapes.len() > 2 {
            return Err(Error::backend("dispatch expects 1 or 2 output tensors"));
        }
        for (d, (g, limit)) in l.groups.iter().zip(self.max_groups.iter()).enumerate() {
            if *g == 0 || g > limit {
                return Err(Error::backend(format!(
                    "dispatch group count {} on dim {d} invalid (limit {limit})",
                    l.groups[d]
                )));
            }
        }
        let wg = l.shader.workgroup_size();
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
        self.validate_launch(l)?;
        let mut out_ids: Vec<(u64, vk::Buffer, Vec<usize>)> = Vec::new();
        for shape in l.out_shapes {
            let elems: usize = shape.iter().product();
            match self.new_slot(elems) {
                Ok((id, buf)) => out_ids.push((id, buf.buffer, shape.clone())),
                Err(e) => {
                    for (id, _, _) in out_ids.iter() {
                        self.drop_slot(*id);
                    }
                    return Err(e);
                }
            }
        }
        let res = self.record(l, &out_ids);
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

    fn record(&mut self, l: &Launch<'_>, out_ids: &[(u64, vk::Buffer, Vec<usize>)]) -> Result<()> {
        let pipeline = self.pipeline(l.shader)?;
        if self.sets_used >= MAX_SETS {
            self.flush()?;
        }
        self.ensure_batch()?;
        let mut handles = [self.dummy.buffer; 6];
        handles[0] = out_ids[0].1;
        if let Some(o) = out_ids.get(1) {
            handles[1] = o.1;
        }
        for (i, slot) in l.ins.iter().enumerate() {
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
        let mut params = [0u32; PUSH_WORDS];
        params[..l.params.len()].copy_from_slice(l.params);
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
                .cmd_dispatch(self.cmd, l.groups[0], l.groups[1], l.groups[2]);
        }
        self.batch_dispatches += 1;
        self.stats.dispatches += 1;
        Ok(())
    }
}
