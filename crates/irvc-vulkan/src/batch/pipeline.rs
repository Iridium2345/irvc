//! Pipeline cache, command-buffer batching and fence submission.

use ash::vk;

use irvc_core::{Error, Result};

use crate::Shader;
use crate::vk::{VkCtx, verr};

impl VkCtx {
    pub(super) fn pipeline(&mut self, shader: Shader) -> Result<vk::Pipeline> {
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

    pub(super) fn ensure_batch(&mut self) -> Result<()> {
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

    pub(super) fn next_desc_set(&mut self) -> Result<vk::DescriptorSet> {
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(std::slice::from_ref(&self.desc_layout));
        let sets = unsafe { self.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| verr("allocate descriptor set", e))?;
        self.sets_used += 1;
        Ok(sets[0])
    }
}
