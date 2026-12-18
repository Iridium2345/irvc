//! Pipeline cache, command-buffer batching and fence submission.

use ash::vk;

use irvc_core::{Error, Result};

use crate::Shader;
use crate::vk::{Shared, SharedStats, VkCtx, verr};

impl VkCtx {
    /// Pipeline for `shader`, resolved once per context: the dispatch hot path
    /// reads the context's own map and never touches the shared device map.
    pub(super) fn pipeline(&mut self, shader: Shader) -> Result<vk::Pipeline> {
        if let Some(p) = self.local_pipes.get(&shader) {
            return Ok(*p);
        }
        let pipeline = self.shared_pipeline(shader)?;
        self.local_pipes.insert(shader, pipeline);
        Ok(pipeline)
    }

    /// Shared device pipeline for `shader`, built on first use.
    ///
    /// The shared map's mutex is held across the build: Vulkan requires host
    /// access to the `vk::PipelineCache` to be externally synchronized, so two
    /// contexts may not create pipelines on it concurrently. Builds happen
    /// once per shader per device; the dispatch path reads `local_pipes` and
    /// never takes this lock.
    fn shared_pipeline(&self, shader: Shader) -> Result<vk::Pipeline> {
        let mut cached = self
            .dev
            .pipelines
            .lock()
            .map_err(|_| Shared::poisoned("pipeline cache"))?;
        if let Some(p) = cached.get(&shader) {
            return Ok(*p);
        }
        let built = self.build_pipeline(shader)?;
        cached.insert(shader, built);
        Ok(built)
    }

    fn build_pipeline(&self, shader: Shader) -> Result<vk::Pipeline> {
        let bytes = crate::vk::shader_spv(shader);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("spirv word is 4 bytes")))
            .collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { self.dev.device.create_shader_module(&mod_info, None) }
            .map_err(|e| verr("create shader module", e))?;
        let entry = std::ffi::CString::new("main").expect("valid C string");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.dev.pipe_layout);
        let res = unsafe {
            self.dev.device.create_compute_pipelines(
                self.dev.pipe_cache,
                std::slice::from_ref(&info),
                None,
            )
        };
        unsafe { self.dev.device.destroy_shader_module(module, None) };
        res.map_err(|(_, e)| verr("create compute pipeline", e))?
            .into_iter()
            .next()
            .ok_or_else(|| Error::backend("compute pipeline creation returned none"))
    }

    pub(super) fn ensure_batch(&mut self) -> Result<()> {
        if self.batch_open {
            return Ok(());
        }
        unsafe {
            self.dev
                .device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| verr("reset command buffer", e))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.dev
                .device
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
        let started = std::time::Instant::now();
        unsafe {
            self.dev
                .device
                .end_command_buffer(self.cmd)
                .map_err(|e| verr("end command buffer", e))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            self.dev
                .device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| verr("queue submit", e))?;
            self.dev
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| verr("wait for fence", e))?;
            self.dev
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| verr("reset fence", e))?;
            self.dev
                .device
                .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| verr("reset descriptor pool", e))?;
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        self.batch_open = false;
        self.batch_dispatches = 0;
        self.sets_used = 0;
        self.pending_reads.clear();
        self.pending_writes.clear();
        self.batch_limit = crate::vk::adapt_limit(self.batch_limit, ms);
        SharedStats::bump(&self.dev.stats.batches);
        self.recycle_pending();
        Ok(())
    }

    /// Move buffers released during the batch back into this context's pool.
    /// The fence waited above proves no submission still references them.
    fn recycle_pending(&mut self) {
        self.free_bufs.append(&mut self.pending_free);
    }

    pub(super) fn next_desc_set(&mut self) -> Result<vk::DescriptorSet> {
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(std::slice::from_ref(&self.dev.desc_layout));
        let sets = unsafe { self.dev.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| verr("allocate descriptor set", e))?;
        self.sets_used += 1;
        Ok(sets[0])
    }
}
