//! Command-buffer recording of one dispatch: descriptors, push constants and barriers.

use ash::vk;

use irvc_core::Result;

use super::Dispatch;
use crate::vk::{MAX_SETS, PUSH_WORDS, SharedStats, VkCtx};

impl VkCtx {
    pub(super) fn record(&mut self, d: &Dispatch<'_>, out_bufs: &[vk::Buffer]) -> Result<()> {
        let pipeline = self.pipeline(d.shader)?;
        if self.sets_used >= MAX_SETS || self.batch_dispatches >= self.batch_limit {
            self.flush()?;
        }
        self.ensure_batch()?;
        let set = self.write_descriptors(d, out_bufs)?;
        self.bind_and_dispatch(pipeline, set, d);
        self.batch_dispatches += 1;
        SharedStats::bump(&self.dev.stats.dispatches);
        Ok(())
    }

    /// Bind the output and input buffers to a fresh descriptor set.
    fn write_descriptors(
        &mut self,
        d: &Dispatch<'_>,
        out_bufs: &[vk::Buffer],
    ) -> Result<vk::DescriptorSet> {
        let mut handles = [self.dev.dummy.buffer; 6];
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
        unsafe { self.dev.device.update_descriptor_sets(&writes, &[]) };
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
                self.dev.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&mb),
                    &[],
                    &[],
                );
                SharedStats::bump(&self.dev.stats.barriers);
            }
            self.dev
                .device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.dev.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.dev.pipe_layout,
                0,
                &[set],
                &[],
            );
            self.dev.device.cmd_push_constants(
                self.cmd,
                self.dev.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            self.dev
                .device
                .cmd_dispatch(self.cmd, d.groups[0], d.groups[1], d.groups[2]);
        }
    }
}
