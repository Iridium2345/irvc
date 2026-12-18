//! Dispatch validation and output-allocation entry points.

use ash::vk;

use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use super::{Dispatch, Launch};
use crate::vk::{PUSH_WORDS, VkCtx};

impl VkCtx {
    fn validate_dispatch(&self, d: &Dispatch<'_>) -> Result<()> {
        if d.params.len() > PUSH_WORDS {
            return Err(Error::backend(format!(
                "dispatch params {} exceed push constant words {PUSH_WORDS}",
                d.params.len()
            )));
        }
        for (i, (g, limit)) in d.groups.iter().zip(self.dev.max_groups.iter()).enumerate() {
            if *g == 0 || g > limit {
                return Err(Error::backend(format!(
                    "dispatch group count {} on dim {i} invalid (limit {limit})",
                    d.groups[i]
                )));
            }
        }
        let wg = d.shader.workgroup_size();
        let invocations = u64::from(wg[0]) * u64::from(wg[1]) * u64::from(wg[2]);
        if invocations > u64::from(self.dev.max_invocations) {
            return Err(Error::backend(format!(
                "shader local size {invocations} exceeds device limit {}",
                self.dev.max_invocations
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

    /// Record one compute dispatch that writes into already allocated output
    /// tensors (multi-dispatch ops such as Concat and the chained GRU chunks).
    pub fn launch_into(&mut self, outs: &[&DevTensor], d: &Dispatch<'_>) -> Result<()> {
        if outs.is_empty() || outs.len() > 2 {
            return Err(Error::backend("dispatch expects 1 or 2 output tensors"));
        }
        self.validate_dispatch(d)?;
        let mut out_bufs = Vec::with_capacity(outs.len());
        for out in outs {
            out_bufs.push(self.slot(out)?.buf.buffer);
        }
        self.record(d, &out_bufs)
    }
}
