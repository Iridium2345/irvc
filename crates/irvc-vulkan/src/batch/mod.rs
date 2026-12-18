//! Batched compute dispatch on device-resident tensors: pipelines are cached,
//! descriptors are allocated per dispatch, and all dispatches recorded between
//! two flushes are submitted as one command buffer.

mod launch;
mod pipeline;
mod record;

#[cfg(test)]
mod limit_tests;

use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use crate::Shader;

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
