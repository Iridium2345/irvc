//! Device-resident execution surface for backends with device memory.
//!
//! A [`DevTensor`] names a tensor stored in a backend's device memory. Handles
//! are owned by the backend that created them and carry a reference count:
//! every handle returned by [`DeviceExec`] owns one reference, `release` drops
//! that reference, and the buffer returns to the backend's pool at zero.
//! Ops borrow their inputs and return new owning handles.

use irvc_core::{Result, Tensor};

use crate::{
    BinaryOp, ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, LayerNormAttr, PoolAttr, ReduceOp,
    ResizeAttr, UnaryOp,
};

/// Handle to a tensor resident in a backend's device memory.
///
/// `owner` identifies the device context; a handle is rejected by any other
/// context. `shape` is the logical tensor shape in elements.
#[derive(Debug, PartialEq, Eq)]
pub struct DevTensor {
    pub owner: u64,
    pub id: u64,
    pub shape: Vec<usize>,
}

impl DevTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Outputs of a device-resident GRU node.
pub struct DevGruOutput {
    pub y: DevTensor,
    pub y_h: DevTensor,
}

/// Backend surface for tensors that stay in device memory across ops.
pub trait DeviceExec: Send + Sync {
    /// Stable identifier of this device context.
    fn device_id(&self) -> u64;

    /// Copy a host tensor into a new device buffer (one owning reference).
    fn upload(&self, t: &Tensor) -> Result<DevTensor>;
    /// Copy a device tensor back to host memory.
    fn download(&self, t: &DevTensor) -> Result<Tensor>;
    /// New owning handle for the same buffer under a different shape; the
    /// element count must match.
    fn view(&self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor>;
    /// Drop one owning reference; the buffer returns to the pool at zero.
    fn release(&self, t: DevTensor);
    /// Wait for recorded dispatches to complete.
    fn flush(&self) -> Result<()>;

    fn conv(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvAttr,
    ) -> Result<DevTensor>;

    fn conv_transpose(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<DevTensor>;

    fn matmul(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor>;

    fn gemm(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        c: Option<&DevTensor>,
        attr: &GemmAttr,
    ) -> Result<DevTensor>;

    fn layer_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        attr: &LayerNormAttr,
    ) -> Result<DevTensor>;

    fn softmax(&self, x: &DevTensor, axis: i64) -> Result<DevTensor>;

    fn instance_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        eps: f32,
    ) -> Result<DevTensor>;

    fn average_pool(&self, x: &DevTensor, attr: &PoolAttr) -> Result<DevTensor>;

    fn gru(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        r: &DevTensor,
        b: &DevTensor,
        attr: &GruAttr,
    ) -> Result<DevGruOutput>;

    fn unary(&self, op: UnaryOp, x: &DevTensor) -> Result<DevTensor>;

    fn binary(&self, op: BinaryOp, a: &DevTensor, b: &DevTensor) -> Result<DevTensor>;

    fn reduce(
        &self,
        op: ReduceOp,
        x: &DevTensor,
        axes: &[usize],
        keepdims: bool,
    ) -> Result<DevTensor>;

    fn resize(&self, x: &DevTensor, scales: &[f32], attr: &ResizeAttr) -> Result<DevTensor>;
}
