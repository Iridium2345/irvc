//! Backend abstraction shared by the CPU (AVX) and Vulkan compute backends.
//!
//! Heavy numeric ops are expressed on dense host [`Tensor`] values; the graph
//! executor in `irvc-graph` binds each graph to a backend implementation and
//! handles shape/metadata ops on the host. Backends with device memory also
//! implement [`device::DeviceExec`], reached through [`Backend::device_exec`],
//! so the executor can keep intermediates device-resident.

pub mod device;

pub use device::{CmpKind, DevGruOutput, DevTensor, DeviceExec};

use irvc_core::{Result, Tensor};

/// Largest tensor rank a backend addresses through per-dimension kernel
/// arguments; higher ranks stay on the host implementation.
pub const DEVICE_MAX_RANK: usize = 6;

/// Which compute backend a stage runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Vulkan,
}

impl BackendKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
        }
    }
}

/// Activation a conv kernel applies to its output while the accumulator is
/// still in registers. The graph executor records the activation of a `Conv`
/// whose sole consumer is that activation, so the consumer node then has no
/// work of its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Epilogue {
    None,
    Relu,
    LeakyRelu(f32),
}

/// Attributes of an ONNX `Conv` node (rank 3 = 1-D, rank 4 = 2-D).
#[derive(Debug, Clone, PartialEq)]
pub struct ConvAttr {
    pub kernel_shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub group: usize,
    pub epilogue: Epilogue,
}

impl ConvAttr {
    /// 1-D conv with symmetric pads (single pad value per side).
    pub fn conv1d(k: usize, stride: usize, pad: usize, dilation: usize, group: usize) -> Self {
        Self {
            kernel_shape: vec![k],
            strides: vec![stride],
            pads: vec![pad, pad],
            dilations: vec![dilation],
            group,
            epilogue: Epilogue::None,
        }
    }
}

/// Attributes of an ONNX `ConvTranspose` node.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvTransposeAttr {
    pub kernel_shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub group: usize,
    pub output_padding: Vec<usize>,
}

/// Attributes of an ONNX `Gemm` node.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmAttr {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
}

/// Attributes of an ONNX `LayerNormalization` node.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNormAttr {
    pub axis: i64,
    pub eps: f32,
}

/// Attributes of an ONNX `AveragePool` node.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolAttr {
    pub kernel_shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
}

/// Attributes of an ONNX `GRU` node.
#[derive(Debug, Clone, PartialEq)]
pub struct GruAttr {
    pub hidden_size: usize,
    pub direction: String,
    pub linear_before_reset: bool,
    pub layout: usize,
}

/// Outputs of an ONNX `GRU` node.
pub struct GruOutput {
    pub y: Tensor,
    pub y_h: Tensor,
}

/// Attributes of an ONNX `Resize` node (nearest/asymmetric subset).
#[derive(Debug, Clone, PartialEq)]
pub struct ResizeAttr {
    pub mode: String,
    pub coordinate_transformation_mode: String,
    pub nearest_mode: String,
}

/// Constant-mode `Pad` plan: output shape plus the pads of every axis in
/// source order (`pads[0..rank]` before the data, `pads[rank..2*rank]` after).
#[derive(Debug, Clone, PartialEq)]
pub struct PadSpec {
    pub out_shape: Vec<usize>,
    pub pads: Vec<i64>,
    pub fill: f32,
}

/// Resolved `Slice` plan: one `starts`/`steps` entry per output dim. `starts[d]`
/// is the source index of output coordinate 0 and `steps[d]` the signed stride
/// between consecutive output coordinates (non-sliced dims use `0` and `1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SliceSpec {
    pub out_shape: Vec<usize>,
    pub starts: Vec<i64>,
    pub steps: Vec<i64>,
}

/// Elementwise unary ops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOp {
    Neg,
    Exp,
    Sqrt,
    Erf,
    Tanh,
    Sigmoid,
    Relu,
    LeakyRelu(f32),
    Sin,
}

/// Elementwise binary ops (with ONNX broadcast).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
}

/// Reduction ops over the given axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReduceOp {
    Mean,
    Sum,
}

/// Dense numeric kernels used by graph execution.
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;

    /// Device-resident execution surface; `None` when the backend keeps every
    /// tensor in host memory (the host-tensor methods above are then the only
    /// path the graph executor uses).
    fn device_exec(&self) -> Option<&dyn DeviceExec> {
        None
    }

    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, attr: &ConvAttr) -> Result<Tensor>;

    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<Tensor>;

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor>;

    fn layer_norm(
        &self,
        x: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        attr: &LayerNormAttr,
    ) -> Result<Tensor>;

    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor>;

    fn instance_norm(&self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor>;

    fn average_pool(&self, x: &Tensor, attr: &PoolAttr) -> Result<Tensor>;

    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        attr: &GruAttr,
    ) -> Result<GruOutput>;

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor>;

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor>;

    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor>;
}
