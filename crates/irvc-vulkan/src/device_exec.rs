//! [`DeviceExec`] implementation forwarding to the Vulkan kernel modules.

use irvc_backend::{
    BinaryOp, CmpKind, ConvAttr, ConvTransposeAttr, DevGruOutput, DevTensor, DeviceExec, GemmAttr,
    GruAttr, LayerNormAttr, PadSpec, PoolAttr, ReduceOp, ResizeAttr, SliceSpec, UnaryOp,
};
use irvc_core::{Result, Tensor};

use crate::ops_net::GruInputs;
use crate::{VulkanBackend, ops_conv, ops_data, ops_join, ops_math, ops_net};

impl DeviceExec for VulkanBackend {
    fn device_id(&self) -> u64 {
        self.owner()
    }

    fn upload(&self, t: &Tensor) -> Result<DevTensor> {
        self.exec()?.upload(t)
    }

    fn download(&self, t: &DevTensor) -> Result<Tensor> {
        self.exec()?.download(t)
    }

    fn view(&self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor> {
        self.exec()?.view(t, shape)
    }

    fn release(&self, t: DevTensor) {
        if let Ok(mut ctx) = self.exec() {
            ctx.release(t);
        }
    }

    fn flush(&self) -> Result<()> {
        self.exec()?.flush()
    }

    fn conv(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_conv::conv_op(c, x, w, b, attr))
    }

    fn conv_transpose(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_conv::conv_transpose_op(c, x, w, b, attr))
    }

    fn matmul(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_net::matmul_op(c, a, b))
    }

    fn gemm(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        c: Option<&DevTensor>,
        attr: &GemmAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|ctx| ops_net::gemm_op(ctx, a, b, c, attr))
    }

    fn layer_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        attr: &LayerNormAttr,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::layer_norm_op(c, x, scale, bias, attr))
    }

    fn softmax(&self, x: &DevTensor, axis: i64) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::softmax_op(c, x, axis))
    }

    fn instance_norm(
        &self,
        x: &DevTensor,
        scale: &DevTensor,
        bias: &DevTensor,
        eps: f32,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::instance_norm_op(c, x, scale, bias, eps))
    }

    fn average_pool(&self, x: &DevTensor, attr: &PoolAttr) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::average_pool_op(c, x, attr))
    }

    fn gru(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        r: &DevTensor,
        b: &DevTensor,
        attr: &GruAttr,
    ) -> Result<DevGruOutput> {
        self.with_ctx(|c| ops_net::gru_op(c, &GruInputs { x, w, r, b }, attr))
    }

    fn unary(&self, op: UnaryOp, x: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::unary_op(c, op, x))
    }

    fn binary(&self, op: BinaryOp, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::binary_op(c, op, a, b))
    }

    fn reduce(
        &self,
        op: ReduceOp,
        x: &DevTensor,
        axes: &[usize],
        keepdims: bool,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::reduce_op(c, op, x, axes, keepdims))
    }

    fn resize(&self, x: &DevTensor, scales: &[f32], attr: &ResizeAttr) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::resize_op(c, x, scales, attr))
    }

    fn compare(&self, op: CmpKind, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::compare_op(c, op, a, b))
    }

    fn select(&self, cond: &DevTensor, x: &DevTensor, y: &DevTensor) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::select_op(c, cond, x, y))
    }

    fn cumsum(
        &self,
        x: &DevTensor,
        axis: usize,
        exclusive: bool,
        reverse: bool,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_math::cumsum_op(c, x, axis, exclusive, reverse))
    }

    fn pad(&self, x: &DevTensor, spec: &PadSpec) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::pad_op(c, x, spec))
    }

    fn slice(&self, x: &DevTensor, spec: &SliceSpec) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::slice_op(c, x, spec))
    }

    fn transpose(&self, x: &DevTensor, perm: &[usize]) -> Result<DevTensor> {
        self.with_ctx(|c| ops_data::transpose_op(c, x, perm))
    }

    fn concat(&self, inputs: &[&DevTensor], axis: usize) -> Result<DevTensor> {
        self.with_ctx(|c| ops_join::concat_op(c, inputs, axis))
    }

    fn gather(
        &self,
        data: &DevTensor,
        indices: &[i64],
        indices_shape: &[usize],
        axis: usize,
    ) -> Result<DevTensor> {
        self.with_ctx(|c| ops_join::gather_op(c, data, indices, indices_shape, axis))
    }
}
