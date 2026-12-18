//! Host-facing [`Backend`] implementation: upload inputs, dispatch, download output.

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DeviceExec, GemmAttr, GruAttr,
    GruOutput, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};

use crate::ops_net::GruInputs;
use crate::{VulkanBackend, ops_conv, ops_math, ops_net, release_all};

impl Backend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn device_exec(&self) -> Option<&dyn DeviceExec> {
        Some(self)
    }

    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, attr: &ConvAttr) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(w), b], |c, d| {
            ops_conv::conv_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        attr: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(w), b], |c, d| {
            ops_conv::conv_transpose_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b)], |c, d| {
            ops_net::matmul_op(c, d[0].as_ref().unwrap(), d[1].as_ref().unwrap())
        })
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b), c], |ctx, d| {
            ops_net::gemm_op(
                ctx,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref(),
                attr,
            )
        })
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        attr: &LayerNormAttr,
    ) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(scale), Some(bias)], |c, d| {
            ops_math::layer_norm_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref().unwrap(),
                attr,
            )
        })
    }

    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::softmax_op(c, d[0].as_ref().unwrap(), axis)
        })
    }

    fn instance_norm(&self, x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
        self.host_call(&[Some(x), Some(scale), Some(bias)], |c, d| {
            ops_math::instance_norm_op(
                c,
                d[0].as_ref().unwrap(),
                d[1].as_ref().unwrap(),
                d[2].as_ref().unwrap(),
                eps,
            )
        })
    }

    fn average_pool(&self, x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::average_pool_op(c, d[0].as_ref().unwrap(), attr)
        })
    }

    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        attr: &GruAttr,
    ) -> Result<GruOutput> {
        let mut ctx = self.exec()?;
        let mut devs = Vec::with_capacity(4);
        for t in [x, w, r, b] {
            match ctx.upload(t) {
                Ok(d) => devs.push(d),
                Err(e) => {
                    release_all(&mut ctx, devs.into_iter().map(Some).collect());
                    return Err(e);
                }
            }
        }
        let ins = GruInputs {
            x: &devs[0],
            w: &devs[1],
            r: &devs[2],
            b: &devs[3],
        };
        let out = ops_net::gru_op(&mut ctx, &ins, attr);
        release_all(&mut ctx, devs.into_iter().map(Some).collect());
        let out = out?;
        let y = ctx.download(&out.y)?;
        let y_h = ctx.download(&out.y_h)?;
        ctx.release(out.y);
        ctx.release(out.y_h);
        Ok(GruOutput { y, y_h })
    }

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::unary_op(c, op, d[0].as_ref().unwrap())
        })
    }

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.host_call(&[Some(a), Some(b)], |c, d| {
            ops_math::binary_op(c, op, d[0].as_ref().unwrap(), d[1].as_ref().unwrap())
        })
    }

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::reduce_op(c, op, d[0].as_ref().unwrap(), axes, keepdims)
        })
    }

    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
        self.host_call(&[Some(x)], |c, d| {
            ops_math::resize_op(c, d[0].as_ref().unwrap(), scales, attr)
        })
    }
}
