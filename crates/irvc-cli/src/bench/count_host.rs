//! Host-path FLOP counting wrapper for `irvc-v2 bench`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DeviceExec, GemmAttr, GruAttr,
    GruOutput, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};

use super::count_dev::CountingDev;

/// Wraps a backend and accumulates an estimate of executed FLOPs.
pub(super) struct Counting<'a> {
    inner: &'a dyn Backend,
    flops: Arc<AtomicU64>,
    dev: Option<CountingDev<'a>>,
}

impl<'a> Counting<'a> {
    pub(super) fn new(inner: &'a dyn Backend) -> Self {
        let flops = Arc::new(AtomicU64::new(0));
        let dev = inner.device_exec().map(|d| CountingDev {
            inner: d,
            flops: flops.clone(),
        });
        Self { inner, flops, dev }
    }
    fn add(&self, n: u64) {
        self.flops.fetch_add(n, Ordering::Relaxed);
    }
    fn add_elems(&self, t: &Tensor, per_elem: u64) {
        self.add(t.numel() as u64 * per_elem);
    }
    pub(super) fn total(&self) -> u64 {
        self.flops.load(Ordering::Relaxed)
    }
}

impl Backend for Counting<'_> {
    fn kind(&self) -> BackendKind {
        self.inner.kind()
    }
    fn device_exec(&self) -> Option<&dyn DeviceExec> {
        self.dev.as_ref().map(|d| d as &dyn DeviceExec)
    }
    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
        let out = self.inner.conv(x, w, b, a)?;
        let cin_g = w.shape.get(1).copied().unwrap_or(1) as u64;
        let kernel: u64 = w.shape[2..]
            .iter()
            .map(|&d| d as u64)
            .product::<u64>()
            .max(1);
        self.add(out.numel() as u64 * 2 * cin_g * kernel);
        Ok(out)
    }
    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        a: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        let out = self.inner.conv_transpose(x, w, b, a)?;
        let cout_g = w.shape.get(1).copied().unwrap_or(1) as u64;
        let kernel: u64 = w.shape[2..]
            .iter()
            .map(|&d| d as u64)
            .product::<u64>()
            .max(1);
        self.add(x.numel() as u64 * 2 * cout_g * kernel);
        Ok(out)
    }
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let out = self.inner.matmul(a, b)?;
        let k = a.shape.last().copied().unwrap_or(1) as u64;
        self.add(out.numel() as u64 * 2 * k);
        Ok(out)
    }
    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        let out = self.inner.gemm(a, b, c, attr)?;
        let (m, k) = if attr.trans_a {
            (a.shape[1], a.shape[0])
        } else {
            (a.shape[0], a.shape[1])
        };
        let n = out.shape.get(1).copied().unwrap_or(1);
        self.add(2 * m as u64 * n as u64 * k as u64);
        Ok(out)
    }
    fn layer_norm(&self, x: &Tensor, s: &Tensor, b: &Tensor, a: &LayerNormAttr) -> Result<Tensor> {
        let out = self.inner.layer_norm(x, s, b, a)?;
        self.add_elems(x, 6);
        Ok(out)
    }
    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        let out = self.inner.softmax(x, axis)?;
        self.add_elems(x, 5);
        Ok(out)
    }
    fn instance_norm(&self, x: &Tensor, s: &Tensor, b: &Tensor, eps: f32) -> Result<Tensor> {
        let out = self.inner.instance_norm(x, s, b, eps)?;
        self.add_elems(x, 6);
        Ok(out)
    }
    fn average_pool(&self, x: &Tensor, a: &PoolAttr) -> Result<Tensor> {
        let out = self.inner.average_pool(x, a)?;
        let k: u64 = a
            .kernel_shape
            .iter()
            .map(|&d| d as u64)
            .product::<u64>()
            .max(1);
        self.add(out.numel() as u64 * k);
        Ok(out)
    }
    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        a: &GruAttr,
    ) -> Result<GruOutput> {
        let out = self.inner.gru(x, w, r, b, a)?;
        let h = a.hidden_size as u64;
        let seq = x.shape.first().copied().unwrap_or(0) as u64;
        let batch = x.shape.get(1).copied().unwrap_or(0) as u64;
        let input = x.shape.get(2).copied().unwrap_or(0) as u64;
        let dirs = match a.direction.as_str() {
            "bidirectional" => 2u64,
            _ => 1u64,
        };
        self.add(seq * batch * dirs * 2 * 3 * h * (input + h));
        Ok(out)
    }
    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        let out = self.inner.unary(op, x)?;
        self.add_elems(x, 1);
        Ok(out)
    }
    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let out = self.inner.binary(op, a, b)?;
        self.add_elems(&out, 1);
        Ok(out)
    }
    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        let out = self.inner.reduce(op, x, axes, keepdims)?;
        self.add_elems(x, 1);
        Ok(out)
    }
    fn resize(&self, x: &Tensor, scales: &[f32], a: &ResizeAttr) -> Result<Tensor> {
        let out = self.inner.resize(x, scales, a)?;
        self.add_elems(&out, 1);
        Ok(out)
    }
}
