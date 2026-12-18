//! Device-path FLOP counting shim for `irvc-v2 bench`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use irvc_backend::{
    BinaryOp, ConvAttr, ConvTransposeAttr, DevGruOutput, DevTensor, DeviceExec, GemmAttr, GruAttr,
    LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};

/// Device-path shim forwarding to the inner [`DeviceExec`] while counting FLOPs.
pub(super) struct CountingDev<'a> {
    pub(super) inner: &'a dyn DeviceExec,
    pub(super) flops: Arc<AtomicU64>,
}

impl CountingDev<'_> {
    fn add(&self, n: u64) {
        self.flops.fetch_add(n, Ordering::Relaxed);
    }
    fn elems(&self, t: &DevTensor, per_elem: u64) {
        self.add(t.numel() as u64 * per_elem);
    }
}

impl DeviceExec for CountingDev<'_> {
    fn device_id(&self) -> u64 {
        self.inner.device_id()
    }
    fn upload(&self, t: &Tensor) -> Result<DevTensor> {
        self.inner.upload(t)
    }
    fn download(&self, t: &DevTensor) -> Result<Tensor> {
        self.inner.download(t)
    }
    fn view(&self, t: &DevTensor, shape: Vec<usize>) -> Result<DevTensor> {
        self.inner.view(t, shape)
    }
    fn release(&self, t: DevTensor) {
        self.inner.release(t);
    }
    fn flush(&self) -> Result<()> {
        self.inner.flush()
    }
    fn conv(
        &self,
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        a: &ConvAttr,
    ) -> Result<DevTensor> {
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
        x: &DevTensor,
        w: &DevTensor,
        b: Option<&DevTensor>,
        a: &ConvTransposeAttr,
    ) -> Result<DevTensor> {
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
    fn matmul(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        let out = self.inner.matmul(a, b)?;
        let k = a.shape.last().copied().unwrap_or(1) as u64;
        self.add(out.numel() as u64 * 2 * k);
        Ok(out)
    }
    fn gemm(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        c: Option<&DevTensor>,
        attr: &GemmAttr,
    ) -> Result<DevTensor> {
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
    fn layer_norm(
        &self,
        x: &DevTensor,
        s: &DevTensor,
        b: &DevTensor,
        a: &LayerNormAttr,
    ) -> Result<DevTensor> {
        let out = self.inner.layer_norm(x, s, b, a)?;
        self.elems(x, 6);
        Ok(out)
    }
    fn softmax(&self, x: &DevTensor, axis: i64) -> Result<DevTensor> {
        let out = self.inner.softmax(x, axis)?;
        self.elems(x, 5);
        Ok(out)
    }
    fn instance_norm(
        &self,
        x: &DevTensor,
        s: &DevTensor,
        b: &DevTensor,
        eps: f32,
    ) -> Result<DevTensor> {
        let out = self.inner.instance_norm(x, s, b, eps)?;
        self.elems(x, 6);
        Ok(out)
    }
    fn average_pool(&self, x: &DevTensor, a: &PoolAttr) -> Result<DevTensor> {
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
        x: &DevTensor,
        w: &DevTensor,
        r: &DevTensor,
        b: &DevTensor,
        a: &GruAttr,
    ) -> Result<DevGruOutput> {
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
    fn unary(&self, op: UnaryOp, x: &DevTensor) -> Result<DevTensor> {
        let out = self.inner.unary(op, x)?;
        self.elems(x, 1);
        Ok(out)
    }
    fn binary(&self, op: BinaryOp, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        let out = self.inner.binary(op, a, b)?;
        self.elems(&out, 1);
        Ok(out)
    }
    fn reduce(
        &self,
        op: ReduceOp,
        x: &DevTensor,
        axes: &[usize],
        keepdims: bool,
    ) -> Result<DevTensor> {
        let out = self.inner.reduce(op, x, axes, keepdims)?;
        self.elems(x, 1);
        Ok(out)
    }
    fn resize(&self, x: &DevTensor, scales: &[f32], a: &ResizeAttr) -> Result<DevTensor> {
        let out = self.inner.resize(x, scales, a)?;
        self.elems(&out, 1);
        Ok(out)
    }
    fn compare(
        &self,
        op: irvc_backend::CmpKind,
        a: &DevTensor,
        b: &DevTensor,
    ) -> Result<DevTensor> {
        let out = self.inner.compare(op, a, b)?;
        self.elems(&out, 1);
        Ok(out)
    }
    fn select(&self, cond: &DevTensor, x: &DevTensor, y: &DevTensor) -> Result<DevTensor> {
        let out = self.inner.select(cond, x, y)?;
        self.elems(&out, 1);
        Ok(out)
    }
    fn cumsum(
        &self,
        x: &DevTensor,
        axis: usize,
        exclusive: bool,
        reverse: bool,
    ) -> Result<DevTensor> {
        let out = self.inner.cumsum(x, axis, exclusive, reverse)?;
        self.elems(&out, 1);
        Ok(out)
    }
    fn pad(&self, x: &DevTensor, spec: &irvc_backend::PadSpec) -> Result<DevTensor> {
        self.inner.pad(x, spec)
    }
    fn slice(&self, x: &DevTensor, spec: &irvc_backend::SliceSpec) -> Result<DevTensor> {
        self.inner.slice(x, spec)
    }
    fn transpose(&self, x: &DevTensor, perm: &[usize]) -> Result<DevTensor> {
        self.inner.transpose(x, perm)
    }
    fn concat(&self, inputs: &[&DevTensor], axis: usize) -> Result<DevTensor> {
        self.inner.concat(inputs, axis)
    }
    fn gather(
        &self,
        data: &DevTensor,
        indices: &[i64],
        indices_shape: &[usize],
        axis: usize,
    ) -> Result<DevTensor> {
        self.inner.gather(data, indices, indices_shape, axis)
    }
}
