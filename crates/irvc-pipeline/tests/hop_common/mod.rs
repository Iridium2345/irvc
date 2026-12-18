//! Shared probe backend and model helpers for the hop pipeline tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DeviceExec, GemmAttr, GruAttr,
    GruOutput, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::OfflinePipeline;
use irvc_pipeline::{fixtures_dir, model_dir, share_dir};

pub const HOP_SR: u32 = 16000;
pub const HOP_SAMPLES: usize = 5280;

pub fn models_ok() -> bool {
    let model = model_dir();
    let ok = model.join("linxi.onnx").is_file()
        && share_dir().join("rmvpe.onnx").is_file()
        && share_dir().join("vec-768-layer-12.onnx").is_file();
    if !ok {
        eprintln!("skip: models missing");
    }
    ok
}

pub fn load_pipe() -> Result<OfflinePipeline> {
    let params = Params::from_file(&fixtures_dir().join("params.json"))?;
    OfflinePipeline::load(&model_dir(), &share_dir(), &fixtures_dir(), params)
}

pub fn window(phase: f32) -> Vec<f32> {
    (0..HOP_SAMPLES)
        .map(|k| ((k as f32) * 0.001 + phase).sin() * 0.1)
        .collect()
}

#[derive(Default)]
pub struct State {
    pub front: AtomicUsize,
    pub generator: AtomicUsize,
    pub overlap: AtomicBool,
    pub front_overlap: AtomicBool,
}

pub struct Probe<'a> {
    pub inner: &'a dyn Backend,
    pub st: Arc<State>,
    pub is_gen: bool,
    pub kind: BackendKind,
}

impl Probe<'_> {
    /// Record one op call; flags when the two stages are active together.
    fn track<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let (mine, other) = if self.is_gen {
            (&self.st.generator, &self.st.front)
        } else {
            if self.st.front.load(Ordering::Relaxed) > 0 {
                self.st.front_overlap.store(true, Ordering::Relaxed);
            }
            (&self.st.front, &self.st.generator)
        };
        if other.load(Ordering::Relaxed) > 0 {
            self.st.overlap.store(true, Ordering::Relaxed);
        }
        mine.fetch_add(1, Ordering::Relaxed);
        let r = f();
        mine.fetch_sub(1, Ordering::Relaxed);
        r
    }
}

impl Backend for Probe<'_> {
    fn kind(&self) -> BackendKind {
        self.kind
    }
    fn device_exec(&self) -> Option<&dyn DeviceExec> {
        self.inner.device_exec()
    }
    fn conv(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
        self.track(|| self.inner.conv(x, w, b, a))
    }
    fn conv_transpose(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        a: &ConvTransposeAttr,
    ) -> Result<Tensor> {
        self.track(|| self.inner.conv_transpose(x, w, b, a))
    }
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.track(|| self.inner.matmul(a, b))
    }
    fn gemm(&self, a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
        self.track(|| self.inner.gemm(a, b, c, attr))
    }
    fn layer_norm(&self, x: &Tensor, s: &Tensor, b: &Tensor, a: &LayerNormAttr) -> Result<Tensor> {
        self.track(|| self.inner.layer_norm(x, s, b, a))
    }
    fn softmax(&self, x: &Tensor, axis: i64) -> Result<Tensor> {
        self.track(|| self.inner.softmax(x, axis))
    }
    fn instance_norm(&self, x: &Tensor, s: &Tensor, b: &Tensor, eps: f32) -> Result<Tensor> {
        self.track(|| self.inner.instance_norm(x, s, b, eps))
    }
    fn average_pool(&self, x: &Tensor, a: &PoolAttr) -> Result<Tensor> {
        self.track(|| self.inner.average_pool(x, a))
    }
    fn gru(
        &self,
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        b: &Tensor,
        a: &GruAttr,
    ) -> Result<GruOutput> {
        self.track(|| self.inner.gru(x, w, r, b, a))
    }
    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        self.track(|| self.inner.unary(op, x))
    }
    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.track(|| self.inner.binary(op, a, b))
    }
    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
        self.track(|| self.inner.reduce(op, x, axes, keepdims))
    }
    fn resize(&self, x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
        self.track(|| self.inner.resize(x, scales, attr))
    }
}
