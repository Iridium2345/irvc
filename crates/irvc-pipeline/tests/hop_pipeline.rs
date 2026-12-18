//! Hop pipeline red tests: front/generator overlap and bitwise serial parity.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DeviceExec, GemmAttr, GruAttr,
    GruOutput, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::{HopPipeline, OfflinePipeline, StageBackends};
use irvc_pipeline::{fixtures_dir, model_dir, share_dir};

#[derive(Default)]
struct State {
    front: AtomicUsize,
    generator: AtomicUsize,
    overlap: AtomicBool,
}

struct Probe<'a> {
    inner: &'a dyn Backend,
    st: Arc<State>,
    is_gen: bool,
}

impl Probe<'_> {
    /// Record one op call; flags when the two stages are active together.
    fn track<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let (mine, other) = if self.is_gen {
            (&self.st.generator, &self.st.front)
        } else {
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
        self.inner.kind()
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

const HOP_SR: u32 = 16000;
const HOP_SAMPLES: usize = 5280;

fn window(phase: f32) -> Vec<f32> {
    (0..HOP_SAMPLES)
        .map(|k| ((k as f32) * 0.001 + phase).sin() * 0.1)
        .collect()
}

fn serial_runs(hp: &HopPipeline<'_>, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let cpu = CpuBackend;
    let plain = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let mut serial: Vec<Vec<f32>> = Vec::new();
    for w in windows {
        let r = hp.run(&plain, HOP_SR, std::slice::from_ref(w))?;
        serial.extend(r.audio);
    }
    Ok(serial)
}

fn pipelined_run(hp: &HopPipeline<'_>, windows: &[Vec<f32>]) -> Result<(Vec<Vec<f32>>, bool)> {
    let cpu = CpuBackend;
    let st = Arc::new(State::default());
    let probe_front = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: false,
    };
    let probe_gen = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: true,
    };
    let backends = StageBackends {
        features: &probe_front,
        f0: &probe_front,
        generator: &probe_gen,
    };
    let run = hp.run(&backends, HOP_SR, windows)?;
    Ok((run.audio, st.overlap.load(Ordering::Relaxed)))
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn hop_pipeline_propagates_stage_error() -> Result<()> {
    let model = model_dir();
    if !model.join("linxi.onnx").is_file() || !share_dir().join("rmvpe.onnx").is_file() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let params = Params::from_file(&fixtures_dir().join("params.json"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), params)?;
    let hp = HopPipeline::new(&pipe);
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    // A window too short to produce a single frame must fail the whole run
    // and yield no partial audio.
    let windows = vec![vec![0.0f32; 8]];
    let r = hp.run(&backends, HOP_SR, &windows);
    assert!(r.is_err(), "short hop window must return an error");
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn hop_pipeline_overlaps_and_matches_serial() -> Result<()> {
    let model = model_dir();
    if !model.join("linxi.onnx").is_file()
        || !share_dir().join("rmvpe.onnx").is_file()
        || !share_dir().join("vec-768-layer-12.onnx").is_file()
    {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let params = Params::from_file(&fixtures_dir().join("params.json"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), params)?;
    let hp = HopPipeline::new(&pipe);
    let windows = vec![window(0.0), window(0.7)];
    let serial = serial_runs(&hp, &windows)?;
    let (pipelined, overlap) = pipelined_run(&hp, &windows)?;
    assert_eq!(pipelined.len(), serial.len(), "one audio buffer per hop");
    for (i, (a, b)) in pipelined.iter().zip(serial.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "hop {i} audio length");
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "hop {i} audio differs from the serial run");
    }
    assert!(
        overlap,
        "front of hop k+1 must run while generator of hop k runs"
    );
    eprintln!(
        "hop pipeline: overlap observed, {} hops bitwise equal",
        pipelined.len()
    );
    Ok(())
}
