//! `irvc-v2 bench`: per-stage synthetic-input timing + GFLOP/s on a backend.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use irvc_backend::{
    Backend, BackendKind, BinaryOp, ConvAttr, ConvTransposeAttr, DevGruOutput, DevTensor,
    DeviceExec, GemmAttr, GruAttr, GruOutput, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr,
    UnaryOp,
};
use irvc_core::{Error, Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_vulkan::VulkanBackend;

/// Wraps a backend and accumulates an estimate of executed FLOPs.
struct Counting<'a> {
    inner: &'a dyn Backend,
    flops: Arc<AtomicU64>,
    dev: Option<CountingDev<'a>>,
}

/// Device-path shim forwarding to the inner [`DeviceExec`] while counting FLOPs.
struct CountingDev<'a> {
    inner: &'a dyn DeviceExec,
    flops: Arc<AtomicU64>,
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

impl<'a> Counting<'a> {
    fn new(inner: &'a dyn Backend) -> Self {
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
    fn total(&self) -> u64 {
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

fn arg_val<'a>(args: &'a [String], i: &mut usize, key: &str) -> Result<&'a String> {
    *i += 1;
    args.get(*i)
        .ok_or_else(|| Error::params(format!("missing value for `{key}`")))
}

fn default_dir(env: &str, fallback: &str) -> std::path::PathBuf {
    std::env::var(env)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| fallback.into())
}

/// Bench scenario: which window shapes to use and what the hop budget is.
#[derive(Clone, Copy)]
struct Scenario {
    name: &'static str,
    window: usize,
    frames: usize,
    rmvpe_frames: usize,
    hop_ms: f64,
}

impl Scenario {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "realtime" => Ok(Self {
                name: "realtime",
                window: 5280,
                frames: 34,
                rmvpe_frames: 64,
                hop_ms: 330.0,
            }),
            other => Err(Error::params(format!("unknown scenario `{other}`"))),
        }
    }
}

fn bench_stage(
    label: &str,
    graph: &Graph,
    feeds: &HashMap<String, Tensor>,
    backend: &dyn Backend,
    reps: usize,
) -> Result<f64> {
    let counting = Counting::new(backend);
    let _ = graph.run(feeds, &counting)?;
    let flops = counting.total();
    let mut best_ms = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let counting = Counting::new(backend);
        let t = Instant::now();
        let _ = graph.run(feeds, &counting)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if ms < best_ms {
            best_ms = ms;
        }
    }
    let gflops = flops as f64 / (best_ms / 1000.0) / 1e9;
    println!(
        "stage={label} backend={} best_ms={best_ms:.1} gflops={gflops:.1}",
        backend.kind().name()
    );
    Ok(best_ms)
}

/// Entry point for `irvc-v2 bench`.
pub fn run_bench(args: &[String]) -> Result<i32> {
    let mut model_dir = default_dir("IRVC_V2_MODEL_DIR", "../output_model/onnx/linxi");
    let mut share_dir = default_dir("IRVC_V2_SHARE_DIR", "../deploy/onnx-e2e");
    let mut backend_name = "cpu".to_string();
    let mut scenario: Option<Scenario> = None;
    let mut window = 16000usize;
    let mut frames = 64usize;
    let mut rmvpe_frames_override: Option<usize> = None;
    let mut reps = 3usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => model_dir = arg_val(args, &mut i, "--model-dir")?.into(),
            "--share-dir" => share_dir = arg_val(args, &mut i, "--share-dir")?.into(),
            "--backend" => backend_name = arg_val(args, &mut i, "--backend")?.clone(),
            "--scenario" => scenario = Some(Scenario::parse(arg_val(args, &mut i, "--scenario")?)?),
            "--window-samples" => {
                window = arg_val(args, &mut i, "--window-samples")?
                    .parse()
                    .map_err(|_| Error::params("bad --window-samples"))?
            }
            "--frames" => {
                frames = arg_val(args, &mut i, "--frames")?
                    .parse()
                    .map_err(|_| Error::params("bad --frames"))?
            }
            "--rmvpe-frames" => {
                rmvpe_frames_override = Some(
                    arg_val(args, &mut i, "--rmvpe-frames")?
                        .parse()
                        .map_err(|_| Error::params("bad --rmvpe-frames"))?,
                )
            }
            "--reps" => {
                reps = arg_val(args, &mut i, "--reps")?
                    .parse()
                    .map_err(|_| Error::params("bad --reps"))?
            }
            other => return Err(Error::params(format!("unknown option `{other}`"))),
        }
        i += 1;
    }
    if let Some(sc) = scenario {
        window = sc.window;
        frames = sc.frames;
        rmvpe_frames_override = Some(sc.rmvpe_frames);
        if !args.iter().any(|a| a == "--reps") {
            reps = 5;
        }
    }
    let cpu = CpuBackend;
    let vk: Option<VulkanBackend> = match backend_name.as_str() {
        "cpu" => None,
        "vulkan" | "hybrid" => Some(VulkanBackend::new()?),
        "auto" => match VulkanBackend::new() {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("auto: vulkan unavailable ({e}); using cpu");
                None
            }
        },
        other => return Err(Error::params(format!("unknown backend `{other}`"))),
    };
    let (cv_b, f0_b, gen_b): (&dyn Backend, &dyn Backend, &dyn Backend) =
        match (&backend_name[..], &vk) {
            (_, None) => (&cpu, &cpu, &cpu),
            ("vulkan", Some(v)) => (v, v, v),
            (_, Some(v)) => (&cpu, &cpu, v),
        };
    let cv = Graph::from_file(&share_dir.join("vec-768-layer-12.onnx"), 42)?;
    let rmvpe = Graph::from_file(&share_dir.join("rmvpe.onnx"), 42)?;
    let generator = Graph::from_file(&model_dir.join("linxi.onnx"), 42)?;

    let mut cv_feeds = HashMap::new();
    let cv_in: Vec<f32> = (0..window)
        .map(|k| ((k as f32) * 0.001).sin() * 0.1)
        .collect();
    cv_feeds.insert(
        "source".to_string(),
        Tensor::new_f32(vec![1, 1, window], cv_in)?,
    );
    let cv_ms = bench_stage("contentvec", &cv, &cv_feeds, cv_b, reps)?;

    let mut r_feeds = HashMap::new();
    let r_base = rmvpe_frames_override.unwrap_or(frames);
    let r_frames = 32 * r_base.div_ceil(32);
    let r_in: Vec<f32> = (0..128 * r_frames)
        .map(|k| ((k as f32) * 0.003).sin() * 0.1)
        .collect();
    r_feeds.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, r_frames], r_in)?,
    );
    let f0_ms = bench_stage("rmvpe", &rmvpe, &r_feeds, f0_b, reps)?;

    let mut g_feeds = HashMap::new();
    let phone: Vec<f32> = (0..frames * 768)
        .map(|k| ((k as f32) * 0.001).sin() * 0.1)
        .collect();
    let rnd: Vec<f32> = (0..192 * frames)
        .map(|k| ((k as f32) * 0.002).cos() * 0.1)
        .collect();
    g_feeds.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, frames, 768], phone)?,
    );
    g_feeds.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![frames as i64])?,
    );
    g_feeds.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, frames], vec![3; frames])?,
    );
    g_feeds.insert(
        "pitchf".to_string(),
        Tensor::new_f32(vec![1, frames], vec![200.0; frames])?,
    );
    g_feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
    g_feeds.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, frames], rnd)?,
    );
    let gen_ms = bench_stage("generator", &generator, &g_feeds, gen_b, reps)?;
    if let Some(sc) = scenario {
        report_scenario(sc, &backend_name, cv_ms, f0_ms, gen_ms);
    }
    Ok(0)
}

fn report_scenario(sc: Scenario, backend: &str, cv_ms: f64, f0_ms: f64, gen_ms: f64) {
    let front = cv_ms.max(f0_ms);
    let hop_ms = front + gen_ms;
    let budget_ms = match backend {
        "cpu" => sc.hop_ms,
        _ => sc.hop_ms / 2.0,
    };
    let rtf = hop_ms / sc.hop_ms;
    let verdict = if hop_ms <= budget_ms {
        "pass"
    } else {
        "over-budget"
    };
    println!(
        "scenario={} backend={} window={} frames={} rmvpe_frames={} hop_ms={hop_ms:.1} \
         front_ms={front:.1} generator_ms={gen_ms:.1} budget_ms={budget_ms:.1} rtf={rtf:.3} gate={verdict}",
        sc.name, backend, sc.window, sc.frames, sc.rmvpe_frames
    );
}
