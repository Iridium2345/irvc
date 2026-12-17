//! ONNX graph executor over dense host tensors and pluggable backends.

pub mod attrs;
pub mod device;
mod device_data;
pub mod exec;
pub mod host_ops;
pub mod host_tensor;
pub mod opspec;
pub mod rng;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use irvc_backend::{Backend, DevTensor, DeviceExec};
use irvc_core::{Error, Result, Tensor};
use irvc_onnx::ModelProto;

use attrs::AttrMap;
use device::{DevCtx, Src, Val};
use exec::ExecCtx;
use rng::Rng;

/// Executable graph node with parsed attributes.
#[derive(Debug, Clone)]
pub struct GraphNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: AttrMap,
}

/// Per-node timing result from [`Graph::run_profiled`].
#[derive(Debug, Clone)]
pub struct OpTiming {
    pub name: String,
    pub op_type: String,
    pub ms: f64,
}

/// Loaded ONNX graph plus initializer weights.
pub struct Graph {
    pub name: String,
    pub nodes: Vec<GraphNode>,
    pub initializers: HashMap<String, Tensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    rng_seed: u64,
    rng: Mutex<Rng>,
    weights: Mutex<HashMap<(u64, String), DevTensor>>,
}

impl Graph {
    /// Build a graph from a parsed ONNX model; `rng_seed` seeds random ops.
    pub fn from_model(model: &ModelProto, rng_seed: u64) -> Result<Self> {
        let g = &model.graph;
        let mut initializers: HashMap<String, Tensor> = HashMap::new();
        for t in &g.initializers {
            let tensor = t.to_tensor()?;
            initializers.insert(t.name.clone(), tensor);
        }
        let mut nodes: Vec<GraphNode> = Vec::with_capacity(g.nodes.len());
        for n in &g.nodes {
            let outputs: Vec<String> = n.outputs.clone();
            nodes.push(GraphNode {
                name: n.name.clone(),
                op_type: n.op_type.clone(),
                inputs: n.inputs.clone(),
                outputs,
                attrs: AttrMap::from_node(n),
            });
        }
        let inputs: Vec<String> = g
            .inputs
            .iter()
            .map(|v| v.name.clone())
            .filter(|n| !initializers.contains_key(n))
            .collect();
        let outputs: Vec<String> = g.outputs.iter().map(|v| v.name.clone()).collect();
        Ok(Self {
            name: g.name.clone(),
            nodes,
            initializers,
            inputs,
            outputs,
            rng_seed,
            rng: Mutex::new(Rng::new(rng_seed)),
            weights: Mutex::new(HashMap::new()),
        })
    }

    /// Load and parse an `.onnx` file into a graph.
    pub fn from_file(path: &Path, rng_seed: u64) -> Result<Self> {
        let model = irvc_onnx::load_file(path)?;
        Self::from_model(&model, rng_seed)
    }

    /// Execute the graph with the given input feeds on `backend`.
    pub fn run(
        &self,
        feeds: &HashMap<String, Tensor>,
        backend: &dyn Backend,
    ) -> Result<HashMap<String, Tensor>> {
        self.run_inner(feeds, backend, None)
    }

    /// Execute like [`Graph::run`] and return per-node wall times sorted by duration.
    pub fn run_profiled(
        &self,
        feeds: &HashMap<String, Tensor>,
        backend: &dyn Backend,
    ) -> Result<(HashMap<String, Tensor>, Vec<OpTiming>)> {
        let mut timings = Vec::new();
        let out = self.run_inner(feeds, backend, Some(&mut timings))?;
        timings.sort_by(|a, b| b.ms.partial_cmp(&a.ms).unwrap_or(std::cmp::Ordering::Equal));
        Ok((out, timings))
    }

    fn run_inner(
        &self,
        feeds: &HashMap<String, Tensor>,
        backend: &dyn Backend,
        mut timings: Option<&mut Vec<OpTiming>>,
    ) -> Result<HashMap<String, Tensor>> {
        for name in &self.inputs {
            if !feeds.contains_key(name) {
                return Err(Error::inference(format!("missing graph input `{name}`")));
            }
        }
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            for inp in &node.inputs {
                if !inp.is_empty() {
                    last_use.insert(inp.as_str(), i);
                }
            }
        }
        let output_names: HashSet<&str> = self.outputs.iter().map(|s| s.as_str()).collect();
        let mut env: HashMap<String, Val> = HashMap::new();
        let mut rng = self
            .rng
            .lock()
            .map_err(|_| Error::inference("graph rng mutex poisoned"))?;
        *rng = Rng::new(self.rng_seed);
        let dev = backend.device_exec();
        let mut weights = self
            .weights
            .lock()
            .map_err(|_| Error::inference("graph weight cache mutex poisoned"))?;
        if let Some(d) = dev {
            let owner = d.device_id();
            weights.retain(|(o, _), _| *o == owner);
        }
        let outcome = {
            let mut run = Run {
                env: &mut env,
                dc: dev.map(|d| DevCtx::new(d, &mut weights)),
                rng: &mut rng,
            };
            let outcome = self.run_nodes(
                feeds,
                backend,
                &mut run,
                &last_use,
                &output_names,
                &mut timings,
            );
            if let Some(dc) = run.dc.as_mut() {
                dc.finish();
            }
            outcome
        };
        let collected = match outcome {
            Ok(()) => self.collect_outputs(feeds, &env, dev),
            Err(e) => Err(e),
        };
        let drain: Vec<Val> = env.drain().map(|(_, v)| v).collect();
        for v in drain {
            if let Val::Dev(t) = v
                && let Some(d) = dev
            {
                d.release(t);
            }
        }
        if let Some(d) = dev {
            d.flush()?;
        }
        drop(weights);
        collected
    }

    fn run_nodes(
        &self,
        feeds: &HashMap<String, Tensor>,
        backend: &dyn Backend,
        run: &mut Run<'_, '_>,
        last_use: &HashMap<&str, usize>,
        output_names: &HashSet<&str>,
        timings: &mut Option<&mut Vec<OpTiming>>,
    ) -> Result<()> {
        for (i, node) in self.nodes.iter().enumerate() {
            let n_out = node.outputs.iter().filter(|o| !o.is_empty()).count();
            let ctx = ExecCtx {
                op_type: &node.op_type,
                name: &node.name,
                attrs: &node.attrs,
                n_outputs: n_out,
                backend,
            };
            let started = Instant::now();
            let outs = self.exec_placed(&ctx, node, feeds, run).map_err(|e| {
                Error::inference(format!(
                    "node `{}` ({}) failed: {e}",
                    node.name, node.op_type
                ))
            })?;
            if let Some(t) = timings.as_deref_mut() {
                t.push(OpTiming {
                    name: node.name.clone(),
                    op_type: node.op_type.clone(),
                    ms: started.elapsed().as_secs_f64() * 1000.0,
                });
            }
            if outs.len() != n_out {
                return Err(Error::inference(format!(
                    "node `{}` ({}) produced {} outputs, expected {n_out}",
                    node.name,
                    node.op_type,
                    outs.len()
                )));
            }
            for (out_name, v) in node.outputs.iter().zip(outs) {
                if out_name.is_empty() {
                    continue;
                }
                if let Some(Val::Dev(old)) = run.env.insert(out_name.clone(), v)
                    && let Some(dc) = run.dc.as_mut()
                {
                    dc.dev.release(old);
                }
            }
            for inp in &node.inputs {
                if inp.is_empty() || last_use.get(inp.as_str()) != Some(&i) {
                    continue;
                }
                if output_names.contains(inp.as_str()) {
                    continue;
                }
                if let Some(v) = run.env.remove(inp) {
                    if let Val::Dev(d) = v
                        && let Some(dc) = run.dc.as_mut()
                    {
                        dc.dev.release(d);
                    }
                    if let Some(dc) = run.dc.as_mut() {
                        dc.release_temp(inp);
                    }
                }
            }
        }
        Ok(())
    }

    fn exec_placed(
        &self,
        ctx: &ExecCtx<'_>,
        node: &GraphNode,
        feeds: &HashMap<String, Tensor>,
        run: &mut Run<'_, '_>,
    ) -> Result<Vec<Val>> {
        let Run { env, dc, rng } = run;
        if let Some(d) = dc.as_mut() {
            let srcs = resolve_srcs(node, env, feeds, &self.initializers)?;
            if let Some(plan) = device::plan_node(ctx, &srcs) {
                return device::exec_dev(ctx, d, &srcs, plan);
            }
        }
        let dev = dc.as_ref().map(|c| c.dev);
        let outs = self.exec_host(ctx, node, env, feeds, dev, rng)?;
        Ok(outs.into_iter().map(Val::Host).collect())
    }

    fn exec_host(
        &self,
        ctx: &ExecCtx<'_>,
        node: &GraphNode,
        env: &HashMap<String, Val>,
        feeds: &HashMap<String, Tensor>,
        dev: Option<&dyn DeviceExec>,
        rng: &mut Rng,
    ) -> Result<Vec<Tensor>> {
        use std::borrow::Cow;
        let mut bufs: Vec<Option<Cow<'_, Tensor>>> = Vec::with_capacity(node.inputs.len());
        for inp in &node.inputs {
            if inp.is_empty() {
                bufs.push(None);
                continue;
            }
            if let Some(v) = env.get(inp) {
                match v {
                    Val::Host(t) => bufs.push(Some(Cow::Borrowed(t))),
                    Val::Dev(d) => {
                        let dev = dev.ok_or_else(|| {
                            Error::inference(format!("{inp}: no device to materialise host copy"))
                        })?;
                        bufs.push(Some(Cow::Owned(dev.download(d)?)));
                    }
                }
            } else if let Some(t) = feeds.get(inp) {
                bufs.push(Some(Cow::Borrowed(t)));
            } else if let Some(t) = self.initializers.get(inp) {
                bufs.push(Some(Cow::Borrowed(t)));
            } else {
                return Err(Error::inference(format!(
                    "{} `{}`: missing input `{inp}`",
                    node.op_type, node.name
                )));
            }
        }
        let ins: Vec<Option<&Tensor>> = bufs.iter().map(|b| b.as_deref()).collect();
        exec::exec_node(ctx, &ins, &node.inputs, rng)
    }

    fn collect_outputs(
        &self,
        feeds: &HashMap<String, Tensor>,
        env: &HashMap<String, Val>,
        dev: Option<&dyn DeviceExec>,
    ) -> Result<HashMap<String, Tensor>> {
        let mut result = HashMap::new();
        for name in &self.outputs {
            let t = match env.get(name) {
                Some(Val::Host(t)) => t.clone(),
                Some(Val::Dev(d)) => {
                    let dev = dev.ok_or_else(|| {
                        Error::inference(format!("output `{name}` has no device to download"))
                    })?;
                    dev.download(d)?
                }
                None => feeds
                    .get(name)
                    .or_else(|| self.initializers.get(name))
                    .ok_or_else(|| Error::inference(format!("missing graph output `{name}`")))?
                    .clone(),
            };
            result.insert(name.clone(), t);
        }
        Ok(result)
    }
}

/// Mutable per-run state shared by node execution.
struct Run<'a, 'b> {
    env: &'a mut HashMap<String, Val>,
    dc: Option<DevCtx<'b>>,
    rng: &'a mut Rng,
}

fn resolve_srcs<'a>(
    node: &'a GraphNode,
    env: &'a HashMap<String, Val>,
    feeds: &'a HashMap<String, Tensor>,
    inits: &'a HashMap<String, Tensor>,
) -> Result<Vec<Option<Src<'a>>>> {
    let mut srcs = Vec::with_capacity(node.inputs.len());
    for inp in &node.inputs {
        if inp.is_empty() {
            srcs.push(None);
            continue;
        }
        if let Some(v) = env.get(inp) {
            srcs.push(Some(Src::Env(inp.as_str(), v)));
        } else if let Some(t) = feeds.get(inp) {
            srcs.push(Some(Src::Feed(inp.as_str(), t)));
        } else if let Some(t) = inits.get(inp) {
            srcs.push(Some(Src::Init(inp.as_str(), t)));
        } else {
            return Err(Error::inference(format!(
                "{} `{}`: missing input `{inp}`",
                node.op_type, node.name
            )));
        }
    }
    Ok(srcs)
}
