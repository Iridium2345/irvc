//! ONNX graph executor over dense host tensors and pluggable backends.

pub mod attrs;
pub mod exec;
pub mod host_ops;
pub mod host_tensor;
pub mod rng;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};
use irvc_onnx::ModelProto;

use attrs::AttrMap;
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
        let mut env: HashMap<String, Tensor> = HashMap::new();
        let mut rng = self
            .rng
            .lock()
            .map_err(|_| Error::inference("graph rng mutex poisoned"))?;
        *rng = Rng::new(self.rng_seed);
        for (i, node) in self.nodes.iter().enumerate() {
            let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(node.inputs.len());
            for inp in &node.inputs {
                if inp.is_empty() {
                    ins.push(None);
                    continue;
                }
                let t = env
                    .get(inp)
                    .or_else(|| feeds.get(inp))
                    .or_else(|| self.initializers.get(inp))
                    .ok_or_else(|| {
                        Error::inference(format!(
                            "{} `{}`: missing input `{inp}`",
                            node.op_type, node.name
                        ))
                    })?;
                ins.push(Some(t));
            }
            let n_out = node.outputs.iter().filter(|o| !o.is_empty()).count();
            let ctx = ExecCtx {
                op_type: &node.op_type,
                name: &node.name,
                attrs: &node.attrs,
                n_outputs: n_out,
                backend,
            };
            let started = std::time::Instant::now();
            let outs = exec::exec_node(&ctx, &ins, &node.inputs, &mut rng).map_err(|e| {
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
            let mut it = outs.into_iter();
            for out_name in &node.outputs {
                if out_name.is_empty() {
                    continue;
                }
                let t = it.next().ok_or_else(|| {
                    Error::inference(format!("node `{}`: output count mismatch", node.name))
                })?;
                env.insert(out_name.clone(), t);
            }
            for inp in &node.inputs {
                if inp.is_empty() {
                    continue;
                }
                if last_use.get(inp.as_str()) == Some(&i) && !output_names.contains(inp.as_str()) {
                    env.remove(inp);
                }
            }
        }
        let mut result = HashMap::new();
        for name in &self.outputs {
            let t = env
                .get(name)
                .or_else(|| feeds.get(name))
                .or_else(|| self.initializers.get(name))
                .ok_or_else(|| Error::inference(format!("missing graph output `{name}`")))?;
            result.insert(name.clone(), t.clone());
        }
        Ok(result)
    }
}
