//! ONNX graph executor over dense host tensors and pluggable backends.

pub mod attrs;
pub mod device;
mod device_data;
pub mod exec;
mod fusion;
mod graph_host;
mod graph_run;
pub mod host_ops;
pub mod host_tensor;
pub mod opspec;
pub mod rng;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use irvc_backend::{Backend, DevTensor};
use irvc_core::{Result, Tensor};
use irvc_onnx::ModelProto;

use attrs::AttrMap;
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

use device::SmallCache;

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
    small: Mutex<SmallCache>,
    fusion: fusion::Fusion,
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
        let fusion = fusion::plan(&nodes, &outputs);
        Ok(Self {
            name: g.name.clone(),
            nodes,
            initializers,
            inputs,
            outputs,
            rng_seed,
            rng: Mutex::new(Rng::new(rng_seed)),
            weights: Mutex::new(HashMap::new()),
            small: Mutex::new(HashMap::new()),
            fusion,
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
}
