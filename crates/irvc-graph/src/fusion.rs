//! Static fusion plan: an activation whose only input is a `Conv` output is
//! folded into that conv's output write.
//!
//! The plan is computed once when the graph is built. The conv kernel applies
//! the activation while the accumulator is still in registers, and the
//! activation node becomes a pass-through of its input, so the activation
//! never reads or writes the tensor again.

use std::collections::{HashMap, HashSet};

use irvc_backend::Epilogue;
use irvc_core::{Error, Result};

use crate::GraphNode;
use crate::device::Val;
use crate::opspec;

/// How the executor runs the nodes of one graph.
#[derive(Debug, Default)]
pub(crate) struct Fusion {
    /// `Conv` node index -> activation its kernel applies on output.
    pub(crate) epilogue: HashMap<usize, Epilogue>,
    /// Activation node indices whose work the feeding conv already did.
    pub(crate) folded: HashSet<usize>,
}

/// What the executor does with one node under the current plan.
pub(crate) struct NodeFuse {
    /// The activation is already applied by the feeding conv: move the value
    /// across without running the node.
    pub(crate) folded: bool,
    /// Activation the conv kernel applies to its output.
    pub(crate) epilogue: Epilogue,
}

impl Fusion {
    /// Plan for node `i`; `allowed` is false for backends without device
    /// memory, where the standalone activation is already a parallel pass over
    /// the finished buffer and folding it saves nothing.
    pub(crate) fn for_node(&self, i: usize, allowed: bool) -> NodeFuse {
        if !allowed {
            return NodeFuse {
                folded: false,
                epilogue: Epilogue::None,
            };
        }
        NodeFuse {
            folded: self.folded.contains(&i),
            epilogue: self.epilogue.get(&i).copied().unwrap_or(Epilogue::None),
        }
    }
}

/// Build the plan for one graph.
pub(crate) fn plan(nodes: &[GraphNode], outputs: &[String]) -> Fusion {
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.as_str()).or_default().push(i);
            }
        }
    }
    let is_output = |name: &str| outputs.iter().any(|o| o == name);
    let mut fusion = Fusion::default();
    for (i, node) in nodes.iter().enumerate() {
        if node.op_type != "Conv" || node.outputs.len() != 1 {
            continue;
        }
        let out = &node.outputs[0];
        if is_output(out) {
            continue;
        }
        let Some(users) = consumers.get(out.as_str()) else {
            continue;
        };
        if users.len() != 1 {
            continue;
        }
        let j = users[0];
        let act = &nodes[j];
        if act.inputs.first() != Some(out) || act.outputs.len() != 1 {
            continue;
        }
        if is_output(&act.outputs[0]) {
            continue;
        }
        let Some(ep) = opspec::epilogue_of(&act.op_type, &act.attrs) else {
            continue;
        };
        fusion.epilogue.insert(i, ep);
        fusion.folded.insert(j);
    }
    fusion
}

/// Value a folded activation node produces: its input, which the feeding conv
/// already activated. The activation has this single consumer, so the value
/// moves to the activation's output without a copy.
pub(crate) fn take_folded(env: &mut HashMap<String, Val>, node: &GraphNode) -> Result<Val> {
    let inp = node.inputs.first().ok_or_else(|| {
        Error::inference(format!("{} `{}`: missing input", node.op_type, node.name))
    })?;
    env.remove(inp).ok_or_else(|| {
        Error::inference(format!(
            "{} `{}`: folded input `{inp}` is not in the environment",
            node.op_type, node.name
        ))
    })
}
