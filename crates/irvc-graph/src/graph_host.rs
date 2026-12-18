//! Host-side node materialisation and source resolution.

use std::borrow::Cow;
use std::collections::HashMap;

use irvc_backend::DeviceExec;
use irvc_core::{Error, Result, Tensor};

use crate::device::{self, Src, Val};
use crate::exec::{self, ExecCtx};
use crate::graph_run::{Run, RunCfg};
use crate::rng::Rng;
use crate::{Graph, GraphNode};

pub(super) struct HostInputs<'a> {
    pub(super) env: &'a HashMap<String, Val>,
    pub(super) feeds: &'a HashMap<String, Tensor>,
    pub(super) dev: Option<&'a dyn DeviceExec>,
}

impl Graph {
    pub(super) fn exec_placed(
        &self,
        ctx: &ExecCtx<'_>,
        node: &GraphNode,
        cfg: &RunCfg<'_>,
        run: &mut Run<'_, '_>,
    ) -> Result<Vec<Val>> {
        let Run { env, dc, rng } = run;
        if let Some(d) = dc.as_mut() {
            let srcs = resolve_srcs(node, env, cfg.feeds, &self.initializers)?;
            if let Some(plan) = device::plan_node(ctx, &srcs) {
                return device::exec_dev(ctx, d, &srcs, plan);
            }
        }
        let dev = dc.as_ref().map(|c| c.dev);
        let inputs = HostInputs {
            env,
            feeds: cfg.feeds,
            dev,
        };
        let outs = self.exec_host(ctx, node, &inputs, rng)?;
        Ok(outs.into_iter().map(Val::Host).collect())
    }

    fn exec_host(
        &self,
        ctx: &ExecCtx<'_>,
        node: &GraphNode,
        inputs: &HostInputs<'_>,
        rng: &mut Rng,
    ) -> Result<Vec<Tensor>> {
        let mut bufs: Vec<Option<Cow<'_, Tensor>>> = Vec::with_capacity(node.inputs.len());
        for inp in &node.inputs {
            if inp.is_empty() {
                bufs.push(None);
                continue;
            }
            if let Some(v) = inputs.env.get(inp) {
                match v {
                    Val::Host(t) => bufs.push(Some(Cow::Borrowed(t))),
                    Val::Dev(d) => {
                        let dev = inputs.dev.ok_or_else(|| {
                            Error::inference(format!("{inp}: no device to materialise host copy"))
                        })?;
                        // RandomNormalLike reads only the input's shape/dtype.
                        if node.op_type == "RandomNormalLike" {
                            let zeros = vec![0.0f32; d.numel()];
                            bufs.push(Some(Cow::Owned(Tensor::new_f32(d.shape.clone(), zeros)?)));
                        } else {
                            bufs.push(Some(Cow::Owned(dev.download(d)?)));
                        }
                    }
                }
            } else if let Some(t) = inputs.feeds.get(inp) {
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
