//! Graph execution path: run setup, node loop and placement helpers.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use irvc_backend::{Backend, DeviceExec};
use irvc_core::{Error, Result, Tensor};

use crate::device::{DevCtx, Val};
use crate::exec::ExecCtx;
use crate::rng::Rng;
use crate::{Graph, GraphNode, OpTiming};

pub(super) struct Run<'a, 'b> {
    pub(super) env: &'a mut HashMap<String, Val>,
    pub(super) dc: Option<DevCtx<'b>>,
    pub(super) rng: &'a mut Rng,
}

/// Per-run feed handles and liveness information derived from the graph.
pub(super) struct RunCfg<'a> {
    pub(super) feeds: &'a HashMap<String, Tensor>,
    pub(super) backend: &'a dyn Backend,
    last_use: HashMap<&'a str, usize>,
    output_names: HashSet<&'a str>,
}

impl<'a> RunCfg<'a> {
    fn new(
        nodes: &'a [GraphNode],
        outputs: &'a [String],
        feeds: &'a HashMap<String, Tensor>,
        backend: &'a dyn Backend,
    ) -> Self {
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (i, node) in nodes.iter().enumerate() {
            for inp in &node.inputs {
                if !inp.is_empty() {
                    last_use.insert(inp.as_str(), i);
                }
            }
        }
        let output_names: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
        Self {
            feeds,
            backend,
            last_use,
            output_names,
        }
    }
}

impl Graph {
    pub(super) fn run_inner(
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
        let cfg = RunCfg::new(&self.nodes, &self.outputs, feeds, backend);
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
        let mut small = self
            .small
            .lock()
            .map_err(|_| Error::inference("graph small-const cache mutex poisoned"))?;
        if let Some(d) = dev {
            crate::device::prune_caches(&mut weights, &mut small, d);
        }
        let outcome = {
            let mut run = Run {
                env: &mut env,
                dc: dev.map(|d| DevCtx::new(d, &mut weights, &mut small)),
                rng: &mut rng,
            };
            let outcome = self.run_nodes(&cfg, &mut run, &mut timings);
            if let Some(dc) = run.dc.as_mut() {
                dc.finish();
            }
            outcome
        };
        let collected = self.finish_run(&cfg, outcome, &mut env, dev);
        drop(weights);
        drop(small);
        collected
    }

    fn finish_run(
        &self,
        cfg: &RunCfg<'_>,
        outcome: Result<()>,
        env: &mut HashMap<String, Val>,
        dev: Option<&dyn DeviceExec>,
    ) -> Result<HashMap<String, Tensor>> {
        let collected = match outcome {
            Ok(()) => self.collect_outputs(cfg.feeds, env, dev),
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
        collected
    }

    fn run_nodes(
        &self,
        cfg: &RunCfg<'_>,
        run: &mut Run<'_, '_>,
        timings: &mut Option<&mut Vec<OpTiming>>,
    ) -> Result<()> {
        for (i, node) in self.nodes.iter().enumerate() {
            let outs = self.exec_timed(i, node, cfg, run, timings)?;
            let n_out = node.outputs.iter().filter(|o| !o.is_empty()).count();
            if outs.len() != n_out {
                return Err(Error::inference(format!(
                    "node `{}` ({}) produced {} outputs, expected {n_out}",
                    node.name,
                    node.op_type,
                    outs.len()
                )));
            }
            store_outputs(run, node, outs);
            release_dead_inputs(run, node, i, cfg);
        }
        Ok(())
    }

    fn exec_timed(
        &self,
        idx: usize,
        node: &GraphNode,
        cfg: &RunCfg<'_>,
        run: &mut Run<'_, '_>,
        timings: &mut Option<&mut Vec<OpTiming>>,
    ) -> Result<Vec<Val>> {
        // The fold pays off only on a device, where the standalone activation
        // is its own dispatch over a buffer a conv just wrote.
        let fold = cfg.backend.device_exec().is_some();
        let fuse = self.fusion.for_node(idx, fold);
        if fuse.folded {
            return crate::fusion::take_folded(run.env, node).map(|v| vec![v]);
        }
        let n_out = node.outputs.iter().filter(|o| !o.is_empty()).count();
        let ctx = ExecCtx {
            op_type: &node.op_type,
            name: &node.name,
            attrs: &node.attrs,
            n_outputs: n_out,
            backend: cfg.backend,
            epilogue: fuse.epilogue,
        };
        let started = Instant::now();
        let outs = self.exec_placed(&ctx, node, cfg, run).map_err(|e| {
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
        Ok(outs)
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

fn store_outputs(run: &mut Run<'_, '_>, node: &GraphNode, outs: Vec<Val>) {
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
}

fn release_dead_inputs(run: &mut Run<'_, '_>, node: &GraphNode, i: usize, cfg: &RunCfg<'_>) {
    for inp in &node.inputs {
        if inp.is_empty() || cfg.last_use.get(inp.as_str()) != Some(&i) {
            continue;
        }
        if cfg.output_names.contains(inp.as_str()) {
            continue;
        }
        if let Some(v) = run.env.remove(inp)
            && let Some(dc) = run.dc.as_mut()
        {
            if let Val::Dev(d) = v {
                dc.dev.release(d);
            }
            dc.release_temp(inp);
        }
    }
}
