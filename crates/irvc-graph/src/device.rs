//! Device-resident graph execution.
//!
//! Values produced by backend kernels stay in device memory between nodes as
//! [`DevTensor`] handles; host-only nodes materialise host copies explicitly and
//! the results are uploaded again when a device node consumes them. Metadata
//! ops that only relabel shapes (`Identity`, `Reshape`, `Unsqueeze`, `Squeeze`,
//! `Shape`) operate on the handle without moving data.

use std::collections::HashMap;

use irvc_backend::{DevTensor, DeviceExec, UnaryOp};
use irvc_core::{DType, Error, Result, Tensor};

use crate::device_data;
use crate::exec::ExecCtx;
use crate::host_ops;
use crate::opspec;

/// A tensor value in the graph environment.
pub(crate) enum Val {
    Host(Tensor),
    Dev(DevTensor),
}

/// Where an input name resolves for the current node.
pub(crate) enum Src<'a> {
    Env(&'a str, &'a Val),
    Feed(&'a str, &'a Tensor),
    Init(&'a str, &'a Tensor),
}

impl Src<'_> {
    pub(crate) fn dtype(&self) -> DType {
        match self {
            Self::Env(_, Val::Host(t)) => t.dtype(),
            Self::Env(_, Val::Dev(_)) => DType::F32,
            Self::Feed(_, t) | Self::Init(_, t) => t.dtype(),
        }
    }

    pub(crate) fn host(&self) -> Option<&Tensor> {
        match self {
            Self::Env(_, Val::Host(t)) => Some(t),
            Self::Env(_, Val::Dev(_)) => None,
            Self::Feed(_, t) | Self::Init(_, t) => Some(t),
        }
    }

    /// Logical shape of the value, host- or device-resident.
    pub(crate) fn shape(&self) -> Option<&[usize]> {
        match self {
            Self::Env(_, Val::Host(t)) => Some(&t.shape),
            Self::Env(_, Val::Dev(d)) => Some(&d.shape),
            Self::Feed(_, t) | Self::Init(_, t) => Some(&t.shape),
        }
    }
}

/// Per-run device state: persistent weight handles plus uploads of host values
/// consumed by device nodes (released at the end of the run).
pub(crate) struct DevCtx<'a> {
    pub(crate) dev: &'a dyn DeviceExec,
    pub(crate) owner: u64,
    pub(crate) weights: &'a mut HashMap<(u64, String), DevTensor>,
    pub(crate) temps: HashMap<String, DevTensor>,
}

impl<'a> DevCtx<'a> {
    pub(crate) fn new(
        dev: &'a dyn DeviceExec,
        weights: &'a mut HashMap<(u64, String), DevTensor>,
    ) -> Self {
        let owner = dev.device_id();
        Self {
            dev,
            owner,
            weights,
            temps: HashMap::new(),
        }
    }

    fn upload_temp(&mut self, name: &str, t: &Tensor) -> Result<()> {
        if self.temps.contains_key(name) {
            return Ok(());
        }
        let d = self.dev.upload(t)?;
        self.temps.insert(name.to_string(), d);
        Ok(())
    }

    fn upload_weight(&mut self, name: &str, t: &Tensor) -> Result<()> {
        let key = (self.owner, name.to_string());
        if self.weights.contains_key(&key) {
            return Ok(());
        }
        let d = self.dev.upload(t)?;
        self.weights.insert(key, d);
        Ok(())
    }

    /// Ensure the data inputs at `idxs` have device handles.
    pub(crate) fn ensure(&mut self, idxs: &[usize], srcs: &[Option<Src<'_>>]) -> Result<()> {
        for &i in idxs {
            match srcs.get(i) {
                Some(Some(Src::Env(name, Val::Host(t)))) => self.upload_temp(name, t)?,
                Some(Some(Src::Feed(name, t))) => self.upload_temp(name, t)?,
                Some(Some(Src::Init(name, t))) => self.upload_weight(name, t)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn get<'b>(&'b self, src: &'b Option<Src<'_>>) -> Result<&'b DevTensor> {
        match src {
            Some(Src::Env(_, Val::Dev(d))) => Ok(d),
            Some(Src::Env(n, Val::Host(_))) | Some(Src::Feed(n, _)) => self
                .temps
                .get(*n)
                .ok_or_else(|| Error::backend(format!("device upload `{n}` missing"))),
            Some(Src::Init(n, _)) => self
                .weights
                .get(&(self.owner, n.to_string()))
                .ok_or_else(|| Error::backend(format!("device weight `{n}` missing"))),
            None => Err(Error::inference("missing device input")),
        }
    }

    pub(crate) fn req<'b>(
        &'b self,
        srcs: &'b [Option<Src<'_>>],
        i: usize,
        op: &str,
        name: &str,
    ) -> Result<&'b DevTensor> {
        match srcs.get(i) {
            Some(d) => self.get(d),
            None => Err(Error::inference(format!(
                "{op} `{name}`: missing input {i}"
            ))),
        }
    }

    /// Release the per-run upload for `name` once its value is dead.
    pub(crate) fn release_temp(&mut self, name: &str) {
        if let Some(d) = self.temps.remove(name) {
            self.dev.release(d);
        }
    }

    /// Release every per-run upload; cached weights stay resident.
    pub(crate) fn finish(&mut self) {
        for (_, d) in self.temps.drain() {
            self.dev.release(d);
        }
    }
}

/// Whether the source at `s` holds F32 data (device handles are F32).
pub(crate) fn is_f32(s: Option<&Option<Src<'_>>>) -> bool {
    matches!(s, Some(Some(src)) if src.dtype() == DType::F32)
}

fn is_dev(s: Option<&Option<Src<'_>>>) -> bool {
    matches!(s, Some(Some(Src::Env(_, Val::Dev(_)))))
}

/// Placement decision for one node on the device path.
pub(crate) enum DevPlan {
    /// A kernel from the device op table.
    Kernel,
    /// A data-movement op with its validated plan.
    Data(device_data::DataPlan),
}

/// Placement decision for a node: `None` keeps the node on the host path.
pub(crate) fn plan_node(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> Option<DevPlan> {
    if let Some(p) = device_data::plan(ctx, srcs) {
        return Some(DevPlan::Data(p));
    }
    can_run_dev(ctx, srcs).then_some(DevPlan::Kernel)
}

/// Whether the node can run on the device with the given inputs.
pub(crate) fn can_run_dev(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> bool {
    let op = ctx.op_type;
    let at = |i: usize| srcs.get(i);
    if opspec::unary_from_name(op).is_some() || op == "LeakyRelu" {
        return is_f32(at(0));
    }
    if opspec::binary_from_name(op).is_some() {
        return is_f32(at(0)) && is_f32(at(1));
    }
    match op {
        "Identity" | "Shape" => is_dev(at(0)),
        "Cast" => is_dev(at(0)) && ctx.attrs.int("to") == Some(1),
        "Reshape" | "Unsqueeze" | "Squeeze" => is_dev(at(0)),
        "ReduceMean" | "ReduceSum" | "Softmax" | "AveragePool" => is_f32(at(0)),
        "Resize" => {
            is_f32(at(0))
                && at(3).is_none_or(|s| s.is_none())
                && at(2)
                    .and_then(|s| s.as_ref().and_then(|x| x.host()))
                    .or_else(|| at(1).and_then(|s| s.as_ref().and_then(|x| x.host())))
                    .is_some()
        }
        "Conv" | "ConvTranspose" | "MatMul" | "Gemm" => is_f32(at(0)) && is_f32(at(1)),
        "LayerNormalization" => {
            ctx.n_outputs == 1 && is_f32(at(0)) && is_f32(at(1)) && is_f32(at(2))
        }
        "InstanceNormalization" => is_f32(at(0)) && is_f32(at(1)) && is_f32(at(2)),
        "GRU" => (0..4).all(|i| is_f32(at(i))),
        _ => false,
    }
}

/// Execute a device-planned node; returns the node outputs in device memory
/// (except `Shape`/`Cast`-like metadata results, which are host tensors).
pub(crate) fn exec_dev(
    ctx: &ExecCtx<'_>,
    dc: &mut DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
    plan: DevPlan,
) -> Result<Vec<Val>> {
    let op = ctx.op_type;
    if let DevPlan::Data(p) = &plan {
        return device_data::exec(ctx, dc, srcs, p);
    }
    if op == "Identity" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let out = dc.dev.view(x, x.shape.clone())?;
        return Ok(vec![Val::Dev(out)]);
    }
    if op == "Shape" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let dims = opspec::shape_dims(ctx.attrs, &x.shape, ctx.name)?;
        return Ok(vec![Val::Host(Tensor::new_i64(vec![dims.len()], dims)?)]);
    }
    if op == "Cast" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let out = dc.dev.view(x, x.shape.clone())?;
        return Ok(vec![Val::Dev(out)]);
    }
    if matches!(op, "Reshape" | "Unsqueeze" | "Squeeze") {
        let out = exec_meta(ctx, dc, srcs)?;
        return Ok(vec![Val::Dev(out)]);
    }
    ensure_data(op, dc, srcs)?;
    let out = exec_kernel(ctx, dc, srcs)?;
    Ok(out.into_iter().map(Val::Dev).collect())
}

/// Data inputs a device kernel reads as device tensors.
fn data_inputs(op: &str) -> Vec<usize> {
    match op {
        "LeakyRelu" | "ReduceMean" | "ReduceSum" | "Softmax" | "AveragePool" | "Resize" => vec![0],
        "LayerNormalization" | "InstanceNormalization" => vec![0, 1, 2],
        "Conv" | "ConvTranspose" | "Gemm" => vec![0, 1, 2],
        "MatMul" => vec![0, 1],
        "GRU" => vec![0, 1, 2, 3],
        _ if opspec::unary_from_name(op).is_some() => vec![0],
        _ if opspec::binary_from_name(op).is_some() => vec![0, 1],
        _ => Vec::new(),
    }
}

fn ensure_data(op: &str, dc: &mut DevCtx<'_>, srcs: &[Option<Src<'_>>]) -> Result<()> {
    let idxs = data_inputs(op);
    dc.ensure(&idxs, srcs)
}

fn exec_meta(ctx: &ExecCtx<'_>, dc: &DevCtx<'_>, srcs: &[Option<Src<'_>>]) -> Result<DevTensor> {
    let op = ctx.op_type;
    let x = dc.req(srcs, 0, op, ctx.name)?;
    let host_ints = |i: usize| -> Result<Option<Vec<i64>>> {
        match srcs.get(i) {
            Some(Some(src)) => match src.host() {
                Some(t) => Ok(Some(t.to_i64_vec()?)),
                None => Err(Error::inference(format!(
                    "{op} `{}`: input {i} must be host-resident",
                    ctx.name
                ))),
            },
            _ => Ok(None),
        }
    };
    let shape = match op {
        "Reshape" => {
            let sh = host_ints(1)?
                .ok_or_else(|| Error::inference(format!("{op} `{}`: missing input 1", ctx.name)))?;
            let allowzero = ctx.attrs.int_or("allowzero", 0) != 0;
            host_ops::reshape_shape(&x.shape, &sh, allowzero)?
        }
        "Unsqueeze" => {
            let axes = match host_ints(1)? {
                Some(v) => v,
                None => ctx.attrs.required_ints("axes", op)?,
            };
            host_ops::unsqueeze_shape(&x.shape, &axes)?
        }
        "Squeeze" => {
            let axes = host_ints(1)?;
            host_ops::squeeze_shape(&x.shape, axes.as_deref())?
        }
        other => return Err(Error::unsupported(other)),
    };
    dc.dev.view(x, shape)
}

fn exec_kernel(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if let Some(u) = opspec::unary_from_name(op) {
        let x = dc.req(srcs, 0, op, name)?;
        return Ok(vec![dc.dev.unary(u, x)?]);
    }
    if op == "LeakyRelu" {
        let x = dc.req(srcs, 0, op, name)?;
        let alpha = ctx.attrs.float_or("alpha", 0.01);
        return Ok(vec![dc.dev.unary(UnaryOp::LeakyRelu(alpha), x)?]);
    }
    if let Some(b) = opspec::binary_from_name(op) {
        let a = dc.req(srcs, 0, op, name)?;
        let c = dc.req(srcs, 1, op, name)?;
        return Ok(vec![dc.dev.binary(b, a, c)?]);
    }
    exec_kernel_edge(ctx, dc, srcs)
}

fn exec_kernel_edge(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let dev = dc.dev;
    match op {
        "ReduceMean" | "ReduceSum" => {
            let x = dc.req(srcs, 0, op, name)?;
            let axes_in = match srcs.get(1) {
                Some(Some(s)) => match s.host() {
                    Some(t) => Some(t.to_i64_vec()?),
                    None => {
                        return Err(Error::inference(format!(
                            "{op} `{name}`: axes input must be host-resident"
                        )));
                    }
                },
                _ => None,
            };
            let Some((rop, axes)) = opspec::reduce_plan(ctx.attrs, op, x.shape.len(), axes_in)?
            else {
                return Ok(vec![dev.view(x, x.shape.clone())?]);
            };
            let keepdims = ctx.attrs.int_or("keepdims", 1) != 0;
            Ok(vec![dev.reduce(rop, x, &axes, keepdims)?])
        }
        "Softmax" => {
            let x = dc.req(srcs, 0, op, name)?;
            Ok(vec![dev.softmax(x, ctx.attrs.int_or("axis", -1))?])
        }
        "LayerNormalization" => {
            let x = dc.req(srcs, 0, op, name)?;
            let scale = dc.req(srcs, 1, op, name)?;
            let bias = dc.req(srcs, 2, op, name)?;
            let attr = opspec::layer_norm_attr(ctx.attrs);
            Ok(vec![dev.layer_norm(x, scale, bias, &attr)?])
        }
        "InstanceNormalization" => {
            let x = dc.req(srcs, 0, op, name)?;
            let scale = dc.req(srcs, 1, op, name)?;
            let bias = dc.req(srcs, 2, op, name)?;
            let eps = ctx.attrs.float_or("epsilon", 1e-5);
            Ok(vec![dev.instance_norm(x, scale, bias, eps)?])
        }
        "Conv" => {
            let x = dc.req(srcs, 0, op, name)?;
            let w = dc.req(srcs, 1, op, name)?;
            let b = opt_dev(dc, srcs, 2)?;
            let attr = opspec::conv_attr(ctx.attrs, x.shape.len(), &w.shape)?;
            Ok(vec![dev.conv(x, w, b, &attr)?])
        }
        "ConvTranspose" => {
            let x = dc.req(srcs, 0, op, name)?;
            let w = dc.req(srcs, 1, op, name)?;
            let b = opt_dev(dc, srcs, 2)?;
            let attr = opspec::conv_transpose_attr(ctx.attrs, x.shape.len(), &w.shape)?;
            Ok(vec![dev.conv_transpose(x, w, b, &attr)?])
        }
        "MatMul" => {
            let a = dc.req(srcs, 0, op, name)?;
            let b = dc.req(srcs, 1, op, name)?;
            Ok(vec![dev.matmul(a, b)?])
        }
        "Gemm" => {
            let a = dc.req(srcs, 0, op, name)?;
            let b = dc.req(srcs, 1, op, name)?;
            let c = opt_dev(dc, srcs, 2)?;
            let attr = opspec::gemm_attr(ctx.attrs);
            Ok(vec![dev.gemm(a, b, c, &attr)?])
        }
        "AveragePool" => {
            let x = dc.req(srcs, 0, op, name)?;
            let attr = opspec::pool_attr(ctx.attrs, op, x.shape.len())?;
            Ok(vec![dev.average_pool(x, &attr)?])
        }
        "Resize" => {
            let x = dc.req(srcs, 0, op, name)?;
            let scales_t = srcs
                .get(2)
                .and_then(|s| s.as_ref().and_then(|v| v.host()))
                .or_else(|| srcs.get(1).and_then(|s| s.as_ref().and_then(|v| v.host())))
                .ok_or_else(|| Error::inference(format!("Resize `{name}`: missing host scales")))?;
            let scales = scales_t.as_f32()?;
            let attr = opspec::resize_attr(ctx.attrs);
            Ok(vec![dev.resize(x, scales, &attr)?])
        }
        "GRU" => exec_gru(ctx, dc, srcs),
        other => Err(Error::unsupported(other)),
    }
}

fn opt_dev<'b>(
    dc: &'b DevCtx<'_>,
    srcs: &'b [Option<Src<'_>>],
    i: usize,
) -> Result<Option<&'b DevTensor>> {
    match srcs.get(i) {
        Some(Some(_)) => Ok(Some(dc.req(srcs, i, "", "")?)),
        _ => Ok(None),
    }
}

fn exec_gru(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if matches!(srcs.get(4), Some(Some(_))) {
        return Err(Error::unsupported("GRU sequence_lens"));
    }
    if let Some(Some(src)) = srcs.get(5) {
        let h0 = match src.host() {
            Some(t) => t.as_f32()?,
            None => return Err(Error::unsupported("GRU device initial_h")),
        };
        if h0.iter().any(|&v| v != 0.0) {
            return Err(Error::unsupported("GRU nonzero initial_h"));
        }
    }
    let x = dc.req(srcs, 0, op, name)?;
    let w = dc.req(srcs, 1, op, name)?;
    let r = dc.req(srcs, 2, op, name)?;
    let b = dc.req(srcs, 3, op, name)?;
    let attr = opspec::gru_attr(ctx.attrs)?;
    let out = dc.dev.gru(x, w, r, b, &attr)?;
    if ctx.n_outputs > 1 {
        Ok(vec![out.y, out.y_h])
    } else {
        dc.dev.release(out.y_h);
        Ok(vec![out.y])
    }
}
