//! Node execution dispatch: host ops, backend kernels and random ops.

mod data;
mod kernel;
mod meta;
mod random;
mod select;

use irvc_backend::{Backend, Epilogue};
use irvc_core::{DType, Error, Result, Tensor};

use crate::attrs::AttrMap;
use crate::host_tensor;
use crate::opspec::{binary_from_name, unary_from_name};
use crate::rng::Rng;

pub(super) fn req<'a>(
    ins: &[Option<&'a Tensor>],
    i: usize,
    op: &str,
    name: &str,
) -> Result<&'a Tensor> {
    match ins.get(i) {
        Some(Some(t)) => Ok(*t),
        _ => Err(Error::inference(format!(
            "{op} `{name}`: missing input {i}"
        ))),
    }
}

pub(super) fn opt<'a>(ins: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    match ins.get(i) {
        Some(Some(t)) => Some(*t),
        _ => None,
    }
}

pub(super) fn ints_arg(ins: &[Option<&Tensor>], i: usize) -> Result<Option<Vec<i64>>> {
    match opt(ins, i) {
        Some(t) => Ok(Some(t.to_i64_vec()?)),
        None => Ok(None),
    }
}

pub(super) fn const_tensor(attrs: &AttrMap) -> Result<Option<Tensor>> {
    match attrs.tensor("value") {
        Some(tp) => Ok(Some(tp.to_tensor()?)),
        None => Ok(None),
    }
}

pub struct ExecCtx<'a> {
    pub op_type: &'a str,
    pub name: &'a str,
    pub attrs: &'a AttrMap,
    pub n_outputs: usize,
    pub backend: &'a dyn Backend,
    /// Activation folded into a `Conv` kernel's output write, when the node
    /// following this conv is that activation.
    pub epilogue: Epilogue,
}

pub fn exec_node(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
    rng: &mut Rng,
) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if let Some(u) = unary_from_name(op) {
        return Ok(vec![ctx.backend.unary(u, req(ins, 0, op, name)?)?]);
    }
    if let Some(b) = binary_from_name(op) {
        let a = req(ins, 0, op, name)?;
        let c = req(ins, 1, op, name)?;
        if a.dtype() == DType::F32 && c.dtype() == DType::F32 {
            return Ok(vec![ctx.backend.binary(b, a, c)?]);
        }
        return Ok(vec![host_tensor::int_binary(op, a, c)?]);
    }
    exec_edge(ctx, ins, ins_names, rng)
}

fn exec_edge(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
    rng: &mut Rng,
) -> Result<Vec<Tensor>> {
    if let Some(out) = meta::exec(ctx, ins) {
        return out;
    }
    if let Some(out) = data::exec(ctx, ins) {
        return out;
    }
    if let Some(out) = select::exec(ctx, ins) {
        return out;
    }
    if let Some(out) = random::exec(ctx, ins, rng) {
        return out;
    }
    if let Some(out) = kernel::exec(ctx, ins, ins_names) {
        return out;
    }
    Err(Error::unsupported(ctx.op_type))
}
