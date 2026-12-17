//! Random host ops.

use irvc_core::{Error, Result, Tensor};

use super::{ExecCtx, req};
use crate::opspec::usizes;
use crate::rng::Rng;

pub(super) fn exec(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    rng: &mut Rng,
) -> Option<Result<Vec<Tensor>>> {
    let out = match ctx.op_type {
        "RandomUniform" => op_random_uniform(ctx, rng),
        "RandomNormalLike" => op_random_normal_like(ctx, ins, rng),
        _ => return None,
    };
    Some(out)
}

fn op_random_uniform(ctx: &ExecCtx<'_>, rng: &mut Rng) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let attrs = ctx.attrs;
    let shape = usizes(&attrs.required_ints("shape", op)?)?;
    if attrs.int_or("dtype", 1) != 1 {
        return Err(Error::unsupported("RandomUniform non-f32 dtype"));
    }
    let low = attrs.float_or("low", 0.0);
    let high = attrs.float_or("high", 1.0);
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|_| low + (high - low) * rng.uniform_f32())
        .collect();
    Ok(vec![Tensor::new_f32(shape, data)?])
}

fn op_random_normal_like(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    rng: &mut Rng,
) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let x = req(ins, 0, op, name)?;
    let mean = attrs.float_or("mean", 0.0);
    let scale = attrs.float_or("scale", 1.0);
    let data: Vec<f32> = (0..x.numel())
        .map(|_| mean + scale * rng.normal_f32())
        .collect();
    Ok(vec![Tensor::new_f32(x.shape.clone(), data)?])
}
