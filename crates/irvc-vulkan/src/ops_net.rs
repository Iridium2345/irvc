//! Vulkan matmul/gemm and GRU kernels over device-resident tensors.
//!
//! MatMul and Gemm share the tiled `gemm.comp` shader: batched broadcast
//! strides cover MatMul, and alpha/beta/transpose flags cover Gemm.

use irvc_backend::{DevGruOutput, DevTensor, GemmAttr, GruAttr};
use irvc_core::{Error, Result, broadcast_shape, broadcast_strides};

use crate::Shader;
use crate::batch::Launch;
use crate::vk::VkCtx;

fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn one(mut outs: Vec<DevTensor>) -> Result<DevTensor> {
    outs.pop()
        .ok_or_else(|| Error::backend("vulkan dispatch returned no output"))
}

fn groups_for(m: usize, n: usize, z: usize) -> Result<[u32; 3]> {
    let z = u32::try_from(z).map_err(|_| Error::shape("gemm batch count overflow"))?;
    if m == 0 || n == 0 {
        return Err(Error::shape("gemm output has a zero dimension"));
    }
    Ok([ceil_div(n, 64), ceil_div(m, 64), z])
}

fn gemm_params(m: usize, n: usize, k: usize, flags: u32, alpha: f32, beta: f32) -> Vec<u32> {
    vec![
        m as u32,
        n as u32,
        k as u32,
        flags,
        alpha.to_bits(),
        beta.to_bits(),
        0,
        1,
        0,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

pub(crate) fn matmul_op(ctx: &mut VkCtx, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
    if a.shape.is_empty() || b.shape.is_empty() {
        return Err(Error::shape("matmul requires rank >= 1 inputs"));
    }
    let a_1d = a.shape.len() == 1;
    let b_1d = b.shape.len() == 1;
    let a2: Vec<usize> = if a_1d {
        vec![1, a.shape[0]]
    } else {
        a.shape.clone()
    };
    let b2: Vec<usize> = if b_1d {
        vec![b.shape[0], 1]
    } else {
        b.shape.clone()
    };
    let (ar, br) = (a2.len(), b2.len());
    let (m, k) = (a2[ar - 2], a2[ar - 1]);
    let (kb, n) = (b2[br - 2], b2[br - 1]);
    if k != kb {
        return Err(Error::shape(format!("matmul K mismatch: {k} vs {kb}")));
    }
    let batch_a = &a2[..ar - 2];
    let batch_b = &b2[..br - 2];
    let batch = broadcast_shape(batch_a, batch_b)?;
    if batch.len() > 4 {
        return Err(Error::unsupported("vulkan matmul batch rank > 4"));
    }
    let sa = broadcast_strides(batch_a, &batch)?;
    let sb = broadcast_strides(batch_b, &batch)?;
    let bnum: usize = batch.iter().product();
    let groups = groups_for(m, n, bnum)?;
    let mut params = vec![
        m as u32,
        n as u32,
        k as u32,
        0,
        1.0f32.to_bits(),
        0,
        0,
        bnum as u32,
        batch.len() as u32,
    ];
    for d in 0..4 {
        params.push(batch.get(d).copied().unwrap_or(1) as u32);
    }
    for (d, v) in sa.iter().chain(std::iter::repeat(&0)).take(4).enumerate() {
        params.push(if d < batch.len() {
            (v * m * k) as u32
        } else {
            0
        });
    }
    for (d, v) in sb.iter().chain(std::iter::repeat(&0)).take(4).enumerate() {
        params.push(if d < batch.len() {
            (v * k * n) as u32
        } else {
            0
        });
    }
    let out_shape = matmul_out_shape(&batch, m, n, a_1d, b_1d, &a.shape, b.shape[0]);
    let outs = ctx.launch(&Launch {
        shader: Shader::Gemm,
        groups,
        ins: [Some(a), Some(b), None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

fn matmul_out_shape(
    batch: &[usize],
    m: usize,
    n: usize,
    a_1d: bool,
    b_1d: bool,
    a_shape: &[usize],
    _b0: usize,
) -> Vec<usize> {
    if a_1d && b_1d {
        return Vec::new();
    }
    let mut out_shape = batch.to_vec();
    if a_1d {
        out_shape.push(n);
    } else if b_1d {
        out_shape.push(m);
    } else {
        let _ = a_shape;
        out_shape.push(m);
        out_shape.push(n);
    }
    out_shape
}

pub(crate) fn gemm_op(
    ctx: &mut VkCtx,
    a: &DevTensor,
    b: &DevTensor,
    c: Option<&DevTensor>,
    attr: &GemmAttr,
) -> Result<DevTensor> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(Error::shape("gemm requires 2-D inputs"));
    }
    let (m, k) = if attr.trans_a {
        (a.shape[1], a.shape[0])
    } else {
        (a.shape[0], a.shape[1])
    };
    let (kb, n) = if attr.trans_b {
        (b.shape[1], b.shape[0])
    } else {
        (b.shape[0], b.shape[1])
    };
    if k != kb {
        return Err(Error::shape(format!("gemm K mismatch: {k} vs {kb}")));
    }
    let mut cmode = 0u32;
    if let Some(ct) = c
        && attr.beta != 0.0
    {
        cmode = match ct.numel() {
            x if x == m * n => 4,
            x if x == n => 2,
            x if x == m => 3,
            1 => 1,
            _ => return Err(Error::unsupported("vulkan gemm C broadcast shape")),
        };
    }
    let flags = u32::from(attr.trans_a) | (u32::from(attr.trans_b) << 1);
    let mut params = gemm_params(m, n, k, flags, attr.alpha, attr.beta);
    params[6] = cmode;
    let groups = groups_for(m, n, 1)?;
    let out_shape = vec![m, n];
    let outs = ctx.launch(&Launch {
        shader: Shader::Gemm,
        groups,
        ins: [Some(a), Some(b), c, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn gru_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    w: &DevTensor,
    r: &DevTensor,
    b: &DevTensor,
    attr: &GruAttr,
) -> Result<DevGruOutput> {
    let h = attr.hidden_size;
    if attr.layout != 0 {
        return Err(Error::unsupported("vulkan GRU layout=1"));
    }
    if h == 0 || h > 256 {
        return Err(Error::unsupported(&format!(
            "vulkan GRU hidden_size {h} (must be 1..=256)"
        )));
    }
    let bidir = attr.direction == "bidirectional";
    let reverse_only = attr.direction == "reverse";
    if attr.direction != "forward" && !bidir && !reverse_only {
        return Err(Error::params(format!(
            "unknown GRU direction {}",
            attr.direction
        )));
    }
    let dirs = if bidir { 2 } else { 1 };
    if x.shape.len() != 3 {
        return Err(Error::shape("GRU expects rank-3 input"));
    }
    let (seq, batch, input) = (x.shape[0], x.shape[1], x.shape[2]);
    if w.shape != vec![dirs, 3 * h, input]
        || r.shape != vec![dirs, 3 * h, h]
        || b.shape != vec![dirs, 6 * h]
    {
        return Err(Error::shape(format!(
            "GRU weight shapes {:?} {:?} {:?} mismatch for dirs={dirs} h={h} input={input}",
            w.shape, r.shape, b.shape
        )));
    }
    let params = [
        seq as u32,
        batch as u32,
        input as u32,
        h as u32,
        dirs as u32,
        u32::from(attr.linear_before_reset),
        u32::from(reverse_only),
    ];
    let y_shape = vec![seq, dirs, batch, h];
    let yh_shape = vec![dirs, batch, h];
    let groups = [
        u32::try_from(dirs * batch).map_err(|_| Error::shape("GRU batch overflow"))?,
        1,
        1,
    ];
    let outs = ctx.launch(&Launch {
        shader: Shader::Gru,
        groups,
        ins: [Some(x), Some(w), Some(r), Some(b)],
        params: &params,
        out_shapes: &[y_shape.clone(), yh_shape.clone()],
    })?;
    if outs.len() != 2 {
        return Err(Error::backend("vulkan GRU returned wrong output count"));
    }
    let mut it = outs.into_iter();
    let y = it.next().expect("two outputs");
    let y_h = it.next().expect("two outputs");
    Ok(DevGruOutput { y, y_h })
}
