//! MatMul and Gemm kernels sharing the tiled `gemm.comp` shader.

use irvc_backend::{DevTensor, GemmAttr};
use irvc_core::{Error, Result, broadcast_shape, broadcast_strides};

use crate::Shader;
use crate::batch::{Launch, one};
use crate::vk::VkCtx;

fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn groups_for(m: usize, n: usize, z: usize) -> Result<[u32; 3]> {
    let z = u32::try_from(z).map_err(|_| Error::shape("gemm batch count overflow"))?;
    if m == 0 || n == 0 {
        return Err(Error::shape("gemm output has a zero dimension"));
    }
    Ok([ceil_div(n, 64), ceil_div(m, 64), z])
}

struct GemmParams {
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    alpha: f32,
    beta: f32,
}

fn gemm_params(p: &GemmParams) -> Vec<u32> {
    vec![
        p.m as u32,
        p.n as u32,
        p.k as u32,
        p.flags,
        p.alpha.to_bits(),
        p.beta.to_bits(),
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

struct MatmulShape {
    m: usize,
    n: usize,
    k: usize,
    a_1d: bool,
    b_1d: bool,
    batch: Vec<usize>,
    sa: Vec<usize>,
    sb: Vec<usize>,
}

fn matmul_shape(a: &DevTensor, b: &DevTensor) -> Result<MatmulShape> {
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
    let batch = broadcast_shape(&a2[..ar - 2], &b2[..br - 2])?;
    if batch.len() > 4 {
        return Err(Error::unsupported("vulkan matmul batch rank > 4"));
    }
    let sa = broadcast_strides(&a2[..ar - 2], &batch)?;
    let sb = broadcast_strides(&b2[..br - 2], &batch)?;
    Ok(MatmulShape {
        m,
        n,
        k,
        a_1d,
        b_1d,
        batch,
        sa,
        sb,
    })
}

fn matmul_params(s: &MatmulShape) -> Vec<u32> {
    let bnum: usize = s.batch.iter().product();
    let mut params = vec![
        s.m as u32,
        s.n as u32,
        s.k as u32,
        0,
        1.0f32.to_bits(),
        0,
        0,
        bnum as u32,
        s.batch.len() as u32,
    ];
    for d in 0..4 {
        params.push(s.batch.get(d).copied().unwrap_or(1) as u32);
    }
    for (d, v) in s.sa.iter().chain(std::iter::repeat(&0)).take(4).enumerate() {
        params.push(if d < s.batch.len() {
            (v * s.m * s.k) as u32
        } else {
            0
        });
    }
    for (d, v) in s.sb.iter().chain(std::iter::repeat(&0)).take(4).enumerate() {
        params.push(if d < s.batch.len() {
            (v * s.k * s.n) as u32
        } else {
            0
        });
    }
    params
}

fn matmul_out_shape(batch: &[usize], m: usize, n: usize, a_1d: bool, b_1d: bool) -> Vec<usize> {
    if a_1d && b_1d {
        return Vec::new();
    }
    let mut out_shape = batch.to_vec();
    if a_1d {
        out_shape.push(n);
    } else if b_1d {
        out_shape.push(m);
    } else {
        out_shape.push(m);
        out_shape.push(n);
    }
    out_shape
}

pub(crate) fn matmul_op(ctx: &mut VkCtx, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
    let s = matmul_shape(a, b)?;
    let bnum: usize = s.batch.iter().product();
    let groups = groups_for(s.m, s.n, bnum)?;
    let params = matmul_params(&s);
    let out_shape = matmul_out_shape(&s.batch, s.m, s.n, s.a_1d, s.b_1d);
    let outs = ctx.launch(&Launch {
        shader: Shader::Gemm,
        groups,
        ins: [Some(a), Some(b), None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

fn gemm_cmode(c: Option<&DevTensor>, m: usize, n: usize, beta: f32) -> Result<u32> {
    let Some(ct) = c else {
        return Ok(0);
    };
    if beta == 0.0 {
        return Ok(0);
    }
    Ok(match ct.numel() {
        x if x == m * n => 4,
        x if x == n => 2,
        x if x == m => 3,
        1 => 1,
        _ => return Err(Error::unsupported("vulkan gemm C broadcast shape")),
    })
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
    let cmode = gemm_cmode(c, m, n, attr.beta)?;
    let flags = u32::from(attr.trans_a) | (u32::from(attr.trans_b) << 1);
    let mut params = gemm_params(&GemmParams {
        m,
        n,
        k,
        flags,
        alpha: attr.alpha,
        beta: attr.beta,
    });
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
