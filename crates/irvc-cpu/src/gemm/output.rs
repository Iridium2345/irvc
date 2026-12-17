//! Gemm C-operand accumulation (`alpha * A @ B + beta * C`).

use irvc_core::{Error, Result, Tensor, broadcast_strides};

fn add_flat(out: &mut [f32], cv: &[f32], apply: impl Fn(&mut f32, f32)) {
    for (o, &v) in out.iter_mut().zip(cv) {
        apply(o, v);
    }
}

/// `out += beta * C` for a dense `m x n` output and any broadcastable `C`.
pub(super) fn add_beta_c(out: &mut [f32], m: usize, n: usize, c: &Tensor, beta: f32) -> Result<()> {
    let cv = c.as_f32()?;
    if beta == 0.0 {
        return Ok(());
    }
    let add = |o: &mut f32, v: f32| *o += beta * v;
    if cv.len() == m * n {
        add_flat(out, cv, add);
        return Ok(());
    }
    if cv.len() == n {
        for row in out.chunks_mut(n) {
            add_flat(row, cv, add);
        }
        return Ok(());
    }
    if cv.len() == m {
        for (mi, row) in out.chunks_mut(n).enumerate() {
            let offset = beta * cv[mi];
            for o in row.iter_mut() {
                *o += offset;
            }
        }
        return Ok(());
    }
    if cv.len() == 1 {
        let offset = beta * cv[0];
        for o in out.iter_mut() {
            *o += offset;
        }
        return Ok(());
    }
    add_broadcast(out, (m, n), c, cv, beta)
}

fn add_broadcast(
    out: &mut [f32],
    dims: (usize, usize),
    c: &Tensor,
    cv: &[f32],
    beta: f32,
) -> Result<()> {
    if cv.is_empty() {
        return Err(Error::shape("gemm C operand is empty"));
    }
    let (m, n) = dims;
    let bs = broadcast_strides(&c.shape, &[m, n])?;
    for mi in 0..m {
        for ni in 0..n {
            let off: usize = mi * bs[0] + ni * bs[1];
            out[mi * n + ni] += beta * cv[off];
        }
    }
    Ok(())
}
