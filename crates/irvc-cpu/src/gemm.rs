//! CPU kernels for MatMul and Gemm.

use irvc_backend::GemmAttr;
use irvc_core::{Error, Result, Tensor, broadcast_shape, broadcast_strides, strides};

use crate::par::par_rows;

/// C[m, n] = A[m, k] @ B[k, n] with row-blocked cache reuse.
const ROW_BLOCK: usize = 8;

fn matmul_rows(a: &[f32], b: &[f32], rows: &mut [f32], r0: usize, n: usize, k: usize) {
    for r in rows.chunks_mut(n) {
        r.fill(0.0);
    }
    let cnt = rows.len() / n;
    for ki in 0..k {
        let b_row = &b[ki * n..ki * n + n];
        for ri in 0..cnt {
            let av = a[(r0 + ri) * k + ki];
            if av != 0.0 {
                crate::simd::axpy(&mut rows[ri * n..(ri + 1) * n], b_row, av);
            }
        }
    }
}

pub fn matmul_2d(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    let rb = ROW_BLOCK.min(m.max(1));
    let full = (m / rb) * rb;
    if full > 0 {
        let out_full = &mut out[..full * n];
        par_rows(out_full, rb * n, |bi, block| {
            matmul_rows(a, b, block, bi * rb, n, k);
        });
    }
    if full < m {
        matmul_rows(a, b, &mut out[full * n..], full, n, k);
    }
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.rank() == 0 || b.rank() == 0 {
        return Err(Error::shape("matmul requires rank >= 1 inputs"));
    }
    let a_1d = a.rank() == 1;
    let b_1d = b.rank() == 1;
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
    let ar = a2.len();
    let br = b2.len();
    let (m, k) = (a2[ar - 2], a2[ar - 1]);
    let (kb, n) = (b2[br - 2], b2[br - 1]);
    if k != kb {
        return Err(Error::shape(format!("matmul K mismatch: {k} vs {kb}")));
    }
    let batch_a = &a2[..ar - 2];
    let batch_b = &b2[..br - 2];
    let batch = broadcast_shape(batch_a, batch_b)?;
    let sa = broadcast_strides(batch_a, &batch)?;
    let sb = broadcast_strides(batch_b, &batch)?;
    let bnum: usize = batch.iter().product();
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let mut out = vec![0.0f32; bnum * m * n];
    let mut idx = vec![0usize; batch.len()];
    for bi in 0..bnum {
        let mut oa = 0usize;
        let mut ob = 0usize;
        for d in 0..batch.len() {
            oa += idx[d] * sa[d];
            ob += idx[d] * sb[d];
        }
        let a_off = oa * m * k;
        let b_off = ob * k * n;
        matmul_2d(
            &av[a_off..a_off + m * k],
            &bv[b_off..b_off + k * n],
            &mut out[bi * m * n..(bi + 1) * m * n],
            m,
            n,
            k,
        );
        for d in (0..batch.len()).rev() {
            idx[d] += 1;
            if idx[d] < batch[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    let mut out_shape = batch;
    out_shape.push(m);
    out_shape.push(n);
    if a_1d && b_1d {
        out_shape.clear();
    } else if a_1d {
        out_shape.remove(out_shape.len() - 2);
    } else if b_1d {
        out_shape.pop();
    }
    Tensor::new_f32(out_shape, out)
}

pub fn gemm(a: &Tensor, b: &Tensor, c: Option<&Tensor>, attr: &GemmAttr) -> Result<Tensor> {
    if a.rank() != 2 || b.rank() != 2 {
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
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let a_t;
    let a_mat: &[f32] = if attr.trans_a {
        a_t = transpose2d(av, k, m);
        &a_t
    } else {
        av
    };
    let b_t;
    let b_mat: &[f32] = if attr.trans_b {
        b_t = transpose2d(bv, n, k);
        &b_t
    } else {
        bv
    };
    let mut out = vec![0.0f32; m * n];
    matmul_2d(a_mat, b_mat, &mut out, m, n, k);
    if attr.alpha != 1.0 {
        for v in out.iter_mut() {
            *v *= attr.alpha;
        }
    }
    if let Some(ct) = c {
        add_beta_c(&mut out, m, n, ct, attr.beta)?;
    }
    Tensor::new_f32(vec![m, n], out)
}

fn transpose2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    const BS: usize = 32;
    let mut i0 = 0usize;
    while i0 < rows {
        let i1 = (i0 + BS).min(rows);
        let mut j0 = 0usize;
        while j0 < cols {
            let j1 = (j0 + BS).min(cols);
            for i in i0..i1 {
                for j in j0..j1 {
                    out[j * rows + i] = src[i * cols + j];
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }
    out
}

fn add_beta_c(out: &mut [f32], m: usize, n: usize, c: &Tensor, beta: f32) -> Result<()> {
    let cv = c.as_f32()?;
    if beta == 0.0 {
        return Ok(());
    }
    if cv.len() == m * n {
        for (o, &v) in out.iter_mut().zip(cv) {
            *o += beta * v;
        }
        return Ok(());
    }
    if cv.len() == n {
        for row in out.chunks_mut(n) {
            for (o, &v) in row.iter_mut().zip(cv) {
                *o += beta * v;
            }
        }
        return Ok(());
    }
    if cv.len() == m {
        for (mi, row) in out.chunks_mut(n).enumerate() {
            let add = beta * cv[mi];
            for o in row.iter_mut() {
                *o += add;
            }
        }
        return Ok(());
    }
    if cv.len() == 1 {
        let add = beta * cv[0];
        for o in out.iter_mut() {
            *o += add;
        }
        return Ok(());
    }
    let out_shape = [m, n];
    let bs = broadcast_strides(&c.shape, &out_shape)?;
    let c_str = strides(&c.shape);
    let _ = c_str;
    for mi in 0..m {
        for ni in 0..n {
            let ci = [mi, ni];
            let off: usize = ci.iter().zip(&bs).map(|(i, s)| i * s).sum();
            out[mi * n + ni] += beta * cv[off.min(cv.len() - 1)];
        }
    }
    Ok(())
}
