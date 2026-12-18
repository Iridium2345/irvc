//! CPU kernels for MatMul and Gemm built on the shared micro-tile kernel.

mod narrow;
mod output;
mod product;
mod skinny;

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_backend::GemmAttr;
use irvc_core::{Error, Result, Tensor, broadcast_shape, broadcast_strides};

use crate::par::par_rows;
use output::add_beta_c;
pub(crate) use product::Product;
use product::{product, product_serial};

/// Dense strided product into `out` on the shared micro-tile kernel.
pub(crate) fn dense_product(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    product(p, out)
}

/// Operands of one batch of a batched product.
fn batch_product<'a>(
    src: (&'a [f32], &'a [f32]),
    bi: usize,
    batch: &[usize],
    strides: (&[usize], &[usize]),
    dims: (usize, usize, usize),
) -> Product<'a> {
    let (av, bv) = src;
    let (sa, sb) = strides;
    let (m, n, k) = dims;
    let mut oa = 0usize;
    let mut ob = 0usize;
    let mut rest = bi;
    for d in (0..batch.len()).rev() {
        let i = rest % batch[d];
        rest /= batch[d];
        oa += i * sa[d];
        ob += i * sb[d];
    }
    Product {
        a: &av[oa * m * k..oa * m * k + m * k],
        a_row: k,
        a_k: 1,
        b: &bv[ob * k * n..ob * k * n + k * n],
        b_row: n,
        b_col: 1,
        m,
        n,
        k,
    }
}

/// Shape of the matmul output: the batch shape plus `m x n`, with the
/// rank-1 operand dimensions squeezed out.
fn finish_matmul(
    out: Vec<f32>,
    mut out_shape: Vec<usize>,
    dims: (usize, usize),
    rank1: (bool, bool),
) -> Result<Tensor> {
    let (m, n) = dims;
    let (a_1d, b_1d) = rank1;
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

/// Batched matmul over `out` with one task per batch.
fn matmul_by_batch(
    src: (&[f32], &[f32]),
    out: &mut [f32],
    batch: &[usize],
    strides: (&[usize], &[usize]),
    dims: (usize, usize, usize),
) -> Result<()> {
    let (m, n, _k) = dims;
    let bnum: usize = batch.iter().product();
    if bnum >= 2 && bnum >= crate::par::threads() / 2 {
        let failed = AtomicBool::new(false);
        par_rows(out, m * n, |bi, chunk| {
            let p = batch_product(src, bi, batch, strides, dims);
            if product_serial(&p, chunk).is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.load(Ordering::Relaxed) {
            return Err(Error::shape("matmul tile out of bounds"));
        }
        return Ok(());
    }
    for bi in 0..bnum {
        let p = batch_product(src, bi, batch, strides, dims);
        product(&p, &mut out[bi * m * n..(bi + 1) * m * n])?;
    }
    Ok(())
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.rank() == 0 || b.rank() == 0 {
        return Err(Error::shape("matmul requires rank >= 1 inputs"));
    }
    let a_1d = a.rank() == 1;
    let b_1d = b.rank() == 1;
    let a2 = if a_1d {
        vec![1, a.shape[0]]
    } else {
        a.shape.clone()
    };
    let b2 = if b_1d {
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
    let sa = broadcast_strides(batch_a, &batch)?;
    let sb = broadcast_strides(batch_b, &batch)?;
    let bnum: usize = batch.iter().product();
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let mut out = vec![0.0f32; bnum * m * n];
    run_matmul((av, bv), &mut out, &batch, (&sa, &sb), (m, n, k))?;
    finish_matmul(out, batch, (m, n), (a_1d, b_1d))
}

/// Resolve the flattened single-row batch or the general batched product.
fn run_matmul(
    src: (&[f32], &[f32]),
    out: &mut [f32],
    batch: &[usize],
    strides: (&[usize], &[usize]),
    dims: (usize, usize, usize),
) -> Result<()> {
    let (av, bv) = src;
    let (sa, sb) = strides;
    let (m, n, k) = dims;
    let bnum: usize = batch.iter().product();
    // Batched single-row products against a shared right operand flatten into
    // one dense product: contiguous `A[b, 0, k]` batches are `A[b, k]`.
    if m == 1 && bnum > 1 && sb.iter().all(|&s| s == 0) && sa.iter().product::<usize>() == 1 {
        let p = Product {
            a: &av[..bnum * k],
            a_row: k,
            a_k: 1,
            b: &bv[..k * n],
            b_row: n,
            b_col: 1,
            m: bnum,
            n,
            k,
        };
        return product(&p, &mut out[..bnum * n]);
    }
    matmul_by_batch((av, bv), out, batch, strides, dims)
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
    let mut out = vec![0.0f32; m * n];
    let (a_row, a_k) = if attr.trans_a { (1, m) } else { (k, 1) };
    let (b_row, b_col) = if attr.trans_b { (1, k) } else { (n, 1) };
    let p = Product {
        a: av,
        a_row,
        a_k,
        b: bv,
        b_row,
        b_col,
        m,
        n,
        k,
    };
    product(&p, &mut out)?;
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
