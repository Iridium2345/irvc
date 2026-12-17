//! Vulkan kernels for convolutions, matmul/gemm and GRU.
//!
//! Parameter-packing loops index several parallel shape/stride arrays with the
//! same dimension counter; explicit indices stay clearer than synchronized iterators.
#![allow(clippy::needless_range_loop)]

use irvc_backend::{ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, GruOutput};
use irvc_core::{Error, Result, Tensor, broadcast_shape, broadcast_strides};

use crate::{Shader, VulkanBackend};

fn conv_out_len(
    in_len: usize,
    pad0: usize,
    pad1: usize,
    k: usize,
    stride: usize,
    dil: usize,
) -> Result<usize> {
    if k == 0 || stride == 0 {
        return Err(Error::params("conv kernel/stride must be non-zero"));
    }
    let eff = dil
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::params("conv dilation overflow"))?;
    let total = in_len + pad0 + pad1;
    if total < eff {
        return Err(Error::shape(format!(
            "conv input {in_len} with pads {pad0}/{pad1} smaller than kernel extent {eff}"
        )));
    }
    Ok((total - eff) / stride + 1)
}

fn deconv_out_len(
    in_len: usize,
    pad0: usize,
    pad1: usize,
    k: usize,
    stride: usize,
    dil: usize,
    out_pad: usize,
) -> Result<usize> {
    if in_len == 0 || k == 0 || stride == 0 {
        return Err(Error::params(
            "conv_transpose empty input or zero kernel/stride",
        ));
    }
    let eff = dil
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::params("conv_transpose dilation overflow"))?;
    let base = (in_len - 1) * stride + eff + out_pad;
    if base < pad0 + pad1 {
        return Err(Error::shape("conv_transpose output length negative"));
    }
    Ok(base - pad0 - pad1)
}

fn need_pads(pads: &[usize], n: usize) -> Result<()> {
    if pads.len() < n {
        return Err(Error::params(format!(
            "expected {n} pads, got {}",
            pads.len()
        )));
    }
    Ok(())
}

pub(crate) fn conv_op(
    backend: &VulkanBackend,
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    attr: &ConvAttr,
) -> Result<Tensor> {
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let bs = match b {
        Some(t) => Some(t.as_f32()?),
        None => None,
    };
    let group = attr.group.max(1);
    let has_bias = u32::from(bs.is_some());
    match x.rank() {
        3 => {
            let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
            let (cout, cin_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
            if cin != cin_g * group || cout % group != 0 {
                return Err(Error::shape(format!(
                    "conv1d channel mismatch: cin={cin} w_cin={cin_g} group={group} cout={cout}"
                )));
            }
            if attr.strides.is_empty() || attr.dilations.is_empty() {
                return Err(Error::params("conv1d missing strides/dilations"));
            }
            need_pads(&attr.pads, 2)?;
            let (stride, pad0, pad1, dil) = (
                attr.strides[0],
                attr.pads[0],
                attr.pads[1],
                attr.dilations[0],
            );
            let lout = conv_out_len(lin, pad0, pad1, k, stride, dil)?;
            let total = n * cout * lout;
            let params = [
                total as u32,
                0,
                n as u32,
                cin as u32,
                cout as u32,
                1,
                lin as u32,
                1,
                k as u32,
                1,
                stride as u32,
                0,
                pad0 as u32,
                1,
                dil as u32,
                1,
                lout as u32,
                group as u32,
                has_bias,
            ];
            let out = backend.dispatch1(
                Shader::Conv,
                total as u64,
                [Some(xs), Some(ws), bs, None],
                &params,
                total,
            )?;
            Tensor::new_f32(vec![n, cout, lout], out)
        }
        4 => {
            let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
            if cin != cin_g * group || cout % group != 0 {
                return Err(Error::shape("conv2d channel/group mismatch"));
            }
            if attr.strides.len() < 2 || attr.dilations.len() < 2 {
                return Err(Error::params("conv2d missing strides/dilations"));
            }
            need_pads(&attr.pads, 4)?;
            let (sh, sw) = (attr.strides[0], attr.strides[1]);
            let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
            let (dh, dw) = (attr.dilations[0], attr.dilations[1]);
            let oh = conv_out_len(h, pt, pb, kh, sh, dh)?;
            let ow = conv_out_len(wd, pl, pr, kw, sw, dw)?;
            let total = n * cout * oh * ow;
            let params = [
                total as u32,
                1,
                n as u32,
                cin as u32,
                cout as u32,
                h as u32,
                wd as u32,
                kh as u32,
                kw as u32,
                sh as u32,
                sw as u32,
                pt as u32,
                pl as u32,
                dh as u32,
                dw as u32,
                oh as u32,
                ow as u32,
                group as u32,
                has_bias,
            ];
            let out = backend.dispatch1(
                Shader::Conv,
                total as u64,
                [Some(xs), Some(ws), bs, None],
                &params,
                total,
            )?;
            Tensor::new_f32(vec![n, cout, oh, ow], out)
        }
        r => Err(Error::unsupported(&format!("vulkan conv rank {r}"))),
    }
}

pub(crate) fn conv_transpose_op(
    backend: &VulkanBackend,
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    attr: &ConvTransposeAttr,
) -> Result<Tensor> {
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let bs = match b {
        Some(t) => Some(t.as_f32()?),
        None => None,
    };
    let group = attr.group.max(1);
    let has_bias = u32::from(bs.is_some());
    match x.rank() {
        3 => {
            let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
            let (w_cin, cout_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
            if w_cin != cin {
                return Err(Error::shape(format!(
                    "deconv1d weight cin {w_cin} != {cin}"
                )));
            }
            let cout = cout_g * group;
            if attr.strides.is_empty() || attr.dilations.is_empty() {
                return Err(Error::params("conv_transpose1d missing strides/dilations"));
            }
            need_pads(&attr.pads, 2)?;
            let (stride, pad0, pad1, dil) = (
                attr.strides[0],
                attr.pads[0],
                attr.pads[1],
                attr.dilations[0],
            );
            let out_pad = attr.output_padding.first().copied().unwrap_or(0);
            let lout = deconv_out_len(lin, pad0, pad1, k, stride, dil, out_pad)?;
            let total = n * cout * lout;
            let params = [
                total as u32,
                0,
                cin as u32,
                cout as u32,
                1,
                lin as u32,
                1,
                k as u32,
                1,
                stride as u32,
                0,
                pad0 as u32,
                1,
                dil as u32,
                1,
                lout as u32,
                group as u32,
                has_bias,
            ];
            let out = backend.dispatch1(
                Shader::ConvTranspose,
                total as u64,
                [Some(xs), Some(ws), bs, None],
                &params,
                total,
            )?;
            Tensor::new_f32(vec![n, cout, lout], out)
        }
        4 => {
            let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (w_cin, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
            if w_cin != cin {
                return Err(Error::shape(format!(
                    "deconv2d weight cin {w_cin} != {cin}"
                )));
            }
            let cout = cout_g * group;
            if attr.strides.len() < 2 || attr.dilations.len() < 2 {
                return Err(Error::params("conv_transpose2d missing strides/dilations"));
            }
            need_pads(&attr.pads, 4)?;
            let (sh, sw) = (attr.strides[0], attr.strides[1]);
            let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
            let (dh, dw) = (attr.dilations[0], attr.dilations[1]);
            let op_h = attr.output_padding.first().copied().unwrap_or(0);
            let op_w = attr.output_padding.get(1).copied().unwrap_or(0);
            let oh = deconv_out_len(h, pt, pb, kh, sh, dh, op_h)?;
            let ow = deconv_out_len(wd, pl, pr, kw, sw, dw, op_w)?;
            let total = n * cout * oh * ow;
            let params = [
                total as u32,
                1,
                cin as u32,
                cout as u32,
                h as u32,
                wd as u32,
                kh as u32,
                kw as u32,
                sh as u32,
                sw as u32,
                pt as u32,
                pl as u32,
                dh as u32,
                dw as u32,
                oh as u32,
                ow as u32,
                group as u32,
                has_bias,
            ];
            let out = backend.dispatch1(
                Shader::ConvTranspose,
                total as u64,
                [Some(xs), Some(ws), bs, None],
                &params,
                total,
            )?;
            Tensor::new_f32(vec![n, cout, oh, ow], out)
        }
        r => Err(Error::unsupported(&format!(
            "vulkan conv_transpose rank {r}"
        ))),
    }
}

pub(crate) fn matmul_op(backend: &VulkanBackend, a: &Tensor, b: &Tensor) -> Result<Tensor> {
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
    let total = bnum * m * n;
    let mut params = vec![
        m as u32,
        n as u32,
        k as u32,
        batch.len() as u32,
        bnum as u32,
    ];
    for d in 0..4 {
        params.push(if d < batch.len() { batch[d] as u32 } else { 1 });
    }
    for d in 0..4 {
        params.push(if d < batch.len() {
            (sa[d] * m * k) as u32
        } else {
            0
        });
    }
    for d in 0..4 {
        params.push(if d < batch.len() {
            (sb[d] * k * n) as u32
        } else {
            0
        });
    }
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let out = backend.dispatch1(
        Shader::MatMul,
        total as u64,
        [Some(av), Some(bv), None, None],
        &params,
        total,
    )?;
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

pub(crate) fn gemm_op(
    backend: &VulkanBackend,
    a: &Tensor,
    b: &Tensor,
    c: Option<&Tensor>,
    attr: &GemmAttr,
) -> Result<Tensor> {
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
    let mut cmode = 0u32;
    let mut cv: Option<&[f32]> = None;
    if let Some(ct) = c {
        let v = ct.as_f32()?;
        if attr.beta != 0.0 {
            cmode = if v.len() == m * n {
                4
            } else if v.len() == n {
                2
            } else if v.len() == m {
                3
            } else if v.len() == 1 {
                1
            } else {
                return Err(Error::unsupported("vulkan gemm C broadcast shape"));
            };
            cv = Some(v);
        }
    }
    let flags = u32::from(attr.trans_a) | (u32::from(attr.trans_b) << 1);
    let params = [
        m as u32,
        n as u32,
        k as u32,
        flags,
        attr.alpha.to_bits(),
        attr.beta.to_bits(),
        cmode,
    ];
    let total = m * n;
    let out = backend.dispatch1(
        Shader::Gemm,
        total as u64,
        [Some(av), Some(bv), cv, None],
        &params,
        total,
    )?;
    Tensor::new_f32(vec![m, n], out)
}

pub(crate) fn gru_op(
    backend: &VulkanBackend,
    x: &Tensor,
    w: &Tensor,
    r: &Tensor,
    b: &Tensor,
    attr: &GruAttr,
) -> Result<GruOutput> {
    let xv = x.as_f32()?;
    let wv = w.as_f32()?;
    let rv = r.as_f32()?;
    let bv = b.as_f32()?;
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
    if x.rank() != 3 {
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
    let y_len = seq * dirs * batch * h;
    let yh_len = dirs * batch * h;
    let total_threads = (dirs * batch * 256) as u64;
    let (yv, yhv) = backend.dispatch2(
        Shader::Gru,
        total_threads,
        [Some(xv), Some(wv), Some(rv), Some(bv)],
        &params,
        y_len,
        yh_len,
    )?;
    Ok(GruOutput {
        y: Tensor::new_f32(vec![seq, dirs, batch, h], yv)?,
        y_h: Tensor::new_f32(vec![dirs, batch, h], yhv)?,
    })
}
