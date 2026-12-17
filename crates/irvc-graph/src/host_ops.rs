//! Host (shape/metadata) tensor ops for graph execution.

use irvc_core::{Error, Result, Tensor, TensorData, broadcast_strides, flat_index, strides};

/// Map `src` elements into a new shape through a flat element index table.
pub fn remap(src: &Tensor, shape: Vec<usize>, map: &[usize]) -> Result<Tensor> {
    let len: usize = shape.iter().product();
    if map.len() != len {
        return Err(Error::shape(format!(
            "remap: map len {} != output numel {len}",
            map.len()
        )));
    }
    let src_len = src.numel();
    if let Some(&bad) = map.iter().find(|&&i| i >= src_len) {
        return Err(Error::shape(format!(
            "remap: index {bad} out of range for source numel {src_len} (src shape {:?}, out shape {:?})",
            src.shape, shape
        )));
    }
    let data = match &src.data {
        TensorData::F32(v) => TensorData::F32(map.iter().map(|&i| v[i]).collect()),
        TensorData::I64(v) => TensorData::I64(map.iter().map(|&i| v[i]).collect()),
        TensorData::I32(v) => TensorData::I32(map.iter().map(|&i| v[i]).collect()),
        TensorData::Bool(v) => TensorData::Bool(map.iter().map(|&i| v[i]).collect()),
        TensorData::U8(v) => TensorData::U8(map.iter().map(|&i| v[i]).collect()),
    };
    Ok(Tensor { shape, data })
}

/// Flat offsets of every multi-index in `shape` with strides `st`.
fn index_offsets(shape: &[usize], st: &[usize]) -> Vec<usize> {
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let mut idx = vec![0usize; shape.len()];
    for _ in 0..total {
        out.push(flat_index(&idx, st));
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Normalize a negative axis against `rank` and bounds-check it.
pub fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(Error::shape(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(a as usize)
}

pub fn shape_of(t: &Tensor) -> Result<Tensor> {
    let dims: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
    let n = dims.len();
    Tensor::new_i64(vec![n], dims)
}

/// Output shape of `reshape`; shared by host and device-resident execution.
pub fn reshape_shape(shape: &[usize], shape_in: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(shape_in.len());
    let mut infer_at: Option<usize> = None;
    for (i, &d) in shape_in.iter().enumerate() {
        if d == -1 {
            if infer_at.is_some() {
                return Err(Error::shape("reshape: multiple -1 dimensions"));
            }
            infer_at = Some(i);
            out.push(1);
        } else if d == 0 && !allowzero {
            let src = *shape.get(i).ok_or_else(|| {
                Error::shape(format!("reshape: zero dim at axis {i} out of range"))
            })?;
            out.push(src);
        } else {
            out.push(
                usize::try_from(d)
                    .map_err(|_| Error::shape(format!("reshape: negative dim {d}")))?,
            );
        }
    }
    let numel: usize = shape.iter().product();
    let known: usize = out.iter().product();
    if let Some(i) = infer_at {
        if known == 0 || !numel.is_multiple_of(known) {
            return Err(Error::shape(format!(
                "reshape: cannot infer dim for {shape_in:?} from numel {numel}"
            )));
        }
        out[i] = numel / known;
    }
    Ok(out)
}

pub fn reshape(t: &Tensor, shape_in: &[i64], allowzero: bool) -> Result<Tensor> {
    let out = reshape_shape(&t.shape, shape_in, allowzero)?;
    t.reshape(out)
}

pub fn transpose(t: &Tensor, perm: Option<&[i64]>) -> Result<Tensor> {
    let rank = t.rank();
    let perm: Vec<usize> = match perm {
        Some(p) => p
            .iter()
            .map(|&v| norm_axis(v, rank))
            .collect::<Result<Vec<_>>>()?,
        None => (0..rank).rev().collect(),
    };
    if perm.len() != rank {
        return Err(Error::shape(format!(
            "transpose: perm {perm:?} rank != {rank}"
        )));
    }
    let mut seen = vec![false; rank];
    for &p in &perm {
        if seen[p] {
            return Err(Error::shape(format!(
                "transpose: duplicated dim in perm {perm:?}"
            )));
        }
        seen[p] = true;
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| t.shape[p]).collect();
    let in_strides = strides(&t.shape);
    let numel = t.numel();
    let mut map = Vec::with_capacity(numel);
    let mut out_idx = vec![0usize; rank];
    for _ in 0..numel {
        let mut off = 0usize;
        for d in 0..rank {
            off += out_idx[d] * in_strides[perm[d]];
        }
        map.push(off);
        for d in (0..rank).rev() {
            out_idx[d] += 1;
            if out_idx[d] < out_shape[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }
    remap(t, out_shape, &map)
}

/// Output shape of `unsqueeze`; shared by host and device-resident execution.
pub fn unsqueeze_shape(shape: &[usize], axes: &[i64]) -> Result<Vec<usize>> {
    let rank = shape.len();
    let new_rank = rank + axes.len();
    let mut pos: Vec<usize> = axes
        .iter()
        .map(|&a| norm_axis(a, new_rank))
        .collect::<Result<Vec<_>>>()?;
    pos.sort_unstable();
    for w in pos.windows(2) {
        if w[0] == w[1] {
            return Err(Error::shape(format!("unsqueeze: duplicate axes {axes:?}")));
        }
    }
    let mut out = Vec::with_capacity(new_rank);
    let mut src = 0usize;
    for i in 0..new_rank {
        if pos.contains(&i) {
            out.push(1);
        } else {
            out.push(shape[src]);
            src += 1;
        }
    }
    Ok(out)
}

pub fn unsqueeze(t: &Tensor, axes: &[i64]) -> Result<Tensor> {
    let out = unsqueeze_shape(&t.shape, axes)?;
    Ok(Tensor {
        shape: out,
        data: t.data.clone(),
    })
}

/// Output shape of `squeeze`; shared by host and device-resident execution.
pub fn squeeze_shape(shape: &[usize], axes: Option<&[i64]>) -> Result<Vec<usize>> {
    let rank = shape.len();
    let mut out = Vec::new();
    match axes {
        None => {
            for &d in shape {
                if d != 1 {
                    out.push(d);
                }
            }
        }
        Some(ax) => {
            let mut drop = vec![false; rank];
            for &a in ax {
                let p = norm_axis(a, rank)?;
                if shape[p] != 1 {
                    return Err(Error::shape(format!(
                        "squeeze: axis {a} dim {} != 1",
                        shape[p]
                    )));
                }
                drop[p] = true;
            }
            for (i, &dropped) in drop.iter().enumerate() {
                if !dropped {
                    out.push(shape[i]);
                }
            }
        }
    }
    Ok(out)
}

pub fn squeeze(t: &Tensor, axes: Option<&[i64]>) -> Result<Tensor> {
    let out = squeeze_shape(&t.shape, axes)?;
    Ok(Tensor {
        shape: out,
        data: t.data.clone(),
    })
}

pub fn slice(
    t: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<Tensor> {
    let rank = t.rank();
    if starts.len() != ends.len() {
        return Err(Error::shape("slice: starts/ends length mismatch"));
    }
    let axes: Vec<usize> = if axes.is_empty() {
        (0..starts.len() as i64)
            .map(|i| norm_axis(i, rank))
            .collect::<Result<Vec<_>>>()?
    } else {
        axes.iter()
            .map(|&a| norm_axis(a, rank))
            .collect::<Result<Vec<_>>>()?
    };
    if axes.len() != starts.len() {
        return Err(Error::shape("slice: axes length mismatch"));
    }
    let mut ranges: Vec<Vec<usize>> = (0..rank).map(|d| (0..t.shape[d]).collect()).collect();
    for i in 0..starts.len() {
        let ax = axes[i];
        let dim = t.shape[ax] as i64;
        let step = steps.get(i).copied().unwrap_or(1);
        if step == 0 {
            return Err(Error::shape("slice: step 0"));
        }
        if dim == 0 {
            ranges[ax].clear();
            continue;
        }
        let mut s = starts[i];
        let mut e = ends[i];
        if s < 0 {
            s += dim;
        }
        if e < 0 {
            e += dim;
        }
        let (s, e) = if step > 0 {
            (s.clamp(0, dim), e.clamp(0, dim))
        } else {
            (s.clamp(0, dim - 1), e.clamp(-1, dim - 1))
        };
        let mut r = Vec::new();
        let mut v = s;
        while if step > 0 { v < e } else { v > e } {
            r.push(v as usize);
            v += step;
        }
        ranges[ax] = r;
    }
    let out_shape: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
    let in_strides = strides(&t.shape);
    let total: usize = out_shape.iter().product();
    let mut map: Vec<usize> = Vec::with_capacity(total);
    let mut out_idx = vec![0usize; rank];
    for _ in 0..total {
        let mut off = 0usize;
        for d in 0..rank {
            off += ranges[d][out_idx[d]] * in_strides[d];
        }
        map.push(off);
        for d in (0..rank).rev() {
            out_idx[d] += 1;
            if out_idx[d] < out_shape[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }
    remap(t, out_shape, &map)
}

pub fn concat(inputs: &[&Tensor], axis: i64) -> Result<Tensor> {
    if inputs.is_empty() {
        return Err(Error::shape("concat: no inputs"));
    }
    let rank = inputs[0].rank();
    let ax = norm_axis(axis, rank)?;
    let mut out_shape = inputs[0].shape.clone();
    let mut depths = Vec::with_capacity(inputs.len());
    let mut out_depth = 0usize;
    let outer: usize = inputs[0].shape[..ax].iter().product();
    let inner: usize = inputs[0].shape[ax + 1..].iter().product();
    for t in inputs {
        if t.rank() != rank {
            return Err(Error::shape("concat: rank mismatch"));
        }
        for d in 0..rank {
            if d != ax && t.shape[d] != inputs[0].shape[d] {
                return Err(Error::shape(format!("concat: dim {d} mismatch")));
            }
        }
        depths.push(t.shape[ax]);
        out_depth += t.shape[ax];
    }
    out_shape[ax] = out_depth;
    let total = outer * out_depth * inner;
    macro_rules! do_concat {
        ($variant:ident, $zero:expr) => {{
            let mut out = vec![$zero; total];
            let mut offset = 0usize;
            for (ti, t) in inputs.iter().enumerate() {
                let TensorData::$variant(v) = &t.data else {
                    return Err(Error::shape("concat: dtype mismatch"));
                };
                let depth = depths[ti];
                for o in 0..outer {
                    let s = o * depth * inner;
                    let d = (o * out_depth + offset) * inner;
                    out[d..d + depth * inner].copy_from_slice(&v[s..s + depth * inner]);
                }
                offset += depth;
            }
            Tensor {
                shape: out_shape.clone(),
                data: TensorData::$variant(out),
            }
        }};
    }
    Ok(match &inputs[0].data {
        TensorData::F32(_) => do_concat!(F32, 0.0f32),
        TensorData::I64(_) => do_concat!(I64, 0i64),
        TensorData::I32(_) => do_concat!(I32, 0i32),
        TensorData::Bool(_) => do_concat!(Bool, false),
        TensorData::U8(_) => do_concat!(U8, 0u8),
    })
}

pub fn gather(data: &Tensor, indices: &Tensor, axis: i64) -> Result<Tensor> {
    let rank = data.rank();
    let ax = norm_axis(axis, rank)?;
    let idx = indices.to_i64_vec()?;
    let dim = data.shape[ax] as i64;
    let mut out_shape = data.shape[..ax].to_vec();
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[ax + 1..]);
    let d_strides = strides(&data.shape);
    let pre_offsets = index_offsets(&data.shape[..ax], &d_strides[..ax]);
    let post_offsets = index_offsets(&data.shape[ax + 1..], &d_strides[ax + 1..]);
    let mut map = Vec::with_capacity(pre_offsets.len() * idx.len() * post_offsets.len());
    for &po in &pre_offsets {
        for &ii in &idx {
            let mut a = ii;
            if a < 0 {
                a += dim;
            }
            if a < 0 || a >= dim {
                return Err(Error::shape(format!(
                    "gather: index {ii} out of range for dim {dim}"
                )));
            }
            let base = po + a as usize * d_strides[ax];
            for &qo in &post_offsets {
                map.push(base + qo);
            }
        }
    }
    remap(data, out_shape, &map)
}

fn take_range(t: &Tensor, ax: usize, start: i64, len: i64) -> Result<Tensor> {
    slice(t, &[start], &[start + len], &[ax as i64], &[1])
}

pub fn split(t: &Tensor, axis: i64, sizes: Option<&[usize]>, n_out: usize) -> Result<Vec<Tensor>> {
    let rank = t.rank();
    let ax = norm_axis(axis, rank)?;
    let dim = t.shape[ax];
    let sizes: Vec<usize> = match sizes {
        Some(s) => {
            let sum: usize = s.iter().sum();
            if sum != dim {
                return Err(Error::shape(format!("split: sizes sum {sum} != dim {dim}")));
            }
            s.to_vec()
        }
        None => {
            if n_out == 0 || !dim.is_multiple_of(n_out) {
                return Err(Error::shape(format!(
                    "split: cannot split dim {dim} into {n_out}"
                )));
            }
            vec![dim / n_out; n_out]
        }
    };
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0i64;
    for &sz in &sizes {
        out.push(take_range(t, ax, start, sz as i64)?);
        start += sz as i64;
    }
    Ok(out)
}

pub fn expand(t: &Tensor, target: &[i64]) -> Result<Tensor> {
    let target_shape: Vec<usize> = target
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| Error::shape(format!("expand: negative target dim {d}")))
        })
        .collect::<Result<_>>()?;
    let out_shape = irvc_core::broadcast_shape(&t.shape, &target_shape)?;
    let b_strides = broadcast_strides(&t.shape, &out_shape)?;
    let total: usize = out_shape.iter().product();
    let mut map = Vec::with_capacity(total);
    let mut idx = vec![0usize; out_shape.len()];
    for _ in 0..total {
        map.push(flat_index(&idx, &b_strides));
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    remap(t, out_shape, &map)
}

pub fn pad(t: &Tensor, pads: &[i64], mode: &str, value: f32) -> Result<Tensor> {
    if mode != "constant" {
        return Err(Error::unsupported(&format!("Pad mode {mode}")));
    }
    let rank = t.rank();
    if pads.len() != 2 * rank {
        return Err(Error::shape(format!(
            "pad: pads len {} != 2*rank {rank}",
            pads.len()
        )));
    }
    let mut out_shape: Vec<usize> = Vec::with_capacity(rank);
    for d in 0..rank {
        let dim = t.shape[d] as i64 + pads[d] + pads[rank + d];
        if dim <= 0 {
            return Err(Error::shape(format!(
                "pad: axis {d} output dim {dim} <= 0 (shape {:?}, pads {pads:?})",
                t.shape
            )));
        }
        out_shape.push(dim as usize);
    }
    let total: usize = out_shape.iter().product();
    let out_strides = strides(&out_shape);
    // map source element -> output flat offset (None when cropped away by negative pads)
    let src_numel = t.numel();
    let mut src_to_out: Vec<Option<usize>> = Vec::with_capacity(src_numel);
    let mut out_idx = vec![0usize; rank];
    let mut idx = vec![0usize; rank];
    for _ in 0..src_numel {
        let mut valid = true;
        for d in 0..rank {
            let v = idx[d] as i64 + pads[d];
            if v < 0 || v >= out_shape[d] as i64 {
                valid = false;
                break;
            }
            out_idx[d] = v as usize;
        }
        if valid {
            src_to_out.push(Some(flat_index(&out_idx, &out_strides)));
        } else {
            src_to_out.push(None);
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < t.shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    macro_rules! do_pad {
        ($variant:ident, $fill:expr) => {{
            let TensorData::$variant(src) = &t.data else {
                return Err(Error::shape("pad: dtype mismatch"));
            };
            let mut out = vec![$fill; total];
            for (si, dst) in src_to_out.iter().enumerate() {
                if let Some(di) = dst {
                    out[*di] = src[si];
                }
            }
            Tensor {
                shape: out_shape.clone(),
                data: TensorData::$variant(out),
            }
        }};
    }
    Ok(match &t.data {
        TensorData::F32(_) => do_pad!(F32, value),
        TensorData::I64(_) => do_pad!(I64, value as i64),
        TensorData::I32(_) => do_pad!(I32, value as i32),
        TensorData::Bool(_) => do_pad!(Bool, value != 0.0),
        TensorData::U8(_) => do_pad!(U8, value as u8),
    })
}

/// Inference-mode BatchNormalization over the channel axis (rank >= 2).
pub fn batch_norm(
    x: &Tensor,
    scale: &Tensor,
    bias: &Tensor,
    mean: &Tensor,
    var: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let sv = scale.as_f32()?;
    let bv = bias.as_f32()?;
    let mv = mean.as_f32()?;
    let vv = var.as_f32()?;
    let c = sv.len();
    if bv.len() != c || mv.len() != c || vv.len() != c {
        return Err(Error::shape("batch_norm parameter length mismatch"));
    }
    if x.rank() < 2 || x.shape[1] != c {
        return Err(Error::shape(format!(
            "batch_norm channel dim {:?} != {c}",
            x.shape
        )));
    }
    let outer = x.shape[0];
    let inner = xv.len() / (outer * c);
    let mut out = vec![0.0f32; xv.len()];
    for n in 0..outer {
        for ch in 0..c {
            let f = sv[ch] / (vv[ch] + eps).sqrt();
            let b = bv[ch] - mv[ch] * f;
            let base = (n * c + ch) * inner;
            for j in 0..inner {
                out[base + j] = xv[base + j] * f + b;
            }
        }
    }
    Tensor::new_f32(x.shape.clone(), out)
}

pub fn constant_of_shape(shape_t: &Tensor, value: Option<&Tensor>) -> Result<Tensor> {
    let shape = shape_t.to_shape_vec()?;
    let n: usize = shape.iter().product();
    let data = match value.map(|v| &v.data) {
        None => TensorData::F32(vec![0.0; n]),
        Some(TensorData::F32(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::F32(vec![s; n])
        }
        Some(TensorData::I64(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::I64(vec![s; n])
        }
        Some(TensorData::I32(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::I32(vec![s; n])
        }
        Some(TensorData::Bool(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::Bool(vec![s; n])
        }
        Some(TensorData::U8(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::U8(vec![s; n])
        }
    };
    Ok(Tensor { shape, data })
}
