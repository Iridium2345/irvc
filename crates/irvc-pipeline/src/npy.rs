//! Minimal NumPy `.npy` reader for float32/int64/int32 golden fixtures.

use std::path::Path;

use irvc_core::{Error, Result, Tensor};

pub fn load_npy(path: &Path) -> Result<Tensor> {
    let bytes = std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
    parse_npy(&bytes)
}

struct NpyHeader {
    descr: String,
    fortran: bool,
    shape: Vec<usize>,
    data_start: usize,
}

fn parse_header(bytes: &[u8]) -> Result<NpyHeader> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(Error::parse("not an npy file"));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        _ => return Err(Error::parse(format!("unsupported npy version {major}"))),
    };
    let header = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len])
        .map_err(|e| Error::parse(format!("npy header: {e}")))?;
    let descr = find_quoted(header, "'descr':")?;
    let fortran = header.contains("'fortran_order': True");
    let shape = find_shape(header)?;
    Ok(NpyHeader {
        descr,
        fortran,
        shape,
        data_start: hdr_start + hdr_len,
    })
}

pub fn parse_npy(bytes: &[u8]) -> Result<Tensor> {
    let h = parse_header(bytes)?;
    let descr = h.descr;
    let fortran = h.fortran;
    let shape = h.shape;
    let data = &bytes[h.data_start..];
    let n: usize = shape.iter().product();
    match descr.as_str() {
        "<f4" | "|f4" | "f4" => {
            let v: Vec<f32> = data
                .chunks_exact(4)
                .take(n)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let v = reorder(v, &shape, fortran);
            Tensor::new_f32(shape, v)
        }
        "<i8" | "|i8" | "i8" => {
            let v: Vec<i64> = data
                .chunks_exact(8)
                .take(n)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let v = reorder(v, &shape, fortran);
            Tensor::new_i64(shape, v)
        }
        "<i4" | "|i4" | "i4" => {
            let v: Vec<i32> = data
                .chunks_exact(4)
                .take(n)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let v = reorder(v, &shape, fortran);
            Tensor::new_i32(shape, v)
        }
        other => Err(Error::parse(format!("unsupported npy dtype `{other}`"))),
    }
}

fn reorder<T: Copy>(v: Vec<T>, shape: &[usize], fortran: bool) -> Vec<T> {
    if !fortran || shape.len() <= 1 {
        return v;
    }
    let n = v.len();
    let mut out = Vec::with_capacity(n);
    // Column-major offset for a row-major multi-index.
    let mut idx = vec![0usize; shape.len()];
    for _ in 0..n {
        let mut off = 0usize;
        let mut acc = 1usize;
        for d in 0..shape.len() {
            off += idx[d] * acc;
            acc *= shape[d];
        }
        out.push(v[off]);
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

fn find_quoted(header: &str, key: &str) -> Result<String> {
    let pos = header
        .find(key)
        .ok_or_else(|| Error::parse(format!("npy header missing {key}")))?;
    let rest = &header[pos + key.len()..];
    let start = rest
        .find('\'')
        .ok_or_else(|| Error::parse("npy descr missing opening quote"))?;
    let tail = &rest[start + 1..];
    let end = tail
        .find('\'')
        .ok_or_else(|| Error::parse("npy descr missing closing quote"))?;
    Ok(tail[..end].to_string())
}

fn find_shape(header: &str) -> Result<Vec<usize>> {
    let pos = header
        .find("'shape':")
        .ok_or_else(|| Error::parse("npy header missing 'shape'"))?;
    let rest = &header[pos..];
    let start = rest
        .find('(')
        .ok_or_else(|| Error::parse("npy shape missing '('"))?;
    let end = rest
        .find(')')
        .ok_or_else(|| Error::parse("npy shape missing ')'"))?;
    let inner = &rest[start + 1..end];
    let mut shape = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        shape.push(
            p.parse::<usize>()
                .map_err(|_| Error::parse(format!("bad npy dim `{p}`")))?,
        );
    }
    Ok(shape)
}
