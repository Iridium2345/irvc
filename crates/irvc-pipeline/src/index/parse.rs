//! Faiss index binary-format parser.

use irvc_core::{Error, Result};

use super::IvfFlatIndex;
use super::cursor::Cursor;

struct Header {
    d: usize,
    ntotal: usize,
    nlist: usize,
    nprobe: usize,
    metric: i32,
}

struct InvertedLists {
    rows: Vec<f32>,
    ids: Vec<i64>,
    id_to_row: Vec<i64>,
    list_offsets: Vec<usize>,
}

impl IvfFlatIndex {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let h = parse_header(&mut c)?;
        let quantizer = parse_quantizer(&mut c, &h)?;
        parse_direct_map(&mut c)?;
        let sizes = parse_invlists(&mut c, &h)?;
        let lists = read_lists(&mut c, &h, &sizes)?;
        Ok(Self {
            d: h.d,
            ntotal: h.ntotal,
            nlist: h.nlist,
            nprobe: h.nprobe,
            metric: h.metric,
            quantizer,
            rows: lists.rows,
            ids: lists.ids,
            id_to_row: lists.id_to_row,
            list_offsets: lists.list_offsets,
        })
    }
}

fn parse_header(c: &mut Cursor<'_>) -> Result<Header> {
    c.fourcc(b"IwFl")?;
    let d = c.i32()? as usize;
    let ntotal = c.i64()? as usize;
    let _dummy1 = c.i64()?;
    let _dummy2 = c.i64()?;
    let trained = c.u8()?;
    if trained == 0 {
        return Err(Error::parse("faiss index is not trained"));
    }
    let metric = c.i32()?;
    if metric != 1 {
        return Err(Error::parse(format!(
            "faiss index metric {metric} unsupported (only L2=1)"
        )));
    }
    let nlist = c.i64()? as usize;
    let nprobe = c.i64()? as usize;
    Ok(Header {
        d,
        ntotal,
        nlist,
        nprobe,
        metric,
    })
}

fn parse_quantizer(c: &mut Cursor<'_>, h: &Header) -> Result<Vec<f32>> {
    c.fourcc(b"IxF2")?;
    let qd = c.i32()? as usize;
    let qntotal = c.i64()? as usize;
    let _ = c.i64()?;
    let _ = c.i64()?;
    let _ = c.u8()?;
    let qmetric = c.i32()?;
    if qd != h.d || qntotal != h.nlist || qmetric != 1 {
        return Err(Error::parse(format!(
            "faiss quantizer mismatch: d={qd} ntotal={qntotal} metric={qmetric}"
        )));
    }
    let qcount = c.u64()? as usize;
    if qcount != h.nlist * h.d {
        return Err(Error::parse("faiss quantizer vector count mismatch"));
    }
    c.floats(qcount)
}

fn parse_direct_map(c: &mut Cursor<'_>) -> Result<()> {
    // DirectMap (NoMap = 0, empty array vector).
    let dm_type = c.u8()?;
    if dm_type != 0 {
        return Err(Error::parse(format!(
            "faiss direct map type {dm_type} unsupported"
        )));
    }
    let dm_len = c.u64()? as usize;
    if dm_len != 0 {
        return Err(Error::parse("faiss unexpected direct map array"));
    }
    Ok(())
}

fn parse_invlists(c: &mut Cursor<'_>, h: &Header) -> Result<Vec<usize>> {
    c.fourcc(b"ilar")?;
    let il_nlist = c.u64()? as usize;
    let code_size = c.u64()? as usize;
    if il_nlist != h.nlist || code_size != h.d * 4 {
        return Err(Error::parse(format!(
            "faiss invlists mismatch: nlist={il_nlist} code_size={code_size}"
        )));
    }
    c.fourcc(b"full")?;
    let n_sizes = c.u64()? as usize;
    if n_sizes != h.nlist {
        return Err(Error::parse("faiss sizes count mismatch"));
    }
    let mut sizes = Vec::with_capacity(h.nlist);
    for _ in 0..h.nlist {
        sizes.push(c.u64()? as usize);
    }
    let sum: usize = sizes.iter().sum();
    if sum != h.ntotal {
        return Err(Error::parse(format!(
            "faiss sizes sum {sum} != ntotal {}",
            h.ntotal
        )));
    }
    Ok(sizes)
}

fn read_lists(c: &mut Cursor<'_>, h: &Header, sizes: &[usize]) -> Result<InvertedLists> {
    let mut rows = Vec::with_capacity(h.ntotal * h.d);
    let mut ids = Vec::with_capacity(h.ntotal);
    let mut id_to_row = vec![-1i64; h.ntotal];
    let mut list_offsets = Vec::with_capacity(h.nlist + 1);
    let mut row = 0usize;
    for &n in sizes {
        list_offsets.push(row);
        rows.extend(c.floats(n * h.d)?);
        let raw_ids = c.take(n * 8)?;
        for chunk in raw_ids.chunks_exact(8) {
            let id = i64::from_le_bytes(chunk.try_into().unwrap());
            if id < 0 || id as usize >= h.ntotal {
                return Err(Error::parse(format!("faiss id {id} out of range")));
            }
            id_to_row[id as usize] = row as i64;
            row += 1;
            ids.push(id);
        }
    }
    list_offsets.push(row);
    Ok(InvertedLists {
        rows,
        ids,
        id_to_row,
        list_offsets,
    })
}
