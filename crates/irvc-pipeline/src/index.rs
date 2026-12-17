//! Faiss `IndexIVFFlat` (fourcc `IwFl`) reader and hubert-feature blend.

use std::path::Path;

use irvc_core::{Error, Result};

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| Error::parse("faiss index truncated"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn fourcc(&mut self, expect: &[u8; 4]) -> Result<()> {
        let got = self.take(4)?;
        if got != expect {
            return Err(Error::parse(format!(
                "faiss: expected fourcc {:?}, got {:?}",
                String::from_utf8_lossy(expect),
                String::from_utf8_lossy(got)
            )));
        }
        Ok(())
    }
    fn floats(&mut self, n: usize) -> Result<Vec<f32>> {
        let raw = self.take(n * 4)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// In-memory flat-quantizer IVFFlat index (L2 metric, fp32 vectors).
pub struct IvfFlatIndex {
    pub d: usize,
    pub ntotal: usize,
    pub nlist: usize,
    pub nprobe: usize,
    pub metric: i32,
    quantizer: Vec<f32>,
    rows: Vec<f32>,
    ids: Vec<i64>,
    id_to_row: Vec<i64>,
    list_offsets: Vec<usize>,
}

impl IvfFlatIndex {
    pub fn load(path: &Path) -> Result<Self> {
        let data =
            std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::parse(&data)
    }

    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut c = Cursor { b: data, pos: 0 };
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
        c.fourcc(b"IxF2")?;
        let qd = c.i32()? as usize;
        let qntotal = c.i64()? as usize;
        let _ = c.i64()?;
        let _ = c.i64()?;
        let _ = c.u8()?;
        let qmetric = c.i32()?;
        if qd != d || qntotal != nlist || qmetric != 1 {
            return Err(Error::parse(format!(
                "faiss quantizer mismatch: d={qd} ntotal={qntotal} metric={qmetric}"
            )));
        }
        let qcount = c.u64()? as usize;
        if qcount != nlist * d {
            return Err(Error::parse("faiss quantizer vector count mismatch"));
        }
        let quantizer = c.floats(qcount)?;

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

        c.fourcc(b"ilar")?;
        let il_nlist = c.u64()? as usize;
        let code_size = c.u64()? as usize;
        if il_nlist != nlist || code_size != d * 4 {
            return Err(Error::parse(format!(
                "faiss invlists mismatch: nlist={il_nlist} code_size={code_size}"
            )));
        }
        c.fourcc(b"full")?;
        let n_sizes = c.u64()? as usize;
        if n_sizes != nlist {
            return Err(Error::parse("faiss sizes count mismatch"));
        }
        let mut sizes = Vec::with_capacity(nlist);
        for _ in 0..nlist {
            sizes.push(c.u64()? as usize);
        }
        let sum: usize = sizes.iter().sum();
        if sum != ntotal {
            return Err(Error::parse(format!(
                "faiss sizes sum {sum} != ntotal {ntotal}"
            )));
        }
        let mut rows = Vec::with_capacity(ntotal * d);
        let mut ids = Vec::with_capacity(ntotal);
        let mut id_to_row = vec![-1i64; ntotal];
        let mut list_offsets = Vec::with_capacity(nlist + 1);
        let mut row = 0usize;
        for &n in &sizes {
            list_offsets.push(row);
            rows.extend(c.floats(n * d)?);
            let raw_ids = c.take(n * 8)?;
            for chunk in raw_ids.chunks_exact(8) {
                let id = i64::from_le_bytes(chunk.try_into().unwrap());
                if id < 0 || id as usize >= ntotal {
                    return Err(Error::parse(format!("faiss id {id} out of range")));
                }
                id_to_row[id as usize] = row as i64;
                row += 1;
                ids.push(id);
            }
        }
        list_offsets.push(row);
        Ok(Self {
            d,
            ntotal,
            nlist,
            nprobe,
            metric,
            quantizer,
            rows,
            ids,
            id_to_row,
            list_offsets,
        })
    }

    fn row_of(&self, id: i64) -> Option<&[f32]> {
        if id < 0 || id as usize >= self.ntotal {
            return None;
        }
        let r = self.id_to_row[id as usize];
        if r < 0 {
            return None;
        }
        let off = r as usize * self.d;
        Some(&self.rows[off..off + self.d])
    }

    /// Brute-force squared-L2 distance used for both quantizer and list scans.
    fn l2sq(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0.0f32; 4];
        let mut i = 0;
        while i + 4 <= a.len() {
            for t in 0..4 {
                let df = a[i + t] - b[i + t];
                acc[t] += df * df;
            }
            i += 4;
        }
        let mut s = acc[0] + acc[1] + acc[2] + acc[3];
        while i < a.len() {
            let df = a[i] - b[i];
            s += df * df;
            i += 1;
        }
        s
    }

    fn search_one(&self, qv: &[f32], k: usize, nprobe: usize) -> Vec<(f32, i64)> {
        let mut centroids: Vec<(f32, usize)> = (0..self.nlist)
            .map(|ci| {
                let cv = &self.quantizer[ci * self.d..(ci + 1) * self.d];
                (Self::l2sq(qv, cv), ci)
            })
            .collect();
        let probe_n = nprobe.min(centroids.len());
        centroids.select_nth_unstable_by(probe_n - 1, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        centroids[..probe_n]
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut best: Vec<(f32, i64)> = Vec::with_capacity(k + 1);
        for &(_, ci) in &centroids[..probe_n] {
            let start = self.list_offsets[ci];
            let end = self.list_offsets[ci + 1];
            for r in start..end {
                let rv = &self.rows[r * self.d..(r + 1) * self.d];
                let dis = Self::l2sq(qv, rv);
                let id = self.ids[r];
                if best.len() < k {
                    best.push((dis, id));
                    best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                } else if dis < best[k - 1].0 {
                    best[k - 1] = (dis, id);
                    best.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                }
            }
        }
        best
    }

    /// Top-`k` nearest neighbours for each query row (faiss order: ascending D).
    pub fn search(&self, queries: &[f32], nq: usize, k: usize) -> Result<(Vec<f32>, Vec<i64>)> {
        if queries.len() != nq * self.d {
            return Err(Error::shape(format!(
                "index search: queries len {} != {nq} * {}",
                queries.len(),
                self.d
            )));
        }
        let mut dist = vec![f32::MAX; nq * k];
        let mut ids = vec![-1i64; nq * k];
        if nq == 0 {
            return Ok((dist, ids));
        }
        let nprobe = self.nprobe.max(1);
        let nt = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(nq);
        let per = nq.div_ceil(nt);
        std::thread::scope(|s| {
            for (ci, (dc, ic)) in dist
                .chunks_mut(per * k)
                .zip(ids.chunks_mut(per * k))
                .enumerate()
            {
                let q_start = ci * per;
                let q_count = dc.len() / k;
                s.spawn(move || {
                    for ql in 0..q_count {
                        let q = q_start + ql;
                        let qv = &queries[q * self.d..(q + 1) * self.d];
                        let best = self.search_one(qv, k, nprobe);
                        for (j, (dis, id)) in best.into_iter().enumerate() {
                            dc[ql * k + j] = dis;
                            ic[ql * k + j] = id;
                        }
                    }
                });
            }
        });
        Ok((dist, ids))
    }

    /// Apply the reference `apply_index` blend in place on `feats` rows [t, d].
    pub fn blend(&self, feats: &mut [f32], t: usize, rate: f32) -> Result<()> {
        if rate == 0.0 || self.ntotal == 0 {
            return Ok(());
        }
        if feats.len() != t * self.d {
            return Err(Error::shape(format!(
                "index blend: feats len {} != {t} * {}",
                feats.len(),
                self.d
            )));
        }
        let k = 8usize;
        let (dist, ids) = self.search(feats, t, k)?;
        let mut out = vec![0.0f32; t * self.d];
        let mut w = vec![0.0f32; k];
        let mut q = vec![0.0f32; self.d];
        for row in 0..t {
            let mut wsum = 0.0f32;
            for j in 0..k {
                w[j] = 0.0;
                let id = ids[row * k + j];
                if id < 0 {
                    continue;
                }
                let d0 = dist[row * k + j];
                let sq = d0 * d0 + 1e-8; // reference squares faiss distance again
                let wj = 1.0 / sq;
                w[j] = wj;
                wsum += wj;
            }
            let wsum = if wsum == 0.0 { 1e-8 } else { wsum };
            q.fill(0.0);
            for j in 0..k {
                if w[j] == 0.0 {
                    continue;
                }
                let Some(vec) = self.row_of(ids[row * k + j]) else {
                    continue;
                };
                let wn = w[j] / wsum;
                for (qi, &vi) in q.iter_mut().zip(vec) {
                    *qi += wn * vi;
                }
            }
            let base = row * self.d;
            for d0 in 0..self.d {
                let orig = feats[base + d0];
                out[base + d0] = (1.0 - rate) * orig + rate * q[d0];
            }
        }
        feats.copy_from_slice(&out);
        Ok(())
    }
}
