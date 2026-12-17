//! Faiss index search and feature blending.

use irvc_core::{Error, Result};

use super::IvfFlatIndex;

struct BlendState<'a> {
    out: &'a mut [f32],
    dist: &'a [f32],
    ids: &'a [i64],
    w: Vec<f32>,
    q: Vec<f32>,
    k: usize,
}

impl IvfFlatIndex {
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
        {
            let mut st = BlendState {
                out: &mut out,
                dist: &dist,
                ids: &ids,
                w: vec![0.0f32; k],
                q: vec![0.0f32; self.d],
                k,
            };
            for row in 0..t {
                st.blend_row(self, feats, row, rate);
            }
        }
        feats.copy_from_slice(&out);
        Ok(())
    }
}

impl<'a> BlendState<'a> {
    fn weights(&mut self, row: usize) -> f32 {
        let mut wsum = 0.0f32;
        for j in 0..self.k {
            self.w[j] = 0.0;
            let id = self.ids[row * self.k + j];
            if id < 0 {
                continue;
            }
            let d0 = self.dist[row * self.k + j];
            let sq = d0 * d0 + 1e-8; // reference squares faiss distance again
            let wj = 1.0 / sq;
            self.w[j] = wj;
            wsum += wj;
        }
        if wsum == 0.0 { 1e-8 } else { wsum }
    }

    fn blend_row(&mut self, idx: &IvfFlatIndex, feats: &[f32], row: usize, rate: f32) {
        let wsum = self.weights(row);
        self.q.fill(0.0);
        for j in 0..self.k {
            if self.w[j] == 0.0 {
                continue;
            }
            let Some(vec) = idx.row_of(self.ids[row * self.k + j]) else {
                continue;
            };
            let wn = self.w[j] / wsum;
            for (qi, &vi) in self.q.iter_mut().zip(vec) {
                *qi += wn * vi;
            }
        }
        let base = row * idx.d;
        for d0 in 0..idx.d {
            let orig = feats[base + d0];
            self.out[base + d0] = (1.0 - rate) * orig + rate * self.q[d0];
        }
    }
}
