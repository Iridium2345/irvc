//! Weight packing and input padding for the 1-D transposed convolution.

use std::sync::Arc;

use crate::par::par_rows;

use super::deconv_run::Geom;
use super::pack_cache::{PackKey, get_or_pack};

/// Packed `wp[group][tap][co_g][ci]` for one 1-D transposed convolution; the
/// packed form is cached per process by weight content and geometry.
pub(super) fn pack_weights(
    w: &[f32],
    cin_pg: usize,
    cout_g: usize,
    k: usize,
    group: usize,
) -> Arc<Vec<f32>> {
    let key = PackKey::new(1, w, [cin_pg, cout_g, k, group, 0, 0, 0, 0, 0, 0]);
    get_or_pack(key, w, || {
        let block = cout_g * cin_pg;
        let mut wp = vec![0.0f32; group * k * block];
        par_rows(&mut wp, block, |row, dst| {
            let g = row / k;
            let ki = row % k;
            for co in 0..cout_g {
                for ci in 0..cin_pg {
                    let src = ((g * cin_pg + ci) * cout_g + co) * k + ki;
                    dst[co * cin_pg + ci] = w[src];
                }
            }
        });
        wp
    })
}

pub(super) fn pad_input(x: &[f32], cin: usize, l_in: usize, g: &Geom) -> Vec<f32> {
    let mut xpad = vec![0.0f32; cin * g.l_pad];
    par_rows(&mut xpad, g.l_pad, |ci, row| {
        row[g.pad..g.pad + l_in].copy_from_slice(&x[ci * l_in..(ci + 1) * l_in]);
    });
    xpad
}
