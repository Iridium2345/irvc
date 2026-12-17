//! Weight packing and input padding for the 1-D transposed convolution.

use crate::par::par_rows;

use super::deconv_run::Geom;

/// Pack `w[ci][co_g][ki]` into `wp[group][tap][co_g][ci]`.
pub(super) fn pack_weights(
    w: &[f32],
    cin_pg: usize,
    cout_g: usize,
    k: usize,
    group: usize,
) -> Vec<f32> {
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
}

pub(super) fn pad_input(x: &[f32], cin: usize, l_in: usize, g: &Geom) -> Vec<f32> {
    let mut xpad = vec![0.0f32; cin * g.l_pad];
    par_rows(&mut xpad, g.l_pad, |ci, row| {
        row[g.pad..g.pad + l_in].copy_from_slice(&x[ci * l_in..(ci + 1) * l_in]);
    });
    xpad
}
