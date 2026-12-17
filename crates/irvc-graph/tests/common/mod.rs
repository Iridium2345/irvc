//! Shared helpers for host tensor op parity tests.

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn row_strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * shape[d + 1];
    }
    st
}

pub fn unflatten(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for d in (0..shape.len()).rev() {
        idx[d] = i % shape[d];
        i /= shape[d];
    }
    idx
}

pub fn ramp(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.017).sin() * 2.0 + 0.1)
        .collect()
}
