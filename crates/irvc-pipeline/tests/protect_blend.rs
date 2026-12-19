//! Contract tests for pitch protection blending: unvoiced rows blend the
//! indexed feature row with the pre-index ContentVec row.

use irvc_core::Error;
use irvc_pipeline::protect::blend_rows;

#[test]
fn protect_blend_matches_applio_semantics() {
    // 2 rows x 2 dims: row 0 voiced (pitchf > 0), row 1 unvoiced (pitchf <= 0).
    let mut feats = vec![1.0f32, 2.0, 3.0, 4.0];
    let raw = vec![10.0f32, 20.0, 30.0, 40.0];
    let pitchf = [120.0f32, 0.0];
    blend_rows(&mut feats, &raw, &pitchf, 0.2).expect("blend");
    assert_eq!(&feats[..2], &[1.0f32, 2.0], "voiced row unchanged");
    let want = [0.2f32 * 3.0 + 0.8 * 30.0, 0.2 * 4.0 + 0.8 * 40.0];
    assert!((feats[2] - want[0]).abs() < 1e-6 && (feats[3] - want[1]).abs() < 1e-6);
    // protect >= 0.5 is a no-op (Applio skips the blend entirely).
    let mut plain = vec![3.0f32, 4.0];
    blend_rows(&mut plain, &raw[..2], &[0.0f32], 0.5).expect("noop");
    assert_eq!(plain, vec![3.0f32, 4.0]);
}

#[test]
fn protect_blend_rejects_length_mismatch() {
    let mut feats = vec![1.0f32; 4];
    let err = blend_rows(&mut feats, &[1.0f32; 2], &[0.0f32, 0.0], 0.2).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
}
