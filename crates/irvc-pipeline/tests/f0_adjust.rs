//! F0 adjustment contract: autotune snapping and proposed-pitch offset.

use irvc_pipeline::f0;

#[test]
fn autotune_snaps_to_nearest_note_by_strength() {
    let f = [440.0f32, 450.0, 100.0];
    let full = f0::autotune_f0(&f, 1.0);
    assert!((full[0] - 440.0).abs() < 1e-3, "A4 stays A4");
    assert!((full[1] - 440.0).abs() < 1e-3, "450 snaps to 440");
    assert!((full[2] - 98.0).abs() < 1e-3, "100 snaps to G2 98.0");
    let half = f0::autotune_f0(&f, 0.5);
    assert!(
        (half[1] - 445.0).abs() < 1e-3,
        "half strength blends halfway"
    );
    let none = f0::autotune_f0(&f, 0.0);
    assert_eq!(none, f);
}

#[test]
fn autotune_zero_frame_follows_reference_formula() {
    // Applio snaps every frame including 0.0 to the nearest note (G1 49.00).
    let out = f0::autotune_f0(&[0.0f32], 1.0);
    assert!((out[0] - 49.0).abs() < 1e-2, "got {}", out[0]);
}

#[test]
fn proposed_pitch_up_key_from_median() {
    let f = vec![100.0f32; 10];
    assert_eq!(f0::proposed_pitch_up_key(&f, 155.0), 8);
    let low = vec![10.0f32; 10];
    assert_eq!(f0::proposed_pitch_up_key(&low, 155.0), 12);
    let high = vec![900.0f32; 10];
    assert_eq!(f0::proposed_pitch_up_key(&high, 155.0), -12);
    let none = vec![0.0f32; 5];
    assert_eq!(f0::proposed_pitch_up_key(&none, 155.0), 0);
}

#[test]
fn proposed_pitch_median_interpolates_over_unvoiced() {
    // zeros between voiced frames are linearly interpolated before the median
    let mut f = vec![100.0f32; 20];
    for v in f.iter_mut().skip(5).take(10) {
        *v = 0.0;
    }
    assert_eq!(f0::proposed_pitch_up_key(&f, 155.0), 8);
}
