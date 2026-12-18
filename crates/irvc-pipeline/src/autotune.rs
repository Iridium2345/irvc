//! Applio `autotune_f0`: snap each F0 frame to its nearest reference note.

/// Applio `note_dict` in Hz (G1..C6, A4 = 440), 54 notes.
const NOTES: [f32; 54] = [
    49.00, 51.91, 55.00, 58.27, 61.74, 65.41, 69.30, 73.42, 77.78, 82.41, 87.31, 92.50, 98.00,
    103.83, 110.00, 116.54, 123.47, 130.81, 138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00,
    207.65, 220.00, 233.08, 246.94, 261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99, 392.00,
    415.30, 440.00, 466.16, 493.88, 523.25, 554.37, 587.33, 622.25, 659.25, 698.46, 739.99, 783.99,
    830.61, 880.00, 932.33, 987.77, 1046.50,
];

/// Snap every F0 frame to its nearest note, blending by `strength` (0..=1),
/// exactly like Applio `autotune_f0` (zero frames snap too).
pub fn autotune_f0(f0: &[f32], strength: f32) -> Vec<f32> {
    f0.iter()
        .map(|&freq| {
            let mut note = NOTES[0];
            for &n in &NOTES[1..] {
                if (n - freq).abs() < (note - freq).abs() {
                    note = n;
                }
            }
            freq + (note - freq) * strength
        })
        .collect()
}
