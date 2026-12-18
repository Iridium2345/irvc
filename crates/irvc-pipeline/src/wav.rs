//! Minimal mono WAV reader/writer (PCM16/24 and float32).

use std::path::Path;

use irvc_core::{Error, Result};

/// Read a WAV file as mono float32 samples; multi-channel is averaged.
pub fn read_wav(path: &Path) -> Result<(u32, Vec<f32>)> {
    let bytes = std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
    parse_wav(&bytes)
}

pub fn parse_wav(bytes: &[u8]) -> Result<(u32, Vec<f32>)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::parse("not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = bytes.get(pos + 8..pos + 8 + size);
        let body = match body {
            Some(b) => b,
            None => return Err(Error::parse("truncated WAV chunk")),
        };
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(Error::parse("short fmt chunk"));
            }
            let format = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits = u16::from_le_bytes([body[14], body[15]]);
            fmt = Some((format, channels, sr, bits));
        } else if id == b"data" {
            let (format, channels, sr, bits) =
                fmt.ok_or_else(|| Error::parse("data before fmt"))?;
            let samples = decode_samples(format, bits, channels, body)?;
            return Ok((sr, samples));
        }
        pos += 8 + size + (size & 1);
    }
    Err(Error::parse("WAV has no data chunk"))
}

fn decode_samples(format: u16, bits: u16, channels: u16, body: &[u8]) -> Result<Vec<f32>> {
    if channels == 0 {
        return Err(Error::parse("WAV channels = 0"));
    }
    let ch = channels as usize;
    let mut frames: Vec<f32> = Vec::new();
    match (format, bits) {
        (3, 32) => {
            for frame in body.chunks_exact(4 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = c * 4;
                    acc += f32::from_le_bytes(frame[off..off + 4].try_into().unwrap());
                }
                frames.push(acc / ch as f32);
            }
        }
        (1, 16) => {
            for frame in body.chunks_exact(2 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = c * 2;
                    let v = i16::from_le_bytes([frame[off], frame[off + 1]]);
                    acc += v as f32 / 32768.0;
                }
                frames.push(acc / ch as f32);
            }
        }
        (1, 24) => {
            for frame in body.chunks_exact(3 * ch) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = c * 3;
                    let v = i32::from_le_bytes([0, frame[off], frame[off + 1], frame[off + 2]]);
                    acc += v as f32 / 8388608.0;
                }
                frames.push(acc / ch as f32);
            }
        }
        _ => {
            return Err(Error::parse(format!(
                "unsupported WAV format={format} bits={bits}"
            )));
        }
    }
    Ok(frames)
}

/// Encode mono float32 samples as a 32-bit float WAV byte stream.
pub fn encode_wav_f32(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
    let data_len = samples.len() * 4;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Write mono float32 WAV.
pub fn write_wav_f32(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    let out = encode_wav_f32(sample_rate, samples);
    std::fs::write(path, &out).map_err(|e| Error::io(format!("{}: {e}", path.display())))
}
