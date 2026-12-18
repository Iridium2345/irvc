//! Realtime TCP audio frame protocol: 22-byte little-endian header followed by
//! `nsamples` PCM16LE mono samples.

use std::io::{Read, Write};

use irvc_core::{Error, Result};

pub const MAGIC: [u8; 4] = *b"IRVC";
pub const VERSION: u16 = 1;
/// magic (4) + version (2) + stream id (4) + seq (4) + sample rate (4) +
/// nsamples (2) + reserved (2).
pub const HEADER_LEN: usize = 22;
pub const MAX_SAMPLES: usize = u16::MAX as usize;

/// One decoded audio frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub stream_id: u32,
    pub seq: u32,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Encode a frame; `samples.len()` must fit the u16 count field.
pub fn encode(stream_id: u32, seq: u32, sample_rate: u32, samples: &[f32]) -> Result<Vec<u8>> {
    if samples.len() > MAX_SAMPLES {
        return Err(Error::params(format!(
            "frame has {} samples, max {MAX_SAMPLES}",
            samples.len()
        )));
    }
    let mut out = Vec::with_capacity(HEADER_LEN + samples.len() * 2);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(samples.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for &s in samples {
        let q = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}

/// Decode a complete frame; bad magic/version, truncation and a body length
/// that disagrees with the sample count are explicit errors.
pub fn decode(bytes: &[u8]) -> Result<Frame> {
    if bytes.len() < HEADER_LEN {
        return Err(Error::parse("frame shorter than header"));
    }
    if bytes[..4] != MAGIC {
        return Err(Error::parse("frame magic mismatch"));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != VERSION {
        return Err(Error::parse(format!("unsupported frame version {version}")));
    }
    let n = u16::from_le_bytes([bytes[18], bytes[19]]) as usize;
    let body = &bytes[HEADER_LEN..];
    if body.len() != n * 2 {
        return Err(Error::parse(format!(
            "frame body {} bytes != {n} samples",
            body.len()
        )));
    }
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let q = i16::from_le_bytes([body[2 * i], body[2 * i + 1]]);
        samples.push(q as f32 / 32768.0);
    }
    Ok(Frame {
        stream_id: u32_at(bytes, 6),
        seq: u32_at(bytes, 10),
        sample_rate: u32_at(bytes, 14),
        samples,
    })
}

/// Write one encoded frame to `w`.
pub fn write_frame<W: Write>(
    w: &mut W,
    stream_id: u32,
    seq: u32,
    sample_rate: u32,
    samples: &[f32],
) -> Result<()> {
    let bytes = encode(stream_id, seq, sample_rate, samples)?;
    w.write_all(&bytes)
        .map_err(|e| Error::io(format!("frame write: {e}")))
}

/// Read one frame; returns `Ok(None)` on a clean EOF at a frame boundary.
pub fn read_frame<R: Read>(r: &mut R) -> Result<Option<Frame>> {
    let mut hdr = [0u8; HEADER_LEN];
    let mut got = 0usize;
    while got < HEADER_LEN {
        let n = r
            .read(&mut hdr[got..])
            .map_err(|e| Error::io(format!("frame read: {e}")))?;
        if n == 0 {
            if got == 0 {
                return Ok(None);
            }
            return Err(Error::parse(format!(
                "truncated frame header: {got} of {HEADER_LEN} bytes"
            )));
        }
        got += n;
    }
    let n = u16::from_le_bytes([hdr[18], hdr[19]]) as usize;
    let mut body = vec![0u8; n * 2];
    r.read_exact(&mut body)
        .map_err(|e| Error::parse(format!("truncated frame body: {e}")))?;
    let mut full = Vec::with_capacity(HEADER_LEN + body.len());
    full.extend_from_slice(&hdr);
    full.extend_from_slice(&body);
    decode(&full).map(Some)
}
