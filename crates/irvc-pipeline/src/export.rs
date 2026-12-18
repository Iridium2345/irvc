//! Output container encoding: WAV (f32), FLAC and MP3.
//!
//! WAV writes the same 32-bit float mono stream as [`crate::wav`]; FLAC and MP3
//! encode 16-bit PCM taken from the float samples (`s * 32768`, rounded,
//! saturating).

use flacenc::component::BitRepr;
use flacenc::error::Verify;
use irvc_core::{Error, Result};
use sori_mp3_enc::{Quality, Settings};

/// Output container selected by `export_format` (`"WAV"`, `"MP3"`, `"FLAC"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Wav,
    Mp3,
    Flac,
}

impl ExportFormat {
    /// Parse an `export_format` config value; any other value is a params error.
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_uppercase().as_str() {
            "WAV" => Ok(Self::Wav),
            "MP3" => Ok(Self::Mp3),
            "FLAC" => Ok(Self::Flac),
            other => Err(Error::params(format!(
                "unsupported export_format `{other}` (expected WAV, MP3 or FLAC)"
            ))),
        }
    }
}

/// Encode mono float32 samples at `sample_rate` Hz into `format`.
///
/// Rejects a zero sample rate, non-finite samples and an empty buffer; encoder
/// rejections (for example an MP3 sample rate the encoder cannot take) surface
/// as [`Error::Params`].
pub fn encode(format: ExportFormat, sample_rate: u32, samples: &[f32]) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        return Err(Error::params("export: sample rate must be > 0"));
    }
    if samples.is_empty() {
        return Err(Error::params("export: no samples to encode"));
    }
    for (i, s) in samples.iter().enumerate() {
        if !s.is_finite() {
            return Err(Error::params(format!(
                "export: non-finite sample at index {i}"
            )));
        }
    }
    match format {
        ExportFormat::Wav => Ok(crate::wav::encode_wav_f32(sample_rate, samples)),
        ExportFormat::Flac => flac_bytes(sample_rate, &to_i16(samples)),
        ExportFormat::Mp3 => {
            let (rate, pcm) = mp3_input(sample_rate, samples)?;
            mp3_bytes(rate, &pcm)
        }
    }
}

/// MP3 frame rates the encoder accepts; any other input rate is explicitly
/// resampled to 48 kHz before encoding.
const MP3_RATES: [u32; 8] = [48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025];

fn mp3_input(sample_rate: u32, samples: &[f32]) -> Result<(u32, Vec<i16>)> {
    if MP3_RATES.contains(&sample_rate) {
        return Ok((sample_rate, to_i16(samples)));
    }
    let resampled = crate::resample::resample(samples, sample_rate, 48000)?;
    Ok((48000, to_i16(&resampled)))
}

fn to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|s| {
            (s.clamp(-1.0, 1.0) * 32768.0)
                .round()
                .clamp(-32768.0, 32767.0) as i16
        })
        .collect()
}

fn flac_bytes(sample_rate: u32, pcm: &[i16]) -> Result<Vec<u8>> {
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| Error::params(format!("flac config: {e}")))?;
    let samples: Vec<i32> = pcm.iter().map(|&v| i32::from(v)).collect();
    let source = flacenc::source::MemSource::from_samples(&samples, 1, 16, sample_rate as usize);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| Error::params(format!("flac encode: {e}")))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| Error::params(format!("flac stream: {e}")))?;
    Ok(sink.into_inner())
}

fn mp3_bytes(sample_rate: u32, pcm: &[i16]) -> Result<Vec<u8>> {
    let settings = Settings::new(sample_rate, 1, Quality::Standard);
    sori_mp3_enc::encode_i16(&settings, pcm).map_err(|e| Error::params(format!("mp3 encode: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(sample_rate: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    fn stream_info(flac: &[u8]) -> (u32, u32, u32, u64) {
        assert_eq!(&flac[..4], b"fLaC");
        assert_eq!(flac[4] & 0x7f, 0, "first block must be STREAMINFO");
        assert_eq!(u32::from_be_bytes([0, flac[5], flac[6], flac[7]]), 34);
        let b = &flac[8..];
        let sr = (u32::from(b[10]) << 12) | (u32::from(b[11]) << 4) | (u32::from(b[12]) >> 4);
        let channels = u32::from((b[12] >> 1) & 0x07) + 1;
        let bits = (u32::from(b[12] & 0x01) << 4 | u32::from(b[13] >> 4)) + 1;
        let total = (u64::from(b[13] & 0x0f) << 32)
            | (u64::from(b[14]) << 24)
            | (u64::from(b[15]) << 16)
            | (u64::from(b[16]) << 8)
            | u64::from(b[17]);
        (sr, channels, bits, total)
    }

    #[test]
    fn parse_accepts_the_three_names_and_rejects_others() {
        assert_eq!(ExportFormat::parse("WAV").unwrap(), ExportFormat::Wav);
        assert_eq!(ExportFormat::parse("MP3").unwrap(), ExportFormat::Mp3);
        assert_eq!(ExportFormat::parse("FLAC").unwrap(), ExportFormat::Flac);
        let err = ExportFormat::parse("OGG").unwrap_err();
        assert!(matches!(err, Error::Params(_)), "got {err:?}");
        assert_eq!(ExportFormat::parse("wav").unwrap(), ExportFormat::Wav);
        assert!(matches!(
            ExportFormat::parse("ogg").unwrap_err(),
            Error::Params(_)
        ));
    }

    #[test]
    fn wav_matches_wav_writer_and_roundtrips() {
        let sr = 40000;
        let samples = tone(sr, 800);
        let bytes = encode(ExportFormat::Wav, sr, &samples).unwrap();
        let path =
            std::env::temp_dir().join(format!("irvc_v2_export_wav_{}.wav", std::process::id()));
        crate::wav::write_wav_f32(&path, sr, &samples).unwrap();
        let on_disk = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(bytes, on_disk);
        let (got_sr, got) = crate::wav::parse_wav(&bytes).unwrap();
        assert_eq!(got_sr, sr);
        assert_eq!(got, samples);
    }

    #[test]
    fn flac_header_carries_rate_channels_bits_and_length() {
        let sr = 40000;
        let samples = tone(sr, 800);
        let bytes = encode(ExportFormat::Flac, sr, &samples).unwrap();
        assert_eq!(stream_info(&bytes), (sr, 1, 16, 800));
        assert_eq!(bytes, encode(ExportFormat::Flac, sr, &samples).unwrap());
        // STREAMINFO ends at byte 42; the first frame starts with the 14-bit
        // frame sync followed by a fixed-block-size strategy bit.
        assert_eq!(&bytes[42..44], &[0xFF, 0xF8], "first FLAC frame sync");
    }

    #[test]
    fn mp3_has_frame_sync_and_grows_with_input() {
        let sr = 40000;
        let short = encode(ExportFormat::Mp3, sr, &tone(sr, 8000)).unwrap();
        let long = encode(ExportFormat::Mp3, sr, &tone(sr, 16000)).unwrap();
        assert_eq!(&short[..2], &[0xFF, 0xFB], "MPEG-1 Layer III frame sync");
        assert!(
            long.len() > short.len(),
            "{} vs {}",
            long.len(),
            short.len()
        );
        assert_eq!(
            short,
            encode(ExportFormat::Mp3, sr, &tone(sr, 8000)).unwrap()
        );
    }

    #[test]
    fn rejects_bad_sample_rate_empty_buffer_and_non_finite_samples() {
        let sr = 40000;
        for fmt in [ExportFormat::Wav, ExportFormat::Mp3, ExportFormat::Flac] {
            let err = encode(fmt, 0, &tone(sr, 800)).unwrap_err();
            assert!(matches!(err, Error::Params(_)), "{fmt:?}: {err:?}");
            let err = encode(fmt, sr, &[]).unwrap_err();
            assert!(matches!(err, Error::Params(_)), "{fmt:?}: {err:?}");
            let mut bad = tone(sr, 800);
            bad[400] = f32::NAN;
            let err = encode(fmt, sr, &bad).unwrap_err();
            assert!(matches!(err, Error::Params(_)), "{fmt:?}: {err:?}");
        }
        let err = encode(ExportFormat::Mp3, 1000, &tone(1000, 800));
        assert!(
            err.is_ok(),
            "non-standard rates resample to 48 kHz: {err:?}"
        );
    }

    #[test]
    fn mp3_resamples_nonstandard_rates_to_48k() {
        let bytes = encode(ExportFormat::Mp3, 40000, &tone(40000, 8000)).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xFB]);
        // MPEG-1 Layer III header: sample-rate index 1 = 48 kHz.
        assert_eq!((bytes[2] >> 2) & 0b11, 1, "MP3 must be 48 kHz");
    }

    #[test]
    fn loud_and_quiet_samples_stay_within_full_scale() {
        let sr = 40000;
        let samples: Vec<f32> = (0..800)
            .map(|i| match i % 4 {
                0 => 1.0,
                1 => -1.0,
                2 => 2.0,
                _ => -2.0,
            })
            .collect();
        assert_eq!(
            to_i16(&samples).iter().take(4).copied().collect::<Vec<_>>(),
            vec![32767, -32768, 32767, -32768]
        );
        let bytes = encode(ExportFormat::Flac, sr, &samples).unwrap();
        assert_eq!(stream_info(&bytes).3, 800);
    }
}
