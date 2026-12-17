//! Flat JSON object parser for `params.json`.

use irvc_core::{Error, Result};

pub(super) fn parse_f32(s: &str, key: &str) -> Result<f32> {
    s.parse::<f32>()
        .map_err(|_| Error::params(format!("params `{key}` is not a number")))
}

/// Parse a flat JSON object with string keys and primitive values.
pub(super) fn parse_flat_json(text: &str) -> Result<Vec<(String, String)>> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();
    skip_ws(bytes, &mut pos);
    expect(bytes, &mut pos, b'{')?;
    loop {
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b'}' {
            break;
        }
        let key = parse_json_string(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        expect(bytes, &mut pos, b':')?;
        skip_ws(bytes, &mut pos);
        let val = if pos < bytes.len() && bytes[pos] == b'"' {
            parse_json_string(bytes, &mut pos)?
        } else {
            let start = pos;
            while pos < bytes.len()
                && !matches!(bytes[pos], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
            {
                pos += 1;
            }
            String::from_utf8_lossy(&bytes[start..pos]).into_owned()
        };
        out.push((key, val));
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        }
    }
    Ok(out)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\n' | b'\r' | b'\t') {
        *pos += 1;
    }
}

fn expect(bytes: &[u8], pos: &mut usize, ch: u8) -> Result<()> {
    if bytes.get(*pos) != Some(&ch) {
        return Err(Error::parse(format!(
            "json: expected `{}` at byte {pos}",
            ch as char
        )));
    }
    *pos += 1;
    Ok(())
}

fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Result<String> {
    expect(bytes, pos, b'"')?;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != b'"' {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(Error::parse("json: unterminated string"));
    }
    let s = String::from_utf8_lossy(&bytes[start..*pos]).into_owned();
    *pos += 1;
    Ok(s)
}
