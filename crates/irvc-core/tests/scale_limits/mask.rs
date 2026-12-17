//! Mask comments, string literals and char literals so structural scanning
//! only observes Rust code. Output has the same length as the input; masked
//! bytes become spaces while newlines are preserved.

pub fn mask(src: &str) -> Vec<u8> {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0usize;
    while i < b.len() {
        let next = b.get(i + 1).copied();
        if b[i] == b'/' && next == Some(b'/') {
            i = line_comment(&mut out, b, i);
        } else if b[i] == b'/' && next == Some(b'*') {
            i = block_comment(&mut out, b, i);
        } else if let Some(quote) = raw_start(b, i) {
            i = raw_string(&mut out, b, i, quote);
        } else if b[i] == b'"' {
            i = string_lit(&mut out, b, i);
        } else if b[i] == b'\'' {
            i = quote(&mut out, b, i);
        } else {
            i += 1;
        }
    }
    out
}

fn blank(out: &mut [u8], from: usize, to: usize) {
    let to = to.min(out.len());
    if from >= to {
        return;
    }
    for byte in &mut out[from..to] {
        if *byte != b'\n' {
            *byte = b' ';
        }
    }
}

fn line_comment(out: &mut [u8], b: &[u8], i: usize) -> usize {
    let end = b[i..]
        .iter()
        .position(|&c| c == b'\n')
        .map_or(b.len(), |p| i + p);
    blank(out, i, end);
    end
}

fn block_comment(out: &mut [u8], b: &[u8], i: usize) -> usize {
    let mut depth = 0usize;
    let mut j = i;
    while j < b.len() {
        if b[j] == b'/' && b.get(j + 1) == Some(&b'*') {
            depth += 1;
            j += 2;
        } else if b[j] == b'*' && b.get(j + 1) == Some(&b'/') {
            depth -= 1;
            j += 2;
            if depth == 0 {
                blank(out, i, j);
                return j;
            }
        } else {
            j += 1;
        }
    }
    blank(out, i, b.len());
    b.len()
}

fn raw_start(b: &[u8], i: usize) -> Option<usize> {
    if i > 0 && is_ident(b[i - 1]) {
        return None;
    }
    let mut j = i;
    if b[j] == b'b' || b[j] == b'c' {
        if b.get(j + 1) != Some(&b'r') {
            return None;
        }
        j += 1;
    }
    if b.get(j) != Some(&b'r') {
        return None;
    }
    j += 1;
    while b.get(j) == Some(&b'#') {
        j += 1;
    }
    (b.get(j) == Some(&b'"')).then_some(j)
}

fn raw_string(out: &mut [u8], b: &[u8], start: usize, quote: usize) -> usize {
    let prefix = if b[start] == b'r' { 1 } else { 2 };
    let hashes = quote - start - prefix;
    let mut j = quote + 1;
    while j < b.len() {
        if b[j] == b'"' && b[j + 1..].starts_with(&vec![b'#'; hashes]) {
            let end = j + 1 + hashes;
            blank(out, start, end);
            return end;
        }
        j += 1;
    }
    blank(out, start, b.len());
    b.len()
}

fn string_lit(out: &mut [u8], b: &[u8], i: usize) -> usize {
    let mut j = i + 1;
    while j < b.len() {
        if b[j] == b'\\' {
            j += 2;
        } else if b[j] == b'"' {
            blank(out, i, j + 1);
            return j + 1;
        } else {
            j += 1;
        }
    }
    blank(out, i, b.len());
    b.len()
}

fn quote(out: &mut [u8], b: &[u8], i: usize) -> usize {
    if b.get(i + 1) == Some(&b'\\') {
        let mut j = i + 3;
        while j < b.len() {
            if b[j] == b'\\' {
                j += 2;
            } else if b[j] == b'\'' {
                blank(out, i, j + 1);
                return j + 1;
            } else if b[j] == b'\n' {
                break;
            } else {
                j += 1;
            }
        }
        return i + 1;
    }
    let Some(ch) = std::str::from_utf8(&b[i + 1..])
        .ok()
        .and_then(|s| s.chars().next())
    else {
        return i + 1;
    };
    let end = i + 1 + ch.len_utf8();
    if b.get(end) == Some(&b'\'') {
        blank(out, i, end + 1);
        end + 1
    } else {
        i + 1
    }
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}
