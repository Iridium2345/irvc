//! Locate function items in masked Rust source: signature parameter count and
//! byte span of the body (or trailing semicolon for declarations).

pub struct FnSpan {
    pub name: String,
    pub params: usize,
    pub start: usize,
    pub end: usize,
}

pub fn functions(masked: &[u8]) -> Vec<FnSpan> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 1 < masked.len() {
        if masked[i] == b'f' && masked[i + 1] == b'n' {
            let before = i == 0 || !is_ident(masked[i - 1]);
            let after = i + 2;
            if before
                && (after >= masked.len() || !is_ident(masked[after]))
                && let Some(span) = parse_fn(masked, i, after)
            {
                out.push(span);
            }
        }
        i += 1;
    }
    out
}

fn parse_fn(masked: &[u8], start: usize, after_kw: usize) -> Option<FnSpan> {
    let mut j = skip_ws(masked, after_kw);
    if masked.get(j) == Some(&b'r') && masked.get(j + 1) == Some(&b'#') {
        j += 2;
    }
    let name_start = j;
    while j < masked.len() && is_ident(masked[j]) {
        j += 1;
    }
    if j == name_start {
        return None;
    }
    let name = String::from_utf8_lossy(&masked[name_start..j]).into_owned();
    j = skip_ws(masked, j);
    if masked.get(j) == Some(&b'<') {
        j = skip_angles(masked, j)?;
        j = skip_ws(masked, j);
    }
    if masked.get(j) != Some(&b'(') {
        return None;
    }
    let close = match_paren(masked, j)?;
    let params = count_params(&masked[j + 1..close]);
    let (end, has_body) = item_end(masked, close + 1)?;
    let end = if has_body {
        match_brace(masked, end)?
    } else {
        end
    };
    Some(FnSpan {
        name,
        params,
        start,
        end,
    })
}

fn item_end(masked: &[u8], from: usize) -> Option<(usize, bool)> {
    let (mut paren, mut bracket, mut angle) = (0i32, 0i32, 0i32);
    let mut j = from;
    while j < masked.len() {
        let c = masked[j];
        if c == b'-' && masked.get(j + 1) == Some(&b'>') {
            j += 2;
            continue;
        }
        match c {
            b'(' => paren += 1,
            b')' => paren -= 1,
            b'[' => bracket += 1,
            b']' => bracket -= 1,
            b'<' => angle += 1,
            b'>' => angle -= 1,
            b'{' if paren == 0 && bracket == 0 && angle == 0 => return Some((j, true)),
            b';' if paren == 0 && bracket == 0 && angle == 0 => return Some((j, false)),
            _ => {}
        }
        j += 1;
    }
    None
}

fn skip_angles(masked: &[u8], from: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut j = from;
    while j < masked.len() {
        let c = masked[j];
        if c == b'-' && masked.get(j + 1) == Some(&b'>') {
            j += 2;
            continue;
        }
        if c == b'<' {
            depth += 1;
        } else if c == b'>' {
            depth -= 1;
            if depth == 0 {
                return Some(j + 1);
            }
        } else if c == b';' || c == b'{' {
            return None;
        }
        j += 1;
    }
    None
}

fn match_paren(masked: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut j = open;
    while j < masked.len() {
        if masked[j] == b'(' {
            depth += 1;
        } else if masked[j] == b')' {
            depth -= 1;
            if depth == 0 {
                return Some(j);
            }
        }
        j += 1;
    }
    None
}

fn match_brace(masked: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut j = open;
    while j < masked.len() {
        if masked[j] == b'{' {
            depth += 1;
        } else if masked[j] == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(j);
            }
        }
        j += 1;
    }
    None
}

fn count_params(slice: &[u8]) -> usize {
    let (mut paren, mut bracket, mut brace, mut angle) = (0i32, 0i32, 0i32, 0i32);
    let mut params = 0usize;
    let mut cur_start = 0usize;
    let mut j = 0usize;
    while j <= slice.len() {
        let at_end = j == slice.len();
        let c = if at_end { b',' } else { slice[j] };
        if !at_end && c == b'-' && slice.get(j + 1) == Some(&b'>') {
            j += 2;
            continue;
        }
        if !at_end {
            match c {
                b'(' => paren += 1,
                b')' => paren -= 1,
                b'[' => bracket += 1,
                b']' => bracket -= 1,
                b'{' => brace += 1,
                b'}' => brace -= 1,
                b'<' => angle += 1,
                b'>' => angle -= 1,
                _ => {}
            }
        }
        let split = at_end || (c == b',' && paren == 0 && bracket == 0 && brace == 0 && angle == 0);
        if split {
            let param = &slice[cur_start..j.min(slice.len())];
            if !trim(param).is_empty() && !is_receiver(param) {
                params += 1;
            }
            cur_start = j + 1;
        }
        j += 1;
    }
    params
}

fn is_receiver(param: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(param) else {
        return false;
    };
    let s = s.trim();
    let s = s.strip_prefix('&').unwrap_or(s).trim();
    let s = strip_lifetime(s);
    let s = s.strip_prefix("mut ").unwrap_or(s).trim();
    s == "self" || s.starts_with("self:")
}

fn strip_lifetime(s: &str) -> &str {
    let Some(rest) = s.strip_prefix('\'') else {
        return s;
    };
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    rest[end..].trim()
}

fn trim(slice: &[u8]) -> &[u8] {
    let mut a = 0usize;
    let mut b = slice.len();
    while a < b && slice[a].is_ascii_whitespace() {
        a += 1;
    }
    while b > a && slice[b - 1].is_ascii_whitespace() {
        b -= 1;
    }
    &slice[a..b]
}

fn skip_ws(masked: &[u8], from: usize) -> usize {
    let mut j = from;
    while j < masked.len() && masked[j].is_ascii_whitespace() {
        j += 1;
    }
    j
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}
