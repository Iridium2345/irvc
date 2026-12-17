//! Scan Rust source files for file/function/parameter scale-limit violations.

use std::path::{Path, PathBuf};

use crate::mask;
use crate::parse;

pub const MAX_FILE_LINES: usize = 250;
pub const MAX_FN_LINES: usize = 50;
pub const MAX_PARAMS: usize = 5;

#[derive(Debug, Clone)]
pub struct Violation {
    pub file: PathBuf,
    pub line: usize,
    pub message: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScanStats {
    pub files: usize,
    pub functions: usize,
}

pub fn scan_workspace(root: &Path) -> (Vec<Violation>, ScanStats) {
    let mut files = Vec::new();
    let mut violations = Vec::new();
    collect_rs(&root.join("crates"), &mut files, &mut violations);
    files.sort();
    let mut stats = ScanStats::default();
    for path in files {
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) => {
                violations.push(Violation {
                    file: path,
                    line: 1,
                    message: format!("unreadable source: {e}"),
                });
                continue;
            }
        };
        let (mut found, fns) = check_source(&path, &text);
        stats.files += 1;
        stats.functions += fns;
        violations.append(&mut found);
    }
    (violations, stats)
}

pub fn check_source(file: &Path, text: &str) -> (Vec<Violation>, usize) {
    let mut out = Vec::new();
    let lines = text.lines().count();
    if lines > MAX_FILE_LINES {
        out.push(Violation {
            file: file.to_path_buf(),
            line: 1,
            message: format!("file has {lines} lines (max {MAX_FILE_LINES})"),
        });
    }
    let masked = mask::mask(text);
    let fns = parse::functions(&masked);
    for f in &fns {
        let start = line_of(&masked, f.start);
        let end = line_of(&masked, f.end);
        let len = end - start + 1;
        if len > MAX_FN_LINES {
            out.push(Violation {
                file: file.to_path_buf(),
                line: start,
                message: format!("fn {} spans {len} lines (max {MAX_FN_LINES})", f.name),
            });
        }
        if f.params > MAX_PARAMS {
            out.push(Violation {
                file: file.to_path_buf(),
                line: start,
                message: format!("fn {} has {} params (max {MAX_PARAMS})", f.name, f.params),
            });
        }
    }
    (out, fns.len())
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>, violations: &mut Vec<Violation>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            violations.push(Violation {
                file: dir.to_path_buf(),
                line: 1,
                message: format!("unreadable directory: {e}"),
            });
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => {
                violations.push(Violation {
                    file: dir.to_path_buf(),
                    line: 1,
                    message: format!("unreadable directory entry: {e}"),
                });
                continue;
            }
        };
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) != Some("target") {
                collect_rs(&path, out, violations);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn line_of(masked: &[u8], pos: usize) -> usize {
    let pos = pos.min(masked.len());
    masked[..pos].iter().filter(|&&b| b == b'\n').count() + 1
}
