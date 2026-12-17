//! Workspace scale-limit gate: file <= 250 lines, function <= 50 lines,
//! parameters <= 5 (the `self` receiver is not counted).
//!
//! The scanner works on source text after masking comments and literals so
//! braces and `fn` tokens inside them never affect the measurement.

mod mask;
mod parse;
mod scan;
mod selftest;

use std::path::Path;

#[test]
fn workspace_scale_limits() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../");
    let (violations, stats) = scan::scan_workspace(&root);
    assert!(
        stats.files >= 100 && stats.functions >= 500,
        "scanner saw too little source: {} files, {} functions",
        stats.files,
        stats.functions
    );
    if !violations.is_empty() {
        let detail: Vec<String> = violations
            .iter()
            .map(|v| format!("{}:{}: {}", v.file.display(), v.line, v.message))
            .collect();
        panic!(
            "scale-limit violations ({}):\n{}",
            detail.len(),
            detail.join("\n")
        );
    }
}
