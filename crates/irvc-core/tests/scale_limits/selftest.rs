//! Non-vacuous self-tests for the scale-limit scanner: synthetic violations
//! must be reported and boundary values must pass.

use std::path::Path;

use crate::scan;

fn violations(src: &str) -> Vec<scan::Violation> {
    let (found, _) = scan::check_source(Path::new("sample.rs"), src);
    found
}

fn has_kind(found: &[scan::Violation], needle: &str) -> bool {
    found.iter().any(|v| v.message.contains(needle))
}

fn fn_source(lines: usize) -> String {
    let mut out = String::from("fn probe() {\n");
    for _ in 2..lines {
        out.push_str("    let _ = 1;\n");
    }
    out.push('}');
    out
}

#[test]
fn file_line_limit_boundary() {
    let ok = "// x\n".repeat(scan::MAX_FILE_LINES);
    assert!(violations(&ok).is_empty());
    let bad = "// x\n".repeat(scan::MAX_FILE_LINES + 1);
    let found = violations(&bad);
    assert!(
        has_kind(
            &found,
            &format!("file has {} lines", scan::MAX_FILE_LINES + 1)
        ),
        "expected a file line-limit violation, got {found:?}"
    );
}

#[test]
fn function_line_limit_boundary() {
    let ok = fn_source(scan::MAX_FN_LINES);
    assert!(violations(&ok).is_empty(), "50-line fn must pass");
    let bad = fn_source(scan::MAX_FN_LINES + 1);
    let found = violations(&bad);
    assert!(
        has_kind(&found, "fn probe spans 51 lines"),
        "expected a function line-limit violation, got {found:?}"
    );
}

#[test]
fn parameter_limit_and_receiver() {
    let ok = "fn probe(a: u8, b: u8, c: u8, d: u8, e: u8) {}";
    assert!(violations(ok).is_empty());
    let bad = "fn probe(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {}";
    assert!(has_kind(&violations(bad), "fn probe has 6 params"));
    let method = "struct S; impl S { fn probe(&self, a: u8, b: u8, c: u8, d: u8, e: u8) {} }";
    assert!(violations(method).is_empty(), "self receiver is excluded");
    let method =
        "struct S; impl S { fn probe(&mut self, a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {} }";
    assert!(has_kind(&violations(method), "fn probe has 6 params"));
}

#[test]
fn generic_commas_count_as_one_param() {
    let src = "fn probe(a: Option<(u8, u8)>, b: Vec<Vec<u8>>, c: u8, d: u8, e: u8) {}";
    assert!(violations(src).is_empty());
    let src =
        "fn probe(\n    a: u8,\n    b: u8,\n    c: u8,\n    d: u8,\n    e: u8,\n    f: u8,\n) {}";
    assert!(has_kind(&violations(src), "fn probe has 6 params"));
}

#[test]
fn comments_and_literals_are_ignored() {
    let src = concat!(
        "// fn fake(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {}\n",
        "/* nested /* fn fake() {} */ fn fake2() {} */\n",
        "const S: &str = \"fn fake(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {\";\n",
        "const R: &str = r#\"fn fake(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {}\"#;\n",
        "fn ok() {}\n",
    );
    let found = violations(src);
    assert!(
        found.is_empty(),
        "masked literals must not be parsed: {found:?}"
    );
}

#[test]
fn string_braces_do_not_distort_bodies() {
    let src = concat!(
        "fn ok() {\n",
        "    let _ = \"}\";\n",
        "}\n",
        "fn late(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) {}\n",
    );
    assert!(has_kind(&violations(src), "fn late has 6 params"));
}
