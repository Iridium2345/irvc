//! Compiles GLSL compute shaders to SPIR-V with `glslc` at build time.

use std::path::Path;
use std::process::Command;

const SHADERS: &[&str] = &[
    "unary",
    "binary",
    "reduce",
    "layernorm",
    "softmax",
    "instancenorm",
    "avgpool",
    "conv",
    "convtranspose",
    "gemm",
    "resize",
    "gru",
    "pad",
    "slice",
    "transpose",
    "copy",
    "gather",
    "cmp",
    "select",
    "cumsum",
];

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");
    let shader_dir = Path::new(&manifest).join("shaders");
    for name in SHADERS {
        let src = shader_dir.join(format!("{name}.comp"));
        let dst = Path::new(&out_dir).join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        let status = Command::new("glslc")
            .arg("-O")
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to run glslc for {}: {e} (install shaderc/glslang)",
                    src.display()
                )
            });
        if !status.success() {
            panic!("glslc failed for {}", src.display());
        }
    }
}
