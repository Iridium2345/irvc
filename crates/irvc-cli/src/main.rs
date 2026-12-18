//! `irvc-v2` CLI: offline convert and bench commands.

mod bench;
mod convert;
mod serve;

use irvc_core::Error;

const USAGE: &str = "irvc-v2 <convert|bench|serve> [options]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    let rest = &args[1..];
    let result = match cmd.as_str() {
        "convert" => convert::run_convert(rest),
        "bench" => bench::run_bench(rest),
        "serve" => serve::run_serve(rest),
        "--help" | "-h" => {
            eprintln!(
                "{USAGE}\n  convert --input <wav> --output <wav> [--model-dir <dir>] [--share-dir <dir>] [--config <toml>] [--backend cpu|vulkan|hybrid|auto] [--index-rate <f32>] [--protect <f32>] [--pitch <i32>] [--rms-mix-rate <f32>] [--filter-radius <u32>] [--rnd-seed <u64>]\n  bench [--model-dir <dir>] [--share-dir <dir>] [--config <toml>] [--backend cpu|vulkan|hybrid|auto] [--window-samples <n>] [--frames <T>] [--reps <n>]"
            );
            Ok(0)
        }
        other => Err(Error::params(format!("unknown command `{other}`"))),
    };
    match result {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
