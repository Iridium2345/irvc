//! `irvc-v2-client`: realtime client for `irvc-v2 serve` (Linux: PulseAudio,
//! or WAV-file mode when no audio device is available).

use std::process::ExitCode;

use irvc_client::cli::parse_args;
use irvc_client::run::run;

const USAGE: &str = "irvc-v2-client [--server 127.0.0.1:17600] [--capture <source>] [--playback <sink>] [--sample-rate 40000] [--block-ms 50] [--dev-rate 48000] [--dev-block-ms 20] [--input-wav <in>] [--output-wav <out>] [--duration-ms <n>] [--stream-id 1]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match real_main(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn real_main(args: &[String]) -> irvc_core::Result<()> {
    let opts = parse_args(args)?;
    let st = run(&opts)?;
    println!(
        "ok: frames_sent={} frames_recv={} out_samples={} max_send_lag_ms={:.1}",
        st.frames_sent, st.frames_recv, st.out_samples, st.max_send_lag_ms
    );
    Ok(())
}
