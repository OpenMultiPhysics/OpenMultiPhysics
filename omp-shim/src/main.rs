//! Zero-dependency multi-call launcher shim for OpenMultiPhysics console tools on Windows.
//!
//! Copied in portable Windows packages as `omp-mcp.exe`, `omp-server.exe`, `omp-stream.exe`, and
//! `omp-worker.exe`. Inspects its own executable stem and forwards all arguments and stdio to the
//! sibling `omp-cli.exe` with `OMP_MULTICALL=<stem>`.

use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("omp-shim: cannot locate current executable: {e}");
            return ExitCode::from(1);
        }
    };
    let mode = exe
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("omp-cli")
        .to_ascii_lowercase();
    let target_name = if cfg!(windows) { "omp-cli.exe" } else { "omp-cli" };
    let target: PathBuf = exe.with_file_name(target_name);
    let mut cmd = Command::new(&target);
    cmd.env("OMP_MULTICALL", &mode);
    cmd.args(std::env::args_os().skip(1));
    match cmd.status() {
        Ok(status) => match status.code() {
            Some(c) => ExitCode::from((c & 0xff) as u8),
            None => ExitCode::from(1),
        },
        Err(e) => {
            eprintln!("omp-shim: failed to launch {}: {e}", target.display());
            ExitCode::from(1)
        }
    }
}
