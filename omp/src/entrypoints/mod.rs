//! Shared CLI / service entry points for the multi-call OpenMultiPhysics executable.
//!
//! Packaging builds one binary on Unix (`omp`, with `omp-cli`, `omp-mcp`, `omp-server`, `omp-stream`,
//! and `omp-worker` as symlinks) and two binaries on Windows (`omp.exe` for the GUI subsystem and
//! `omp-cli.exe` for the console subsystem, with tiny `omp-shim.exe` launchers for the other tools).
//! Dispatch checks `OMP_MULTICALL` first, then the basename of `argv[0]`.

pub mod cli;
pub mod mcp;
pub mod server;
pub mod stream;
pub mod worker;

fn requested_mode() -> Option<String> {
    if let Ok(mode) = std::env::var("OMP_MULTICALL") {
        let m = mode.trim().to_ascii_lowercase();
        if !m.is_empty() {
            return Some(m);
        }
    }
    let arg0 = std::env::args_os().next()?;
    let stem = std::path::Path::new(&arg0)
        .file_stem()?
        .to_str()?
        .to_ascii_lowercase();
    Some(stem)
}

/// Dispatches to a non-GUI entry point when invoked under its alias (`omp-cli`, `omp-mcp`,
/// `omp-server`, `omp-stream`, `omp-worker`) or with `OMP_MULTICALL` set. Returns `true` if a
/// mode ran (the caller should return immediately), or `false` to continue with the binary's
/// default entry point (GUI for `omp`, CLI for `omp-cli`).
pub fn dispatch_multicall() -> bool {
    match requested_mode().as_deref() {
        Some("omp-cli" | "cli") => {
            cli::main();
            true
        }
        Some("omp-mcp" | "mcp") => {
            mcp::main();
            true
        }
        Some("omp-server" | "server") => {
            server::main();
            true
        }
        Some("omp-stream" | "stream") => {
            stream::main();
            true
        }
        Some("omp-worker" | "worker") => {
            worker::main();
            true
        }
        _ => false,
    }
}
