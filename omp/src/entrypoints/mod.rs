//! Shared CLI / service entry points for the multi-call OpenMultiPhysics executable.
//!
//! Packaging builds one binary on Unix (`omp`, with `omp-cli`, `omp-mcp`, `omp-server`, `omp-stream`,
//! and `omp-worker` as symlinks) and one core binary on Windows (`omp-cli.exe` console multi-call
//! subsystem with embedded GUI entry point) plus tiny zero-dependency launcher shims (`omp-gui-shim.exe`
//! packaged as `omp.exe` with `windows_subsystem = "windows"`, and `omp-shim.exe` for the console tools).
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
    let stem = std::path::Path::new(&arg0).file_stem()?.to_str()?.to_ascii_lowercase();
    Some(stem)
}

/// Returns `true` when invoked with `OMP_MULTICALL=gui` (or `OMP_MULTICALL=omp`, or via an
/// `omp` executable stem). Used by `omp-cli.exe` on Windows when launched by the `omp.exe`
/// GUI-subsystem shim (`omp-gui-shim`).
pub fn wants_gui() -> bool {
    matches!(requested_mode().as_deref(), Some("gui" | "omp"))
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
