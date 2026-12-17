//! OpenMultiPhysics GUI entry point.
// release builds on Windows are a GUI-subsystem program: no console window next to the app
// (omp-cli and omp-mcp stay console programs)
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod app;
mod gui_entry;

fn main() -> eframe::Result<()> {
    // Multi-call dispatch: on Unix portable packages, omp-cli / omp-mcp / omp-server / omp-stream / omp-worker
    // are symlinks to this single binary, sharing the entire solver & CAD payload without duplicating it.
    if omp::entrypoints::dispatch_multicall() {
        return Ok(());
    }
    gui_entry::run()
}
