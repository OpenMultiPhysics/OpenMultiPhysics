#[cfg(any(target_os = "linux", target_os = "windows"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    if omp::entrypoints::wants_gui() {
        #[cfg(all(feature = "gui", any(windows, feature = "cli-gui")))]
        {
            if let Err(e) = omp::gui_entry::run() {
                eprintln!("OpenMultiPhysics GUI error: {e}");
                std::process::exit(1);
            }
            return;
        }
        #[cfg(not(all(feature = "gui", any(windows, feature = "cli-gui"))))]
        {
            eprintln!("omp-cli: built without embedded GUI support; run the `omp` binary instead");
            std::process::exit(1);
        }
    }
    if !omp::entrypoints::dispatch_multicall() {
        omp::entrypoints::cli::main();
    }
}
