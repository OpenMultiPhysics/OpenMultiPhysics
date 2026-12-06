//! Runtime availability probing (wgpu + dynamic CUDA detection).

/// Returns `true` when the CUDA driver library is dynamically present, initializes cleanly,
/// and reports at least one CUDA device. Never panics if `libcuda` / `nvcuda` is absent.
#[cfg(not(target_os = "macos"))]
pub fn cuda_available() -> bool {
    let probe = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `is_culib_present` attempts `libloading::Library::new` on `cuda`/`nvcuda`
        // without aborting if the library is missing.
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        if !present {
            return false;
        }
        if cudarc::driver::result::init().is_err() {
            return false;
        }
        cudarc::driver::result::device::get_count()
            .map(|count| count > 0)
            .unwrap_or(false)
    }));
    probe.unwrap_or(false)
}

#[cfg(target_os = "macos")]
pub fn cuda_available() -> bool {
    false
}

/// Returns the list of operational compute runtimes on this host in `HELLO` advertisement order.
///
/// `"wgpu"` is always present; `"cuda"` is appended on non-macOS hosts when the CUDA driver
/// loads dynamically and exposes at least one device.
pub fn available_runtimes() -> Vec<&'static str> {
    let mut runtimes = vec!["wgpu"];
    if cuda_available() {
        runtimes.push("cuda");
    }
    runtimes
}
