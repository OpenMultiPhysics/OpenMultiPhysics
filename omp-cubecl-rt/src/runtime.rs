//! Runtime availability probing (`wgpu` + dynamic CUDA detection) and persistent CubeCL cache setup.

use std::path::{Path, PathBuf};
use std::sync::Once;

/// Returns `true` when the CUDA driver library is dynamically present, initializes cleanly,
/// and reports at least one CUDA device. Never panics if `libcuda` / `nvcuda` is absent.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_available() -> bool {
    let probe = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `is_culib_present` attempts dynamic loading of `libcuda` / `nvcuda`
        // without aborting if the library is absent.
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        if !present {
            return false;
        }
        if cudarc::driver::result::init().is_err() {
            return false;
        }
        cudarc::driver::result::device::get_count().map(|count| count > 0).unwrap_or(false)
    }));
    probe.unwrap_or(false)
}

#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
pub fn cuda_available() -> bool {
    false
}

/// Returns the list of operational compute runtimes on this host.
///
/// `"wgpu"` is included when the `wgpu` feature is enabled; `"cuda"` is appended on non-macOS
/// hosts when the `cuda` feature is enabled and the CUDA driver exposes at least one device.
pub fn available_runtimes() -> Vec<&'static str> {
    let mut runtimes = Vec::new();
    #[cfg(feature = "wgpu")]
    runtimes.push("wgpu");
    if cuda_available() {
        runtimes.push("cuda");
    }
    runtimes
}

static CACHE_INIT: Once = Once::new();

/// Resolves the preferred persistent CubeCL cache directory:
/// 1. Explicit `CUBECL_CACHE_DIR` override (if non-empty).
/// 2. Platform user cache directory (`openmultiphysics/cubecl`).
/// 3. Fallback temporary directory (`openmultiphysics-cubecl`).
pub fn resolve_cubecl_cache_dir_from(
    explicit: Option<&str>,
    xdg_cache: Option<&str>,
    home: Option<&str>,
    local_app_data: Option<&str>,
    temp_dir: &Path,
) -> (PathBuf, bool) {
    if let Some(dir) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return (PathBuf::from(dir), true);
    }

    #[cfg(target_os = "macos")]
    {
        let _ = (xdg_cache, local_app_data);
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join("Library").join("Caches").join("openmultiphysics").join("cubecl"), false);
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = xdg_cache;
        if let Some(la) = local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(la).join("openmultiphysics").join("cubecl"), false);
        }
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join("AppData").join("Local").join("openmultiphysics").join("cubecl"), false);
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = local_app_data;
        if let Some(xdg) = xdg_cache.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(xdg).join("openmultiphysics").join("cubecl"), false);
        }
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join(".cache").join("openmultiphysics").join("cubecl"), false);
        }
    }

    (temp_dir.join("openmultiphysics-cubecl"), false)
}

fn ensure_dir_writable(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let probe = dir.join(format!(".omp_cubecl_probe_{}", std::process::id()));
    std::fs::write(&probe, b"ok").map_err(|e| format!("write probe failed: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Configures CubeCL's persistent kernel/autotune cache root once per process.
///
/// Respects an explicit `CUBECL_CACHE_DIR` override; otherwise uses a per-user writable cache
/// directory so compiled kernels survive across invocations. Fails gracefully if the target
/// directory is read-only.
pub fn init_cubecl_cache() {
    CACHE_INIT.call_once(|| {
        use cubecl::config::RuntimeConfig as _;
        // Trigger CubeCL config singleton load first so its `on_loaded()` hook does not later
        // overwrite the explicit environment root configured below.
        let _ = cubecl::config::CubeClRuntimeConfig::get();

        let explicit = std::env::var("CUBECL_CACHE_DIR").ok();
        let xdg = std::env::var("XDG_CACHE_HOME").ok();
        let home = std::env::var("HOME").ok().or_else(|| std::env::var("USERPROFILE").ok());
        let local_app = std::env::var("LOCALAPPDATA").ok();
        let temp_dir = std::env::temp_dir();

        let (dir, is_explicit) = resolve_cubecl_cache_dir_from(
            explicit.as_deref(),
            xdg.as_deref(),
            home.as_deref(),
            local_app.as_deref(),
            &temp_dir,
        );

        match ensure_dir_writable(&dir) {
            Ok(()) => {
                cubecl::environment::set_root(dir);
            }
            Err(err) => {
                if is_explicit {
                    eprintln!(
                        "omp-cubecl-rt: CUBECL_CACHE_DIR '{}' is not writable ({err}); continuing without persistent kernel cache",
                        dir.display()
                    );
                } else {
                    let fallback = temp_dir.join("openmultiphysics-cubecl");
                    if fallback != dir && ensure_dir_writable(&fallback).is_ok() {
                        cubecl::environment::set_root(fallback);
                    } else {
                        eprintln!(
                            "omp-cubecl-rt: CubeCL cache directory '{}' is not writable ({err}); continuing without persistent kernel cache",
                            dir.display()
                        );
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubecl_cache_dir_respects_override_and_platform_default() {
        let tmp = PathBuf::from("/tmp");
        let (p, explicit) =
            resolve_cubecl_cache_dir_from(Some("/custom/cache"), Some("/xdg"), Some("/home/u"), Some("C:\\App"), &tmp);
        assert_eq!(p, PathBuf::from("/custom/cache"));
        assert!(explicit);

        let (p2, explicit2) =
            resolve_cubecl_cache_dir_from(Some("   "), Some("/xdg"), Some("/home/u"), Some("C:\\App"), &tmp);
        assert!(!explicit2);
        assert!(p2.ends_with(Path::new("openmultiphysics").join("cubecl")));

        let (p3, explicit3) = resolve_cubecl_cache_dir_from(None, None, None, None, &tmp);
        assert!(!explicit3);
        assert_eq!(p3, tmp.join("openmultiphysics-cubecl"));
    }
}
