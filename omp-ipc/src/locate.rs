//! Shared executable locator for the unified `omp-gpu` helper and standalone
//! `omp-lbm` / `omp-mpm` / `omp-vbd` binaries.

use std::path::PathBuf;

/// `CREATE_NO_WINDOW`: prevents spawned helper processes from opening a console window on Windows.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Returns the platform executable filename (`<stem>.exe` on Windows, `<stem>` elsewhere).
pub fn exe_name(stem: &str) -> String {
    if cfg!(windows) { format!("{stem}.exe") } else { stem.to_string() }
}

/// Package root directories matching `omp-core::platform::roots()`: for a macOS `.app` bundle
/// (`Contents/MacOS`), `Contents/Resources`, `Contents`, the executable folder, and the folder
/// containing the bundle; elsewhere, the executable's folder.
pub fn package_roots() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if dir.ends_with("Contents/MacOS") {
            if let Some(contents) = dir.parent() {
                v.push(contents.join("Resources"));
                v.push(contents.to_path_buf());
            }
            v.push(dir.to_path_buf());
            if let Some(bundle_parent) = dir.ancestors().nth(3) {
                v.push(bundle_parent.to_path_buf());
            }
        } else {
            v.push(dir.to_path_buf());
        }
    }
    v
}

/// Candidate directories searched for a helper executable:
/// 1. Explicit environment variable override (`env_var`, if non-empty).
/// 2. `<bundle>/Contents/Frameworks/<lib_subdir>` (self-contained macOS `.app`), `<root>/lib/<lib_subdir>`,
///    and `<root>` for each directory in [`package_roots()`].
/// 3. Workspace `target/{dist,release,debug}`.
pub fn helper_search_dirs(env_var: &str, lib_subdir: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os(env_var)
        && !d.is_empty()
    {
        v.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.ends_with("Contents/MacOS")
        && let Some(contents) = dir.parent()
    {
        v.push(contents.join("Frameworks").join(lib_subdir));
    }
    for r in package_roots() {
        v.push(r.join("lib").join(lib_subdir));
        v.push(r);
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/dist")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Folders searched for the unified multi-call `omp-gpu` helper (`OMP_GPU_DIR`, `lib/gpu`,
/// package roots, and workspace `target/{dist,release,debug}`).
pub fn gpu_search_dirs() -> Vec<PathBuf> {
    helper_search_dirs("OMP_GPU_DIR", "gpu")
}

/// Path of the unified multi-call `omp-gpu` helper executable, if installed.
pub fn locate_gpu() -> Option<PathBuf> {
    let file = exe_name("omp-gpu");
    gpu_search_dirs().into_iter().map(|d| d.join(&file)).find(|p| p.is_file())
}

/// Path of a standalone helper executable (`omp-lbm`, `omp-mpm`, `omp-vbd`), if installed.
pub fn locate_helper_standalone(env_var: &str, lib_subdir: &str, bin_stem: &str) -> Option<PathBuf> {
    let file = exe_name(bin_stem);
    helper_search_dirs(env_var, lib_subdir).into_iter().map(|d| d.join(&file)).find(|p| p.is_file())
}

/// Resolves `(executable_path, optional_subcommand)` preferring the standalone helper binary
/// and falling back to the unified multi-call `omp-gpu <subcmd>` helper.
pub fn resolve_helper_cmd(
    env_var: &str,
    lib_subdir: &str,
    bin_stem: &str,
    subcmd: &'static str,
) -> Option<(PathBuf, Option<&'static str>)> {
    if let Some(path) = locate_helper_standalone(env_var, lib_subdir, bin_stem) {
        return Some((path, None));
    }
    locate_gpu().map(|path| (path, Some(subcmd)))
}
