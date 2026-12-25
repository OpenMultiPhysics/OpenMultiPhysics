//! Start-up helpers shared by the three executables (`omp`, `omp-cli`, `omp-mcp`) and the data lookups.
//!
//! Layout of a portable package (`scripts/package.sh`):
//!
//! ```text
//! omp, omp-cli, omp-mcp            (macOS: OpenMultiPhysics.app/Contents/MacOS/omp + omp-cli, omp-mcp next to the app)
//! lib/<omp|chrono|cantera|mkl|occt|runtime>/   bundled shared libraries, grouped by library
//! data/ (vehicle, colormaps, cantera/)         run-time data
//! LICENSE-MIT, LICENSE-APACHE,                license texts
//! THIRD_PARTY_NOTICES.md, licenses/
//! ```
//!
//! On Linux and macOS the executables and libraries find each other through relative rpaths. Windows has no rpath:
//! the loader only searches the executable's folder, the system folders and `PATH`, so the executables delay-load
//! the bridge libraries (`/DELAYLOAD`, see `build.rs`) and [`init`] first puts every `lib/<subdir>` in front of
//! `PATH`. Call [`init`] as the very first statement of `main`, before anything that reaches the C bridges.

use std::path::PathBuf;

/// Library groups below `lib/` of a package. Keep in sync with `scripts/package.sh` and `build.rs` (rpaths).
pub const LIB_SUBDIRS: &[&str] = &["omp", "chrono", "cantera", "mkl", "occt", "runtime"];

/// Folder of the running executable.
pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()))
}

/// Folders that may hold the package's `lib/` and `data/`:
/// - On macOS inside a self-contained app bundle (`OpenMultiPhysics.app/Contents/MacOS`), checks
///   `Contents/Resources` (bundled `data/` and `licenses/`), `Contents` (bundled `Frameworks/`),
///   the executable folder, and the parent folder containing the `.app` bundle.
/// - Elsewhere, the executable's folder.
pub fn roots() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(dir) = exe_dir() {
        if dir.ends_with("Contents/MacOS") {
            if let Some(contents) = dir.parent() {
                v.push(contents.join("Resources"));
                v.push(contents.to_path_buf());
            }
            v.push(dir.clone());
            if let Some(bundle_parent) = dir.ancestors().nth(3) {
                v.push(bundle_parent.to_path_buf());
            }
        } else {
            v.push(dir);
        }
    }
    v
}

/// Candidate parent directories that hold grouped runtime libraries (`omp/`, `chrono/`, `cantera/`,
/// `gpu/`, `fmu/`, `ffmpeg/`, `oidn/`, ...): `Contents/Frameworks` inside a macOS `.app` bundle,
/// plus `<root>/lib` for every package root in [`roots`].
pub fn lib_roots() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(dir) = exe_dir()
        && dir.ends_with("Contents/MacOS")
        && let Some(contents) = dir.parent()
    {
        v.push(contents.join("Frameworks"));
    }
    for r in roots() {
        v.push(r.join("lib"));
    }
    v
}

/// Prepares the process for loading the bundled libraries. Windows: prepends `<package>/lib/<subdir>` for every
/// subdirectory to `PATH` (the search order of the delay-load helper and of the dependencies of the libraries).
/// Other systems: nothing to do (relative rpaths). First statement of `main`.
pub fn init() {
    #[cfg(windows)]
    windows::init();
}

/// Loads the delay-loaded libraries right away (Windows), so a broken package ends with a clear message instead of
/// an exception at the first call. Call it after [`init`] and after `wbm::sparse::init_runtime()` (the Intel OpenMP
/// runtime reads `KMP_BLOCKTIME` when it is loaded). No-op elsewhere.
pub fn preload() {
    #[cfg(windows)]
    windows::preload();
}

#[cfg(windows)]
mod windows {
    use super::{LIB_SUBDIRS, roots};
    use std::ffi::{OsStr, OsString, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetLastError() -> u32;
        fn GetConsoleWindow() -> *mut c_void;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(wnd: *mut c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    /// Libraries linked with /DELAYLOAD (`build.rs` sets the list, ';' separated).
    const DELAY_LOADED: &str = match option_env!("OMP_DELAYLOAD_DLLS") {
        Some(s) => s,
        None => "",
    };

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// `<package>/lib/<subdir>` folders, the known groups first; empty in a development build (no lib/ next to the
    /// executable), which keeps the PATH it was started with.
    fn lib_dirs() -> Vec<PathBuf> {
        let Some(lib) = roots().into_iter().map(|r| r.join("lib")).find(|l| l.is_dir()) else { return Vec::new() };
        let mut dirs: Vec<PathBuf> = LIB_SUBDIRS.iter().map(|s| lib.join(s)).filter(|d| d.is_dir()).collect();
        if let Ok(rd) = std::fs::read_dir(&lib) {
            let mut extra: Vec<PathBuf> =
                rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && !dirs.contains(p)).collect();
            extra.sort();
            dirs.extend(extra);
        }
        dirs
    }

    pub fn init() {
        let dirs = lib_dirs();
        if dirs.is_empty() {
            return;
        }
        let old = std::env::var_os("PATH").unwrap_or_default();
        if let Ok(path) = std::env::join_paths(dirs.into_iter().chain(std::env::split_paths(&old))) {
            // SAFETY: called first thing in main, before any other thread exists
            unsafe { std::env::set_var("PATH", path) };
        }
    }

    pub fn preload() {
        let dirs = lib_dirs();
        if dirs.is_empty() {
            return;
        }
        for name in DELAY_LOADED.split(';').filter(|n| !n.is_empty()) {
            let w = wide(OsStr::new(name));
            // SAFETY: `w` is a NUL-terminated UTF-16 string
            if unsafe { LoadLibraryW(w.as_ptr()) }.is_null() {
                let code = unsafe { GetLastError() };
                let dirs: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
                fail(&format!(
                    "OpenMultiPhysics cannot load {name} (Windows error {code}; 126 = the file or one of its dependencies is missing, 193 = wrong architecture).\n\nSearched: {}\n\nKeep the lib folder next to the program.",
                    dirs.join("; ")
                ));
            }
        }
    }

    fn fail(msg: &str) -> ! {
        eprintln!("{msg}");
        // a GUI executable has no console: show the message in a dialog as well
        if unsafe { GetConsoleWindow() }.is_null() {
            let text = wide(OsStr::new(msg));
            let title: Vec<u16> = OsString::from("OpenMultiPhysics").encode_wide().chain(std::iter::once(0)).collect();
            unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), 0x10) };
        }
        std::process::exit(1)
    }
}

/// The per-user settings folder (`OMP_CONFIG_DIR` overrides it).
pub fn config_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OMP_CONFIG_DIR") {
        return PathBuf::from(d);
    }
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if cfg!(target_os = "macos") {
        home().join("Library/Application Support/OpenMultiPhysics")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(&home).join("OpenMultiPhysics")
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home().join(".config"))
            .join("openmultiphysics")
    }
}

/// Writes a file only the user can read.
pub fn write_private(path: &std::path::Path, content: &str) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
        // an existing file keeps its old mode: tighten it
        let _ = std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o600));
        f.write_all(content.as_bytes())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, content)
    }
}

/// `CREATE_NO_WINDOW`: a child process of a GUI program gets no console window.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
