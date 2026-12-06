//! Versions of the application and of the libraries bundled with it. The title bar menu, the home screen and
//! `omp-cli info` show the same list, one library per line.

use std::path::PathBuf;
use std::process::Command;

/// The version lines, in display order. A library that this build does not use says so instead of a version.
pub fn lines() -> Vec<String> {
    let mut out = vec![format!("OpenMultiPhysics {}", crate::VERSION)];
    out.push(format!(
        "Project Chrono {} (library {})",
        crate::chrono::chrono_version(),
        crate::chrono::chrono_library_version()
    ));
    out.push(line("Cantera", Some(crate::gas::cantera::version()).filter(|v| !v.is_empty()), "not in this build"));
    let lbm = crate::cfd::helper::locate_lbm().is_some();
    out.push(if !lbm {
        "omp-lbm: CFD helper not installed".to_string()
    } else {
        let v = option_env!("OMP_LBM_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        let cubecl = option_env!("OMP_CUBECL_VERSION").filter(|v| !v.is_empty()).unwrap_or("0.11");
        format!("omp-lbm {v} (CubeCL {cubecl})")
    });
    out.push(line("Intel oneMKL", option_env!("OMP_MKL_VERSION").filter(|v| !v.is_empty()).map(str::to_string), "not in this build"));
    out.push(line("Apple Accelerate", accelerate_version(), "not in this build"));
    out.push(line("OpenCASCADE", option_env!("OMP_OCCT_VERSION").filter(|v| !v.is_empty()).map(str::to_string), "not in this build"));
    out.push(line("ffmpeg", ffmpeg_version().map(|v| format!("{v} (MP4 export)")), "not found (MP4 export needs it)"));
    out
}

fn line(name: &str, version: Option<String>, missing: &str) -> String {
    match version {
        Some(v) => format!("{name} {v}"),
        None => format!("{name}: {missing}"),
    }
}

/// Apple Accelerate, linked by the bridge on every macOS build (sparse solvers in place of oneMKL). Its version is
/// the `CFBundleShortVersionString` of the system framework's Info.plist.
fn accelerate_version() -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let plist = std::fs::read_to_string("/System/Library/Frameworks/Accelerate.framework/Resources/Info.plist").ok()?;
    let key = plist.find("<key>CFBundleShortVersionString</key>")?;
    let rest = &plist[key..];
    let start = rest.find("<string>")? + "<string>".len();
    let end = start + rest[start..].find("</string>")?;
    Some(rest[start..end].trim().to_string()).filter(|v| !v.is_empty())
}

/// `ffmpeg`: the copy bundled with the package (`lib/ffmpeg/`, found from the executable up to the folder
/// that holds the macOS .app), else the PATH, else the usual install folders (a program started from the
/// Finder or a desktop launcher has a short PATH without Homebrew).
pub fn find_ffmpeg() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(mut d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        // a package keeps it in lib/ffmpeg; a build from the source tree (target/release) finds the one of
        // scripts/fetch_ffmpeg.sh in build/ffmpeg of the repository
        for _ in 0..4 {
            dirs.push(d.join("lib").join("ffmpeg"));
            dirs.push(d.join("build").join("ffmpeg"));
            dirs.push(d.clone());
            if !d.pop() {
                break;
            }
        }
    }
    if let Some(p) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&p));
    }
    for d in ["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin", "/usr/bin", "/snap/bin", "/home/linuxbrew/.linuxbrew/bin"] {
        dirs.push(PathBuf::from(d));
    }
    dirs.into_iter().map(|d| d.join(exe)).find(|p| p.is_file())
}

/// Version number of the ffmpeg found by [`find_ffmpeg`] (`ffmpeg version 7.1.1 Copyright ...`), `None` when it is missing.
/// Read once per process: the app calls [`lines`] on start and the menu draws it every frame from the stored lines.
fn ffmpeg_version() -> Option<String> {
    let out = Command::new(find_ffmpeg()?).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?;
    first.split_whitespace().nth(2).map(str::to_string)
}
