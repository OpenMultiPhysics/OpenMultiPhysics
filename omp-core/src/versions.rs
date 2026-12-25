//! Versions of the application and of the libraries bundled with it. The title bar menu, the home screen and
//! `omp-cli info` show the same list, one library per line.

use std::path::PathBuf;
use crate::hostprobe::sys::{accelerate_version, ffmpeg_version};
#[cfg(target_os = "macos")]
use crate::hostprobe::sys::macos_framework_version;
#[cfg(not(target_os = "macos"))]
use crate::hostprobe::sys::{cuda_driver_version, vulkan_api_version};
#[cfg(target_os = "windows")]
use crate::hostprobe::sys::dx12_version;

/// The version lines, in display order. A library that this build does not use says so instead of a version.
pub fn lines() -> Vec<String> {
    lines_with_gpu(None)
}

/// Same as [`lines`], with an optional active GPU renderer description (e.g. from the GUI's wgpu / OpenGL context).
pub fn lines_with_gpu(active_gpu: Option<String>) -> Vec<String> {
    let mut out = vec![format!("OpenMultiPhysics {}", crate::VERSION)];
    out.push(format!(
        "Project Chrono {} (library {})",
        crate::chrono::chrono_version(),
        crate::chrono::chrono_library_version()
    ));
    out.push(match crate::chrono::sensor_available() {
        2 => "Chrono::Sensor: available (IMU/GPS + ray-traced Camera/LiDAR/Radar)".to_string(),
        1 => "Chrono::Sensor: dynamic only (IMU/GPS; no ray-tracing backend)".to_string(),
        _ => "Chrono::Sensor: not in this build".to_string(),
    });
    out.push(line("Cantera", Some(crate::gas::cantera::version()).filter(|v| !v.is_empty()), "not in this build"));
    let gpu_helper = crate::cfd::helper::locate_gpu().is_some();
    let lbm_standalone = crate::cfd::helper::locate_lbm_standalone().is_some();
    let mpm_standalone = crate::mpm::link::locate_mpm_standalone().is_some();
    let vbd_standalone = crate::vbd::link::locate_vbd_standalone().is_some();
    let cubecl = option_env!("OMP_CUBECL_VERSION").filter(|v| !v.is_empty());
    let c = cubecl.unwrap_or("0.11");
    out.push(if gpu_helper {
        let v = option_env!("OMP_GPU_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-gpu {v} (CubeCL {c}; lbm, mpm, vbd)")
    } else {
        match cubecl {
            Some(c) => format!("omp-gpu: unified GPU helper not installed (CubeCL {c})"),
            None => "omp-gpu: unified GPU helper not installed".to_string(),
        }
    });
    out.push(if lbm_standalone {
        let v = option_env!("OMP_LBM_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-lbm {v} (CubeCL {c})")
    } else if gpu_helper {
        let v = option_env!("OMP_LBM_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-lbm {v} (via omp-gpu, CubeCL {c})")
    } else {
        match cubecl {
            Some(c) => format!("omp-lbm: CFD helper not installed (CubeCL {c})"),
            None => "omp-lbm: CFD helper not installed".to_string(),
        }
    });
    out.push(if mpm_standalone {
        let v = option_env!("OMP_MPM_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-mpm {v} (CubeCL {c})")
    } else if gpu_helper {
        let v = option_env!("OMP_MPM_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-mpm {v} (via omp-gpu, CubeCL {c})")
    } else {
        "omp-mpm: helper not installed (CPU fallback)".to_string()
    });
    out.push(if vbd_standalone {
        let v = option_env!("OMP_VBD_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-vbd {v} (CubeCL {c})")
    } else if gpu_helper {
        let v = option_env!("OMP_VBD_VERSION").filter(|v| !v.is_empty()).unwrap_or(crate::VERSION);
        format!("omp-vbd {v} (via omp-gpu, CubeCL {c})")
    } else {
        "omp-vbd: helper not installed (CPU fallback)".to_string()
    });
    if let Some(w) = option_env!("OMP_WGPU_VERSION").filter(|v| !v.is_empty()) {
        out.push(format!("wgpu {w}"));
    }
    push_gpu_api_lines(&mut out);
    if let Some(gpu) = active_gpu.filter(|s| !s.is_empty()) {
        out.push(format!("GPU: {gpu}"));
    }
    out.push(line(
        "Intel oneMKL",
        option_env!("OMP_MKL_VERSION").filter(|v| !v.is_empty()).map(str::to_string),
        "not in this build",
    ));
    out.push(line("Apple Accelerate", accelerate_version(), "not in this build"));
    out.push(line(
        "OpenCASCADE",
        option_env!("OMP_OCCT_VERSION").filter(|v| !v.is_empty()).map(str::to_string),
        "not in this build",
    ));
    out.push(line("ffmpeg", ffmpeg_version().map(|v| format!("{v} (MP4 export)")), "not found (MP4 export needs it)"));
    out
}

fn line(name: &str, version: Option<String>, missing: &str) -> String {
    match version {
        Some(v) => format!("{name} {v}"),
        None => format!("{name}: {missing}"),
    }
}

/// Platform-specific GPU API / driver versions (Metal on macOS; CUDA, Vulkan, and DirectX 12 on Windows;
/// CUDA and Vulkan on Linux).
fn push_gpu_api_lines(out: &mut Vec<String>) {
    #[cfg(target_os = "macos")]
    {
        out.push(line("Metal", macos_framework_version("Metal"), "not found"));
    }
    #[cfg(not(target_os = "macos"))]
    {
        out.push(line("CUDA", cuda_driver_version(), "not found"));
        out.push(line("Vulkan", vulkan_api_version(), "not found"));
    }
    #[cfg(target_os = "windows")]
    {
        out.push(match dx12_version() {
            Some(v) if !v.is_empty() => format!("DirectX 12 ({v})"),
            Some(_) => "DirectX 12".to_string(),
            None => "DirectX 12: not found".to_string(),
        });
    }
}

/// `ffmpeg`: the copy bundled with the package (`lib/ffmpeg/`, found from the executable up to the folder
/// that holds the macOS .app), else the PATH, else the usual install folders (a program started from the
/// Finder or a desktop launcher has a short PATH without Homebrew).
pub fn find_ffmpeg() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(mut d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        // a package keeps it in lib/ffmpeg (or Contents/Frameworks/ffmpeg inside a macOS .app bundle);
        // a build from the source tree (target/release) finds the one of scripts/fetch_ffmpeg.sh in build/ffmpeg
        for _ in 0..4 {
            dirs.push(d.join("Frameworks").join("ffmpeg"));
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
    for d in [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/opt/local/bin",
        "/usr/bin",
        "/snap/bin",
        "/home/linuxbrew/.linuxbrew/bin",
    ] {
        dirs.push(PathBuf::from(d));
    }
    dirs.into_iter().map(|d| d.join(exe)).find(|p| p.is_file())
}
