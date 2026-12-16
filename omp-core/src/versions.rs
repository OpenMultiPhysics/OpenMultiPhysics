//! Versions of the application and of the libraries bundled with it. The title bar menu, the home screen and
//! `omp-cli info` show the same list, one library per line.

use std::path::PathBuf;
use std::process::Command;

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

/// Reads `CFBundleShortVersionString` from a macOS system framework's `Info.plist`.
fn macos_framework_version(framework: &str) -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let path = format!("/System/Library/Frameworks/{framework}.framework/Resources/Info.plist");
    let plist = std::fs::read_to_string(path).ok()?;
    let key = plist.find("<key>CFBundleShortVersionString</key>")?;
    let rest = &plist[key..];
    let start = rest.find("<string>")? + "<string>".len();
    let end = start + rest[start..].find("</string>")?;
    Some(rest[start..end].trim().to_string()).filter(|v| !v.is_empty())
}

/// Apple Accelerate, linked by the bridge on every macOS build (sparse solvers in place of oneMKL).
fn accelerate_version() -> Option<String> {
    macos_framework_version("Accelerate")
}

/// CUDA driver API version (`cuDriverGetVersion`) via dynamic loading of `libcuda` / `nvcuda`.
/// Does not initialize a CUDA context or spawn external tools.
#[cfg(all(unix, not(target_os = "macos")))]
fn cuda_driver_version() -> Option<String> {
    use std::ffi::CStr;
    let handle = [c"libcuda.so.1", c"libcuda.so"]
        .into_iter()
        .map(|name: &CStr| unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) })
        .find(|h| !h.is_null())?;
    let sym = unsafe { libc::dlsym(handle, c"cuDriverGetVersion".as_ptr()) };
    let mut ver: libc::c_int = 0;
    let ok = if !sym.is_null() {
        let f: unsafe extern "C" fn(*mut libc::c_int) -> libc::c_int = unsafe { std::mem::transmute(sym) };
        unsafe { f(&mut ver) == 0 && ver > 0 }
    } else {
        false
    };
    unsafe { libc::dlclose(handle) };
    ok.then(|| format!("{}.{}", ver / 1000, (ver % 1000) / 10))
}

/// Vulkan loader API version (`vkEnumerateInstanceVersion`) via dynamic loading of `libvulkan`.
#[cfg(all(unix, not(target_os = "macos")))]
fn vulkan_api_version() -> Option<String> {
    use std::ffi::CStr;
    let handle = [c"libvulkan.so.1", c"libvulkan.so"]
        .into_iter()
        .map(|name: &CStr| unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) })
        .find(|h| !h.is_null())?;
    let sym = unsafe { libc::dlsym(handle, c"vkEnumerateInstanceVersion".as_ptr()) };
    let res = if !sym.is_null() {
        let f: unsafe extern "C" fn(*mut u32) -> i32 = unsafe { std::mem::transmute(sym) };
        let mut ver: u32 = 0;
        if unsafe { f(&mut ver) == 0 } {
            Some(format!("{}.{}.{}", (ver >> 22) & 0x7F, (ver >> 12) & 0x3FF, ver & 0xFFF))
        } else {
            None
        }
    } else if !unsafe { libc::dlsym(handle, c"vkCreateInstance".as_ptr()) }.is_null() {
        Some("1.0".to_string())
    } else {
        None
    };
    unsafe { libc::dlclose(handle) };
    res
}

#[cfg(target_os = "windows")]
mod win_gpu {
    use std::ffi::{CStr, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const i8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const i8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    #[link(name = "version")]
    unsafe extern "system" {
        fn GetFileVersionInfoSizeA(filename: *const i8, handle: *mut u32) -> u32;
        fn GetFileVersionInfoA(filename: *const i8, handle: u32, len: u32, data: *mut c_void) -> i32;
        fn VerQueryValueA(block: *const c_void, sub_block: *const i8, buf: *mut *mut c_void, len: *mut u32) -> i32;
    }

    #[repr(C)]
    struct VsFixedFileInfo {
        signature: u32,
        struc_version: u32,
        file_version_ms: u32,
        file_version_ls: u32,
        product_version_ms: u32,
        product_version_ls: u32,
        file_flags_mask: u32,
        file_flags: u32,
        file_os: u32,
        file_type: u32,
        file_subtype: u32,
        file_date_ms: u32,
        file_date_ls: u32,
    }

    pub fn cuda_driver_version() -> Option<String> {
        let handle = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        if handle.is_null() {
            return None;
        }
        let sym = unsafe { GetProcAddress(handle, c"cuDriverGetVersion".as_ptr()) };
        let mut ver: i32 = 0;
        let ok = if !sym.is_null() {
            let f: unsafe extern "system" fn(*mut i32) -> i32 = unsafe { std::mem::transmute(sym) };
            unsafe { f(&mut ver) == 0 && ver > 0 }
        } else {
            false
        };
        unsafe { FreeLibrary(handle) };
        ok.then(|| format!("{}.{}", ver / 1000, (ver % 1000) / 10))
    }

    pub fn vulkan_api_version() -> Option<String> {
        let handle = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr()) };
        if handle.is_null() {
            return None;
        }
        let sym = unsafe { GetProcAddress(handle, c"vkEnumerateInstanceVersion".as_ptr()) };
        let res = if !sym.is_null() {
            let f: unsafe extern "system" fn(*mut u32) -> i32 = unsafe { std::mem::transmute(sym) };
            let mut ver: u32 = 0;
            if unsafe { f(&mut ver) == 0 } {
                Some(format!("{}.{}.{}", (ver >> 22) & 0x7F, (ver >> 12) & 0x3FF, ver & 0xFFF))
            } else {
                None
            }
        } else if !unsafe { GetProcAddress(handle, c"vkCreateInstance".as_ptr()) }.is_null() {
            Some("1.0".to_string())
        } else {
            None
        };
        unsafe { FreeLibrary(handle) };
        res
    }

    fn dll_file_version(dll: &CStr) -> Option<String> {
        let mut dummy: u32 = 0;
        let size = unsafe { GetFileVersionInfoSizeA(dll.as_ptr(), &mut dummy) };
        if size == 0 {
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        if unsafe { GetFileVersionInfoA(dll.as_ptr(), 0, size, buf.as_mut_ptr().cast()) } == 0 {
            return None;
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut len: u32 = 0;
        if unsafe { VerQueryValueA(buf.as_ptr().cast(), c"\\".as_ptr(), &mut ptr, &mut len) } == 0
            || ptr.is_null()
            || (len as usize) < std::mem::size_of::<VsFixedFileInfo>()
        {
            return None;
        }
        let info = unsafe { &*ptr.cast::<VsFixedFileInfo>() };
        if info.signature != 0xFEEF_04BD {
            return None;
        }
        Some(format!(
            "{}.{}.{}.{}",
            info.file_version_ms >> 16,
            info.file_version_ms & 0xFFFF,
            info.file_version_ls >> 16,
            info.file_version_ls & 0xFFFF
        ))
    }

    pub fn dx12_version() -> Option<String> {
        let handle = unsafe { LoadLibraryA(c"d3d12.dll".as_ptr()) };
        if handle.is_null() {
            return None;
        }
        let present = !unsafe { GetProcAddress(handle, c"D3D12CreateDevice".as_ptr()) }.is_null();
        unsafe { FreeLibrary(handle) };
        if !present {
            return None;
        }
        Some(dll_file_version(c"d3d12.dll").unwrap_or_default())
    }
}

#[cfg(target_os = "windows")]
fn cuda_driver_version() -> Option<String> {
    win_gpu::cuda_driver_version()
}

#[cfg(target_os = "windows")]
fn vulkan_api_version() -> Option<String> {
    win_gpu::vulkan_api_version()
}

#[cfg(target_os = "windows")]
fn dx12_version() -> Option<String> {
    win_gpu::dx12_version()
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

/// Version number of the ffmpeg found by [`find_ffmpeg`] (`ffmpeg version 7.1.1 Copyright ...`), `None` when it is missing.
/// Read once per process: the app calls [`lines`] on start and the menu draws it every frame from the stored lines.
fn ffmpeg_version() -> Option<String> {
    let out = Command::new(find_ffmpeg()?).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?;
    first.split_whitespace().nth(2).map(str::to_string)
}
