//! Probes of the operating system and of the GPU driver stack: versions of the system graphics APIs, the Accelerate
//! framework and the ffmpeg executable. Functions return text and keep no state; `versions` and the capabilities report
//! both read them.

use std::process::Command;

/// Reads `CFBundleShortVersionString` from a macOS system framework's `Info.plist`.
pub fn macos_framework_version(framework: &str) -> Option<String> {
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
pub fn accelerate_version() -> Option<String> {
    macos_framework_version("Accelerate")
}

/// CUDA driver API version (`cuDriverGetVersion`) via dynamic loading of `libcuda` / `nvcuda`.
/// Does not initialize a CUDA context or spawn external tools.
#[cfg(all(unix, not(target_os = "macos")))]
pub fn cuda_driver_version() -> Option<String> {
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
pub fn vulkan_api_version() -> Option<String> {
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
pub fn cuda_driver_version() -> Option<String> {
    win_gpu::cuda_driver_version()
}

#[cfg(target_os = "windows")]
pub fn vulkan_api_version() -> Option<String> {
    win_gpu::vulkan_api_version()
}

#[cfg(target_os = "windows")]
pub fn dx12_version() -> Option<String> {
    win_gpu::dx12_version()
}

/// Version number of the ffmpeg found by [`find_ffmpeg`] (`ffmpeg version 7.1.1 Copyright ...`), `None` when it is missing.
/// Read once per process: the app calls [`lines`] on start and the menu draws it every frame from the stored lines.
pub fn ffmpeg_version() -> Option<String> {
    let out = Command::new(crate::versions::find_ffmpeg()?).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?;
    first.split_whitespace().nth(2).map(str::to_string)
}
