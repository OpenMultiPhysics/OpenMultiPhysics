//! Windows: the DLLs of the FMU (Chrono, the C bridges, MKL ...) sit next to this library in `binaries/win64/`, but an
//! importing tool loads the library with the default DLL search order, which does not include its folder. `build.rs`
//! delay-loads every non-system DLL the library imports; this initializer, run by the C runtime when the library is
//! loaded (before any delay-loaded DLL is needed), puts the folder of the library at the front of `PATH`, where the
//! delay-load helper and the dependencies of the loaded DLLs are searched.

use std::ffi::{OsString, c_void};
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, buffer: *mut u16, size: u32) -> u32;
}

/// `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT`
const FROM_ADDRESS_UNCHANGED: u32 = 0x4 | 0x2;

fn own_folder() -> Option<PathBuf> {
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: the address belongs to this library; `module` receives its handle
    if unsafe { GetModuleHandleExW(FROM_ADDRESS_UNCHANGED, own_folder as *const c_void, &mut module) } == 0 {
        return None;
    }
    let mut buf = vec![0u16; 32768];
    // SAFETY: `buf` holds `buf.len()` UTF-16 units
    let n = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if n == 0 || n >= buf.len() {
        return None;
    }
    PathBuf::from(OsString::from_wide(&buf[..n])).parent().map(|p| p.to_path_buf())
}

extern "C" fn put_own_folder_on_path() {
    let Some(dir) = own_folder() else { return };
    let old = std::env::var_os("PATH").unwrap_or_default();
    if let Ok(path) = std::env::join_paths(std::iter::once(dir).chain(std::env::split_paths(&old))) {
        // SAFETY: runs once while the library is being loaded; the importer does not read PATH concurrently
        unsafe { std::env::set_var("PATH", path) };
    }
}

// C runtime initializer list (`.CRT$XCU`): runs before `DllMain` returns, i.e. before the first fmi* call
#[used]
#[unsafe(link_section = ".CRT$XCU")]
static INIT: extern "C" fn() = put_own_folder_on_path;
