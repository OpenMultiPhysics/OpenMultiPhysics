//! Optional offline denoiser: Intel Open Image Denoise (OIDN, Apache-2.0), loaded at run time.
//!
//! There is no link-time dependency: the library is opened with `libloading` and about a dozen functions of its C API
//! (`OpenImageDenoise/oidn.h`, tag v2.5.1) are resolved by name. When the library is missing, [`available`] is `false` and
//! [`denoise`] returns an error; the built-in denoiser of [`super::denoise`] stays the default for everything interactive.
//!
//! Where the library is searched, in this order (the first one that loads and can create a CPU device wins):
//!
//! 1. the file named by the environment variable `OMP_OIDN_LIB`;
//! 2. the package: `<package>/lib/oidn/` and `<package>/lib/oidn/lib/` (for the folders of [`omp_core::platform::roots`]);
//! 3. the per-user download of [`install`]: `<config dir>/oidn/<version>/lib/`;
//! 4. the system: the usual library name through the dynamic loader (`libOpenImageDenoise.so.2`,
//!    `libOpenImageDenoise.2.dylib`, `OpenImageDenoise.dll`) and, on macOS, the Homebrew prefixes.
//!
//! [`install`] is the opt-in download (`omp-cli oidn-install`): one official release archive of
//! `github.com/RenderKit/oidn`, pinned by version and SHA-256, unpacked into the per-user folder. Only the CPU device and its
//! dependencies are kept (about 50 MB for the core library that holds the trained weights), the GPU devices are not used.
//!
//! Threading: one device is created per process and every [`denoise`] call is serialized behind a mutex (OIDN's CPU device
//! uses all cores through oneTBB; two denoise calls at once would only compete for them). [`available`], [`version`] and
//! [`library_path`] never wait for a running denoise call.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The OIDN release that [`install`] downloads (and that the per-user folder is named after).
pub const VERSION: &str = "2.5.1";

const RELEASE_URL: &str = "https://github.com/RenderKit/oidn/releases/download";

// ---------------------------------------------------------------------------------------------------------------------
// C API (OpenImageDenoise/oidn.h, tag v2.5.1). Enums are C `int`s, `bool` is C99 `_Bool`, handles are opaque pointers.
// ---------------------------------------------------------------------------------------------------------------------

type Device = *mut c_void; // OIDNDevice
type Buffer = *mut c_void; // OIDNBuffer
type Filter = *mut c_void; // OIDNFilter

const OIDN_DEVICE_TYPE_DEFAULT: c_int = 0;
const OIDN_DEVICE_TYPE_CPU: c_int = 1;
const OIDN_ERROR_NONE: c_int = 0;
const OIDN_FORMAT_FLOAT3: c_int = 3;

/// The functions of the C API that are used, resolved once. `_lib` keeps the library mapped (the engine lives in a static and
/// is never dropped, so the library is never unloaded while a function pointer could still be called).
struct Api {
    _lib: libloading::Library,
    new_device: unsafe extern "C" fn(c_int) -> Device, // OIDNDevice oidnNewDevice(OIDNDeviceType type)
    release_device: unsafe extern "C" fn(Device),      // void oidnReleaseDevice(OIDNDevice)
    set_device_bool: unsafe extern "C" fn(Device, *const c_char, bool), // void oidnSetDeviceBool(OIDNDevice, const char*, bool)
    get_device_bool: unsafe extern "C" fn(Device, *const c_char) -> bool, // bool oidnGetDeviceBool(OIDNDevice, const char*)
    get_device_int: unsafe extern "C" fn(Device, *const c_char) -> c_int, // int oidnGetDeviceInt(OIDNDevice, const char*)
    commit_device: unsafe extern "C" fn(Device),                          // void oidnCommitDevice(OIDNDevice)
    get_device_error: unsafe extern "C" fn(Device, *mut *const c_char) -> c_int, // OIDNError oidnGetDeviceError(OIDNDevice, const char**)
    new_buffer: unsafe extern "C" fn(Device, usize) -> Buffer, // OIDNBuffer oidnNewBuffer(OIDNDevice, size_t byteSize)
    release_buffer: unsafe extern "C" fn(Buffer),              // void oidnReleaseBuffer(OIDNBuffer)
    get_buffer_data: unsafe extern "C" fn(Buffer) -> *mut c_void, // void* oidnGetBufferData(OIDNBuffer)
    new_filter: unsafe extern "C" fn(Device, *const c_char) -> Filter, // OIDNFilter oidnNewFilter(OIDNDevice, const char* type)
    release_filter: unsafe extern "C" fn(Filter),                      // void oidnReleaseFilter(OIDNFilter)
    // void oidnSetFilterImage(OIDNFilter, const char* name, OIDNBuffer, OIDNFormat, size_t width, size_t height,
    //                         size_t byteOffset, size_t pixelByteStride, size_t rowByteStride)
    set_filter_image:
        unsafe extern "C" fn(Filter, *const c_char, Buffer, c_int, usize, usize, usize, usize, usize),
    // void oidnSetSharedFilterImage(OIDNFilter, const char* name, void* devPtr, OIDNFormat, size_t width, size_t height,
    //                               size_t byteOffset, size_t pixelByteStride, size_t rowByteStride)
    set_shared_filter_image:
        unsafe extern "C" fn(Filter, *const c_char, *mut c_void, c_int, usize, usize, usize, usize, usize),
    set_filter_bool: unsafe extern "C" fn(Filter, *const c_char, bool), // void oidnSetFilterBool(OIDNFilter, const char*, bool)
    commit_filter: unsafe extern "C" fn(Filter),                        // void oidnCommitFilter(OIDNFilter)
    execute_filter: unsafe extern "C" fn(Filter),                       // void oidnExecuteFilter(OIDNFilter)
}

impl Api {
    /// Resolves every function; the error names the first one that is missing (a library of another major version).
    fn resolve(lib: libloading::Library) -> Result<Api, String> {
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: the type of each field is the C signature of the function of that name in oidn.h
                *unsafe { lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $name))?
            };
        }
        let api = Api {
            new_device: sym!("oidnNewDevice"),
            release_device: sym!("oidnReleaseDevice"),
            set_device_bool: sym!("oidnSetDeviceBool"),
            get_device_bool: sym!("oidnGetDeviceBool"),
            get_device_int: sym!("oidnGetDeviceInt"),
            commit_device: sym!("oidnCommitDevice"),
            get_device_error: sym!("oidnGetDeviceError"),
            new_buffer: sym!("oidnNewBuffer"),
            release_buffer: sym!("oidnReleaseBuffer"),
            get_buffer_data: sym!("oidnGetBufferData"),
            new_filter: sym!("oidnNewFilter"),
            release_filter: sym!("oidnReleaseFilter"),
            set_filter_image: sym!("oidnSetFilterImage"),
            set_shared_filter_image: sym!("oidnSetSharedFilterImage"),
            set_filter_bool: sym!("oidnSetFilterBool"),
            commit_filter: sym!("oidnCommitFilter"),
            execute_filter: sym!("oidnExecuteFilter"),
            _lib: lib,
        };
        Ok(api)
    }

    /// The first stored error of the device (and clears it); `None` when there is none. A null device asks for the per-thread
    /// global error (why a device could not be created).
    fn error(&self, device: Device) -> Option<String> {
        let mut msg: *const c_char = std::ptr::null();
        let code = unsafe { (self.get_device_error)(device, &mut msg) };
        if code == OIDN_ERROR_NONE {
            return None;
        }
        let text =
            if msg.is_null() { String::new() } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
        Some(format!("OIDN error {code}: {text}"))
    }
}

/// Reusable compiled filter and host-mapped buffers for one `(w, h, has_alb, has_nrm)` configuration.
struct CachedFilter {
    filter: Filter,
    color: Buffer,
    color_ptr: *mut c_void,
    albedo: Option<(Buffer, *mut c_void)>,
    normal: Option<(Buffer, *mut c_void)>,
    w: u32,
    h: u32,
    has_alb: bool,
    has_nrm: bool,
    len_f32: usize,
}

// SAFETY: `CachedFilter` is only accessed while holding `Engine::run`.
unsafe impl Send for CachedFilter {}

impl CachedFilter {
    fn matches(&self, w: u32, h: u32, has_alb: bool, has_nrm: bool) -> bool {
        self.w == w && self.h == h && self.has_alb == has_alb && self.has_nrm == has_nrm
    }

    fn release(self, api: &Api) {
        unsafe {
            (api.release_filter)(self.filter);
            (api.release_buffer)(self.color);
            if let Some((b, _)) = self.albedo {
                (api.release_buffer)(b);
            }
            if let Some((b, _)) = self.normal {
                (api.release_buffer)(b);
            }
        }
    }
}

/// A loaded library with its committed device.
struct Engine {
    api: Api,
    device: Device,
    path: PathBuf,
    version: String,
    /// Serializes denoise calls and caches the last compiled filter + device buffers across frames.
    run: Mutex<Option<CachedFilter>>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(c) = self.run.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            c.release(&self.api);
        }
        unsafe { (self.api.release_device)(self.device) };
    }
}

// SAFETY: the raw device handle is only used through `run` (denoise) or read-only after creation; OIDN's handles are not tied
// to a thread (the library is documented as thread-safe for independent objects, and calls on one device are serialized here).
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

/// Cached result of the first search (success or the reason for the failure). [`install`] clears it.
static STATE: Mutex<Option<Result<Arc<Engine>, String>>> = Mutex::new(None);

fn engine() -> Result<Arc<Engine>, String> {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.get_or_insert_with(|| load().map(Arc::new)).clone()
}

/// The name of the main library file on this platform (the device and weight libraries are found by it through its rpath).
fn lib_file_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["OpenImageDenoise.dll"]
    } else if cfg!(target_os = "macos") {
        &["libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"]
    } else {
        &["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"]
    }
}

/// Folder of the per-user download of [`VERSION`] (it holds `lib/` and `licenses/`).
pub fn install_dir() -> PathBuf {
    omp_core::platform::config_dir().join("oidn").join(VERSION)
}

/// Files and names to try, most specific first.
fn candidates() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("OMP_OIDN_LIB").filter(|p| !p.is_empty()) {
        v.push(PathBuf::from(p));
    }
    for root in omp_core::platform::roots() {
        for dir in [root.join("lib").join("oidn"), root.join("lib").join("oidn").join("lib")] {
            v.extend(lib_file_names().iter().map(|n| dir.join(n)));
        }
    }
    let user = install_dir().join("lib");
    v.extend(lib_file_names().iter().map(|n| user.join(n)));
    // bare names: the dynamic loader's own search (LD_LIBRARY_PATH, ld.so cache, PATH, DYLD paths)
    v.extend(lib_file_names().iter().map(PathBuf::from));
    if cfg!(target_os = "macos") {
        for prefix in ["/opt/homebrew/lib", "/usr/local/lib", "/opt/local/lib"] {
            v.extend(lib_file_names().iter().map(|n| Path::new(prefix).join(n)));
        }
    }
    v
}

/// Opens a shared library. Windows: a full path also searches the folder of the DLL for its dependencies (`tbb12.dll`, the core
/// library), which the default search of `LoadLibrary` does not do.
fn open_library(p: &Path) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        if p.is_absolute() {
            use libloading::os::windows::{
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
            };
            // SAFETY: loading OIDN runs its initializers only
            return unsafe {
                Library::load_with_flags(p, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
            }
            .map(Into::into);
        }
    }
    // SAFETY: as above
    unsafe { libloading::Library::new(p) }
}

/// Searches and loads the library, creates and commits the CPU device.
fn load() -> Result<Engine, String> {
    // the failure of the last candidate that exists (a library that is there but cannot be used is worth reporting)
    let mut found: Option<String> = None;
    for cand in candidates() {
        // a path with a folder must exist; a bare name goes to the dynamic loader, whose "not found" is the normal case
        let is_bare = cand.components().count() == 1;
        if !is_bare && !cand.is_file() {
            continue;
        }
        match try_load(&cand) {
            Ok(e) => return Ok(e),
            Err(TryError::Missing) => {}
            Err(TryError::Failed(msg)) => found = Some(format!("{}: {msg}", cand.display())),
        }
    }
    Err(match found {
        Some(l) => format!("Open Image Denoise was found but could not be used ({l})"),
        None => format!(
            "Open Image Denoise is not installed (run `omp-cli oidn-install`, or set OMP_OIDN_LIB to {})",
            lib_file_names()[0]
        ),
    })
}

enum TryError {
    /// The dynamic loader does not know the bare name.
    Missing,
    /// The library file exists but is unusable (not loadable, missing function, no device, wrong version).
    Failed(String),
}

fn try_load(path: &Path) -> Result<Engine, TryError> {
    let is_bare = path.components().count() == 1;
    let lib =
        open_library(path).map_err(|e| if is_bare { TryError::Missing } else { TryError::Failed(e.to_string()) })?;
    create_engine(lib, path).map_err(TryError::Failed)
}

fn create_engine(lib: libloading::Library, path: &Path) -> Result<Engine, String> {
    let api = Api::resolve(lib)?;
    // CPU device first: it works on every supported machine and reads host memory directly. A GPU device is only taken when
    // the CPU one is unsupported and the default device can read system memory.
    let mut device = unsafe { (api.new_device)(OIDN_DEVICE_TYPE_CPU) };
    if device.is_null() {
        let cpu_err = api.error(std::ptr::null_mut()).unwrap_or_else(|| "no CPU device".to_string());
        device = unsafe { (api.new_device)(OIDN_DEVICE_TYPE_DEFAULT) };
        if device.is_null() {
            return Err(format!("no device: {cpu_err}"));
        }
        if !unsafe { (api.get_device_bool)(device, c"systemMemorySupported".as_ptr()) } {
            unsafe { (api.release_device)(device) };
            return Err(format!("no device that reads host memory: {cpu_err}"));
        }
    } else {
        // the render threads of the application already occupy the cores: do not pin OIDN's threads to them
        unsafe { (api.set_device_bool)(device, c"setAffinity".as_ptr(), false) };
    }
    unsafe { (api.commit_device)(device) };
    if let Some(e) = api.error(device) {
        unsafe { (api.release_device)(device) };
        return Err(e);
    }
    let int = |name: &CStr| unsafe { (api.get_device_int)(device, name.as_ptr()) };
    let (major, minor, patch) = (int(c"versionMajor"), int(c"versionMinor"), int(c"versionPatch"));
    if major != 2 {
        unsafe { (api.release_device)(device) };
        return Err(format!("unsupported version {major}.{minor}.{patch} (this build uses the 2.x C API)"));
    }
    Ok(Engine {
        api,
        device,
        path: path.to_path_buf(),
        version: format!("{major}.{minor}.{patch}"),
        run: Mutex::new(None),
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// public interface
// ---------------------------------------------------------------------------------------------------------------------

/// The library was found and a device was committed (the result of the first search is cached; [`install`] refreshes it).
pub fn available() -> bool {
    engine().is_ok()
}

/// File the library was loaded from.
pub fn library_path() -> Option<PathBuf> {
    engine().ok().map(|e| e.path.clone())
}

/// Version of the loaded library (`2.5.1`).
pub fn version() -> Option<String> {
    engine().ok().map(|e| e.version.clone())
}

/// Why [`available`] is `false` (the search result), `None` when it is available.
pub fn unavailable_reason() -> Option<String> {
    engine().err()
}

/// Denoises a linear HDR image in place with the generic ray-tracing filter (`RT`, `hdr = true`).
///
/// * `color`: RGB `f32`, `w * h * 3` values, rows top to bottom, non-negative and finite (a path-traced beauty pass);
/// * `albedo`: optional, RGB `f32` in `[0, 1]` (first-hit surface color), same size;
/// * `normal`: optional, RGB `f32` in `[-1, 1]` (first-hit shading normal, world or view space), same size.
///
/// With a guide image the filter is told that the guides are noise-free (`cleanAux`): give it the converged albedo and normal
/// AOVs of the renderer (they are exact for a ray-cast first hit, not a Monte Carlo estimate), not a noisy estimate.
pub fn denoise(
    color: &mut [f32],
    albedo: Option<&[f32]>,
    normal: Option<&[f32]>,
    w: u32,
    h: u32,
) -> Result<(), String> {
    let n = (w as usize).checked_mul(h as usize).and_then(|p| p.checked_mul(3)).ok_or("image too large")?;
    if w == 0 || h == 0 {
        return Err("denoise: empty image".into());
    }
    for (what, len) in
        [("color", Some(color.len())), ("albedo", albedo.map(|a| a.len())), ("normal", normal.map(|a| a.len()))]
    {
        if len.is_some_and(|l| l != n) {
            return Err(format!("denoise: {what} has {} values, expected {n} ({w} x {h} x 3)", len.unwrap_or(0)));
        }
    }
    let eng = engine()?;
    let mut cached_slot = eng.run.lock().unwrap_or_else(|e| e.into_inner());
    let api = &eng.api;
    let dev = eng.device;
    let (wu, hu) = (w as usize, h as usize);
    let (has_alb, has_nrm) = (albedo.is_some(), normal.is_some());
    let bytes = n.checked_mul(std::mem::size_of::<f32>()).ok_or("image too large")?;

    // Fast path: reuse cached OIDNFilter + OIDNBuffer set across sequence frames.
    let need_build = cached_slot.as_ref().is_none_or(|c| !c.matches(w, h, has_alb, has_nrm));
    let mut use_shared_fallback = false;
    if need_build {
        if let Some(old) = cached_slot.take() {
            old.release(api);
        }
        let alloc_buf = |api: &Api, dev: Device, bytes: usize| -> Result<Option<(Buffer, *mut c_void)>, String> {
            let b = unsafe { (api.new_buffer)(dev, bytes) };
            if b.is_null() {
                return Err(api.error(dev).unwrap_or_else(|| "oidnNewBuffer failed".into()));
            }
            let ptr = unsafe { (api.get_buffer_data)(b) };
            if ptr.is_null() {
                unsafe { (api.release_buffer)(b) };
                return Ok(None);
            }
            Ok(Some((b, ptr)))
        };
        let color_buf = alloc_buf(api, dev, bytes)?;
        let mut built = None;
        if let Some((cb, cptr)) = color_buf {
            let alb_res = if has_alb { alloc_buf(api, dev, bytes) } else { Ok(None) };
            let alb_opt = match alb_res {
                Ok(v) if has_alb && v.is_none() => {
                    unsafe { (api.release_buffer)(cb) };
                    use_shared_fallback = true;
                    None
                }
                Ok(v) => v,
                Err(e) => {
                    unsafe { (api.release_buffer)(cb) };
                    return Err(format!("denoise: {e}"));
                }
            };
            if !use_shared_fallback {
                let nrm_res = if has_nrm { alloc_buf(api, dev, bytes) } else { Ok(None) };
                let nrm_opt = match nrm_res {
                    Ok(v) if has_nrm && v.is_none() => {
                        unsafe {
                            if let Some((ab, _)) = alb_opt {
                                (api.release_buffer)(ab);
                            }
                            (api.release_buffer)(cb);
                        }
                        use_shared_fallback = true;
                        None
                    }
                    Ok(v) => v,
                    Err(e) => {
                        unsafe {
                            if let Some((ab, _)) = alb_opt {
                                (api.release_buffer)(ab);
                            }
                            (api.release_buffer)(cb);
                        }
                        return Err(format!("denoise: {e}"));
                    }
                };
                if !use_shared_fallback {
                    let filter = unsafe { (api.new_filter)(dev, c"RT".as_ptr()) };
                    if filter.is_null() {
                        unsafe {
                            if let Some((nb, _)) = nrm_opt {
                                (api.release_buffer)(nb);
                            }
                            if let Some((ab, _)) = alb_opt {
                                (api.release_buffer)(ab);
                            }
                            (api.release_buffer)(cb);
                        }
                        return Err(api.error(dev).unwrap_or_else(|| "oidnNewFilter failed".into()));
                    }
                    let cf = CachedFilter {
                        filter,
                        color: cb,
                        color_ptr: cptr,
                        albedo: alb_opt,
                        normal: nrm_opt,
                        w,
                        h,
                        has_alb,
                        has_nrm,
                        len_f32: n,
                    };
                    let set_img = |name: &CStr, buf: Buffer| unsafe {
                        // pixel and row strides 0: tightly packed
                        (api.set_filter_image)(cf.filter, name.as_ptr(), buf, OIDN_FORMAT_FLOAT3, wu, hu, 0, 0, 0)
                    };
                    set_img(c"color", cf.color);
                    if let Some((ab, _)) = cf.albedo {
                        set_img(c"albedo", ab);
                    }
                    if let Some((nb, _)) = cf.normal {
                        set_img(c"normal", nb);
                    }
                    set_img(c"output", cf.color); // in place, allowed by the filter
                    unsafe {
                        (api.set_filter_bool)(cf.filter, c"hdr".as_ptr(), true);
                        if has_alb || has_nrm {
                            (api.set_filter_bool)(cf.filter, c"cleanAux".as_ptr(), true);
                        }
                        (api.commit_filter)(cf.filter);
                    }
                    if let Some(e) = api.error(dev) {
                        cf.release(api);
                        return Err(format!("denoise: {e}"));
                    }
                    built = Some(cf);
                }
            }
        } else {
            use_shared_fallback = true;
        }
        *cached_slot = built;
    }

    if !use_shared_fallback
        && let Some(cf) = cached_slot.as_ref()
    {
        unsafe {
            std::ptr::copy_nonoverlapping(color.as_ptr(), cf.color_ptr as *mut f32, cf.len_f32);
            if let (Some(a), Some((_, aptr))) = (albedo, cf.albedo) {
                std::ptr::copy_nonoverlapping(a.as_ptr(), aptr as *mut f32, cf.len_f32);
            }
            if let (Some(nm), Some((_, nptr))) = (normal, cf.normal) {
                std::ptr::copy_nonoverlapping(nm.as_ptr(), nptr as *mut f32, cf.len_f32);
            }
            (api.execute_filter)(cf.filter);
        }
        if let Some(e) = api.error(dev) {
            return Err(format!("denoise: {e}"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(cf.color_ptr as *const f32, color.as_mut_ptr(), cf.len_f32);
        }
        return Ok(());
    }

    // Fallback path for devices whose buffers are not directly host-mapped.
    struct FilterGuard<'a>(&'a Api, Filter);
    impl Drop for FilterGuard<'_> {
        fn drop(&mut self) {
            unsafe { (self.0.release_filter)(self.1) };
        }
    }

    let filter = unsafe { (api.new_filter)(dev, c"RT".as_ptr()) };
    if filter.is_null() {
        return Err(api.error(dev).unwrap_or_else(|| "oidnNewFilter failed".into()));
    }
    let _guard = FilterGuard(api, filter);
    let set_image = |name: &CStr, ptr: *mut c_void| unsafe {
        // pixel and row strides 0: tightly packed
        (api.set_shared_filter_image)(filter, name.as_ptr(), ptr, OIDN_FORMAT_FLOAT3, wu, hu, 0, 0, 0)
    };
    let color_ptr = color.as_mut_ptr() as *mut c_void;
    set_image(c"color", color_ptr);
    // the guides are inputs only (OIDN never writes them): the `*const` to `*mut` cast is the C signature, not a write
    if let Some(a) = albedo {
        set_image(c"albedo", a.as_ptr() as *mut c_void);
    }
    if let Some(nm) = normal {
        set_image(c"normal", nm.as_ptr() as *mut c_void);
    }
    set_image(c"output", color_ptr); // in place, allowed by the filter
    unsafe {
        (api.set_filter_bool)(filter, c"hdr".as_ptr(), true);
        if has_alb || has_nrm {
            (api.set_filter_bool)(filter, c"cleanAux".as_ptr(), true);
        }
        (api.commit_filter)(filter);
    }
    if let Some(e) = api.error(dev) {
        return Err(format!("denoise: {e}"));
    }
    unsafe { (api.execute_filter)(filter) };
    match api.error(dev) {
        Some(e) => Err(format!("denoise: {e}")),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// opt-in download
// ---------------------------------------------------------------------------------------------------------------------

/// Release archive of this platform: (file name, SHA-256, folder of the shared libraries inside the archive).
/// The hashes are those of the v2.5.1 release assets (the `digest` that GitHub stores for each asset, and the hash of a
/// download made when they were pinned; both agree).
fn asset() -> Result<(&'static str, &'static str, &'static str), String> {
    let a = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        ("oidn-2.5.1.arm64.macos.tar.gz", "98e0aca8e7ab69e9f4f0191582a500fd8b0d9085d68662f18ab6469e934a6efd", "lib")
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        ("oidn-2.5.1.x86_64.macos.tar.gz", "a4341639005a33ce0d944bd7c771ce34de1465be7eb3189b7c3b5b0064429832", "lib")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        ("oidn-2.5.1.x86_64.linux.tar.gz", "743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6", "lib")
    } else if cfg!(all(windows, target_arch = "x86_64")) {
        ("oidn-2.5.1.x64.windows.zip", "f11f91bc072a5e3a564515724cb72ab8fcfbc445c84a84c197ff9b16cc01396f", "bin")
    } else {
        return Err(
            "Open Image Denoise has no prebuilt release for this platform (macOS arm64 / x86_64, Linux x86_64 and \
                    Windows x64 only); build it from source and set OMP_OIDN_LIB"
                .into(),
        );
    };
    Ok(a)
}

/// Files of the archive's library folder that are kept: the API library, the core library (code and weights), the CPU device
/// and oneTBB (with its NUMA helper). The GPU devices (CUDA, HIP, SYCL, Metal) and the SYCL / Level Zero runtime are not used
/// (the denoiser works on host memory), and are the larger part of the Linux archive.
fn keep(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let is_oidn = n.contains("openimagedenoise");
    (is_oidn && !n.contains("_device_"))
        || n.contains("openimagedenoise_device_cpu")
        || n.starts_with("libtbb")
        || n.starts_with("tbb")
}

fn ctx<T>(what: &str, r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

/// Downloads the pinned release archive of this platform, checks its SHA-256, and unpacks the libraries and licenses into
/// [`install_dir`]. `progress` gets short status lines (one every few percent of the download). Returns the folder with the
/// libraries (`<install_dir>/lib`). A complete earlier installation is kept as it is. Needs `tar` (macOS, Linux, and Windows 10
/// or newer, whose `tar.exe` also reads zip archives).
pub fn install(mut progress: impl FnMut(&str)) -> Result<PathBuf, String> {
    let (file, sha256, lib_in_archive) = asset()?;
    if sha256.len() != 64 {
        return Err(format!("no verified SHA-256 for {file}: refusing to download it"));
    }
    let dest = install_dir();
    let lib_dir = dest.join("lib");
    if dest.join("INSTALLED").is_file() && lib_file_names().iter().any(|n| lib_dir.join(n).is_file()) {
        progress(&format!("Open Image Denoise {VERSION} is already installed in {}", dest.display()));
        rescan();
        return Ok(lib_dir);
    }
    let parent = dest.parent().ok_or("bad install folder")?.to_path_buf();
    // a work folder of this install only: two installs at once (the GUI and omp-cli) must not unpack into each other's files
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let work = parent.join(format!("{VERSION}.partial.{}.{nanos}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    ctx("create the download folder", std::fs::create_dir_all(&work))?;
    let result = install_into(&work, file, sha256, lib_in_archive, &mut progress);
    let staged = match result {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&work);
            return Err(e);
        }
    };
    if dest.join("INSTALLED").is_file() && lib_file_names().iter().any(|n| lib_dir.join(n).is_file()) {
        // another install finished meanwhile: keep it (it may already be loaded)
        progress(&format!("Open Image Denoise {VERSION} was installed meanwhile in {}", dest.display()));
    } else {
        let _ = std::fs::remove_dir_all(&dest);
        if let Err(e) = std::fs::rename(&staged, &dest) {
            let _ = std::fs::remove_dir_all(&work);
            return Err(format!("cannot move the installation into place: {e}"));
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    rescan();
    // verify that the result really works (also reports a missing system dependency or an unsupported CPU)
    let loaded = engine().map_err(|e| format!("installed in {}, but it does not load: {e}", dest.display()))?;
    progress(&format!("Open Image Denoise {} ready: {}", loaded.version, loaded.path.display()));
    Ok(lib_dir)
}

/// Forgets a cached failure, so the next call searches again (for a library that was installed or copied in while the program runs).
/// [`install`] calls it.
pub fn rescan() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(&*st, Some(Err(_))) {
        *st = None;
    }
}

/// Download, verify, extract and sort the files into `<work>/stage`; returns that folder.
fn install_into(
    work: &Path,
    file: &str,
    sha256: &str,
    lib_in_archive: &str,
    progress: &mut impl FnMut(&str),
) -> Result<PathBuf, String> {
    let archive = work.join(file);
    let url = format!("{RELEASE_URL}/v{VERSION}/{file}");
    progress(&format!("downloading {url}"));
    let digest = download(&url, &archive, progress)?;
    if !digest.eq_ignore_ascii_case(sha256) {
        return Err(format!("{file}: SHA-256 mismatch (expected {sha256}, got {digest}); the download was discarded"));
    }
    progress("SHA-256 verified, unpacking");
    let unpacked = work.join("unpacked");
    ctx("create the unpack folder", std::fs::create_dir_all(&unpacked))?;
    extract(&archive, &unpacked)?;
    let _ = std::fs::remove_file(&archive);

    // the archive holds one top folder (`oidn-2.5.1.arm64.macos/`) with bin, doc, include, lib
    let top = ctx("read the unpacked archive", std::fs::read_dir(&unpacked))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.join(lib_in_archive).is_dir())
        .ok_or_else(|| format!("{file}: no `{lib_in_archive}` folder in the archive"))?;
    let stage = work.join("stage");
    let lib = stage.join("lib");
    ctx("create the staging folder", std::fs::create_dir_all(&stage))?;
    // `lib` is moved as a whole (not copied file by file): the libraries are linked by symbolic links (libX.so.2 -> libX.so.2.5.1)
    // and the macOS libraries find each other through `@loader_path/../lib`, so the folder must stay called `lib`
    ctx("move the libraries", std::fs::rename(top.join(lib_in_archive), &lib))?;
    for entry in ctx("read the library folder", std::fs::read_dir(&lib))?.filter_map(|e| e.ok()) {
        let p = entry.path();
        if keep(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let is_real_dir = std::fs::symlink_metadata(&p).map(|m| m.file_type().is_dir()).unwrap_or(false);
        let _ = if is_real_dir { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
    }
    if !lib_file_names().iter().any(|n| lib.join(n).is_file()) {
        return Err(format!("{file}: the library {} is not in the archive", lib_file_names()[0]));
    }
    // licenses: the Apache-2.0 text and the notices of the libraries inside (oneDNN, oneTBB)
    let lic = stage.join("licenses");
    ctx("create the licenses folder", std::fs::create_dir_all(&lic))?;
    if let Ok(rd) = std::fs::read_dir(top.join("doc")) {
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.eq_ignore_ascii_case("LICENSE.txt") || name.to_ascii_lowercase().starts_with("third-party-programs")
            {
                let _ = std::fs::copy(e.path(), lic.join(&name));
            }
        }
    }
    ctx(
        "write the marker",
        std::fs::write(stage.join("INSTALLED"), format!("Open Image Denoise {VERSION}\n{url}\nsha256 {sha256}\n")),
    )?;
    #[cfg(target_os = "macos")]
    {
        // files written by this process carry no quarantine flag; a copy that was moved over from a browser download would, and
        // Gatekeeper then refuses to load an unsigned-by-notarization library. Best effort, silent when there is none.
        let _ = std::process::Command::new("xattr").args(["-dr", "com.apple.quarantine"]).arg(&stage).output();
    }
    Ok(stage)
}

/// Streams `url` into `to` and returns the lower-case hex SHA-256 of the bytes.
fn download(url: &str, to: &Path, progress: &mut impl FnMut(&str)) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    if !url.starts_with("https://github.com/RenderKit/oidn/releases/download/") {
        return Err("refusing to download from outside the official release page".into());
    }
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(1800))).build().into();
    let resp = agent.get(url).call().map_err(|e| format!("GET {url}: {e}"))?;
    let total = resp.body().content_length();
    // the archives are 51 to 67 MB: anything above 400 MB is not them
    let mut reader = resp.into_body().into_with_config().limit(400 << 20).reader();
    let mut out = std::io::BufWriter::new(ctx("create the archive file", std::fs::File::create(to))?);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let (mut got, mut next) = (0u64, 0u64);
    loop {
        let k = reader.read(&mut buf).map_err(|e| format!("download of {url} failed: {e}"))?;
        if k == 0 {
            break;
        }
        hasher.update(&buf[..k]);
        ctx("write the archive file", out.write_all(&buf[..k]))?;
        got += k as u64;
        if got >= next {
            progress(&match total {
                Some(t) if t > 0 => format!("  {} / {} MB ({}%)", got >> 20, t >> 20, got * 100 / t),
                _ => format!("  {} MB", got >> 20),
            });
            next = got + (8 << 20);
        }
    }
    ctx("write the archive file", out.flush())?;
    if total.is_some_and(|t| t != got) {
        return Err(format!("download of {url} is incomplete ({got} of {} bytes)", total.unwrap_or(0)));
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// `tar`. Windows: the `tar.exe` of the system folder (bsdtar), not a `tar` of Git or MSYS that reads `C:` as a host name.
fn tar_program() -> PathBuf {
    if cfg!(windows) {
        if let Some(root) = std::env::var_os("SystemRoot") {
            let p = Path::new(&root).join("System32").join("tar.exe");
            if p.is_file() {
                return p;
            }
        }
    }
    PathBuf::from("tar")
}

/// Unpacks a `.tar.gz` or `.zip` with the system `tar` (bsdtar on macOS and Windows reads both; GNU tar on Linux reads the
/// tarball). Windows without `tar.exe` falls back to PowerShell's `Expand-Archive`.
fn extract(archive: &Path, into: &Path) -> Result<(), String> {
    let out = std::process::Command::new(tar_program()).arg("-xf").arg(archive).arg("-C").arg(into).output();
    match out {
        Ok(o) if o.status.success() => return Ok(()),
        Ok(o) if !cfg!(windows) => return Err(format!("tar failed: {}", String::from_utf8_lossy(&o.stderr).trim())),
        Err(e) if !cfg!(windows) => {
            return Err(format!("cannot run `tar` (needed to unpack {}): {e}", archive.display()));
        }
        _ => {}
    }
    // Windows fallback
    let script = "Expand-Archive -LiteralPath $args[0] -DestinationPath $args[1] -Force";
    let o = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .arg(archive)
        .arg(into)
        .output()
        .map_err(|e| format!("neither `tar` nor PowerShell could unpack {}: {e}", archive.display()))?;
    if o.status.success() {
        Ok(())
    } else {
        Err(format!("Expand-Archive failed: {}", String::from_utf8_lossy(&o.stderr).trim()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_cpu_denoiser_files_only() {
        for n in [
            "libOpenImageDenoise.2.dylib",
            "libOpenImageDenoise_core.2.5.1.dylib",
            "libOpenImageDenoise_device_cpu.so.2.5.1",
            "OpenImageDenoise_core.dll",
            "OpenImageDenoise_device_cpu.dll",
            "tbb12.dll",
            "tbbbind_2_5.dll",
            "libtbb.so.12",
            "libtbbbind_2_0.so.3",
        ] {
            assert!(keep(n), "{n}");
        }
        for n in [
            "libOpenImageDenoise_device_cuda.so.2.5.1",
            "OpenImageDenoise_device_hip.dll",
            "libOpenImageDenoise_device_metal.2.5.1.dylib",
            "libsycl.so.9",
            "sycl9.dll",
            "libur_loader.so.0",
            "ur_adapter_level_zero.dll",
            "oidnDenoise.exe",
            "cmake",
        ] {
            assert!(!keep(n), "{n}");
        }
    }

    #[test]
    fn pinned_hashes_are_complete() {
        // every platform that has an archive has a full SHA-256
        if let Ok((file, sha, _)) = asset() {
            assert_eq!(sha.len(), 64, "{file}");
            assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()), "{file}");
            assert!(file.contains(VERSION));
        }
    }

    /// Smoke and validation in one: a noisy smooth image must come out closer to the clean one. Skipped when the library is not
    /// installed (`omp-cli oidn-install`, or OMP_OIDN_LIB).
    #[test]
    fn denoise_reduces_noise() {
        if !available() {
            eprintln!("skipped: {}", unavailable_reason().unwrap_or_default());
            return;
        }
        let (w, h) = (96u32, 64u32);
        let n = (w * h * 3) as usize;
        // clean: smooth HDR gradient with a bright disc, albedo 0.8 grey, normals +z
        let mut clean = vec![0f32; n];
        let albedo = vec![0.8f32; n];
        let mut normal = vec![0f32; n];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                let disc = if (fx - 0.5).powi(2) + (fy - 0.5).powi(2) < 0.04 { 4.0 } else { 0.0 };
                let v = 0.2 + 0.6 * fx + disc;
                clean[i..i + 3].copy_from_slice(&[v, 0.8 * v, 0.6 * v]);
                normal[i + 2] = 1.0;
            }
        }
        // multiplicative noise from a fixed linear congruential generator (reproducible)
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let mut img: Vec<f32> = clean.iter().map(|c| c * (1.0 + 0.5 * rnd())).collect();
        let mse = |a: &[f32]| a.iter().zip(&clean).map(|(x, c)| (x - c).powi(2)).sum::<f32>() / n as f32;
        let before = mse(&img);
        denoise(&mut img, Some(&albedo), Some(&normal), w, h).expect("denoise with guides");
        let after = mse(&img);
        assert!(after < 0.25 * before, "mse {before} -> {after}");
        // without guides it must work too, and a size mismatch is an error, not a crash
        let mut img2: Vec<f32> = clean.iter().map(|c| c * (1.0 + 0.5 * rnd())).collect();
        denoise(&mut img2, None, None, w, h).expect("denoise without guides");
        assert!(denoise(&mut img2, Some(&albedo[..10]), None, w, h).is_err());
    }
}
