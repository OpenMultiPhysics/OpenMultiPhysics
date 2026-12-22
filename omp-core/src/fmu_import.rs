//! FMI 2.0 and 3.0 Co-Simulation FMU import: the loader behind the `ctl_fmu` control block.
//!
//! A pure-Rust loader (no FMI Library, no Chrono): the `.fmu` archive is unpacked into a private temporary folder,
//! `modelDescription.xml` is parsed, the shared library for this platform is opened with `libloading` and the FMI
//! functions are called through plain C function pointers. The Chrono based `ChExternalFmu` of the bridge
//! (`omp_chrono_c1.cpp`) handles Model Exchange FMUs inside a Chrono system; this module covers Co-Simulation FMUs of any
//! tool, also those exported by [`crate::fmu_export`], without touching the C++ bridge.
//!
//! * [`ModelDescription`]: variables (value reference, causality, variability, type, start value, unit) and the default
//!   experiment of `modelDescription.xml`.
//! * [`FmuSlave`]: one running instance, implemented by [`Fmi2Slave`] and [`Fmi3Slave`] over C function tables
//!   ([`Fmi2Api`], [`Fmi3Api`], resolved from a library with `load`, or filled by hand), and by the built-in test FMU
//!   `builtin:lag1`.
//! * [`FmuUnit`]: a loaded and instantiated FMU with variables addressed by name.
//! * [`FmuBlock`]: the `ctl_fmu` block: inputs from wired signals, outputs to wired signals, start values and string
//!   parameters from an attribute, stepped with the sampling of the signal graph.
//!
//! # Built-in FMU `builtin:lag1`
//! `y' = (k·u − y) / τ` integrated exactly over a step with the input held (`y += (k·u − y)·(1 − exp(−h/τ))`);
//! variables `u` (input), `y` (output), `tau` [s] and `k` (Real parameters) and the String parameter `mode`:
//! `lag` (default) or `passthrough` (`y = k·u`). It lets models with a `ctl_fmu` block run without an FMU file.
//!
//! # Timing in `ctl_fmu`
//! The signal graph samples its blocks at every study step `h` with the inputs of that instant (`u_k` at `t_k`). The block
//! sets `u_k`, advances the FMU from `t_(k−1)` to `t_k` (`doStep(t_(k−1), h)`, input held over the step) and emits the
//! outputs at `t_k`: the same convention as the other dynamic blocks (filters, state-space). At the first sample, the
//! initialization mode is left with the inputs of that instant and the outputs are read without stepping.

use crate::fmu_export::{FmiVersion, lib_ext, platform_dir, zipio};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Strips the Windows extended-length verbatim path prefix (`\\?\` or `\\?\UNC\`) so Win32 APIs and
/// dynamic loaders (`LoadLibraryExW`) resolve dependent DLLs reliably alongside the library.
pub(crate) fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

/// Opens a shared library while ensuring sibling DLLs in its directory are searched on Windows
/// (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`), preventing Win32 Error 126
/// when loading FMUs, ONNX Runtime, or native plugins from non-PATH folders.
///
/// # Safety
/// Same contract as [`libloading::Library::new`]: loading executes library initializers.
pub(crate) unsafe fn open_shared_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    let clean = strip_verbatim_prefix(path);
    #[cfg(windows)]
    {
        if clean.is_absolute() {
            // From Win32 libloaderapi.h.
            const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
            const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;
            // SAFETY: caller upholds `Library::new` contract; `clean` is absolute, so Windows accepts
            // `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` and searches the DLL directory first.
            unsafe {
                libloading::os::windows::Library::load_with_flags(
                    &clean,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
                .map(Into::into)
            }
        } else {
            // Relative paths and bare DLL names reject `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` with Win32 error 87.
            // SAFETY: caller upholds `Library::new` contract.
            unsafe { libloading::Library::new(&clean) }
        }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: caller upholds `Library::new` contract.
        unsafe { libloading::Library::new(&clean) }
    }
}

// ------------------------------------------------------------------------------------------------------------
// model description
// ------------------------------------------------------------------------------------------------------------

/// Base type of a variable of an FMU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmuVarType {
    /// `Real` (FMI 2.0), `Float64` (FMI 3.0)
    Real,
    /// `Integer` (FMI 2.0), `Int32` (FMI 3.0)
    Integer,
    Boolean,
    String,
    /// a type this loader does not handle (`Float32`, `Int64`, `Binary`, `Clock`, enumerations ...)
    Other,
}

/// A variable of `modelDescription.xml`.
#[derive(Clone, Debug)]
pub struct FmuVariable {
    pub name: String,
    pub vr: u32,
    pub causality: String,
    pub variability: String,
    pub ty: FmuVarType,
    pub start: Option<String>,
    pub unit: String,
    pub description: String,
}

/// What this loader needs of `modelDescription.xml`.
#[derive(Clone, Debug)]
pub struct ModelDescription {
    pub version: FmiVersion,
    pub model_name: String,
    /// FMI 2.0 `guid`, FMI 3.0 `instantiationToken`
    pub guid: String,
    /// `modelIdentifier` of the Co-Simulation interface (`None`: the FMU has none)
    pub cs_identifier: Option<String>,
    pub start_time: f64,
    pub stop_time: Option<f64>,
    pub step_size: Option<f64>,
    pub tolerance: Option<f64>,
    pub variables: Vec<FmuVariable>,
}

fn attr_f64(n: roxmltree::Node, name: &str) -> Option<f64> {
    n.attribute(name).and_then(|v| v.trim().parse::<f64>().ok())
}

/// Units of the named types in `TypeDefinitions`, for variables that give a `declaredType` instead of their own
/// `unit`. FMI 2.0: `SimpleType name=".."` holding a `Real unit=".."`; FMI 3.0: `Float64Type name=".." unit=".."`
/// (and the other `*Type` elements). Types without a unit are left out.
fn declared_type_units(root: roxmltree::Node) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    for defs in root.children().filter(|n| n.is_element() && n.tag_name().name() == "TypeDefinitions") {
        for t in defs.children().filter(|n| n.is_element()) {
            let Some(name) = t.attribute("name") else { continue };
            let unit = t
                .attribute("unit")
                .or_else(|| t.children().filter(|c| c.is_element()).find_map(|c| c.attribute("unit")));
            if let Some(u) = unit {
                out.insert(name.to_string(), u.to_string());
            }
        }
    }
    out
}

impl ModelDescription {
    /// Parses the text of a `modelDescription.xml` (FMI 2.0 or 3.0).
    pub fn parse(xml: &str) -> Result<ModelDescription, String> {
        let doc = roxmltree::Document::parse(xml).map_err(|e| format!("modelDescription.xml: {e}"))?;
        let root = doc.root_element();
        if root.tag_name().name() != "fmiModelDescription" {
            return Err("modelDescription.xml: the root element is not fmiModelDescription".into());
        }
        let ver = root.attribute("fmiVersion").unwrap_or("");
        let version = if ver.starts_with("2.") {
            FmiVersion::V2
        } else if ver.starts_with("3.") {
            FmiVersion::V3
        } else {
            return Err(format!(
                "modelDescription.xml: unsupported fmiVersion '{ver}' (FMI 2.0 and 3.0 are supported)"
            ));
        };
        let guid = root
            .attribute(if version == FmiVersion::V2 { "guid" } else { "instantiationToken" })
            .unwrap_or("")
            .to_string();
        let type_units = declared_type_units(root);
        // own `unit` of the variable, else the unit of its `declaredType`
        let unit_of = |own: Option<&str>, declared: Option<&str>| -> String {
            match own {
                Some(u) => u.to_string(),
                None => declared.and_then(|d| type_units.get(d)).cloned().unwrap_or_default(),
            }
        };
        let mut md = ModelDescription {
            version,
            model_name: root.attribute("modelName").unwrap_or("").to_string(),
            guid,
            cs_identifier: None,
            start_time: 0.0,
            stop_time: None,
            step_size: None,
            tolerance: None,
            variables: vec![],
        };
        for n in root.children().filter(|n| n.is_element()) {
            match n.tag_name().name() {
                "CoSimulation" => md.cs_identifier = n.attribute("modelIdentifier").map(|s| s.to_string()),
                "DefaultExperiment" => {
                    md.start_time = attr_f64(n, "startTime").unwrap_or(0.0);
                    md.stop_time = attr_f64(n, "stopTime");
                    md.step_size = attr_f64(n, "stepSize");
                    md.tolerance = attr_f64(n, "tolerance");
                }
                "ModelVariables" => {
                    for v in n.children().filter(|c| c.is_element()) {
                        match version {
                            FmiVersion::V2 => {
                                if v.tag_name().name() != "ScalarVariable" {
                                    continue;
                                }
                                let Some(t) = v.children().find(|c| c.is_element()) else { continue };
                                let ty = match t.tag_name().name() {
                                    "Real" => FmuVarType::Real,
                                    "Integer" => FmuVarType::Integer,
                                    "Boolean" => FmuVarType::Boolean,
                                    "String" => FmuVarType::String,
                                    _ => FmuVarType::Other,
                                };
                                md.variables.push(FmuVariable {
                                    name: v.attribute("name").unwrap_or("").to_string(),
                                    vr: v
                                        .attribute("valueReference")
                                        .and_then(|s| s.trim().parse().ok())
                                        .unwrap_or(u32::MAX),
                                    causality: v.attribute("causality").unwrap_or("local").to_string(),
                                    variability: v.attribute("variability").unwrap_or("continuous").to_string(),
                                    ty,
                                    start: t.attribute("start").map(|s| s.to_string()),
                                    unit: unit_of(t.attribute("unit"), t.attribute("declaredType")),
                                    description: v.attribute("description").unwrap_or("").to_string(),
                                });
                            }
                            FmiVersion::V3 => {
                                let ty = match v.tag_name().name() {
                                    "Float64" => FmuVarType::Real,
                                    "Int32" => FmuVarType::Integer,
                                    "Boolean" => FmuVarType::Boolean,
                                    "String" => FmuVarType::String,
                                    "Float32" | "Int8" | "UInt8" | "Int16" | "UInt16" | "UInt32" | "Int64"
                                    | "UInt64" | "Binary" | "Enumeration" | "Clock" => FmuVarType::Other,
                                    _ => continue,
                                };
                                let start = if ty == FmuVarType::String {
                                    v.children()
                                        .find(|c| c.is_element() && c.tag_name().name() == "Start")
                                        .and_then(|c| c.attribute("value"))
                                        .map(|s| s.to_string())
                                } else {
                                    v.attribute("start").map(|s| s.to_string())
                                };
                                md.variables.push(FmuVariable {
                                    name: v.attribute("name").unwrap_or("").to_string(),
                                    vr: v
                                        .attribute("valueReference")
                                        .and_then(|s| s.trim().parse().ok())
                                        .unwrap_or(u32::MAX),
                                    causality: v.attribute("causality").unwrap_or("local").to_string(),
                                    variability: v.attribute("variability").unwrap_or("continuous").to_string(),
                                    ty,
                                    start,
                                    unit: unit_of(v.attribute("unit"), v.attribute("declaredType")),
                                    description: v.attribute("description").unwrap_or("").to_string(),
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(md)
    }

    /// The variable called `name` (exact, else ignoring case).
    pub fn variable(&self, name: &str) -> Option<&FmuVariable> {
        let t = name.trim();
        self.variables
            .iter()
            .find(|v| v.name == t)
            .or_else(|| self.variables.iter().find(|v| v.name.eq_ignore_ascii_case(t)))
    }

    /// Names of the variables with `causality`.
    pub fn names_with_causality(&self, causality: &str) -> Vec<&str> {
        self.variables.iter().filter(|v| v.causality == causality).map(|v| v.name.as_str()).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------
// instance interface
// ------------------------------------------------------------------------------------------------------------

/// One instance of a Co-Simulation FMU.
pub trait FmuSlave: Send {
    /// FMI 2.0 `fmi2SetupExperiment`; FMI 3.0 keeps the values for `fmi3EnterInitializationMode`. Call before `enter_initialization`.
    fn setup_experiment(&mut self, start: f64, stop: Option<f64>, tolerance: Option<f64>) -> Result<(), String>;
    fn enter_initialization(&mut self) -> Result<(), String>;
    fn exit_initialization(&mut self) -> Result<(), String>;
    fn set_real(&mut self, vr: &[u32], values: &[f64]) -> Result<(), String>;
    fn get_real(&mut self, vr: &[u32]) -> Result<Vec<f64>, String>;
    fn set_integer(&mut self, vr: &[u32], values: &[i32]) -> Result<(), String>;
    fn set_boolean(&mut self, vr: &[u32], values: &[bool]) -> Result<(), String>;
    fn set_string(&mut self, vr: &[u32], values: &[String]) -> Result<(), String>;
    fn get_string(&mut self, vr: &[u32]) -> Result<Vec<String>, String>;
    /// Advances from the communication point `t` by `h`.
    fn do_step(&mut self, t: f64, h: f64) -> Result<(), String>;
    fn terminate(&mut self) -> Result<(), String>;
}

fn status(what: &str, s: c_int) -> Result<(), String> {
    match s {
        0 | 1 => Ok(()),
        2 => Err(format!("{what}: the FMU discarded the call")),
        3 => Err(format!("{what}: the FMU reported an error")),
        4 => Err(format!("{what}: the FMU reported a fatal error")),
        5 => Err(format!("{what}: the FMU is pending (asynchronous Co-Simulation is not supported)")),
        n => Err(format!("{what}: unknown FMI status {n}")),
    }
}

/// `file:///...` URI of `p` as FMI 2.0 `fmuResourceLocation` takes it.
pub fn path_to_file_uri(p: &Path) -> String {
    let s = p.to_string_lossy().replace('\\', "/");
    let mut enc = String::new();
    for c in s.chars() {
        match c {
            ' ' => enc.push_str("%20"),
            '%' => enc.push_str("%25"),
            '#' => enc.push_str("%23"),
            '?' => enc.push_str("%3F"),
            c => enc.push(c),
        }
    }
    if enc.starts_with('/') { format!("file://{enc}") } else { format!("file:///{enc}") }
}

/// The path a `file:` URI (or a plain path) names: `file:///tmp/a%20b` -> `/tmp/a b`, `file:///C:/x` -> `C:/x`.
pub fn file_uri_to_path(uri: &str) -> PathBuf {
    let rest = uri.strip_prefix("file://").map(|r| r.strip_prefix("localhost").unwrap_or(r)).unwrap_or(uri);
    let bytes = rest.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(hex) = rest.get(i + 1..i + 3)
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let s = String::from_utf8_lossy(&out).to_string();
    // "/C:/dir" is a Windows drive path
    let b = s.as_bytes();
    if b.len() >= 3 && b[0] == b'/' && b[2] == b':' && b[1].is_ascii_alphabetic() {
        PathBuf::from(&s[1..])
    } else {
        PathBuf::from(s)
    }
}

unsafe extern "C" fn log_fixed(
    _env: *mut c_void,
    name: *const c_char,
    status: c_int,
    category: *const c_char,
    message: *const c_char,
) {
    // the FMI logger is variadic (printf style); a fixed-argument function reads the named arguments, the format string stays unexpanded
    if std::env::var_os("OMP_FMU_LOG").is_none() {
        return;
    }
    let s = |p: *const c_char| {
        if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string() }
    };
    eprintln!("[fmu {}] status {status} {}: {}", s(name), s(category), s(message));
}

unsafe extern "C" fn alloc_mem(n: usize, size: usize) -> *mut c_void {
    // zeroed memory with the size in a 16-byte header, so that `free_mem` knows the layout
    let total = n.saturating_mul(size).saturating_add(16);
    let Ok(layout) = std::alloc::Layout::from_size_align(total, 16) else { return std::ptr::null_mut() };
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    if base.is_null() {
        return base as *mut c_void;
    }
    unsafe {
        *(base as *mut usize) = total;
        base.add(16) as *mut c_void
    }
}

unsafe extern "C" fn free_mem(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    unsafe {
        let base = (p as *mut u8).sub(16);
        let total = *(base as *const usize);
        if let Ok(layout) = std::alloc::Layout::from_size_align(total, 16) {
            std::alloc::dealloc(base, layout);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// FMI 2.0
// ------------------------------------------------------------------------------------------------------------

/// `fmi2CallbackFunctions`.
#[repr(C)]
pub struct Fmi2CallbackFunctions {
    pub logger: Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *const c_char, *const c_char)>,
    pub allocate_memory: Option<unsafe extern "C" fn(usize, usize) -> *mut c_void>,
    pub free_memory: Option<unsafe extern "C" fn(*mut c_void)>,
    pub step_finished: Option<unsafe extern "C" fn(*mut c_void, c_int)>,
    pub component_environment: *mut c_void,
}

/// The `fmi2*` functions of a Co-Simulation FMU.
#[derive(Clone, Copy)]
pub struct Fmi2Api {
    pub instantiate: unsafe extern "C" fn(
        *const c_char,
        c_int,
        *const c_char,
        *const c_char,
        *const Fmi2CallbackFunctions,
        c_int,
        c_int,
    ) -> *mut c_void,
    pub free_instance: unsafe extern "C" fn(*mut c_void),
    pub setup_experiment: unsafe extern "C" fn(*mut c_void, c_int, f64, f64, c_int, f64) -> c_int,
    pub enter_initialization_mode: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub exit_initialization_mode: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub terminate: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub set_real: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const f64) -> c_int,
    pub get_real: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut f64) -> c_int,
    pub set_integer: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const c_int) -> c_int,
    pub set_boolean: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const c_int) -> c_int,
    pub set_string: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const *const c_char) -> c_int,
    pub get_string: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut *const c_char) -> c_int,
    pub do_step: unsafe extern "C" fn(*mut c_void, f64, f64, c_int) -> c_int,
}

/// Resolves one exported symbol of `lib` (copying the function pointer: the library must stay loaded while it is used).
fn symbol<T: Copy>(lib: &libloading::Library, name: &str) -> Result<T, String> {
    let s: libloading::Symbol<T> =
        unsafe { lib.get(name.as_bytes()) }.map_err(|e| format!("the FMU library has no '{name}': {e}"))?;
    Ok(*s)
}

impl Fmi2Api {
    /// Resolves the Co-Simulation functions in `lib`.
    pub fn load(lib: &libloading::Library) -> Result<Fmi2Api, String> {
        Ok(Fmi2Api {
            instantiate: symbol(lib, "fmi2Instantiate")?,
            free_instance: symbol(lib, "fmi2FreeInstance")?,
            setup_experiment: symbol(lib, "fmi2SetupExperiment")?,
            enter_initialization_mode: symbol(lib, "fmi2EnterInitializationMode")?,
            exit_initialization_mode: symbol(lib, "fmi2ExitInitializationMode")?,
            terminate: symbol(lib, "fmi2Terminate")?,
            set_real: symbol(lib, "fmi2SetReal")?,
            get_real: symbol(lib, "fmi2GetReal")?,
            set_integer: symbol(lib, "fmi2SetInteger")?,
            set_boolean: symbol(lib, "fmi2SetBoolean")?,
            set_string: symbol(lib, "fmi2SetString")?,
            get_string: symbol(lib, "fmi2GetString")?,
            do_step: symbol(lib, "fmi2DoStep")?,
        })
    }
}

/// A running FMI 2.0 Co-Simulation instance.
pub struct Fmi2Slave {
    api: Fmi2Api,
    comp: *mut c_void,
    cb: Box<Fmi2CallbackFunctions>,
    terminated: bool,
    // declared last: dropped after `Drop::drop` freed the instance
    _lib: Option<libloading::Library>,
}

// An FMI instance may be used from any one thread at a time; the block that owns it is behind a mutex.
unsafe impl Send for Fmi2Slave {}

impl Fmi2Slave {
    /// Instantiates a Co-Simulation instance through `api`. `resource_uri` is the `file:` URI of the FMU's `resources` folder.
    pub fn new(
        api: Fmi2Api,
        lib: Option<libloading::Library>,
        instance_name: &str,
        guid: &str,
        resource_uri: &str,
    ) -> Result<Fmi2Slave, String> {
        let cb = Box::new(Fmi2CallbackFunctions {
            logger: Some(log_fixed),
            allocate_memory: Some(alloc_mem),
            free_memory: Some(free_mem),
            step_finished: None,
            component_environment: std::ptr::null_mut(),
        });
        let c_name = CString::new(instance_name).map_err(|_| "instance name contains a NUL byte".to_string())?;
        let c_guid = CString::new(guid).map_err(|_| "GUID contains a NUL byte".to_string())?;
        let c_res = CString::new(resource_uri).map_err(|_| "resource location contains a NUL byte".to_string())?;
        let comp = unsafe {
            (api.instantiate)(
                c_name.as_ptr(),
                1,
                c_guid.as_ptr(),
                c_res.as_ptr(),
                &*cb as *const Fmi2CallbackFunctions,
                0,
                0,
            )
        };
        if comp.is_null() {
            return Err("fmi2Instantiate failed (set OMP_FMU_LOG=1 to see the messages of the FMU)".into());
        }
        Ok(Fmi2Slave { api, comp, cb, terminated: false, _lib: lib })
    }
}

impl Drop for Fmi2Slave {
    fn drop(&mut self) {
        if !self.comp.is_null() {
            if !self.terminated {
                unsafe { (self.api.terminate)(self.comp) };
            }
            unsafe { (self.api.free_instance)(self.comp) };
            self.comp = std::ptr::null_mut();
        }
        let _ = &self.cb;
    }
}

fn c_strings(values: &[String]) -> Result<Vec<CString>, String> {
    values
        .iter()
        .map(|v| CString::new(v.as_str()).map_err(|_| format!("string value '{v}' contains a NUL byte")))
        .collect()
}

impl FmuSlave for Fmi2Slave {
    fn setup_experiment(&mut self, start: f64, stop: Option<f64>, tolerance: Option<f64>) -> Result<(), String> {
        let s = unsafe {
            (self.api.setup_experiment)(
                self.comp,
                tolerance.is_some() as c_int,
                tolerance.unwrap_or(0.0),
                start,
                stop.is_some() as c_int,
                stop.unwrap_or(0.0),
            )
        };
        status("fmi2SetupExperiment", s)
    }
    fn enter_initialization(&mut self) -> Result<(), String> {
        status("fmi2EnterInitializationMode", unsafe { (self.api.enter_initialization_mode)(self.comp) })
    }
    fn exit_initialization(&mut self) -> Result<(), String> {
        status("fmi2ExitInitializationMode", unsafe { (self.api.exit_initialization_mode)(self.comp) })
    }
    fn set_real(&mut self, vr: &[u32], values: &[f64]) -> Result<(), String> {
        if vr.is_empty() {
            return Ok(());
        }
        status("fmi2SetReal", unsafe { (self.api.set_real)(self.comp, vr.as_ptr(), vr.len(), values.as_ptr()) })
    }
    fn get_real(&mut self, vr: &[u32]) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; vr.len()];
        if vr.is_empty() {
            return Ok(out);
        }
        status("fmi2GetReal", unsafe { (self.api.get_real)(self.comp, vr.as_ptr(), vr.len(), out.as_mut_ptr()) })?;
        Ok(out)
    }
    fn set_integer(&mut self, vr: &[u32], values: &[i32]) -> Result<(), String> {
        let v: Vec<c_int> = values.iter().map(|x| *x as c_int).collect();
        status("fmi2SetInteger", unsafe { (self.api.set_integer)(self.comp, vr.as_ptr(), vr.len(), v.as_ptr()) })
    }
    fn set_boolean(&mut self, vr: &[u32], values: &[bool]) -> Result<(), String> {
        let v: Vec<c_int> = values.iter().map(|x| *x as c_int).collect();
        status("fmi2SetBoolean", unsafe { (self.api.set_boolean)(self.comp, vr.as_ptr(), vr.len(), v.as_ptr()) })
    }
    fn set_string(&mut self, vr: &[u32], values: &[String]) -> Result<(), String> {
        let owned = c_strings(values)?;
        let ptrs: Vec<*const c_char> = owned.iter().map(|c| c.as_ptr()).collect();
        status("fmi2SetString", unsafe { (self.api.set_string)(self.comp, vr.as_ptr(), vr.len(), ptrs.as_ptr()) })
    }
    fn get_string(&mut self, vr: &[u32]) -> Result<Vec<String>, String> {
        let mut ptrs: Vec<*const c_char> = vec![std::ptr::null(); vr.len()];
        status("fmi2GetString", unsafe { (self.api.get_string)(self.comp, vr.as_ptr(), vr.len(), ptrs.as_mut_ptr()) })?;
        Ok(ptrs
            .iter()
            .map(
                |p| {
                    if p.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(*p) }.to_string_lossy().to_string()
                    }
                },
            )
            .collect())
    }
    fn do_step(&mut self, t: f64, h: f64) -> Result<(), String> {
        status("fmi2DoStep", unsafe { (self.api.do_step)(self.comp, t, h, 1) })
    }
    fn terminate(&mut self) -> Result<(), String> {
        self.terminated = true;
        status("fmi2Terminate", unsafe { (self.api.terminate)(self.comp) })
    }
}

// ------------------------------------------------------------------------------------------------------------
// FMI 3.0
// ------------------------------------------------------------------------------------------------------------

/// `fmi3LogMessageCallback`.
pub type Fmi3LogMessage = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *const c_char);

/// The `fmi3*` functions of a Co-Simulation FMU.
#[derive(Clone, Copy)]
pub struct Fmi3Api {
    pub instantiate_co_simulation: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *const c_char,
        bool,
        bool,
        bool,
        bool,
        *const u32,
        usize,
        *mut c_void,
        Option<Fmi3LogMessage>,
        Option<unsafe extern "C" fn()>,
    ) -> *mut c_void,
    pub free_instance: unsafe extern "C" fn(*mut c_void),
    pub enter_initialization_mode: unsafe extern "C" fn(*mut c_void, bool, f64, f64, bool, f64) -> c_int,
    pub exit_initialization_mode: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub terminate: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub set_float64: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const f64, usize) -> c_int,
    pub get_float64: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut f64, usize) -> c_int,
    pub set_int32: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const i32, usize) -> c_int,
    pub set_boolean: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const bool, usize) -> c_int,
    pub set_string: unsafe extern "C" fn(*mut c_void, *const u32, usize, *const *const c_char, usize) -> c_int,
    pub get_string: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut *const c_char, usize) -> c_int,
    pub do_step: unsafe extern "C" fn(*mut c_void, f64, f64, bool, *mut bool, *mut bool, *mut bool, *mut f64) -> c_int,
}

impl Fmi3Api {
    /// Resolves the Co-Simulation functions in `lib`.
    pub fn load(lib: &libloading::Library) -> Result<Fmi3Api, String> {
        Ok(Fmi3Api {
            instantiate_co_simulation: symbol(lib, "fmi3InstantiateCoSimulation")?,
            free_instance: symbol(lib, "fmi3FreeInstance")?,
            enter_initialization_mode: symbol(lib, "fmi3EnterInitializationMode")?,
            exit_initialization_mode: symbol(lib, "fmi3ExitInitializationMode")?,
            terminate: symbol(lib, "fmi3Terminate")?,
            set_float64: symbol(lib, "fmi3SetFloat64")?,
            get_float64: symbol(lib, "fmi3GetFloat64")?,
            set_int32: symbol(lib, "fmi3SetInt32")?,
            set_boolean: symbol(lib, "fmi3SetBoolean")?,
            set_string: symbol(lib, "fmi3SetString")?,
            get_string: symbol(lib, "fmi3GetString")?,
            do_step: symbol(lib, "fmi3DoStep")?,
        })
    }
}

/// A running FMI 3.0 Co-Simulation instance.
pub struct Fmi3Slave {
    api: Fmi3Api,
    inst: *mut c_void,
    start: f64,
    stop: Option<f64>,
    tol: Option<f64>,
    terminated: bool,
    _lib: Option<libloading::Library>,
}

unsafe impl Send for Fmi3Slave {}

impl Fmi3Slave {
    /// Instantiates a Co-Simulation instance through `api`. `resource_path` is the FMU's `resources` folder.
    pub fn new(
        api: Fmi3Api,
        lib: Option<libloading::Library>,
        instance_name: &str,
        token: &str,
        resource_path: &str,
    ) -> Result<Fmi3Slave, String> {
        let c_name = CString::new(instance_name).map_err(|_| "instance name contains a NUL byte".to_string())?;
        let c_tok = CString::new(token).map_err(|_| "instantiation token contains a NUL byte".to_string())?;
        let mut res = resource_path.replace('\\', "/");
        if !res.ends_with('/') {
            res.push('/');
        }
        let c_res = CString::new(res).map_err(|_| "resource path contains a NUL byte".to_string())?;
        let inst = unsafe {
            (api.instantiate_co_simulation)(
                c_name.as_ptr(),
                c_tok.as_ptr(),
                c_res.as_ptr(),
                false,
                false,
                false,
                false,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                Some(log3),
                None,
            )
        };
        if inst.is_null() {
            return Err("fmi3InstantiateCoSimulation failed (set OMP_FMU_LOG=1 to see the messages of the FMU)".into());
        }
        Ok(Fmi3Slave { api, inst, start: 0.0, stop: None, tol: None, terminated: false, _lib: lib })
    }
}

unsafe extern "C" fn log3(_env: *mut c_void, status: c_int, category: *const c_char, message: *const c_char) {
    if std::env::var_os("OMP_FMU_LOG").is_none() {
        return;
    }
    let s = |p: *const c_char| {
        if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string() }
    };
    eprintln!("[fmu] status {status} {}: {}", s(category), s(message));
}

impl Drop for Fmi3Slave {
    fn drop(&mut self) {
        if !self.inst.is_null() {
            if !self.terminated {
                unsafe { (self.api.terminate)(self.inst) };
            }
            unsafe { (self.api.free_instance)(self.inst) };
            self.inst = std::ptr::null_mut();
        }
    }
}

impl FmuSlave for Fmi3Slave {
    fn setup_experiment(&mut self, start: f64, stop: Option<f64>, tolerance: Option<f64>) -> Result<(), String> {
        self.start = start;
        self.stop = stop;
        self.tol = tolerance;
        Ok(())
    }
    fn enter_initialization(&mut self) -> Result<(), String> {
        let s = unsafe {
            (self.api.enter_initialization_mode)(
                self.inst,
                self.tol.is_some(),
                self.tol.unwrap_or(0.0),
                self.start,
                self.stop.is_some(),
                self.stop.unwrap_or(0.0),
            )
        };
        status("fmi3EnterInitializationMode", s)
    }
    fn exit_initialization(&mut self) -> Result<(), String> {
        status("fmi3ExitInitializationMode", unsafe { (self.api.exit_initialization_mode)(self.inst) })
    }
    fn set_real(&mut self, vr: &[u32], values: &[f64]) -> Result<(), String> {
        if vr.is_empty() {
            return Ok(());
        }
        status("fmi3SetFloat64", unsafe {
            (self.api.set_float64)(self.inst, vr.as_ptr(), vr.len(), values.as_ptr(), values.len())
        })
    }
    fn get_real(&mut self, vr: &[u32]) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; vr.len()];
        if vr.is_empty() {
            return Ok(out);
        }
        status("fmi3GetFloat64", unsafe {
            (self.api.get_float64)(self.inst, vr.as_ptr(), vr.len(), out.as_mut_ptr(), out.len())
        })?;
        Ok(out)
    }
    fn set_integer(&mut self, vr: &[u32], values: &[i32]) -> Result<(), String> {
        status("fmi3SetInt32", unsafe {
            (self.api.set_int32)(self.inst, vr.as_ptr(), vr.len(), values.as_ptr(), values.len())
        })
    }
    fn set_boolean(&mut self, vr: &[u32], values: &[bool]) -> Result<(), String> {
        status("fmi3SetBoolean", unsafe {
            (self.api.set_boolean)(self.inst, vr.as_ptr(), vr.len(), values.as_ptr(), values.len())
        })
    }
    fn set_string(&mut self, vr: &[u32], values: &[String]) -> Result<(), String> {
        let owned = c_strings(values)?;
        let ptrs: Vec<*const c_char> = owned.iter().map(|c| c.as_ptr()).collect();
        status("fmi3SetString", unsafe {
            (self.api.set_string)(self.inst, vr.as_ptr(), vr.len(), ptrs.as_ptr(), ptrs.len())
        })
    }
    fn get_string(&mut self, vr: &[u32]) -> Result<Vec<String>, String> {
        let mut ptrs: Vec<*const c_char> = vec![std::ptr::null(); vr.len()];
        status("fmi3GetString", unsafe {
            (self.api.get_string)(self.inst, vr.as_ptr(), vr.len(), ptrs.as_mut_ptr(), ptrs.len())
        })?;
        Ok(ptrs
            .iter()
            .map(
                |p| {
                    if p.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(*p) }.to_string_lossy().to_string()
                    }
                },
            )
            .collect())
    }
    fn do_step(&mut self, t: f64, h: f64) -> Result<(), String> {
        let (mut event, mut terminate, mut early, mut last) = (false, false, false, 0.0f64);
        let s = unsafe { (self.api.do_step)(self.inst, t, h, true, &mut event, &mut terminate, &mut early, &mut last) };
        status("fmi3DoStep", s)?;
        if terminate {
            return Err("fmi3DoStep: the FMU asked to terminate the simulation".into());
        }
        if early {
            return Err(format!("fmi3DoStep: the FMU returned early at t = {last} (early return is not supported)"));
        }
        Ok(())
    }
    fn terminate(&mut self) -> Result<(), String> {
        self.terminated = true;
        status("fmi3Terminate", unsafe { (self.api.terminate)(self.inst) })
    }
}

// ------------------------------------------------------------------------------------------------------------
// built-in test FMU
// ------------------------------------------------------------------------------------------------------------

/// Name of the built-in FMU (see the module documentation).
pub const BUILTIN_LAG: &str = "builtin:lag1";

struct BuiltinLag {
    u: f64,
    y: f64,
    tau: f64,
    k: f64,
    passthrough: bool,
}

const BUILTIN_VR_U: u32 = 0;
const BUILTIN_VR_Y: u32 = 1;
const BUILTIN_VR_TAU: u32 = 2;
const BUILTIN_VR_K: u32 = 3;
const BUILTIN_VR_MODE: u32 = 4;

fn builtin_description() -> ModelDescription {
    let var =
        |name: &str, vr: u32, causality: &str, variability: &str, ty: FmuVarType, start: Option<&str>, unit: &str| {
            FmuVariable {
                name: name.into(),
                vr,
                causality: causality.into(),
                variability: variability.into(),
                ty,
                start: start.map(|s| s.to_string()),
                unit: unit.into(),
                description: String::new(),
            }
        };
    ModelDescription {
        version: FmiVersion::V2,
        model_name: "OpenMultiPhysics built-in first-order lag".into(),
        guid: "builtin-lag1".into(),
        cs_identifier: Some("builtin_lag1".into()),
        start_time: 0.0,
        stop_time: None,
        step_size: None,
        tolerance: None,
        variables: vec![
            var("u", BUILTIN_VR_U, "input", "continuous", FmuVarType::Real, Some("0"), ""),
            var("y", BUILTIN_VR_Y, "output", "continuous", FmuVarType::Real, None, ""),
            var("tau", BUILTIN_VR_TAU, "parameter", "fixed", FmuVarType::Real, Some("1"), "s"),
            var("k", BUILTIN_VR_K, "parameter", "fixed", FmuVarType::Real, Some("1"), ""),
            var("mode", BUILTIN_VR_MODE, "parameter", "fixed", FmuVarType::String, Some("lag"), ""),
        ],
    }
}

impl FmuSlave for BuiltinLag {
    fn setup_experiment(&mut self, _start: f64, _stop: Option<f64>, _tolerance: Option<f64>) -> Result<(), String> {
        Ok(())
    }
    fn enter_initialization(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn exit_initialization(&mut self) -> Result<(), String> {
        if self.tau < 0.0 {
            return Err("builtin:lag1: tau must not be negative".into());
        }
        self.y = if self.passthrough { self.k * self.u } else { 0.0 };
        Ok(())
    }
    fn set_real(&mut self, vr: &[u32], values: &[f64]) -> Result<(), String> {
        for (r, v) in vr.iter().zip(values) {
            match *r {
                BUILTIN_VR_U => self.u = *v,
                BUILTIN_VR_TAU => self.tau = *v,
                BUILTIN_VR_K => self.k = *v,
                other => return Err(format!("builtin:lag1: no settable Real variable {other}")),
            }
        }
        Ok(())
    }
    fn get_real(&mut self, vr: &[u32]) -> Result<Vec<f64>, String> {
        vr.iter()
            .map(|r| match *r {
                BUILTIN_VR_U => Ok(self.u),
                BUILTIN_VR_Y => Ok(self.y),
                BUILTIN_VR_TAU => Ok(self.tau),
                BUILTIN_VR_K => Ok(self.k),
                other => Err(format!("builtin:lag1: no Real variable {other}")),
            })
            .collect()
    }
    fn set_integer(&mut self, _vr: &[u32], _values: &[i32]) -> Result<(), String> {
        Err("builtin:lag1 has no Integer variables".into())
    }
    fn set_boolean(&mut self, _vr: &[u32], _values: &[bool]) -> Result<(), String> {
        Err("builtin:lag1 has no Boolean variables".into())
    }
    fn set_string(&mut self, vr: &[u32], values: &[String]) -> Result<(), String> {
        for (r, v) in vr.iter().zip(values) {
            if *r != BUILTIN_VR_MODE {
                return Err(format!("builtin:lag1: no String variable {r}"));
            }
            match v.as_str() {
                "lag" => self.passthrough = false,
                "passthrough" => self.passthrough = true,
                other => return Err(format!("builtin:lag1: mode '{other}' is not 'lag' or 'passthrough'")),
            }
        }
        Ok(())
    }
    fn get_string(&mut self, vr: &[u32]) -> Result<Vec<String>, String> {
        vr.iter()
            .map(|r| {
                if *r == BUILTIN_VR_MODE {
                    Ok(if self.passthrough { "passthrough" } else { "lag" }.to_string())
                } else {
                    Err(format!("builtin:lag1: no String variable {r}"))
                }
            })
            .collect()
    }
    fn do_step(&mut self, _t: f64, h: f64) -> Result<(), String> {
        if self.passthrough || self.tau <= 0.0 {
            self.y = self.k * self.u;
        } else {
            self.y += (self.k * self.u - self.y) * (1.0 - (-h / self.tau).exp());
        }
        Ok(())
    }
    fn terminate(&mut self) -> Result<(), String> {
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------------------
// package
// ------------------------------------------------------------------------------------------------------------

static UNPACK_SEQ: AtomicU64 = AtomicU64::new(0);

/// An FMU unpacked on disk. A folder created by [`FmuPackage::open`] for an archive is removed again when this is dropped.
pub struct FmuPackage {
    pub dir: PathBuf,
    pub md: ModelDescription,
    owned: bool,
}

impl Drop for FmuPackage {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

fn safe_relative(name: &str) -> Option<PathBuf> {
    if name.is_empty() || name.starts_with('/') || name.starts_with('\\') || name.contains(':') {
        return None;
    }
    let mut p = PathBuf::new();
    for part in name.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => return None,
            s => p.push(s),
        }
    }
    Some(p)
}

impl FmuPackage {
    /// Opens an `.fmu` archive (unpacked into a fresh temporary folder) or an already unpacked FMU folder.
    pub fn open(path: &Path) -> Result<FmuPackage, String> {
        if path.is_dir() {
            let xml = std::fs::read_to_string(path.join("modelDescription.xml"))
                .map_err(|e| format!("{}: {e}", path.join("modelDescription.xml").display()))?;
            return Ok(FmuPackage { dir: path.to_path_buf(), md: ModelDescription::parse(&xml)?, owned: false });
        }
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read FMU {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Unpacks the archive `bytes` into a fresh temporary folder.
    pub fn from_bytes(bytes: &[u8]) -> Result<FmuPackage, String> {
        let entries = zipio::read_zip(bytes)?;
        let dir = std::env::temp_dir().join(format!(
            "omp_fmu_{}_{}_{:08x}",
            std::process::id(),
            UNPACK_SEQ.fetch_add(1, Ordering::Relaxed),
            zipio::crc32(bytes)
        ));
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let r = (|| -> Result<ModelDescription, String> {
            for e in &entries {
                if e.name.ends_with('/') {
                    continue;
                }
                let rel = safe_relative(&e.name).ok_or_else(|| format!("the FMU holds an unsafe path '{}'", e.name))?;
                let target = dir.join(rel);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
                }
                std::fs::write(&target, &e.data).map_err(|e| format!("cannot write {}: {e}", target.display()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if e.mode & 0o111 != 0 || e.name.starts_with("binaries/") {
                        let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755));
                    }
                }
            }
            let xml = std::fs::read_to_string(dir.join("modelDescription.xml"))
                .map_err(|_| "the archive has no modelDescription.xml (it is not an FMU)".to_string())?;
            ModelDescription::parse(&xml)
        })();
        match r {
            Ok(md) => Ok(FmuPackage { dir, md, owned: true }),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                Err(e)
            }
        }
    }

    /// The shared library for this platform.
    pub fn binary_path(&self) -> Result<PathBuf, String> {
        let id = self.md.cs_identifier.as_deref().ok_or(
            "the FMU has no Co-Simulation interface (Model Exchange only FMUs are not supported by this block)",
        )?;
        let platform = platform_dir(self.md.version);
        let p = self.dir.join("binaries").join(platform).join(format!("{id}.{}", lib_ext()));
        if p.is_file() {
            Ok(p)
        } else {
            Err(format!(
                "the FMU has no binary for this platform ({}): expected binaries/{platform}/{id}.{}",
                std::env::consts::OS,
                lib_ext()
            ))
        }
    }

    pub fn resources_dir(&self) -> PathBuf {
        self.dir.join("resources")
    }
}

// ------------------------------------------------------------------------------------------------------------
// loaded FMU
// ------------------------------------------------------------------------------------------------------------

/// A loaded, instantiated Co-Simulation FMU with its variables addressed by name.
pub struct FmuUnit {
    pub md: ModelDescription,
    slave: Box<dyn FmuSlave>,
    // dropped after the slave (declaration order): the unpacked folder is removed once the library is closed
    _pkg: Option<FmuPackage>,
    in_init: bool,
    initialized: bool,
}

impl FmuUnit {
    /// Loads and instantiates `spec`: the path of an `.fmu` file or an unpacked FMU folder, or `builtin:lag1`.
    pub fn load(spec: &str, instance_name: &str) -> Result<FmuUnit, String> {
        let spec = spec.trim();
        if spec.eq_ignore_ascii_case(BUILTIN_LAG) {
            return Ok(FmuUnit {
                md: builtin_description(),
                slave: Box::new(BuiltinLag { u: 0.0, y: 0.0, tau: 1.0, k: 1.0, passthrough: false }),
                _pkg: None,
                in_init: false,
                initialized: false,
            });
        }
        if spec.starts_with("builtin:") {
            return Err(format!("unknown built-in FMU '{spec}' (available: {BUILTIN_LAG})"));
        }
        let pkg = FmuPackage::open(&resolve_fmu_path(spec)?)?;
        Self::from_package(pkg, instance_name)
    }

    /// Instantiates the Co-Simulation interface of an unpacked FMU.
    pub fn from_package(pkg: FmuPackage, instance_name: &str) -> Result<FmuUnit, String> {
        let bin = pkg.binary_path()?;
        // SAFETY: loading an FMU shared library runs its initializers; required by the FMI specification.
        let lib = unsafe { open_shared_library(&bin) }
            .map_err(|e| format!("cannot load the FMU library {}: {e}", bin.display()))?;
        let md = pkg.md.clone();
        let slave: Box<dyn FmuSlave> = match md.version {
            FmiVersion::V2 => {
                let api = Fmi2Api::load(&lib)?;
                Box::new(Fmi2Slave::new(
                    api,
                    Some(lib),
                    instance_name,
                    &md.guid,
                    &path_to_file_uri(&pkg.resources_dir()),
                )?)
            }
            FmiVersion::V3 => {
                let api = Fmi3Api::load(&lib)?;
                Box::new(Fmi3Slave::new(
                    api,
                    Some(lib),
                    instance_name,
                    &md.guid,
                    &pkg.resources_dir().to_string_lossy(),
                )?)
            }
        };
        Ok(FmuUnit { md, slave, _pkg: Some(pkg), in_init: false, initialized: false })
    }

    /// Wraps an instance created elsewhere (for example through a hand-filled [`Fmi2Api`]).
    pub fn from_slave(md: ModelDescription, slave: Box<dyn FmuSlave>) -> FmuUnit {
        FmuUnit { md, slave, _pkg: None, in_init: false, initialized: false }
    }

    /// The variable called `name`, or an error naming some of the variables.
    pub fn variable(&self, name: &str) -> Result<&FmuVariable, String> {
        self.md.variable(name).ok_or_else(|| {
            let some: Vec<&str> = self.md.variables.iter().take(12).map(|v| v.name.as_str()).collect();
            format!(
                "the FMU '{}' has no variable '{}'; it has: {}{}",
                self.md.model_name,
                name.trim(),
                some.join(", "),
                if self.md.variables.len() > 12 { ", ..." } else { "" }
            )
        })
    }

    /// A Real variable by name (any causality but `local` is accepted).
    pub fn real_vr(&self, name: &str) -> Result<u32, String> {
        let v = self.variable(name)?;
        if v.ty != FmuVarType::Real {
            return Err(format!("FMU variable '{}' is not a Real", v.name));
        }
        Ok(v.vr)
    }

    /// Experiment setup and entering the initialization mode. Parameters and inputs may be set from now until [`FmuUnit::exit_initialization`].
    pub fn begin(&mut self, start: f64, stop: Option<f64>, tolerance: Option<f64>) -> Result<(), String> {
        if self.in_init || self.initialized {
            return Ok(());
        }
        self.slave.setup_experiment(start, stop, tolerance)?;
        self.slave.enter_initialization()?;
        self.in_init = true;
        Ok(())
    }

    pub fn exit_initialization(&mut self) -> Result<(), String> {
        if !self.in_init {
            return Err("the FMU is not in the initialization mode".into());
        }
        self.slave.exit_initialization()?;
        self.in_init = false;
        self.initialized = true;
        Ok(())
    }

    /// Sets start values from `"name=value; name=value"` (the type of each variable decides how its value is read; strings may be quoted).
    pub fn set_start_values(&mut self, assignments: &str) -> Result<(), String> {
        for part in assignments.split([';', '\n']) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (name, value) =
                part.split_once('=').ok_or_else(|| format!("start value '{part}' is not 'name=value'"))?;
            self.set_named(name.trim(), value.trim())?;
        }
        Ok(())
    }

    /// Sets one variable from text according to its type.
    pub fn set_named(&mut self, name: &str, value: &str) -> Result<(), String> {
        let (vr, ty, vname) = {
            let v = self.variable(name)?;
            (v.vr, v.ty, v.name.clone())
        };
        let unq = value.trim().trim_matches(|c| c == '"' || c == '\'');
        match ty {
            FmuVarType::Real => {
                let x: f64 = unq.parse().map_err(|_| format!("'{vname}': '{unq}' is not a number"))?;
                self.slave.set_real(&[vr], &[x])
            }
            FmuVarType::Integer => {
                let x: i32 = unq.parse().map_err(|_| format!("'{vname}': '{unq}' is not an integer"))?;
                self.slave.set_integer(&[vr], &[x])
            }
            FmuVarType::Boolean => {
                let x = match unq.to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => return Err(format!("'{vname}': '{unq}' is not true or false")),
                };
                self.slave.set_boolean(&[vr], &[x])
            }
            FmuVarType::String => self.slave.set_string(&[vr], &[unq.to_string()]),
            FmuVarType::Other => Err(format!("FMU variable '{vname}' has a type this loader cannot set")),
        }
    }

    pub fn set_reals(&mut self, vr: &[u32], values: &[f64]) -> Result<(), String> {
        self.slave.set_real(vr, values)
    }
    pub fn get_reals(&mut self, vr: &[u32]) -> Result<Vec<f64>, String> {
        self.slave.get_real(vr)
    }
    pub fn get_strings(&mut self, vr: &[u32]) -> Result<Vec<String>, String> {
        self.slave.get_string(vr)
    }
    pub fn do_step(&mut self, t: f64, h: f64) -> Result<(), String> {
        if !self.initialized {
            return Err("the FMU is not initialized".into());
        }
        self.slave.do_step(t, h)
    }
    pub fn terminate(&mut self) -> Result<(), String> {
        self.slave.terminate()
    }
}

/// An FMU file path as given in a model: as is, else relative to `OMP_FMU_DIR`.
pub fn resolve_fmu_path(spec: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(spec.trim());
    if p.exists() {
        return Ok(p);
    }
    if let Ok(dir) = std::env::var("OMP_FMU_DIR") {
        let q = Path::new(&dir).join(spec.trim());
        if q.exists() {
            return Ok(q);
        }
    }
    Err(format!(
        "FMU file '{}' not found (a relative path is looked up in the working folder and in OMP_FMU_DIR)",
        spec.trim()
    ))
}

// ------------------------------------------------------------------------------------------------------------
// ctl_fmu block
// ------------------------------------------------------------------------------------------------------------

/// Most inputs and outputs of a `ctl_fmu` block.
pub const FMU_BLOCK_PORTS: usize = 6;

/// Splits `"a; b; c"` into names (`;` or newlines separate, empty entries are dropped).
pub fn split_names(text: &str) -> Vec<String> {
    text.split([';', '\n']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

struct BlockState {
    unit: FmuUnit,
    in_vrs: Vec<u32>,
    out_vrs: Vec<u32>,
    t: f64,
    acc: f64,
    step: f64,
    started: bool,
    y: Vec<f64>,
    error: Option<String>,
    stop: Option<f64>,
    tol: Option<f64>,
    start_time: f64,
}

/// The FMU of a `ctl_fmu` block (cloning shares the instance).
#[derive(Clone)]
pub struct FmuBlock {
    inner: Arc<Mutex<BlockState>>,
    pub in_names: Vec<String>,
    pub out_names: Vec<String>,
    pub out_units: Vec<String>,
}

impl std::fmt::Debug for FmuBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FmuBlock").field("inputs", &self.in_names).field("outputs", &self.out_names).finish()
    }
}

impl FmuBlock {
    /// Loads the FMU `fmu` and connects the named variables: `in_vars` (up to [`FMU_BLOCK_PORTS`] Real variables, set
    /// from the wired inputs `in1..`), `out_vars` (Real variables, read to the outputs `out1..`), `start_values`
    /// (`"name=value; ..."` applied before the initialization mode is left), the communication `step` [s] (0: every study
    /// step) and the relative tolerance `tol` (0: none).
    pub fn new(
        fmu: &str,
        instance: &str,
        in_vars: &str,
        out_vars: &str,
        start_values: &str,
        step: f64,
        tol: f64,
    ) -> Result<FmuBlock, String> {
        let in_names = split_names(in_vars);
        let out_names = split_names(out_vars);
        if in_names.len() > FMU_BLOCK_PORTS || out_names.len() > FMU_BLOCK_PORTS {
            return Err(format!("a ctl_fmu block has at most {FMU_BLOCK_PORTS} inputs and {FMU_BLOCK_PORTS} outputs"));
        }
        let mut unit = FmuUnit::load(fmu, instance)?;
        let in_vrs: Vec<u32> = in_names.iter().map(|n| unit.real_vr(n)).collect::<Result<_, _>>()?;
        let out_vrs: Vec<u32> = out_names.iter().map(|n| unit.real_vr(n)).collect::<Result<_, _>>()?;
        let out_units: Vec<String> =
            out_names.iter().map(|n| unit.variable(n).map(|v| v.unit.clone()).unwrap_or_default()).collect();
        let (start_time, stop, tolerance) =
            (unit.md.start_time, unit.md.stop_time, if tol > 0.0 { Some(tol) } else { unit.md.tolerance });
        unit.begin(start_time, stop, tolerance)?;
        unit.set_start_values(start_values)?;
        let n_out = out_vrs.len();
        Ok(FmuBlock {
            inner: Arc::new(Mutex::new(BlockState {
                unit,
                in_vrs,
                out_vrs,
                t: start_time,
                acc: 0.0,
                step: step.max(0.0),
                started: false,
                y: vec![0.0; n_out],
                error: None,
                stop,
                tol: tolerance,
                start_time,
            })),
            in_names,
            out_names,
            out_units,
        })
    }

    /// Takes one sample: `u` are the input values of this instant, `dt` the time since the previous sample (0 at the
    /// first). Returns the outputs (held between communication points).
    pub fn step(&self, dt: f64, u: &[f64]) -> Vec<f64> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *g;
        if s.error.is_none()
            && let Err(e) = Self::advance(s, dt, u)
        {
            s.error = Some(e);
        }
        s.y.clone()
    }

    fn advance(s: &mut BlockState, dt: f64, u: &[f64]) -> Result<(), String> {
        let n_in = s.in_vrs.len();
        let mut uu: Vec<f64> = (0..n_in).map(|k| u.get(k).copied().unwrap_or(0.0)).collect();
        for v in uu.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        if !s.started {
            s.unit.set_reals(&s.in_vrs, &uu)?;
            s.unit.exit_initialization()?;
            s.started = true;
            s.y = s.unit.get_reals(&s.out_vrs)?;
            return Ok(());
        }
        if dt <= 0.0 {
            return Ok(());
        }
        s.acc += dt;
        let due = if s.step > 0.0 { s.acc + 1e-9 * s.step.max(dt) >= s.step } else { true };
        if due {
            s.unit.set_reals(&s.in_vrs, &uu)?;
            let h = s.acc;
            s.unit.do_step(s.t, h)?;
            s.t += h;
            s.acc = 0.0;
            s.y = s.unit.get_reals(&s.out_vrs)?;
        }
        Ok(())
    }

    /// The first error of the FMU since the last call (the block then holds its outputs).
    pub fn take_error(&self) -> Option<String> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.error.take()
    }

    /// Start time, stop time and tolerance the FMU was set up with.
    pub fn experiment(&self) -> (f64, Option<f64>, Option<f64>) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.start_time, g.stop, g.tol)
    }
}
