//! The shared library of an exported OpenMultiPhysics FMU: the FMI 2.0 and FMI 3.0 Co-Simulation C API.
//!
//! `omp export-fmu` (`omp::fmu_export`) packs this library, the model (`resources/model.json`) and the interface
//! (`resources/omp_fmu.json`) into a `.fmu`. An importing tool calls the functions below; they are a thin shim over
//! [`omp::fmu_export::FmuRuntime`], which assembles the model on leaving the initialization mode and steps it with the
//! machinery of the real-time mode (`omp::cosim::CoSim`). One library serves both FMI versions: a tool uses the `fmi2*`
//! or the `fmi3*` symbols according to the `fmiVersion` of `modelDescription.xml`.
//!
//! Supported: Co-Simulation with a variable communication step that is a multiple of the model's study step, Real /
//! `Float64` inputs, outputs and parameters, String parameters. Not supported (the functions return `Error`): FMU state
//! get / set / serialization, directional derivatives, input and output derivatives, asynchronous `doStep`, Model
//! Exchange and Scheduled Execution, all other variable types.
//!
//! Every entry point catches panics (a panic must not unwind into the importing tool) and reports them as `Fatal`.

#[cfg(windows)]
mod winload;

use omp_core::fmu_export::FmuRuntime;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

const OK: c_int = 0;
const WARNING: c_int = 1;
const DISCARD: c_int = 2;
const ERROR: c_int = 3;
const FATAL: c_int = 4;

type Logger2 = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *const c_char, *const c_char, ...);
type Logger3 = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, *const c_char);

/// `fmi2CallbackFunctions` (only the logger and the environment are used: memory is managed by Rust).
#[allow(dead_code)]
#[repr(C)]
pub struct Fmi2Callbacks {
    logger: Option<Logger2>,
    allocate_memory: Option<unsafe extern "C" fn(usize, usize) -> *mut c_void>,
    free_memory: Option<unsafe extern "C" fn(*mut c_void)>,
    step_finished: Option<unsafe extern "C" fn(*mut c_void, c_int)>,
    component_environment: *mut c_void,
}

enum Log {
    None,
    V2 { logger: Logger2, env: *mut c_void },
    V3 { logger: Logger3, env: *mut c_void },
}

struct Instance {
    rt: FmuRuntime,
    name: CString,
    log: Log,
    logging_on: bool,
    /// strings handed out by `GetString` stay valid until the next call
    strings: Vec<CString>,
}

impl Instance {
    fn log(&self, status: c_int, category: &str, msg: &str) {
        if !self.logging_on && status < ERROR {
            return;
        }
        let cat = CString::new(category).unwrap_or_default();
        let m = CString::new(msg.replace('\0', " ")).unwrap_or_default();
        match &self.log {
            Log::None => {}
            Log::V2 { logger, env } => unsafe {
                // the message goes through a "%s" format: it may contain '%'
                logger(*env, self.name.as_ptr(), status, cat.as_ptr(), c"%s".as_ptr(), m.as_ptr());
            },
            Log::V3 { logger, env } => unsafe {
                logger(*env, status, cat.as_ptr(), m.as_ptr());
            },
        }
    }
}

/// The directory with `model.json` and `omp_fmu.json` for a resource location given as path (a `resources` folder, or the FMU root).
fn resource_dir(p: &Path) -> PathBuf {
    if p.join("omp_fmu.json").is_file() { p.to_path_buf() } else { p.join("resources") }
}

/// Parses an FMI `fmuResourceLocation` URI or plain filesystem path, handling `file:///`
/// (case-insensitive scheme), `file://localhost/...`, percent-encoding, and Windows drive paths
/// (`file:///C:/...`, `file:///c%3A/...`, `file://C:/...`).
fn parse_resource_location(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let normalized = if let Some(prefix) = trimmed.get(..7)
        && prefix.eq_ignore_ascii_case("file://")
    {
        let rest = &trimmed[7..];
        let rest = rest.split(['?', '#']).next().unwrap_or(rest);
        format!("file://{rest}")
    } else {
        trimmed.to_string()
    };
    omp_core::fmu_import::file_uri_to_path(&normalized)
}

fn env_unset_or_missing_dir(key: &str) -> bool {
    match std::env::var_os(key) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !Path::new(&v).is_dir(),
    }
}

/// Resolves bundled `resources/{cantera,vehicle,bin}` relative to the unpacked FMU resources
/// directory and installs fallback `OMP_CANTERA_DATA`, `OMP_CHRONO_DATA`, and `OMP_GPU_DIR`
/// environment variables when each variable is unset, empty, or points to a missing directory.
fn configure_fmu_resource_env(res_dir: &Path) {
    use std::sync::Mutex;
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let cantera_dir = res_dir.join("cantera");
    if cantera_dir.is_dir() && env_unset_or_missing_dir("OMP_CANTERA_DATA") {
        // SAFETY: Serialized by `ENV_LOCK` during FMU instantiation before launching solvers.
        unsafe { std::env::set_var("OMP_CANTERA_DATA", &cantera_dir) };
    }

    // `omp_core::chrono::data_dir()` expects the parent directory containing `vehicle/`.
    if res_dir.join("vehicle").is_dir() && env_unset_or_missing_dir("OMP_CHRONO_DATA") {
        // SAFETY: Serialized by `ENV_LOCK` during FMU instantiation before launching solvers.
        unsafe { std::env::set_var("OMP_CHRONO_DATA", res_dir) };
    }

    let bin_dir = res_dir.join("bin");
    let gpu_exe = if cfg!(windows) { "omp-gpu.exe" } else { "omp-gpu" };
    if bin_dir.is_dir() && bin_dir.join(gpu_exe).is_file() && env_unset_or_missing_dir("OMP_GPU_DIR") {
        // SAFETY: Serialized by `ENV_LOCK` during FMU instantiation before launching solvers.
        unsafe { std::env::set_var("OMP_GPU_DIR", &bin_dir) };
    }
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string() }
}

fn create(resources: &Path, name: &str, log: Log, logging_on: bool) -> Result<*mut c_void, String> {
    let res_dir = resource_dir(resources);
    configure_fmu_resource_env(&res_dir);
    let rt = FmuRuntime::from_resources_dir(&res_dir)?;
    let inst = Instance { rt, name: CString::new(name).unwrap_or_default(), log, logging_on, strings: vec![] };
    Ok(Box::into_raw(Box::new(inst)) as *mut c_void)
}

/// Runs `f` on the instance `c`, mapping errors and panics to FMI status codes.
unsafe fn with_instance(c: *mut c_void, what: &str, f: impl FnOnce(&mut Instance) -> Result<(), String>) -> c_int {
    if c.is_null() {
        return ERROR;
    }
    let inst = unsafe { &mut *(c as *mut Instance) };
    match catch_unwind(AssertUnwindSafe(|| f(inst))) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => {
            inst.log(ERROR, "logStatusError", &format!("{what}: {e}"));
            ERROR
        }
        Err(_) => {
            inst.log(FATAL, "logStatusFatal", &format!("{what}: internal error (panic)"));
            FATAL
        }
    }
}

unsafe fn vrs<'a>(vr: *const u32, n: usize) -> &'a [u32] {
    if n == 0 || vr.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(vr, n) } }
}

unsafe fn free_instance(c: *mut c_void) {
    if !c.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(c as *mut Instance) })));
    }
}

fn set_reals(inst: &mut Instance, vr: &[u32], values: &[f64]) -> Result<(), String> {
    for (r, v) in vr.iter().zip(values) {
        inst.rt.set_real(*r, *v)?;
    }
    Ok(())
}

fn get_reals(inst: &mut Instance, vr: &[u32], out: &mut [f64]) -> Result<(), String> {
    for (k, r) in vr.iter().enumerate() {
        out[k] = inst.rt.get_real(*r)?;
    }
    Ok(())
}

unsafe fn set_strings(inst: &mut Instance, vr: &[u32], values: *const *const c_char) -> Result<(), String> {
    for (k, r) in vr.iter().enumerate() {
        let s = cstr(unsafe { *values.add(k) });
        inst.rt.set_string(*r, &s)?;
    }
    Ok(())
}

unsafe fn get_strings(inst: &mut Instance, vr: &[u32], out: *mut *const c_char) -> Result<(), String> {
    inst.strings.clear();
    for r in vr {
        let s = inst.rt.get_string(*r)?;
        inst.strings.push(CString::new(s.replace('\0', " ")).unwrap_or_default());
    }
    for (k, s) in inst.strings.iter().enumerate() {
        unsafe { *out.add(k) = s.as_ptr() };
    }
    Ok(())
}

fn unsupported(what: &str) -> c_int {
    let _ = what;
    ERROR
}

// ------------------------------------------------------------------------------------------------------------
// FMI 2.0
// ------------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetTypesPlatform() -> *const c_char {
    c"default".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetVersion() -> *const c_char {
    c"2.0".as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetDebugLogging(
    c: *mut c_void,
    logging_on: c_int,
    _n: usize,
    _categories: *const *const c_char,
) -> c_int {
    unsafe {
        with_instance(c, "fmi2SetDebugLogging", |i| {
            i.logging_on = logging_on != 0;
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2Instantiate(
    instance_name: *const c_char,
    fmu_type: c_int,
    _guid: *const c_char,
    resource_location: *const c_char,
    functions: *const Fmi2Callbacks,
    _visible: c_int,
    logging_on: c_int,
) -> *mut c_void {
    let (logger, env) = if functions.is_null() {
        (None, std::ptr::null_mut())
    } else {
        unsafe { ((*functions).logger, (*functions).component_environment) }
    };
    let log = match logger {
        Some(l) => Log::V2 { logger: l, env },
        None => Log::None,
    };
    let name = cstr(instance_name);
    let say = |msg: &str| {
        if let Log::V2 { logger, env } = &log {
            let n = CString::new(name.as_str()).unwrap_or_default();
            let m = CString::new(msg.replace('\0', " ")).unwrap_or_default();
            unsafe { logger(*env, n.as_ptr(), ERROR, c"logStatusError".as_ptr(), c"%s".as_ptr(), m.as_ptr()) };
        }
    };
    if fmu_type != 1 {
        say("this FMU supports Co-Simulation only");
        return std::ptr::null_mut();
    }
    let dir = parse_resource_location(&cstr(resource_location));
    match catch_unwind(AssertUnwindSafe(|| create(&dir, &name, log_clone(&log), logging_on != 0))) {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            say(&format!("cannot instantiate: {e}"));
            std::ptr::null_mut()
        }
        Err(_) => {
            say("cannot instantiate: internal error (panic)");
            std::ptr::null_mut()
        }
    }
}

fn log_clone(l: &Log) -> Log {
    match l {
        Log::None => Log::None,
        Log::V2 { logger, env } => Log::V2 { logger: *logger, env: *env },
        Log::V3 { logger, env } => Log::V3 { logger: *logger, env: *env },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2FreeInstance(c: *mut c_void) {
    unsafe { free_instance(c) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetupExperiment(
    c: *mut c_void,
    _tol_defined: c_int,
    _tol: f64,
    _start: f64,
    _stop_defined: c_int,
    _stop: f64,
) -> c_int {
    unsafe { with_instance(c, "fmi2SetupExperiment", |_| Ok(())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2EnterInitializationMode(c: *mut c_void) -> c_int {
    unsafe { with_instance(c, "fmi2EnterInitializationMode", |_| Ok(())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2ExitInitializationMode(c: *mut c_void) -> c_int {
    unsafe { with_instance(c, "fmi2ExitInitializationMode", |i| i.rt.exit_initialization()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2Terminate(c: *mut c_void) -> c_int {
    unsafe { with_instance(c, "fmi2Terminate", |_| Ok(())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2Reset(c: *mut c_void) -> c_int {
    unsafe {
        with_instance(c, "fmi2Reset", |i| {
            i.rt.reset();
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetReal(c: *mut c_void, vr: *const u32, n: usize, value: *const f64) -> c_int {
    unsafe {
        let (vr, v) =
            (vrs(vr, n), if n == 0 || value.is_null() { &[][..] } else { std::slice::from_raw_parts(value, n) });
        with_instance(c, "fmi2SetReal", |i| set_reals(i, vr, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2GetReal(c: *mut c_void, vr: *const u32, n: usize, value: *mut f64) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi2GetReal", |_| Ok(()));
        }
        let out = std::slice::from_raw_parts_mut(value, n);
        with_instance(c, "fmi2GetReal", |i| get_reals(i, vr, out))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetInteger(c: *mut c_void, _vr: *const u32, n: usize, _value: *const c_int) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi2SetInteger",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Integer variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2GetInteger(c: *mut c_void, _vr: *const u32, n: usize, _value: *mut c_int) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi2GetInteger",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Integer variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetBoolean(c: *mut c_void, _vr: *const u32, n: usize, _value: *const c_int) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi2SetBoolean",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Boolean variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2GetBoolean(c: *mut c_void, _vr: *const u32, n: usize, _value: *mut c_int) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi2GetBoolean",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Boolean variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2SetString(c: *mut c_void, vr: *const u32, n: usize, value: *const *const c_char) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi2SetString", |_| Ok(()));
        }
        with_instance(c, "fmi2SetString", |i| set_strings(i, vr, value))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2GetString(c: *mut c_void, vr: *const u32, n: usize, value: *mut *const c_char) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi2GetString", |_| Ok(()));
        }
        with_instance(c, "fmi2GetString", |i| get_strings(i, vr, value))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi2DoStep(c: *mut c_void, _t: f64, h: f64, _no_set_prior: c_int) -> c_int {
    unsafe { with_instance(c, "fmi2DoStep", |i| i.rt.do_step(h)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2CancelStep(_c: *mut c_void) -> c_int {
    unsupported("fmi2CancelStep")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetStatus(_c: *mut c_void, _kind: c_int, _value: *mut c_int) -> c_int {
    unsupported("fmi2GetStatus")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetRealStatus(_c: *mut c_void, _kind: c_int, _value: *mut f64) -> c_int {
    unsupported("fmi2GetRealStatus")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetIntegerStatus(_c: *mut c_void, _kind: c_int, _value: *mut c_int) -> c_int {
    unsupported("fmi2GetIntegerStatus")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetBooleanStatus(_c: *mut c_void, _kind: c_int, _value: *mut c_int) -> c_int {
    unsupported("fmi2GetBooleanStatus")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetStringStatus(_c: *mut c_void, _kind: c_int, _value: *mut *const c_char) -> c_int {
    unsupported("fmi2GetStringStatus")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2SetRealInputDerivatives(
    _c: *mut c_void,
    _vr: *const u32,
    _n: usize,
    _order: *const c_int,
    _value: *const f64,
) -> c_int {
    unsupported("fmi2SetRealInputDerivatives")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetRealOutputDerivatives(
    _c: *mut c_void,
    _vr: *const u32,
    _n: usize,
    _order: *const c_int,
    _value: *mut f64,
) -> c_int {
    unsupported("fmi2GetRealOutputDerivatives")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetFMUstate(_c: *mut c_void, _state: *mut *mut c_void) -> c_int {
    unsupported("fmi2GetFMUstate")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2SetFMUstate(_c: *mut c_void, _state: *mut c_void) -> c_int {
    unsupported("fmi2SetFMUstate")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2FreeFMUstate(_c: *mut c_void, _state: *mut *mut c_void) -> c_int {
    unsupported("fmi2FreeFMUstate")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2SerializedFMUstateSize(_c: *mut c_void, _state: *mut c_void, _size: *mut usize) -> c_int {
    unsupported("fmi2SerializedFMUstateSize")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2SerializeFMUstate(_c: *mut c_void, _state: *mut c_void, _data: *mut u8, _size: usize) -> c_int {
    unsupported("fmi2SerializeFMUstate")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2DeSerializeFMUstate(
    _c: *mut c_void,
    _data: *const u8,
    _size: usize,
    _state: *mut *mut c_void,
) -> c_int {
    unsupported("fmi2DeSerializeFMUstate")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi2GetDirectionalDerivative(
    _c: *mut c_void,
    _unknown: *const u32,
    _nu: usize,
    _known: *const u32,
    _nk: usize,
    _dv_known: *const f64,
    _dv_unknown: *mut f64,
) -> c_int {
    unsupported("fmi2GetDirectionalDerivative")
}

// ------------------------------------------------------------------------------------------------------------
// FMI 3.0
// ------------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn fmi3GetVersion() -> *const c_char {
    c"3.0".as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3SetDebugLogging(
    c: *mut c_void,
    logging_on: bool,
    _n: usize,
    _categories: *const *const c_char,
) -> c_int {
    unsafe {
        with_instance(c, "fmi3SetDebugLogging", |i| {
            i.logging_on = logging_on;
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3InstantiateCoSimulation(
    instance_name: *const c_char,
    _instantiation_token: *const c_char,
    resource_path: *const c_char,
    _visible: bool,
    logging_on: bool,
    _event_mode_used: bool,
    _early_return_allowed: bool,
    _required_intermediate_variables: *const u32,
    _n_required_intermediate_variables: usize,
    instance_environment: *mut c_void,
    log_message: Option<Logger3>,
    _intermediate_update: Option<unsafe extern "C" fn()>,
) -> *mut c_void {
    let log = match log_message {
        Some(l) => Log::V3 { logger: l, env: instance_environment },
        None => Log::None,
    };
    let name = cstr(instance_name);
    let say = |msg: &str| {
        if let Log::V3 { logger, env } = &log {
            let m = CString::new(msg.replace('\0', " ")).unwrap_or_default();
            unsafe { logger(*env, ERROR, c"logStatusError".as_ptr(), m.as_ptr()) };
        }
    };
    let dir = parse_resource_location(&cstr(resource_path));
    match catch_unwind(AssertUnwindSafe(|| create(&dir, &name, log_clone(&log), logging_on))) {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            say(&format!("cannot instantiate: {e}"));
            std::ptr::null_mut()
        }
        Err(_) => {
            say("cannot instantiate: internal error (panic)");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3InstantiateModelExchange() -> *mut c_void {
    // Model Exchange is not offered; the model description has no ModelExchange element
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3InstantiateScheduledExecution() -> *mut c_void {
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3FreeInstance(c: *mut c_void) {
    unsafe { free_instance(c) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3EnterInitializationMode(
    c: *mut c_void,
    _tol_defined: bool,
    _tol: f64,
    _start: f64,
    _stop_defined: bool,
    _stop: f64,
) -> c_int {
    unsafe { with_instance(c, "fmi3EnterInitializationMode", |_| Ok(())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3ExitInitializationMode(c: *mut c_void) -> c_int {
    unsafe { with_instance(c, "fmi3ExitInitializationMode", |i| i.rt.exit_initialization()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3Terminate(c: *mut c_void) -> c_int {
    unsafe { with_instance(c, "fmi3Terminate", |_| Ok(())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3Reset(c: *mut c_void) -> c_int {
    unsafe {
        with_instance(c, "fmi3Reset", |i| {
            i.rt.reset();
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3SetFloat64(
    c: *mut c_void,
    vr: *const u32,
    n: usize,
    value: *const f64,
    n_values: usize,
) -> c_int {
    unsafe {
        let (vr, v) = (
            vrs(vr, n),
            if n_values == 0 || value.is_null() { &[][..] } else { std::slice::from_raw_parts(value, n_values) },
        );
        with_instance(c, "fmi3SetFloat64", |i| {
            if v.len() < vr.len() {
                return Err("fewer values than value references".into());
            }
            set_reals(i, vr, v)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3GetFloat64(
    c: *mut c_void,
    vr: *const u32,
    n: usize,
    value: *mut f64,
    n_values: usize,
) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi3GetFloat64", |_| Ok(()));
        }
        let out = std::slice::from_raw_parts_mut(value, n_values.max(n));
        with_instance(c, "fmi3GetFloat64", |i| get_reals(i, vr, out))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3SetInt32(
    c: *mut c_void,
    _vr: *const u32,
    n: usize,
    _value: *const i32,
    _n_values: usize,
) -> c_int {
    unsafe {
        with_instance(c, "fmi3SetInt32", |_| if n == 0 { Ok(()) } else { Err("the FMU has no Int32 variables".into()) })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3GetInt32(
    c: *mut c_void,
    _vr: *const u32,
    n: usize,
    _value: *mut i32,
    _n_values: usize,
) -> c_int {
    unsafe {
        with_instance(c, "fmi3GetInt32", |_| if n == 0 { Ok(()) } else { Err("the FMU has no Int32 variables".into()) })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3SetBoolean(
    c: *mut c_void,
    _vr: *const u32,
    n: usize,
    _value: *const bool,
    _n_values: usize,
) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi3SetBoolean",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Boolean variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3GetBoolean(
    c: *mut c_void,
    _vr: *const u32,
    n: usize,
    _value: *mut bool,
    _n_values: usize,
) -> c_int {
    unsafe {
        with_instance(
            c,
            "fmi3GetBoolean",
            |_| if n == 0 { Ok(()) } else { Err("the FMU has no Boolean variables".into()) },
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3SetString(
    c: *mut c_void,
    vr: *const u32,
    n: usize,
    value: *const *const c_char,
    _n_values: usize,
) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi3SetString", |_| Ok(()));
        }
        with_instance(c, "fmi3SetString", |i| set_strings(i, vr, value))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3GetString(
    c: *mut c_void,
    vr: *const u32,
    n: usize,
    value: *mut *const c_char,
    _n_values: usize,
) -> c_int {
    unsafe {
        let vr = vrs(vr, n);
        if n == 0 || value.is_null() {
            return with_instance(c, "fmi3GetString", |_| Ok(()));
        }
        with_instance(c, "fmi3GetString", |i| get_strings(i, vr, value))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fmi3DoStep(
    c: *mut c_void,
    _t: f64,
    h: f64,
    _no_set_prior: bool,
    event_handling_needed: *mut bool,
    terminate_simulation: *mut bool,
    early_return: *mut bool,
    last_successful_time: *mut f64,
) -> c_int {
    unsafe {
        if !event_handling_needed.is_null() {
            *event_handling_needed = false;
        }
        if !terminate_simulation.is_null() {
            *terminate_simulation = false;
        }
        if !early_return.is_null() {
            *early_return = false;
        }
        let st = with_instance(c, "fmi3DoStep", |i| i.rt.do_step(h));
        if !last_successful_time.is_null() && !c.is_null() && st == OK {
            *last_successful_time = (*(c as *mut Instance)).rt.time();
        }
        st
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3EnterStepMode(_c: *mut c_void) -> c_int {
    // no event mode is used: the instance is always in step mode after initialization
    OK
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3GetFMUState(_c: *mut c_void, _state: *mut *mut c_void) -> c_int {
    unsupported("fmi3GetFMUState")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3SetFMUState(_c: *mut c_void, _state: *mut c_void) -> c_int {
    unsupported("fmi3SetFMUState")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3FreeFMUState(_c: *mut c_void, _state: *mut *mut c_void) -> c_int {
    unsupported("fmi3FreeFMUState")
}

#[unsafe(no_mangle)]
pub extern "C" fn fmi3GetOutputDerivatives(
    _c: *mut c_void,
    _vr: *const u32,
    _n: usize,
    _order: *const i32,
    _value: *mut f64,
    _n_values: usize,
) -> c_int {
    unsupported("fmi3GetOutputDerivatives")
}

// Remaining FMI 3.0 standard C API entry points (Model Exchange, Scheduled Execution, Clocks,
// additional numeric/binary types, FMU state serialization, derivatives, configuration/event modes).
// FMI 3.0 loaders (including FMPy) resolve all standard fmi3* symbols at load time via dlsym/GetProcAddress.
macro_rules! fmi3_unsupported {
    ($($name:ident),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $name(_c: *mut c_void) -> c_int {
                unsupported(stringify!($name))
            }
        )*
    };
}

fmi3_unsupported!(
    fmi3ActivateModelPartition,
    fmi3CompletedIntegratorStep,
    fmi3DeserializeFMUState,
    fmi3EnterConfigurationMode,
    fmi3EnterContinuousTimeMode,
    fmi3EnterEventMode,
    fmi3EvaluateDiscreteStates,
    fmi3ExitConfigurationMode,
    fmi3GetAdjointDerivative,
    fmi3GetBinary,
    fmi3GetClock,
    fmi3GetContinuousStateDerivatives,
    fmi3GetContinuousStates,
    fmi3GetDirectionalDerivative,
    fmi3GetEventIndicators,
    fmi3GetFloat32,
    fmi3GetInt16,
    fmi3GetInt64,
    fmi3GetInt8,
    fmi3GetIntervalDecimal,
    fmi3GetIntervalFraction,
    fmi3GetNominalsOfContinuousStates,
    fmi3GetNumberOfContinuousStates,
    fmi3GetNumberOfEventIndicators,
    fmi3GetNumberOfVariableDependencies,
    fmi3GetShiftDecimal,
    fmi3GetShiftFraction,
    fmi3GetUInt16,
    fmi3GetUInt32,
    fmi3GetUInt64,
    fmi3GetUInt8,
    fmi3GetVariableDependencies,
    fmi3SerializeFMUState,
    fmi3SerializedFMUStateSize,
    fmi3SetBinary,
    fmi3SetClock,
    fmi3SetContinuousStates,
    fmi3SetFloat32,
    fmi3SetInt16,
    fmi3SetInt64,
    fmi3SetInt8,
    fmi3SetIntervalDecimal,
    fmi3SetIntervalFraction,
    fmi3SetShiftDecimal,
    fmi3SetShiftFraction,
    fmi3SetTime,
    fmi3SetUInt16,
    fmi3SetUInt32,
    fmi3SetUInt64,
    fmi3SetUInt8,
    fmi3UpdateDiscreteStates,
);

#[allow(dead_code)]
const _STATUS_NAMES: [c_int; 2] = [WARNING, DISCARD];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_resource_location_handles_file_uris_and_windows_drives() {
        assert_eq!(parse_resource_location("file:///tmp/my%20fmu/resources"), PathBuf::from("/tmp/my fmu/resources"));
        assert_eq!(parse_resource_location("FILE:///C:/Users/me/fmu/resources"), PathBuf::from("C:/Users/me/fmu/resources"));
        assert_eq!(
            parse_resource_location("file:///c%3A/my%20fmu/resources?v=1#frag"),
            PathBuf::from("c:/my fmu/resources")
        );
        assert_eq!(
            parse_resource_location("file://localhost/C:/fmu/resources"),
            PathBuf::from("C:/fmu/resources")
        );
        assert_eq!(parse_resource_location("/plain/path/resources"), PathBuf::from("/plain/path/resources"));
    }

    #[test]
    fn configure_fmu_resource_env_sets_missing_only() {
        let base = std::env::temp_dir().join(format!("omp_fmu_res_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let cantera = base.join("cantera");
        let vehicle = base.join("vehicle");
        let bin = base.join("bin");
        std::fs::create_dir_all(&cantera).unwrap();
        std::fs::create_dir_all(&vehicle).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        let gpu_exe = if cfg!(windows) { "omp-gpu.exe" } else { "omp-gpu" };
        std::fs::write(bin.join(gpu_exe), b"").unwrap();

        let saved_ct = std::env::var_os("OMP_CANTERA_DATA");
        let saved_ch = std::env::var_os("OMP_CHRONO_DATA");
        let saved_gp = std::env::var_os("OMP_GPU_DIR");

        // SAFETY: Single-threaded test verifying env fallback behavior; values are restored below.
        unsafe {
            std::env::set_var("OMP_CANTERA_DATA", base.join("does_not_exist"));
            std::env::remove_var("OMP_CHRONO_DATA");
            std::env::remove_var("OMP_GPU_DIR");
        }
        configure_fmu_resource_env(&base);
        assert_eq!(std::env::var_os("OMP_CANTERA_DATA"), Some(cantera.into_os_string()));
        assert_eq!(std::env::var_os("OMP_CHRONO_DATA"), Some(base.clone().into_os_string()));
        assert_eq!(std::env::var_os("OMP_GPU_DIR"), Some(bin.into_os_string()));

        // SAFETY: Restore previous environment state.
        unsafe {
            match saved_ct {
                Some(v) => std::env::set_var("OMP_CANTERA_DATA", v),
                None => std::env::remove_var("OMP_CANTERA_DATA"),
            }
            match saved_ch {
                Some(v) => std::env::set_var("OMP_CHRONO_DATA", v),
                None => std::env::remove_var("OMP_CHRONO_DATA"),
            }
            match saved_gp {
                Some(v) => std::env::set_var("OMP_GPU_DIR", v),
                None => std::env::remove_var("OMP_GPU_DIR"),
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
