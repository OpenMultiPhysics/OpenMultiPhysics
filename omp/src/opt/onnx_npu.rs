//! Pure-Rust ONNX protobuf exporter and runtime-loaded ONNX Runtime (`libloading`) NPU/accelerator
//! inference backend for [`MlpPinn`] surrogates, with automatic pure-Rust `faer` batched fallback.
//!
//! # Architecture
//!
//! * **Zero compile-time binary downloads, nothing linked at build time:** ONNX Runtime is loaded dynamically at
//!   runtime via `libloading` if installed (`OMP_ONNXRUNTIME_LIB` or standard platform search
//!   paths). When unavailable, inference seamlessly executes on a pure-Rust `faer::Mat<f64>`
//!   batched GEMM path.
//! * **Zero external protobuf crates:** [`encode_mlp_pinn_onnx`] serializes an IR version 8,
//!   opset 17 float32 ONNX `ModelProto` directly from [`MlpPinn`] weights, folding `y_mean` and
//!   `y_std` into the final `Gemm` layer.
//! * **NPU Execution Providers:** supports Apple CoreML / ANE (`CoreMLExecutionProvider`),
//!   Intel OpenVINO NPU (`OpenVINOExecutionProvider`), Qualcomm QNN HTP (`QNNExecutionProvider`),
//!   Windows DirectML (`DmlExecutionProvider`), and ONNX Runtime CPU (`CPUExecutionProvider`).

use crate::opt::pinn::{Activation, MlpPinn};
use faer::Mat;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

/// Inference execution backend preference for compiled PINN / surrogate evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InferenceBackend {
    /// Automatically prefer an available NPU / hardware EP for large batches, falling back
    /// seamlessly to ONNX Runtime CPU or pure-Rust `faer` GEMM.
    #[default]
    Auto,
    /// Prefer any available NPU / accelerator Execution Provider (CoreML, OpenVINO NPU, QNN,
    /// DirectML) even for small batches, falling back gracefully if unavailable.
    Npu,
    /// Apple CoreML / Neural Engine Execution Provider (`CoreMLExecutionProvider`).
    CoreMl,
    /// Intel OpenVINO NPU Execution Provider (`OpenVINOExecutionProvider`, `device_type=NPU`).
    OpenVinoNpu,
    /// Windows DirectML Execution Provider (`DmlExecutionProvider`).
    DirectMl,
    /// Qualcomm QNN Execution Provider (`QNNExecutionProvider`).
    Qnn,
    /// ONNX Runtime CPU Execution Provider (`CPUExecutionProvider`).
    OnnxCpu,
    /// Pure-Rust `faer::Mat<f64>` batched GEMM fallback (never loads ONNX Runtime).
    RustCpu,
}

/// Diagnostic snapshot returned by [`probe_npu_runtime`] describing the runtime-loaded ONNX
/// Runtime shared library and discovered NPU / hardware Execution Providers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuRuntimeInfo {
    /// `true` when ONNX Runtime loaded cleanly and resolved a compatible `OrtApi` table.
    pub available: bool,
    /// Runtime version string reported by `OrtApiBase::GetVersionString`.
    pub runtime_version: Option<String>,
    /// Negotiated `ORT_API_VERSION` used to obtain the `OrtApi` table.
    pub api_version: Option<u32>,
    /// Filesystem path or loader name of the loaded ONNX Runtime library.
    pub library_path: Option<String>,
    /// Execution Provider names returned by `OrtApi::GetAvailableProviders`.
    pub available_providers: Vec<String>,
    pub has_coreml: bool,
    pub has_openvino: bool,
    pub has_qnn: bool,
    pub has_directml: bool,
    pub has_cpu: bool,
    /// Default highest-priority provider selected on this host (or `"RustCpu"`).
    pub selected_provider: String,
    /// Human-readable reason if ONNX Runtime could not be loaded.
    pub error: Option<String>,
}

impl NpuRuntimeInfo {
    fn unavailable(err: impl Into<String>, path: Option<String>) -> Self {
        Self {
            available: false,
            runtime_version: None,
            api_version: None,
            library_path: path,
            available_providers: Vec::new(),
            has_coreml: false,
            has_openvino: false,
            has_qnn: false,
            has_directml: false,
            has_cpu: false,
            selected_provider: "RustCpu".to_string(),
            error: Some(err.into()),
        }
    }
}

// -----------------------------------------------------------------------------------------
// Minimal ONNX Runtime C API ABI bindings (verified against onnxruntime_c_api.h v1.12..1.23)
// -----------------------------------------------------------------------------------------
//
// `struct OrtApi` in Microsoft ONNX Runtime is strictly append-only across API versions.
// Every slot index below is fixed from ORT_API_VERSION 12 (v1.12.0) onward and verified against
// the exported `OrtApis::*` symbols of ONNX Runtime (`libonnxruntime.1.23.2.dylib`):
//
//   [  2] GetErrorMessage(const OrtStatus*) -> const char*
//   [  3] CreateEnv(OrtLoggingLevel, const char*, OrtEnv**) -> OrtStatus*
//   [  8] CreateSessionFromArray(const OrtEnv*, const void*, size_t,
//                                const OrtSessionOptions*, OrtSession**) -> OrtStatus*
//   [  9] Run(OrtSession*, const OrtRunOptions*,
//             const char* const*, const OrtValue* const*, size_t,
//             const char* const*, size_t, OrtValue**) -> OrtStatus*
//   [ 10] CreateSessionOptions(OrtSessionOptions**) -> OrtStatus*
//   [ 23] SetSessionGraphOptimizationLevel(OrtSessionOptions*, GraphOptimizationLevel) -> OrtStatus*
//   [ 24] SetIntraOpNumThreads(OrtSessionOptions*, int) -> OrtStatus*
//   [ 25] SetInterOpNumThreads(OrtSessionOptions*, int) -> OrtStatus*
//   [ 49] CreateTensorWithDataAsOrtValue(const OrtMemoryInfo*, void*, size_t,
//                                        const int64_t*, size_t,
//                                        ONNXTensorElementDataType, OrtValue**) -> OrtStatus*
//   [ 51] GetTensorMutableData(OrtValue*, void**) -> OrtStatus*
//   [ 64] GetTensorShapeElementCount(const OrtTensorTypeAndShapeInfo*, size_t*) -> OrtStatus*
//   [ 65] GetTensorTypeAndShape(const OrtValue*, OrtTensorTypeAndShapeInfo**) -> OrtStatus*
//   [ 69] CreateCpuMemoryInfo(OrtAllocatorType, OrtMemType, OrtMemoryInfo**) -> OrtStatus*
//   [ 92] ReleaseEnv(OrtEnv*)
//   [ 93] ReleaseStatus(OrtStatus*)
//   [ 94] ReleaseMemoryInfo(OrtMemoryInfo*)
//   [ 95] ReleaseSession(OrtSession*)
//   [ 96] ReleaseValue(OrtValue*)
//   [ 99] ReleaseTensorTypeAndShapeInfo(OrtTensorTypeAndShapeInfo*)
//   [100] ReleaseSessionOptions(OrtSessionOptions*)
//   [125] GetAvailableProviders(char***, int*) -> OrtStatus*
//   [126] ReleaseAvailableProviders(char**, int) -> OrtStatus*
//   [216] SessionOptionsAppendExecutionProvider(OrtSessionOptions*, const char*,
//                                               const char* const*, const char* const*,
//                                               size_t) -> OrtStatus*

#[repr(C)]
struct OrtStatus {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtEnv {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtSession {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtSessionOptions {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtRunOptions {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtMemoryInfo {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtValue {
    _private: [u8; 0],
}
#[repr(C)]
struct OrtTensorTypeAndShapeInfo {
    _private: [u8; 0],
}

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "system" fn() -> *const c_char,
}

type OrtGetApiBaseFn = unsafe extern "system" fn() -> *const OrtApiBase;
type AppendCoremlLegacyFn =
    unsafe extern "system" fn(options: *mut OrtSessionOptions, coreml_flags: u32) -> *mut OrtStatus;
type AppendDmlLegacyFn =
    unsafe extern "system" fn(options: *mut OrtSessionOptions, device_id: c_int) -> *mut OrtStatus;

type FnGetErrorMessage = unsafe extern "system" fn(*const OrtStatus) -> *const c_char;
type FnCreateEnv = unsafe extern "system" fn(c_int, *const c_char, *mut *mut OrtEnv) -> *mut OrtStatus;
type FnCreateSessionFromArray = unsafe extern "system" fn(
    *const OrtEnv,
    *const c_void,
    usize,
    *const OrtSessionOptions,
    *mut *mut OrtSession,
) -> *mut OrtStatus;
type FnRun = unsafe extern "system" fn(
    *mut OrtSession,
    *const OrtRunOptions,
    *const *const c_char,
    *const *const OrtValue,
    usize,
    *const *const c_char,
    usize,
    *mut *mut OrtValue,
) -> *mut OrtStatus;
type FnCreateSessionOptions =
    unsafe extern "system" fn(*mut *mut OrtSessionOptions) -> *mut OrtStatus;
type FnSetGraphOptLevel =
    unsafe extern "system" fn(*mut OrtSessionOptions, c_int) -> *mut OrtStatus;
type FnSetNumThreads = unsafe extern "system" fn(*mut OrtSessionOptions, c_int) -> *mut OrtStatus;
type FnCreateTensorWithData = unsafe extern "system" fn(
    *const OrtMemoryInfo,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut OrtValue,
) -> *mut OrtStatus;
type FnGetTensorMutableData =
    unsafe extern "system" fn(*mut OrtValue, *mut *mut c_void) -> *mut OrtStatus;
type FnGetTensorShapeElemCount =
    unsafe extern "system" fn(*const OrtTensorTypeAndShapeInfo, *mut usize) -> *mut OrtStatus;
type FnGetTensorTypeAndShape =
    unsafe extern "system" fn(*const OrtValue, *mut *mut OrtTensorTypeAndShapeInfo) -> *mut OrtStatus;
type FnCreateCpuMemoryInfo =
    unsafe extern "system" fn(c_int, c_int, *mut *mut OrtMemoryInfo) -> *mut OrtStatus;
type FnReleaseEnv = unsafe extern "system" fn(*mut OrtEnv);
type FnReleaseStatus = unsafe extern "system" fn(*mut OrtStatus);
type FnReleaseMemoryInfo = unsafe extern "system" fn(*mut OrtMemoryInfo);
type FnReleaseSession = unsafe extern "system" fn(*mut OrtSession);
type FnReleaseValue = unsafe extern "system" fn(*mut OrtValue);
type FnReleaseTensorTypeInfo = unsafe extern "system" fn(*mut OrtTensorTypeAndShapeInfo);
type FnReleaseSessionOptions = unsafe extern "system" fn(*mut OrtSessionOptions);
type FnGetAvailableProviders =
    unsafe extern "system" fn(*mut *mut *mut c_char, *mut c_int) -> *mut OrtStatus;
type FnReleaseAvailableProviders =
    unsafe extern "system" fn(*mut *mut c_char, c_int) -> *mut OrtStatus;
type FnAppendExecutionProvider = unsafe extern "system" fn(
    *mut OrtSessionOptions,
    *const c_char,
    *const *const c_char,
    *const *const c_char,
    usize,
) -> *mut OrtStatus;

const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;

const SLOT_GET_ERROR_MESSAGE: usize = 2;
const SLOT_CREATE_ENV: usize = 3;
const SLOT_CREATE_SESSION_FROM_ARRAY: usize = 8;
const SLOT_RUN: usize = 9;
const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
const SLOT_SET_INTRA_OP_THREADS: usize = 24;
const SLOT_SET_INTER_OP_THREADS: usize = 25;
const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
const SLOT_GET_TENSOR_SHAPE_ELEM_COUNT: usize = 64;
const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
const SLOT_RELEASE_ENV: usize = 92;
const SLOT_RELEASE_STATUS: usize = 93;
const SLOT_RELEASE_MEMORY_INFO: usize = 94;
const SLOT_RELEASE_SESSION: usize = 95;
const SLOT_RELEASE_VALUE: usize = 96;
const SLOT_RELEASE_TENSOR_TYPE_INFO: usize = 99;
const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;
const SLOT_GET_AVAILABLE_PROVIDERS: usize = 125;
const SLOT_RELEASE_AVAILABLE_PROVIDERS: usize = 126;
const SLOT_APPEND_EXECUTION_PROVIDER: usize = 216;

#[derive(Clone, Copy)]
struct OrtApiTable {
    get_error_message: FnGetErrorMessage,
    create_env: FnCreateEnv,
    create_session_from_array: FnCreateSessionFromArray,
    run: FnRun,
    create_session_options: FnCreateSessionOptions,
    set_graph_opt_level: FnSetGraphOptLevel,
    set_intra_op_threads: FnSetNumThreads,
    set_inter_op_threads: FnSetNumThreads,
    create_tensor_with_data: FnCreateTensorWithData,
    get_tensor_mutable_data: FnGetTensorMutableData,
    get_tensor_shape_elem_count: FnGetTensorShapeElemCount,
    get_tensor_type_and_shape: FnGetTensorTypeAndShape,
    create_cpu_memory_info: FnCreateCpuMemoryInfo,
    release_env: FnReleaseEnv,
    release_status: FnReleaseStatus,
    release_memory_info: FnReleaseMemoryInfo,
    release_session: FnReleaseSession,
    release_value: FnReleaseValue,
    release_tensor_type_info: FnReleaseTensorTypeInfo,
    release_session_options: FnReleaseSessionOptions,
    get_available_providers: FnGetAvailableProviders,
    release_available_providers: FnReleaseAvailableProviders,
    append_execution_provider: FnAppendExecutionProvider,
}

unsafe fn load_slot<T: Copy>(table: *const *const c_void, index: usize) -> Result<T, String> {
    if table.is_null() {
        return Err("OrtApi pointer is null".to_string());
    }
    let fn_ptr = unsafe { *table.add(index) };
    if fn_ptr.is_null() {
        return Err(format!("OrtApi function pointer at slot {index} is null"));
    }
    if std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
        return Err(format!("OrtApi slot {index} size mismatch"));
    }
    // SAFETY: `fn_ptr` is a verified non-null C function pointer from `OrtApi` at `index`.
    Ok(unsafe { std::mem::transmute_copy::<*const c_void, T>(&fn_ptr) })
}

impl OrtApiTable {
    unsafe fn from_raw(table: *const *const c_void) -> Result<Self, String> {
        unsafe {
            Ok(Self {
                get_error_message: load_slot(table, SLOT_GET_ERROR_MESSAGE)?,
                create_env: load_slot(table, SLOT_CREATE_ENV)?,
                create_session_from_array: load_slot(table, SLOT_CREATE_SESSION_FROM_ARRAY)?,
                run: load_slot(table, SLOT_RUN)?,
                create_session_options: load_slot(table, SLOT_CREATE_SESSION_OPTIONS)?,
                set_graph_opt_level: load_slot(table, SLOT_SET_GRAPH_OPT_LEVEL)?,
                set_intra_op_threads: load_slot(table, SLOT_SET_INTRA_OP_THREADS)?,
                set_inter_op_threads: load_slot(table, SLOT_SET_INTER_OP_THREADS)?,
                create_tensor_with_data: load_slot(table, SLOT_CREATE_TENSOR_WITH_DATA)?,
                get_tensor_mutable_data: load_slot(table, SLOT_GET_TENSOR_MUTABLE_DATA)?,
                get_tensor_shape_elem_count: load_slot(table, SLOT_GET_TENSOR_SHAPE_ELEM_COUNT)?,
                get_tensor_type_and_shape: load_slot(table, SLOT_GET_TENSOR_TYPE_AND_SHAPE)?,
                create_cpu_memory_info: load_slot(table, SLOT_CREATE_CPU_MEMORY_INFO)?,
                release_env: load_slot(table, SLOT_RELEASE_ENV)?,
                release_status: load_slot(table, SLOT_RELEASE_STATUS)?,
                release_memory_info: load_slot(table, SLOT_RELEASE_MEMORY_INFO)?,
                release_session: load_slot(table, SLOT_RELEASE_SESSION)?,
                release_value: load_slot(table, SLOT_RELEASE_VALUE)?,
                release_tensor_type_info: load_slot(table, SLOT_RELEASE_TENSOR_TYPE_INFO)?,
                release_session_options: load_slot(table, SLOT_RELEASE_SESSION_OPTIONS)?,
                get_available_providers: load_slot(table, SLOT_GET_AVAILABLE_PROVIDERS)?,
                release_available_providers: load_slot(table, SLOT_RELEASE_AVAILABLE_PROVIDERS)?,
                append_execution_provider: load_slot(table, SLOT_APPEND_EXECUTION_PROVIDER)?,
            })
        }
    }

    unsafe fn check_status(&self, status: *mut OrtStatus, ctx: &str) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.get_error_message)(status);
            let text = if ptr.is_null() {
                "unknown ONNX Runtime error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            };
            (self.release_status)(status);
            text
        };
        Err(format!("{ctx}: {msg}"))
    }
}

struct OrtRuntime {
    api: OrtApiTable,
    env: *mut OrtEnv,
    info: NpuRuntimeInfo,
    append_coreml_legacy: Option<AppendCoremlLegacyFn>,
    append_dml_legacy: Option<AppendDmlLegacyFn>,
    // Kept alive last so `env` is released before the shared library unloads.
    _lib: libloading::Library,
}

// SAFETY: `OrtEnv` and the immutable `OrtApi` table are thread-safe per ONNX Runtime C API docs;
// `OrtSession` execution is synchronized by `OrtSessionHandle`'s internal mutex.
unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        if !self.env.is_null() {
            unsafe { (self.api.release_env)(self.env) };
            self.env = ptr::null_mut();
        }
    }
}

struct OrtSessionOptionsGuard<'a> {
    api: &'a OrtApiTable,
    ptr: *mut OrtSessionOptions,
}

impl Drop for OrtSessionOptionsGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.release_session_options)(self.ptr) };
        }
    }
}

struct OrtMemoryInfoGuard<'a> {
    api: &'a OrtApiTable,
    ptr: *mut OrtMemoryInfo,
}

impl Drop for OrtMemoryInfoGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.release_memory_info)(self.ptr) };
        }
    }
}

struct OrtValueGuard<'a> {
    api: &'a OrtApiTable,
    ptr: *mut OrtValue,
}

impl Drop for OrtValueGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.release_value)(self.ptr) };
        }
    }
}

struct OrtTensorTypeInfoGuard<'a> {
    api: &'a OrtApiTable,
    ptr: *mut OrtTensorTypeAndShapeInfo,
}

impl Drop for OrtTensorTypeInfoGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.release_tensor_type_info)(self.ptr) };
        }
    }
}

struct OrtSessionHandle {
    runtime: Arc<OrtRuntime>,
    session: Mutex<*mut OrtSession>,
    provider: String,
    input_name: CString,
    output_name: CString,
}

// SAFETY: `OrtSessionHandle` holds an `Arc<OrtRuntime>` keeping the environment and library alive,
// and serializes `OrtApi::Run` calls on `session` via `Mutex`.
unsafe impl Send for OrtSessionHandle {}
unsafe impl Sync for OrtSessionHandle {}

impl Drop for OrtSessionHandle {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.session.lock()
            && !guard.is_null()
        {
            unsafe { (self.runtime.api.release_session)(*guard) };
            *guard = ptr::null_mut();
        }
    }
}

impl OrtSessionHandle {
    fn run_f32(&self, input_f32: &[f32], batch_size: usize, dim: usize) -> Result<Vec<f64>, String> {
        let api = &self.runtime.api;
        let sess_guard = self
            .session
            .lock()
            .map_err(|_| "ONNX Runtime session lock poisoned".to_string())?;
        let session = *sess_guard;
        if session.is_null() {
            return Err("ONNX Runtime session handle is null".to_string());
        }

        let mut mem_info_ptr: *mut OrtMemoryInfo = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.create_cpu_memory_info)(
                    ORT_ARENA_ALLOCATOR,
                    ORT_MEM_TYPE_DEFAULT,
                    &mut mem_info_ptr,
                ),
                "CreateCpuMemoryInfo",
            )?;
        }
        let mem_info = OrtMemoryInfoGuard { api, ptr: mem_info_ptr };

        let shape: [i64; 2] = [batch_size as i64, dim as i64];
        let mut input_val_ptr: *mut OrtValue = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.create_tensor_with_data)(
                    mem_info.ptr,
                    input_f32.as_ptr() as *mut c_void,
                    std::mem::size_of_val(input_f32),
                    shape.as_ptr(),
                    shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut input_val_ptr,
                ),
                "CreateTensorWithDataAsOrtValue",
            )?;
        }
        let input_val = OrtValueGuard { api, ptr: input_val_ptr };

        let in_names = [self.input_name.as_ptr()];
        let out_names = [self.output_name.as_ptr()];
        let in_vals = [input_val.ptr as *const OrtValue];
        let mut out_vals: [*mut OrtValue; 1] = [ptr::null_mut()];

        unsafe {
            api.check_status(
                (api.run)(
                    session,
                    ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    1,
                    out_names.as_ptr(),
                    1,
                    out_vals.as_mut_ptr(),
                ),
                "OrtApi::Run",
            )?;
        }
        let out_val = OrtValueGuard { api, ptr: out_vals[0] };
        if out_val.ptr.is_null() {
            return Err("ONNX Runtime returned a null output tensor".to_string());
        }

        let mut type_info_ptr: *mut OrtTensorTypeAndShapeInfo = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.get_tensor_type_and_shape)(out_val.ptr, &mut type_info_ptr),
                "GetTensorTypeAndShape",
            )?;
        }
        let type_info = OrtTensorTypeInfoGuard { api, ptr: type_info_ptr };

        let mut elem_count: usize = 0;
        unsafe {
            api.check_status(
                (api.get_tensor_shape_elem_count)(type_info.ptr, &mut elem_count),
                "GetTensorShapeElementCount",
            )?;
        }
        if elem_count != batch_size {
            return Err(format!(
                "ONNX Runtime output element count mismatch: expected {batch_size}, got {elem_count}"
            ));
        }

        let mut data_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.get_tensor_mutable_data)(out_val.ptr, &mut data_ptr),
                "GetTensorMutableData",
            )?;
        }
        if data_ptr.is_null() {
            return Err("ONNX Runtime output tensor data pointer is null".to_string());
        }
        let out_slice = unsafe { std::slice::from_raw_parts(data_ptr as *const f32, elem_count) };
        Ok(out_slice.iter().map(|&v| v as f64).collect())
    }
}

fn platform_lib_names() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["libonnxruntime.dylib"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libonnxruntime.so", "libonnxruntime.so.1"]
    }
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        &["libonnxruntime.so"]
    }
}

fn candidate_library_paths() -> Vec<PathBuf> {
    let names = platform_lib_names();
    let mut dirs: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        dirs.push(exe_dir.to_path_buf());
        dirs.push(exe_dir.join("lib").join("runtime"));
        if let Some(parent) = exe_dir.parent() {
            dirs.push(parent.join("lib").join("runtime"));
            dirs.push(parent.join("lib"));
        }
    }
    dirs.push(PathBuf::from("lib").join("runtime"));

    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/lib"));
        dirs.push(PathBuf::from("/usr/local/lib"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/local/lib"));
        dirs.push(PathBuf::from("/usr/lib"));
        dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
    }
    #[cfg(target_os = "windows")]
    {
        dirs.push(PathBuf::from(r"C:\Program Files\onnxruntime\lib"));
    }

    let mut out = Vec::new();
    for dir in dirs {
        for name in names {
            let p = dir.join(name);
            if p.is_file() && !out.contains(&p) {
                out.push(p);
            }
        }
    }
    // Finally fall back to the OS dynamic loader's default search path.
    for name in names {
        let p = PathBuf::from(name);
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

fn select_default_provider(providers: &[String]) -> String {
    for pref in [
        "CoreMLExecutionProvider",
        "OpenVINOExecutionProvider",
        "QNNExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ] {
        if providers.iter().any(|p| p == pref) {
            return pref.to_string();
        }
    }
    "RustCpu".to_string()
}

fn load_runtime_from_path(path: &Path) -> Result<Arc<OrtRuntime>, String> {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    static LOADED_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OrtRuntime>>>> = OnceLock::new();
    let cache = LOADED_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(rt) = guard.get(&key)
    {
        return Ok(Arc::clone(rt));
    }

    let lib = unsafe { libloading::Library::new(path) }
        .map_err(|e| format!("failed to load '{}': {e}", path.display()))?;

    let get_api_base: OrtGetApiBaseFn = unsafe {
        *lib.get::<OrtGetApiBaseFn>(b"OrtGetApiBase\0")
            .map_err(|e| format!("missing OrtGetApiBase in '{}': {e}", path.display()))?
    };

    let base_ptr = unsafe { get_api_base() };
    if base_ptr.is_null() {
        return Err(format!("OrtGetApiBase returned null in '{}'", path.display()));
    }

    let version_str = unsafe {
        let vp = ((*base_ptr).get_version_string)();
        if vp.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(vp).to_string_lossy().into_owned()
        }
    };

    let mut chosen_api: Option<(u32, *const *const c_void)> = None;
    for ver in [17u32, 16, 15, 14] {
        let ptr = unsafe { ((*base_ptr).get_api)(ver) };
        if !ptr.is_null() {
            chosen_api = Some((ver, ptr));
            break;
        }
    }
    let (api_version, raw_api_ptr) = chosen_api.ok_or_else(|| {
        format!(
            "ONNX Runtime '{}' (version {version_str}) does not support ORT API v14..v17",
            path.display()
        )
    })?;

    let api = unsafe { OrtApiTable::from_raw(raw_api_ptr)? };

    let mut env_ptr: *mut OrtEnv = ptr::null_mut();
    let log_id = CString::new("openmultiphysics").unwrap();
    unsafe {
        api.check_status(
            (api.create_env)(ORT_LOGGING_LEVEL_ERROR, log_id.as_ptr(), &mut env_ptr),
            "CreateEnv",
        )?;
    }
    if env_ptr.is_null() {
        return Err("CreateEnv succeeded but returned null OrtEnv".to_string());
    }

    let mut providers = Vec::new();
    let mut raw_provs: *mut *mut c_char = ptr::null_mut();
    let mut prov_len: c_int = 0;
    let prov_status = unsafe { (api.get_available_providers)(&mut raw_provs, &mut prov_len) };
    if prov_status.is_null() {
        if !raw_provs.is_null() && prov_len > 0 {
            for i in 0..(prov_len as usize) {
                let s_ptr = unsafe { *raw_provs.add(i) };
                if !s_ptr.is_null() {
                    let name = unsafe { CStr::from_ptr(s_ptr) }.to_string_lossy().into_owned();
                    providers.push(name);
                }
            }
            let rel_st = unsafe { (api.release_available_providers)(raw_provs, prov_len) };
            if !rel_st.is_null() {
                unsafe { (api.release_status)(rel_st) };
            }
        }
    } else {
        unsafe { (api.release_status)(prov_status) };
    }

    let append_coreml_legacy = unsafe {
        lib.get::<AppendCoremlLegacyFn>(b"OrtSessionOptionsAppendExecutionProvider_CoreML\0")
            .ok()
            .map(|s| *s)
    };
    let append_dml_legacy = unsafe {
        lib.get::<AppendDmlLegacyFn>(b"OrtSessionOptionsAppendExecutionProvider_DML\0")
            .ok()
            .map(|s| *s)
    };

    let has_coreml = providers.iter().any(|p| p == "CoreMLExecutionProvider");
    let has_openvino = providers.iter().any(|p| p == "OpenVINOExecutionProvider");
    let has_qnn = providers.iter().any(|p| p == "QNNExecutionProvider");
    let has_directml = providers.iter().any(|p| p == "DmlExecutionProvider");
    let has_cpu = providers.iter().any(|p| p == "CPUExecutionProvider");
    let selected_provider = select_default_provider(&providers);

    let info = NpuRuntimeInfo {
        available: true,
        runtime_version: Some(version_str),
        api_version: Some(api_version),
        library_path: Some(key.display().to_string()),
        available_providers: providers,
        has_coreml,
        has_openvino,
        has_qnn,
        has_directml,
        has_cpu,
        selected_provider,
        error: None,
    };

    let rt = Arc::new(OrtRuntime {
        api,
        env: env_ptr,
        info,
        append_coreml_legacy,
        append_dml_legacy,
        _lib: lib,
    });

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&rt));
    }
    Ok(rt)
}

fn load_ort_runtime_explicit(explicit: Option<&Path>) -> Result<Arc<OrtRuntime>, NpuRuntimeInfo> {
    if let Some(p) = explicit {
        return load_runtime_from_path(p)
            .map_err(|e| NpuRuntimeInfo::unavailable(e, Some(p.display().to_string())));
    }

    if let Some(env_val) = std::env::var_os("OMP_ONNXRUNTIME_LIB")
        && !env_val.is_empty()
    {
        let p = PathBuf::from(env_val);
        return load_runtime_from_path(&p)
            .map_err(|e| NpuRuntimeInfo::unavailable(e, Some(p.display().to_string())));
    }

    let mut last_err = "no ONNX Runtime shared library found in standard search paths".to_string();
    for cand in candidate_library_paths() {
        match load_runtime_from_path(&cand) {
            Ok(rt) => return Ok(rt),
            Err(e) => last_err = e,
        }
    }
    Err(NpuRuntimeInfo::unavailable(last_err, None))
}

/// Probes ONNX Runtime availability and NPU Execution Providers at a specific optional library
/// path (or standard search paths when `explicit_path` is `None`). Never panics.
pub fn probe_npu_runtime_at(explicit_path: Option<&Path>) -> NpuRuntimeInfo {
    match load_ort_runtime_explicit(explicit_path) {
        Ok(rt) => rt.info.clone(),
        Err(info) => info,
    }
}

/// Probes the host for a dynamically loadable ONNX Runtime shared library and available NPU
/// Execution Providers (`CoreML`, `OpenVINO`, `QNN`, `DirectML`, `CPU`).
///
/// Honors `OMP_ONNXRUNTIME_LIB` when set; otherwise searches standard platform locations and
/// caches the probe result for lightweight repeated queries. Never panics if ONNX Runtime is
/// missing or incompatible.
pub fn probe_npu_runtime() -> NpuRuntimeInfo {
    if let Some(env_val) = std::env::var_os("OMP_ONNXRUNTIME_LIB")
        && !env_val.is_empty()
    {
        return probe_npu_runtime_at(Some(Path::new(&env_val)));
    }
    static DEFAULT_PROBE: OnceLock<NpuRuntimeInfo> = OnceLock::new();
    DEFAULT_PROBE.get_or_init(|| probe_npu_runtime_at(None)).clone()
}

// -----------------------------------------------------------------------------------------
// Pure-Rust ONNX Protobuf Encoder (IR version 8, opset 17, float32 tensors)
// -----------------------------------------------------------------------------------------

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(byte);
            break;
        } else {
            buf.push(byte | 0x80);
        }
    }
}

fn write_tag(buf: &mut Vec<u8>, field_number: u32, wire_type: u8) {
    write_varint(buf, ((field_number as u64) << 3) | (wire_type as u64));
}

fn write_varint_field(buf: &mut Vec<u8>, field_number: u32, val: i64) {
    write_tag(buf, field_number, 0);
    write_varint(buf, val as u64);
}

fn write_bytes_field(buf: &mut Vec<u8>, field_number: u32, data: &[u8]) {
    write_tag(buf, field_number, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_string_field(buf: &mut Vec<u8>, field_number: u32, s: &str) {
    write_bytes_field(buf, field_number, s.as_bytes());
}

/// Encodes `TensorProto` (`dims = 1`, `data_type = 2 (FLOAT = 1)`, `name = 8`, `raw_data = 9`).
fn encode_tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + name.len() + values.len() * 4);
    for &d in dims {
        write_varint_field(&mut out, 1, d);
    }
    write_varint_field(&mut out, 2, 1); // TensorProto.DataType.FLOAT = 1
    write_string_field(&mut out, 8, name);
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes_field(&mut out, 9, &raw);
    out
}

/// Encodes `AttributeProto` for an integer attribute (`name = 1`, `i = 3`, `type = 20 (INT = 2)`).
fn encode_attr_int(name: &str, value: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + name.len());
    write_string_field(&mut out, 1, name);
    write_varint_field(&mut out, 3, value);
    write_varint_field(&mut out, 20, 2); // AttributeProto.AttributeType.INT = 2
    out
}

/// Encodes `NodeProto` (`input = 1`, `output = 2`, `name = 3`, `op_type = 4`, `attribute = 5`).
fn encode_node(
    op_type: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: &[Vec<u8>],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    for &inp in inputs {
        write_string_field(&mut out, 1, inp);
    }
    for &outp in outputs {
        write_string_field(&mut out, 2, outp);
    }
    write_string_field(&mut out, 3, name);
    write_string_field(&mut out, 4, op_type);
    for attr in attrs {
        write_bytes_field(&mut out, 5, attr);
    }
    out
}

/// Encodes `ValueInfoProto` for a 2D float32 tensor with symbolic batch dimension `batch_param`
/// and fixed second dimension `cols`.
fn encode_value_info_2d_f32(name: &str, batch_param: &str, cols: i64) -> Vec<u8> {
    // TensorShapeProto.Dimension { dim_param = 2 }
    let mut dim0 = Vec::new();
    write_string_field(&mut dim0, 2, batch_param);
    // TensorShapeProto.Dimension { dim_value = 1 }
    let mut dim1 = Vec::new();
    write_varint_field(&mut dim1, 1, cols);

    // TensorShapeProto { repeated Dimension dim = 1 }
    let mut shape = Vec::new();
    write_bytes_field(&mut shape, 1, &dim0);
    write_bytes_field(&mut shape, 1, &dim1);

    // TypeProto.Tensor { elem_type = 1 (FLOAT = 1), shape = 2 }
    let mut tensor_type = Vec::new();
    write_varint_field(&mut tensor_type, 1, 1);
    write_bytes_field(&mut tensor_type, 2, &shape);

    // TypeProto { tensor_type = 1 }
    let mut type_proto = Vec::new();
    write_bytes_field(&mut type_proto, 1, &tensor_type);

    // ValueInfoProto { name = 1, type = 2 }
    let mut vi = Vec::new();
    write_string_field(&mut vi, 1, name);
    write_bytes_field(&mut vi, 2, &type_proto);
    vi
}

/// Serializes an [`MlpPinn`] into a valid ONNX `ModelProto` (IR version 8, opset 17, float32).
///
/// Graph structure:
/// * Input `"x"` (`FLOAT`, shape `["batch", dim]`)
/// * Input normalization: `x_norm = x * x_scale + x_bias` (`Mul` + `Add`), where
///   `scale_j = 2.0 / x_span[j]` and `bias_j = -1.0 - 2.0 * x_lo[j] / x_span[j]`
/// * Each hidden layer `l`: `Gemm(transB = 1)` followed by `Tanh` (`Activation::Tanh`) or
///   `Sigmoid` + `Mul` (`Activation::Silu`)
/// * Output layer: `Gemm(transB = 1)` with `y_std` and `y_mean` folded directly into the final
///   layer's weights (`W_last * y_std`) and bias (`b_last * y_std + y_mean`)
/// * Output `"y"` (`FLOAT`, shape `["batch", 1]`)
pub fn encode_mlp_pinn_onnx(pinn: &MlpPinn) -> Vec<u8> {
    let dim = pinn.dim;
    let n_layers = pinn.num_layers();
    assert!(n_layers >= 1, "MlpPinn must have at least one layer");

    let mut initializers: Vec<Vec<u8>> = Vec::with_capacity(2 + 2 * n_layers);
    let mut nodes: Vec<Vec<u8>> = Vec::with_capacity(2 + 3 * n_layers);

    // Input normalization constants
    let x_scale: Vec<f32> = (0..dim).map(|j| (2.0 / pinn.x_span[j]) as f32).collect();
    let x_bias: Vec<f32> = (0..dim)
        .map(|j| (-1.0 - 2.0 * pinn.x_lo[j] / pinn.x_span[j]) as f32)
        .collect();
    initializers.push(encode_tensor_f32("x_scale", &[dim as i64], &x_scale));
    initializers.push(encode_tensor_f32("x_bias", &[dim as i64], &x_bias));

    nodes.push(encode_node("Mul", "norm_mul", &["x", "x_scale"], &["x_scaled"], &[]));
    nodes.push(encode_node("Add", "norm_add", &["x_scaled", "x_bias"], &["x_norm"], &[]));

    let trans_b_attr = encode_attr_int("transB", 1);
    let mut prev_tensor = "x_norm".to_string();

    for l in 0..n_layers {
        let (fin, fout, w_slice, b_slice) = pinn.layer_weights_bias(l);
        let w_name = format!("W{l}");
        let b_name = format!("b{l}");
        let is_last = l + 1 == n_layers;

        let (w_f32, b_f32): (Vec<f32>, Vec<f32>) = if is_last {
            (
                w_slice.iter().map(|&v| (v * pinn.y_std) as f32).collect(),
                b_slice
                    .iter()
                    .map(|&v| (v * pinn.y_std + pinn.y_mean) as f32)
                    .collect(),
            )
        } else {
            (
                w_slice.iter().map(|&v| v as f32).collect(),
                b_slice.iter().map(|&v| v as f32).collect(),
            )
        };

        initializers.push(encode_tensor_f32(
            &w_name,
            &[fout as i64, fin as i64],
            &w_f32,
        ));
        initializers.push(encode_tensor_f32(&b_name, &[fout as i64], &b_f32));

        if is_last {
            nodes.push(encode_node(
                "Gemm",
                "gemm_out",
                &[&prev_tensor, &w_name, &b_name],
                &["y"],
                std::slice::from_ref(&trans_b_attr),
            ));
        } else {
            let z_name = format!("z{l}");
            let h_name = format!("h{l}");
            let gemm_name = format!("gemm_{l}");
            nodes.push(encode_node(
                "Gemm",
                &gemm_name,
                &[&prev_tensor, &w_name, &b_name],
                &[&z_name],
                std::slice::from_ref(&trans_b_attr),
            ));
            match pinn.activation {
                Activation::Tanh => {
                    let act_name = format!("tanh_{l}");
                    nodes.push(encode_node("Tanh", &act_name, &[&z_name], &[&h_name], &[]));
                }
                Activation::Silu => {
                    let sig_tensor = format!("sig{l}");
                    let sig_node = format!("sigmoid_{l}");
                    let mul_node = format!("silu_{l}");
                    nodes.push(encode_node(
                        "Sigmoid",
                        &sig_node,
                        &[&z_name],
                        &[&sig_tensor],
                        &[],
                    ));
                    nodes.push(encode_node(
                        "Mul",
                        &mul_node,
                        &[&z_name, &sig_tensor],
                        &[&h_name],
                        &[],
                    ));
                }
            }
            prev_tensor = h_name;
        }
    }

    // GraphProto { node = 1, name = 2, initializer = 5, input = 11, output = 12 }
    let mut graph = Vec::with_capacity(1024);
    for node in &nodes {
        write_bytes_field(&mut graph, 1, node);
    }
    write_string_field(&mut graph, 2, "mlp_pinn");
    for init in &initializers {
        write_bytes_field(&mut graph, 5, init);
    }
    write_bytes_field(&mut graph, 11, &encode_value_info_2d_f32("x", "batch", dim as i64));
    write_bytes_field(&mut graph, 12, &encode_value_info_2d_f32("y", "batch", 1));

    // OperatorSetIdProto { domain = 1 (""), version = 2 (17) }
    let mut opset = Vec::with_capacity(8);
    write_string_field(&mut opset, 1, "");
    write_varint_field(&mut opset, 2, 17);

    // ModelProto { ir_version = 1 (8), producer_name = 2, producer_version = 3,
    //              model_version = 5, graph = 7, opset_import = 8 }
    let mut model = Vec::with_capacity(graph.len() + 64);
    write_varint_field(&mut model, 1, 8);
    write_string_field(&mut model, 2, "OpenMultiPhysics");
    write_string_field(&mut model, 3, env!("CARGO_PKG_VERSION"));
    write_varint_field(&mut model, 5, 1);
    write_bytes_field(&mut model, 7, &graph);
    write_bytes_field(&mut model, 8, &opset);
    model
}

// -----------------------------------------------------------------------------------------
// Pure-Rust faer batched GEMM fallback
// -----------------------------------------------------------------------------------------

#[inline]
fn eval_activation(z: f64, act: Activation) -> f64 {
    match act {
        Activation::Tanh => z.tanh(),
        Activation::Silu => {
            let s = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            z * s
        }
    }
}

#[derive(Debug)]
struct RustBatchLayer {
    /// Transposed weight matrix `[fin, fout]` for `X @ W^T` GEMM.
    w_t: Mat<f64>,
    bias: Vec<f64>,
}

#[derive(Debug)]
struct RustBatchPinn {
    dim: usize,
    activation: Activation,
    x_lo: Vec<f64>,
    x_span: Vec<f64>,
    y_mean: f64,
    y_std: f64,
    layers: Vec<RustBatchLayer>,
}

impl RustBatchPinn {
    fn from_pinn(pinn: &MlpPinn) -> Self {
        let n_layers = pinn.num_layers();
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let (fin, fout, w, b) = pinn.layer_weights_bias(l);
            let w_t = Mat::<f64>::from_fn(fin, fout, |c, r| w[r * fin + c]);
            layers.push(RustBatchLayer { w_t, bias: b.to_vec() });
        }
        Self {
            dim: pinn.dim,
            activation: pinn.activation,
            x_lo: pinn.x_lo.clone(),
            x_span: pinn.x_span.clone(),
            y_mean: pinn.y_mean,
            y_std: pinn.y_std,
            layers,
        }
    }

    fn eval_chunk(&self, chunk: &[Vec<f64>]) -> Vec<f64> {
        let n = chunk.len();
        let d = self.dim;
        let mut cur = Mat::<f64>::from_fn(n, d, |i, j| {
            2.0 * ((chunk[i][j] - self.x_lo[j]) / self.x_span[j]) - 1.0
        });
        let n_layers = self.layers.len();
        for (l, layer) in self.layers.iter().enumerate() {
            let mut z = &cur * &layer.w_t;
            let fout = layer.bias.len();
            if l + 1 < n_layers {
                for r in 0..fout {
                    let br = layer.bias[r];
                    for i in 0..n {
                        z[(i, r)] = eval_activation(z[(i, r)] + br, self.activation);
                    }
                }
            } else {
                for r in 0..fout {
                    let br = layer.bias[r];
                    for i in 0..n {
                        z[(i, r)] += br;
                    }
                }
            }
            cur = z;
        }
        (0..n).map(|i| self.y_mean + self.y_std * cur[(i, 0)]).collect()
    }

    fn predict_batch(&self, xs: &[Vec<f64>]) -> Vec<f64> {
        if xs.is_empty() {
            return Vec::new();
        }
        const CHUNK: usize = 256;
        if xs.len() >= CHUNK * 2 {
            crate::opt::opt_par_install(|| {
                xs.par_chunks(CHUNK)
                    .flat_map_iter(|chunk| self.eval_chunk(chunk))
                    .collect()
            })
        } else {
            self.eval_chunk(xs)
        }
    }
}

/// Fast pure-Rust `faer::Mat<f64>` batched forward pass for [`MlpPinn`], matching
/// [`MlpPinn::predict`] to machine precision.
pub(crate) fn rust_predict_batch(pinn: &MlpPinn, xs: &[Vec<f64>]) -> Vec<f64> {
    if xs.is_empty() {
        return Vec::new();
    }
    for x in xs {
        assert_eq!(
            x.len(),
            pinn.dim,
            "MlpPinn input dimension mismatch: expected {}, got {}",
            pinn.dim,
            x.len()
        );
    }
    RustBatchPinn::from_pinn(pinn).predict_batch(xs)
}

// -----------------------------------------------------------------------------------------
// CompiledPinnInference (ONNX Runtime NPU/CPU + Pure-Rust Fallback)
// -----------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum EpCandidate {
    CoreMl,
    OpenVinoNpu,
    Qnn,
    DirectMl,
    Cpu,
}

impl EpCandidate {
    fn provider_name(self) -> &'static str {
        match self {
            Self::CoreMl => "CoreMLExecutionProvider",
            Self::OpenVinoNpu => "OpenVINOExecutionProvider",
            Self::Qnn => "QNNExecutionProvider",
            Self::DirectMl => "DmlExecutionProvider",
            Self::Cpu => "CPUExecutionProvider",
        }
    }
}

fn append_provider_kv(
    api: &OrtApiTable,
    opts: *mut OrtSessionOptions,
    name: &str,
    kvs: &[(&str, &str)],
) -> Result<(), String> {
    let c_name = CString::new(name).map_err(|e| e.to_string())?;
    let c_keys: Vec<CString> = kvs
        .iter()
        .map(|(k, _)| CString::new(*k))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let c_vals: Vec<CString> = kvs
        .iter()
        .map(|(_, v)| CString::new(*v))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let key_ptrs: Vec<*const c_char> = c_keys.iter().map(|s| s.as_ptr()).collect();
    let val_ptrs: Vec<*const c_char> = c_vals.iter().map(|s| s.as_ptr()).collect();
    let k_ptr = if key_ptrs.is_empty() { ptr::null() } else { key_ptrs.as_ptr() };
    let v_ptr = if val_ptrs.is_empty() { ptr::null() } else { val_ptrs.as_ptr() };
    unsafe {
        api.check_status(
            (api.append_execution_provider)(opts, c_name.as_ptr(), k_ptr, v_ptr, kvs.len()),
            &format!("SessionOptionsAppendExecutionProvider({name})"),
        )
    }
}

fn try_create_ort_session(
    rt: &Arc<OrtRuntime>,
    model_bytes: &[u8],
    candidate: EpCandidate,
) -> Result<OrtSessionHandle, String> {
    let api = &rt.api;
    let mut opts_ptr: *mut OrtSessionOptions = ptr::null_mut();
    unsafe {
        api.check_status(
            (api.create_session_options)(&mut opts_ptr),
            "CreateSessionOptions",
        )?;
    }
    let opts = OrtSessionOptionsGuard { api, ptr: opts_ptr };

    unsafe {
        let _ = api.check_status(
            (api.set_graph_opt_level)(opts.ptr, ORT_ENABLE_ALL),
            "SetSessionGraphOptimizationLevel",
        );
        let _ = api.check_status((api.set_intra_op_threads)(opts.ptr, 1), "SetIntraOpNumThreads");
        let _ = api.check_status((api.set_inter_op_threads)(opts.ptr, 1), "SetInterOpNumThreads");
    }

    match candidate {
        EpCandidate::CoreMl => {
            // NeuralNetwork format handles dynamic batch dimensions without CoreML E5RT warnings
            // while dispatching to ANE + GPU + CPU via MLComputeUnits=ALL.
            let res = append_provider_kv(
                api,
                opts.ptr,
                "CoreML",
                &[("ModelFormat", "NeuralNetwork"), ("MLComputeUnits", "ALL")],
            );
            if res.is_err() {
                if let Some(legacy) = rt.append_coreml_legacy {
                    unsafe {
                        api.check_status(
                            legacy(opts.ptr, 0),
                            "OrtSessionOptionsAppendExecutionProvider_CoreML",
                        )?;
                    }
                } else {
                    res?;
                }
            }
        }
        EpCandidate::OpenVinoNpu => {
            append_provider_kv(api, opts.ptr, "OpenVINO", &[("device_type", "NPU")])?;
        }
        EpCandidate::Qnn => {
            #[cfg(target_os = "windows")]
            let htp_lib = "QnnHtp.dll";
            #[cfg(not(target_os = "windows"))]
            let htp_lib = "libQnnHtp.so";
            if append_provider_kv(api, opts.ptr, "QNN", &[("backend_path", htp_lib)]).is_err() {
                append_provider_kv(api, opts.ptr, "QNN", &[])?;
            }
        }
        EpCandidate::DirectMl => {
            let res = append_provider_kv(api, opts.ptr, "DML", &[("device_id", "0")]);
            if res.is_err() {
                if let Some(legacy) = rt.append_dml_legacy {
                    unsafe {
                        api.check_status(
                            legacy(opts.ptr, 0),
                            "OrtSessionOptionsAppendExecutionProvider_DML",
                        )?;
                    }
                } else {
                    res?;
                }
            }
        }
        EpCandidate::Cpu => {
            // CPUExecutionProvider is always registered as the default fallback in ORT.
        }
    }

    let mut sess_ptr: *mut OrtSession = ptr::null_mut();
    unsafe {
        api.check_status(
            (api.create_session_from_array)(
                rt.env,
                model_bytes.as_ptr() as *const c_void,
                model_bytes.len(),
                opts.ptr,
                &mut sess_ptr,
            ),
            "CreateSessionFromArray",
        )?;
    }
    if sess_ptr.is_null() {
        return Err("CreateSessionFromArray returned null OrtSession".to_string());
    }

    Ok(OrtSessionHandle {
        runtime: Arc::clone(rt),
        session: Mutex::new(sess_ptr),
        provider: candidate.provider_name().to_string(),
        input_name: CString::new("x").unwrap(),
        output_name: CString::new("y").unwrap(),
    })
}

fn provider_candidates(backend: InferenceBackend, info: &NpuRuntimeInfo) -> Vec<EpCandidate> {
    let mut list = Vec::new();
    let push_if = |list: &mut Vec<EpCandidate>, cond: bool, ep: EpCandidate| {
        if cond {
            list.push(ep);
        }
    };
    match backend {
        InferenceBackend::RustCpu => {}
        InferenceBackend::Auto | InferenceBackend::Npu => {
            push_if(&mut list, info.has_coreml, EpCandidate::CoreMl);
            push_if(&mut list, info.has_openvino, EpCandidate::OpenVinoNpu);
            push_if(&mut list, info.has_qnn, EpCandidate::Qnn);
            push_if(&mut list, info.has_directml, EpCandidate::DirectMl);
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
        InferenceBackend::CoreMl => {
            push_if(&mut list, info.has_coreml, EpCandidate::CoreMl);
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
        InferenceBackend::OpenVinoNpu => {
            push_if(&mut list, info.has_openvino, EpCandidate::OpenVinoNpu);
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
        InferenceBackend::DirectMl => {
            push_if(&mut list, info.has_directml, EpCandidate::DirectMl);
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
        InferenceBackend::Qnn => {
            push_if(&mut list, info.has_qnn, EpCandidate::Qnn);
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
        InferenceBackend::OnnxCpu => {
            push_if(&mut list, info.has_cpu, EpCandidate::Cpu);
        }
    }
    list
}

/// Compiled batched inference handle for an [`MlpPinn`], backed either by a live ONNX Runtime
/// session (NPU or CPU Execution Provider) or by a pure-Rust `faer::Mat<f64>` batched fallback.
#[derive(Clone)]
pub struct CompiledPinnInference {
    requested_backend: InferenceBackend,
    active_provider: String,
    min_npu_batch: usize,
    session: Option<Arc<OrtSessionHandle>>,
    fallback: Arc<RustBatchPinn>,
}

impl fmt::Debug for CompiledPinnInference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledPinnInference")
            .field("requested_backend", &self.requested_backend)
            .field("active_provider", &self.active_provider)
            .field("min_npu_batch", &self.min_npu_batch)
            .field("ort_active", &self.session.is_some())
            .field("dim", &self.fallback.dim)
            .finish()
    }
}

impl CompiledPinnInference {
    /// Minimum batch size used by `InferenceBackend::Auto` before dispatching to ONNX Runtime
    /// (avoids float32 marshalling and kernel-launch overhead for tiny batches).
    pub const AUTO_MIN_NPU_BATCH: usize = 16;

    /// Compiles `pinn` for `backend`. Never fails: if ONNX Runtime or the requested NPU Execution
    /// Provider is unavailable on this host, transparently falls back to CPU / pure-Rust `faer`.
    pub fn compile(pinn: &MlpPinn, backend: InferenceBackend) -> Self {
        let fallback = Arc::new(RustBatchPinn::from_pinn(pinn));
        if backend == InferenceBackend::RustCpu {
            return Self {
                requested_backend: backend,
                active_provider: "RustCpu".to_string(),
                min_npu_batch: usize::MAX,
                session: None,
                fallback,
            };
        }

        let min_npu_batch = match backend {
            InferenceBackend::Auto => Self::AUTO_MIN_NPU_BATCH,
            InferenceBackend::RustCpu => usize::MAX,
            _ => 1,
        };

        if let Ok(rt) = load_ort_runtime_explicit(None) {
            let candidates = provider_candidates(backend, &rt.info);
            if !candidates.is_empty() {
                let model_bytes = encode_mlp_pinn_onnx(pinn);
                for cand in candidates {
                    if let Ok(handle) = try_create_ort_session(&rt, &model_bytes, cand) {
                        let provider = handle.provider.clone();
                        return Self {
                            requested_backend: backend,
                            active_provider: provider,
                            min_npu_batch,
                            session: Some(Arc::new(handle)),
                            fallback,
                        };
                    }
                }
            }
        }

        Self {
            requested_backend: backend,
            active_provider: "RustCpu".to_string(),
            min_npu_batch: usize::MAX,
            session: None,
            fallback,
        }
    }

    /// Name of the active hardware / runtime provider (e.g. `"CoreMLExecutionProvider"`,
    /// `"OpenVINOExecutionProvider"`, `"QNNExecutionProvider"`, `"DmlExecutionProvider"`,
    /// `"CPUExecutionProvider"`, or `"RustCpu"`).
    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    /// The [`InferenceBackend`] requested when this handle was compiled.
    pub fn requested_backend(&self) -> InferenceBackend {
        self.requested_backend
    }

    /// Returns `true` when backed by a live ONNX Runtime session.
    pub fn is_ort_active(&self) -> bool {
        self.session.is_some()
    }

    /// Evaluates a batch of `[N, dim]` input points on the active NPU/ORT session (when active and
    /// `xs.len() >= min_npu_batch`) or on the pure-Rust `faer` GEMM fallback.
    pub fn predict_batch(&self, xs: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.fallback.dim;
        for (idx, x) in xs.iter().enumerate() {
            if x.len() != d {
                return Err(format!(
                    "CompiledPinnInference input[{idx}] dimension mismatch: expected {d}, got {}",
                    x.len()
                ));
            }
        }

        if let Some(sess) = &self.session
            && xs.len() >= self.min_npu_batch
        {
            let n = xs.len();
            let mut buf = Vec::with_capacity(n * d);
            for row in xs {
                for &v in row {
                    buf.push(v as f32);
                }
            }
            if let Ok(ys) = sess.run_f32(&buf, n, d)
                && ys.len() == n
                && ys.iter().all(|v| v.is_finite())
            {
                return Ok(ys);
            }
        }

        Ok(self.fallback.predict_batch(xs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::pinn::PinnConfig;

    // Minimal protobuf wire-format decoder for verifying emitted ONNX bytes without external crates.
    #[derive(Debug)]
    #[derive(Clone, Copy)]
    enum WireVal<'a> {
        Varint(u64),
        Bytes(&'a [u8]),
    }

    fn decode_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
        let mut val = 0u64;
        let mut shift = 0u32;
        while *pos < buf.len() {
            let b = buf[*pos];
            *pos += 1;
            val |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(val);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint overflow".into());
            }
        }
        Err("truncated varint".into())
    }

    fn parse_fields(buf: &[u8]) -> Result<Vec<(u32, WireVal<'_>)>, String> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < buf.len() {
            let tag = decode_varint(buf, &mut pos)?;
            let field = (tag >> 3) as u32;
            let wt = (tag & 7) as u8;
            match wt {
                0 => out.push((field, WireVal::Varint(decode_varint(buf, &mut pos)?))),
                2 => {
                    let len = decode_varint(buf, &mut pos)? as usize;
                    if pos + len > buf.len() {
                        return Err("truncated length-delimited field".into());
                    }
                    out.push((field, WireVal::Bytes(&buf[pos..pos + len])));
                    pos += len;
                }
                1 => {
                    if pos + 8 > buf.len() {
                        return Err("truncated fixed64".into());
                    }
                    pos += 8;
                }
                5 => {
                    if pos + 4 > buf.len() {
                        return Err("truncated fixed32".into());
                    }
                    pos += 4;
                }
                _ => return Err(format!("unsupported wire type {wt}")),
            }
        }
        Ok(out)
    }

    fn parse_value_info_shape(bytes: &[u8]) -> (String, Vec<Result<i64, String>>) {
        let mut name = String::new();
        let mut dims = Vec::new();
        for (f, v) in parse_fields(bytes).unwrap() {
            match (f, v) {
                (1, WireVal::Bytes(b)) => name = std::str::from_utf8(b).unwrap().to_string(),
                (2, WireVal::Bytes(tp)) => {
                    for (tf, tv) in parse_fields(tp).unwrap() {
                        if let (1, WireVal::Bytes(tt)) = (tf, tv) {
                            for (ttf, ttv) in parse_fields(tt).unwrap() {
                                if let (1, WireVal::Varint(et)) = (ttf, ttv) {
                                    assert_eq!(et, 1, "expected FLOAT elem_type");
                                }
                                if let (2, WireVal::Bytes(sh)) = (ttf, ttv) {
                                    for (sf, sv) in parse_fields(sh).unwrap() {
                                        if let (1, WireVal::Bytes(dm)) = (sf, sv) {
                                            for (df, dv) in parse_fields(dm).unwrap() {
                                                match (df, dv) {
                                                    (1, WireVal::Varint(n)) => dims.push(Ok(n as i64)),
                                                    (2, WireVal::Bytes(p)) => dims.push(Err(
                                                        std::str::from_utf8(p).unwrap().to_string(),
                                                    )),
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (name, dims)
    }

    fn parse_tensor(bytes: &[u8]) -> (String, Vec<i64>, i64, Vec<f32>) {
        let mut name = String::new();
        let mut dims = Vec::new();
        let mut dtype = 0i64;
        let mut vals = Vec::new();
        for (f, v) in parse_fields(bytes).unwrap() {
            match (f, v) {
                (1, WireVal::Varint(d)) => dims.push(d as i64),
                (2, WireVal::Varint(dt)) => dtype = dt as i64,
                (8, WireVal::Bytes(b)) => name = std::str::from_utf8(b).unwrap().to_string(),
                (9, WireVal::Bytes(raw)) => {
                    assert_eq!(raw.len() % 4, 0);
                    for chunk in raw.chunks_exact(4) {
                        vals.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                }
                _ => {}
            }
        }
        (name, dims, dtype, vals)
    }

    fn fit_tiny_pinn(activation: Activation) -> MlpPinn {
        let xs: Vec<Vec<f64>> = (0..16)
            .map(|i| {
                let t = i as f64 / 15.0;
                vec![-1.0 + 3.0 * t, 0.5 + 2.0 * (t * 2.3).sin(), 4.0 * t * t]
            })
            .collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|x| 1.5 * x[0] - 0.7 * x[1] * x[1] + 0.3 * x[2] + 2.0)
            .collect();
        let cfg = PinnConfig {
            hidden: vec![8, 6],
            activation,
            epochs: 40,
            lr: 1e-2,
            lbfgs_iters: 10,
            seed: 123,
            ..Default::default()
        };
        MlpPinn::fit_data(&xs, &ys, &cfg).expect("tiny MlpPinn fit")
    }

    #[test]
    fn onnx_protobuf_wire_format_tanh_and_silu() {
        for (act, expected_ops) in [
            (
                Activation::Tanh,
                vec!["Mul", "Add", "Gemm", "Tanh", "Gemm", "Tanh", "Gemm"],
            ),
            (
                Activation::Silu,
                vec![
                    "Mul", "Add", "Gemm", "Sigmoid", "Mul", "Gemm", "Sigmoid", "Mul", "Gemm",
                ],
            ),
        ] {
            let pinn = fit_tiny_pinn(act);
            let bytes = pinn.to_onnx_bytes();
            let top = parse_fields(&bytes).expect("valid ModelProto wire format");

            let mut ir_ver = None;
            let mut opset_ver = None;
            let mut graph_bytes = None;
            for (f, v) in top {
                match (f, v) {
                    (1, WireVal::Varint(n)) => ir_ver = Some(n),
                    (7, WireVal::Bytes(b)) => graph_bytes = Some(b),
                    (8, WireVal::Bytes(op)) => {
                        for (of, ov) in parse_fields(op).unwrap() {
                            if let (2, WireVal::Varint(ver)) = (of, ov) {
                                opset_ver = Some(ver);
                            }
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(ir_ver, Some(8), "expected ONNX IR version 8");
            assert_eq!(opset_ver, Some(17), "expected ONNX opset 17");
            let gb = graph_bytes.expect("ModelProto missing GraphProto");

            let mut op_types = Vec::new();
            let mut inits: HashMap<String, (Vec<i64>, Vec<f32>)> = HashMap::new();
            let mut inputs = Vec::new();
            let mut outputs = Vec::new();
            for (gf, gv) in parse_fields(gb).unwrap() {
                match (gf, gv) {
                    (1, WireVal::Bytes(nb)) => {
                        let mut op = String::new();
                        let mut has_trans_b = false;
                        for (nf, nv) in parse_fields(nb).unwrap() {
                            match (nf, nv) {
                                (4, WireVal::Bytes(o)) => {
                                    op = std::str::from_utf8(o).unwrap().to_string();
                                }
                                (5, WireVal::Bytes(ab)) => {
                                    let mut aname = String::new();
                                    let mut aval = 0i64;
                                    let mut atype = 0i64;
                                    for (af, av) in parse_fields(ab).unwrap() {
                                        match (af, av) {
                                            (1, WireVal::Bytes(n)) => {
                                                aname = std::str::from_utf8(n).unwrap().to_string();
                                            }
                                            (3, WireVal::Varint(i)) => aval = i as i64,
                                            (20, WireVal::Varint(t)) => atype = t as i64,
                                            _ => {}
                                        }
                                    }
                                    if aname == "transB" && aval == 1 && atype == 2 {
                                        has_trans_b = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if op == "Gemm" {
                            assert!(has_trans_b, "Gemm node missing transB=1 attribute");
                        }
                        op_types.push(op);
                    }
                    (5, WireVal::Bytes(tb)) => {
                        let (tname, tdims, dtype, tvals) = parse_tensor(tb);
                        assert_eq!(dtype, 1, "initializer {tname} must be FLOAT");
                        let expected_len: usize = tdims.iter().map(|&d| d as usize).product();
                        assert_eq!(tvals.len(), expected_len, "initializer {tname} size mismatch");
                        inits.insert(tname, (tdims, tvals));
                    }
                    (11, WireVal::Bytes(vi)) => inputs.push(parse_value_info_shape(vi)),
                    (12, WireVal::Bytes(vi)) => outputs.push(parse_value_info_shape(vi)),
                    _ => {}
                }
            }

            assert_eq!(op_types, expected_ops);
            assert_eq!(inputs, vec![("x".to_string(), vec![Err("batch".to_string()), Ok(3)])]);
            assert_eq!(outputs, vec![("y".to_string(), vec![Err("batch".to_string()), Ok(1)])]);

            // Verify normalization constants and folded final-layer weights/bias.
            let (sc_dims, sc_vals) = &inits["x_scale"];
            assert_eq!(sc_dims, &[3]);
            for j in 0..3 {
                assert!((sc_vals[j] - (2.0 / pinn.x_span[j]) as f32).abs() < 1e-6);
            }
            let (w2_dims, w2_vals) = &inits["W2"];
            assert_eq!(w2_dims, &[1, 6]);
            let (_, _, w_last, b_last) = pinn.layer_weights_bias(2);
            for (j, &wv) in w_last.iter().enumerate() {
                assert!((w2_vals[j] - (wv * pinn.y_std) as f32).abs() < 1e-6);
            }
            let (b2_dims, b2_vals) = &inits["b2"];
            assert_eq!(b2_dims, &[1]);
            assert!((b2_vals[0] - (b_last[0] * pinn.y_std + pinn.y_mean) as f32).abs() < 1e-6);
        }
    }

    #[test]
    fn compiled_and_pinn_predict_batch_match_scalar_predict() {
        for act in [Activation::Tanh, Activation::Silu] {
            let pinn = fit_tiny_pinn(act);
            let test_xs: Vec<Vec<f64>> = (0..40)
                .map(|i| {
                    let s = i as f64 / 39.0;
                    vec![-1.0 + 3.0 * s, 0.5 + 1.5 * (3.1 * s).cos(), 3.5 * s]
                })
                .collect();
            let scalar: Vec<f64> = test_xs.iter().map(|x| pinn.predict(x)).collect();

            // Pure-Rust f64 batched forward pass matches scalar predict to machine precision.
            let batch_f64 = pinn.predict_batch(&test_xs);
            assert_eq!(batch_f64.len(), scalar.len());
            for (a, b) in batch_f64.iter().zip(scalar.iter()) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "MlpPinn::predict_batch mismatch ({act:?}): {a} vs {b}"
                );
            }

            // Explicit RustCpu backend matches to machine precision.
            let rust_compiled = pinn.compile_inference(InferenceBackend::RustCpu);
            assert_eq!(rust_compiled.active_provider(), "RustCpu");
            let rust_preds = rust_compiled.predict_batch(&test_xs).unwrap();
            for (a, b) in rust_preds.iter().zip(scalar.iter()) {
                assert!((a - b).abs() < 1e-12);
            }

            // Auto backend (ORT f32 if available, else RustCpu f64) matches within float32 tol.
            let auto_compiled = pinn.compile_inference(InferenceBackend::Auto);
            let auto_preds = auto_compiled.predict_batch(&test_xs).unwrap();
            assert_eq!(auto_preds.len(), scalar.len());
            let tol = if auto_compiled.is_ort_active() { 1e-4 } else { 1e-12 };
            for (a, b) in auto_preds.iter().zip(scalar.iter()) {
                assert!(
                    (a - b).abs() < tol,
                    "CompiledPinnInference ({}) mismatch ({act:?}): {a} vs {b}",
                    auto_compiled.active_provider()
                );
            }
        }
    }

    #[test]
    fn probe_missing_or_invalid_onnxruntime_is_graceful() {
        let bogus = Path::new("/nonexistent/openmultiphysics/libonnxruntime_missing.so");
        let info = probe_npu_runtime_at(Some(bogus));
        assert!(!info.available);
        assert_eq!(info.selected_provider, "RustCpu");
        assert!(info.error.is_some());
        assert!(info.available_providers.is_empty());

        // Also verify env-var override path does not panic when pointing to a missing library.
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        struct EnvRestore(Option<std::ffi::OsString>);
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                // SAFETY: caller holds `ENV_LOCK` for the duration of the guard.
                unsafe {
                    if let Some(val) = self.0.take() {
                        std::env::set_var("OMP_ONNXRUNTIME_LIB", val);
                    } else {
                        std::env::remove_var("OMP_ONNXRUNTIME_LIB");
                    }
                }
            }
        }
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvRestore(std::env::var_os("OMP_ONNXRUNTIME_LIB"));
        // SAFETY: serialized by `ENV_LOCK` within this unit test.
        unsafe {
            std::env::set_var("OMP_ONNXRUNTIME_LIB", bogus);
        }
        let env_info = probe_npu_runtime();
        let pinn = fit_tiny_pinn(Activation::Tanh);
        let compiled = pinn.compile_inference(InferenceBackend::Npu);
        drop(_restore);

        assert!(!env_info.available);
        assert_eq!(env_info.selected_provider, "RustCpu");
        assert_eq!(compiled.active_provider(), "RustCpu");
        let y = compiled.predict_batch(&[vec![0.0, 1.0, 2.0]]).unwrap();
        assert_eq!(y.len(), 1);
        assert!((y[0] - pinn.predict(&[0.0, 1.0, 2.0])).abs() < 1e-12);
    }
}
