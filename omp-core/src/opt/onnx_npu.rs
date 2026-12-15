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
use std::collections::{HashMap, HashSet};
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
const ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: c_int = 11;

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

struct OrtSessionState {
    session: *mut OrtSession,
    mem_info: *mut OrtMemoryInfo,
    buf_f32: Vec<f32>,
    buf_f64: Vec<f64>,
}

struct OrtSessionHandle {
    runtime: Arc<OrtRuntime>,
    state: Mutex<OrtSessionState>,
    provider: String,
    input_name: CString,
    output_name: CString,
}

// SAFETY: `OrtSessionHandle` holds an `Arc<OrtRuntime>` keeping the environment and library alive,
// and serializes `OrtApi::Run` calls and scratch buffer reuse via `Mutex`.
unsafe impl Send for OrtSessionHandle {}
unsafe impl Sync for OrtSessionHandle {}

impl Drop for OrtSessionHandle {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.lock() {
            if !guard.mem_info.is_null() {
                unsafe { (self.runtime.api.release_memory_info)(guard.mem_info) };
                guard.mem_info = ptr::null_mut();
            }
            if !guard.session.is_null() {
                unsafe { (self.runtime.api.release_session)(guard.session) };
                guard.session = ptr::null_mut();
            }
        }
    }
}

impl OrtSessionHandle {
    fn run_f32(&self, input_f32: &[f32], batch_size: usize, dim: usize) -> Result<Vec<f64>, String> {
        let api = &self.runtime.api;
        let sess_guard = self
            .state
            .lock()
            .map_err(|_| "ONNX Runtime session lock poisoned".to_string())?;
        let session = sess_guard.session;
        let mem_info = sess_guard.mem_info;
        if session.is_null() || mem_info.is_null() {
            return Err("ONNX Runtime session handle is null".to_string());
        }

        let shape: [i64; 2] = [batch_size as i64, dim as i64];
        let mut input_val_ptr: *mut OrtValue = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.create_tensor_with_data)(
                    mem_info,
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

    fn run_vector(
        &self,
        inputs: &[f64],
        shape: &[i64],
        input_is_f64: bool,
        output_is_f64: bool,
    ) -> Result<Vec<f64>, String> {
        let mut out = Vec::new();
        self.run_vector_into(inputs, shape, input_is_f64, output_is_f64, &mut out)?;
        Ok(out)
    }

    fn run_vector_into(
        &self,
        inputs: &[f64],
        shape: &[i64],
        input_is_f64: bool,
        output_is_f64: bool,
        out: &mut Vec<f64>,
    ) -> Result<(), String> {
        let api = &self.runtime.api;
        let mut sess_guard = self
            .state
            .lock()
            .map_err(|_| "ONNX Runtime session lock poisoned".to_string())?;
        let state = &mut *sess_guard;
        if state.session.is_null() || state.mem_info.is_null() {
            return Err("ONNX Runtime session handle is null".to_string());
        }

        // Reuse cached input conversion buffer while keeping it alive through `OrtApi::Run`.
        let (raw_ptr, byte_len, elem_type) = if input_is_f64 {
            state.buf_f64.clear();
            state.buf_f64.extend_from_slice(inputs);
            (
                state.buf_f64.as_mut_ptr() as *mut c_void,
                std::mem::size_of_val(state.buf_f64.as_slice()),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
            )
        } else {
            state.buf_f32.clear();
            state.buf_f32.extend(inputs.iter().map(|&v| v as f32));
            (
                state.buf_f32.as_mut_ptr() as *mut c_void,
                std::mem::size_of_val(state.buf_f32.as_slice()),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            )
        };

        let mut input_val_ptr: *mut OrtValue = ptr::null_mut();
        unsafe {
            api.check_status(
                (api.create_tensor_with_data)(
                    state.mem_info,
                    raw_ptr,
                    byte_len,
                    shape.as_ptr(),
                    shape.len(),
                    elem_type,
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
                    state.session,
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
        out.clear();
        if output_is_f64 {
            let out_slice =
                unsafe { std::slice::from_raw_parts(data_ptr as *const f64, elem_count) };
            out.extend_from_slice(out_slice);
        } else {
            let out_slice =
                unsafe { std::slice::from_raw_parts(data_ptr as *const f32, elem_count) };
            out.extend(out_slice.iter().map(|&v| v as f64));
        }
        Ok(())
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
    try_create_ort_session_named(rt, model_bytes, candidate, "x", "y")
}

fn try_create_ort_session_named(
    rt: &Arc<OrtRuntime>,
    model_bytes: &[u8],
    candidate: EpCandidate,
    input_name: &str,
    output_name: &str,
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

    let c_in = CString::new(input_name)
        .map_err(|_| format!("ONNX input tensor name '{input_name}' contains an interior NUL"))?;
    let c_out = CString::new(output_name)
        .map_err(|_| format!("ONNX output tensor name '{output_name}' contains an interior NUL"))?;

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
    let mut mem_info_guard = OrtMemoryInfoGuard { api, ptr: mem_info_ptr };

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
    let mem_info = mem_info_guard.ptr;
    mem_info_guard.ptr = ptr::null_mut();

    Ok(OrtSessionHandle {
        runtime: Arc::clone(rt),
        state: Mutex::new(OrtSessionState {
            session: sess_ptr,
            mem_info,
            buf_f32: Vec::new(),
            buf_f64: Vec::new(),
        }),
        provider: candidate.provider_name().to_string(),
        input_name: c_in,
        output_name: c_out,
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

// -----------------------------------------------------------------------------------------
// Minimal Protobuf Wire Decoder (for inspecting arbitrary ONNX ModelProto I/O metadata)
// -----------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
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
            return Err("ONNX protobuf varint overflow".into());
        }
    }
    Err("truncated ONNX protobuf varint".into())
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
                    return Err("truncated ONNX protobuf length-delimited field".into());
                }
                out.push((field, WireVal::Bytes(&buf[pos..pos + len])));
                pos += len;
            }
            1 => {
                if pos + 8 > buf.len() {
                    return Err("truncated ONNX protobuf fixed64".into());
                }
                pos += 8;
            }
            5 => {
                if pos + 4 > buf.len() {
                    return Err("truncated ONNX protobuf fixed32".into());
                }
                pos += 4;
            }
            _ => return Err(format!("unsupported ONNX protobuf wire type {wt}")),
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct OnnxValueMeta {
    name: String,
    elem_type: i64,
    dims: Vec<Option<i64>>,
}

#[derive(Clone, Debug)]
struct OnnxIoMeta {
    input: OnnxValueMeta,
    output: OnnxValueMeta,
}

fn parse_value_info_meta(bytes: &[u8]) -> Result<OnnxValueMeta, String> {
    let mut name = String::new();
    let mut elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as i64;
    let mut dims = Vec::new();
    for (f, v) in parse_fields(bytes)? {
        match (f, v) {
            (1, WireVal::Bytes(b)) => {
                name = std::str::from_utf8(b)
                    .map_err(|e| format!("invalid UTF-8 tensor name in ONNX graph: {e}"))?
                    .to_string();
            }
            (2, WireVal::Bytes(tp)) => {
                for (tf, tv) in parse_fields(tp)? {
                    if let (1, WireVal::Bytes(tt)) = (tf, tv) {
                        for (ttf, ttv) in parse_fields(tt)? {
                            if let (1, WireVal::Varint(et)) = (ttf, ttv) {
                                elem_type = et as i64;
                            } else if let (2, WireVal::Bytes(sh)) = (ttf, ttv) {
                                for (sf, sv) in parse_fields(sh)? {
                                    if let (1, WireVal::Bytes(dm)) = (sf, sv) {
                                        let mut dim_val: Option<i64> = None;
                                        for (df, dv) in parse_fields(dm)? {
                                            if let (1, WireVal::Varint(n)) = (df, dv) {
                                                let iv = n as i64;
                                                if iv > 0 {
                                                    dim_val = Some(iv);
                                                }
                                            }
                                        }
                                        dims.push(dim_val);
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
    Ok(OnnxValueMeta { name, elem_type, dims })
}

fn parse_onnx_io_meta(model_bytes: &[u8]) -> Result<OnnxIoMeta, String> {
    let mut graph_bytes: Option<&[u8]> = None;
    for (f, v) in parse_fields(model_bytes)? {
        if let (7, WireVal::Bytes(gb)) = (f, v) {
            graph_bytes = Some(gb);
        }
    }
    let gb = graph_bytes.ok_or_else(|| "ONNX ModelProto is missing GraphProto (field 7)".to_string())?;

    let mut init_names: HashSet<String> = HashSet::new();
    let mut raw_inputs: Vec<OnnxValueMeta> = Vec::new();
    let mut raw_outputs: Vec<OnnxValueMeta> = Vec::new();

    for (gf, gv) in parse_fields(gb)? {
        match (gf, gv) {
            (5, WireVal::Bytes(tb)) => {
                for (tf, tv) in parse_fields(tb)? {
                    if let (8, WireVal::Bytes(nb)) = (tf, tv)
                        && let Ok(s) = std::str::from_utf8(nb)
                    {
                        init_names.insert(s.to_string());
                    }
                }
            }
            (11, WireVal::Bytes(vi)) => raw_inputs.push(parse_value_info_meta(vi)?),
            (12, WireVal::Bytes(vi)) => raw_outputs.push(parse_value_info_meta(vi)?),
            _ => {}
        }
    }

    let input = raw_inputs
        .into_iter()
        .find(|m| !m.name.is_empty() && !init_names.contains(&m.name))
        .ok_or_else(|| "ONNX graph has no non-initializer input tensor".to_string())?;
    let output = raw_outputs
        .into_iter()
        .find(|m| !m.name.is_empty())
        .ok_or_else(|| "ONNX graph has no output tensor".to_string())?;

    let check_dtype = |label: &str, et: i64| -> Result<(), String> {
        if et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as i64
            || et == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64
        {
            Ok(())
        } else {
            Err(format!(
                "ONNX {label} tensor element type {et} is not supported (expected FLOAT=1 or DOUBLE=11)"
            ))
        }
    };
    check_dtype("input", input.elem_type)?;
    check_dtype("output", output.elem_type)?;

    Ok(OnnxIoMeta { input, output })
}

fn static_feature_dim(dims: &[Option<i64>]) -> Option<usize> {
    if dims.is_empty() {
        return None;
    }
    if dims.len() == 1 {
        return dims[0].filter(|&d| d > 0).map(|d| d as usize);
    }
    // Single-sample feature dim only applies when the leading batch dimension is dynamic
    // (`None`) or fixed to 1 (`Some(1)`); guard fixed static batch sizes > 1 (or <= 0).
    if let Some(batch) = dims[0]
        && batch != 1
    {
        return None;
    }
    // For batch-leading shapes like [batch, n] or [1, n], return the product of trailing static dims.
    let mut prod = 1usize;
    for d in &dims[1..] {
        let v = (*d)?;
        if v <= 0 {
            return None;
        }
        prod = prod.checked_mul(v as usize)?;
    }
    Some(prod)
}

fn resolve_input_shape(dims: &[Option<i64>], n_in: usize) -> Result<Vec<i64>, String> {
    if dims.is_empty() {
        return Ok(vec![1, n_in as i64]);
    }
    if dims.len() == 1 {
        if let Some(expected) = dims[0]
            && expected as usize != n_in
        {
            return Err(format!(
                "ONNX input length mismatch: model expects {expected}, got {n_in}"
            ));
        }
        return Ok(vec![n_in as i64]);
    }
    // Rank >= 2: set leading batch / dynamic dims to 1; resolve last dim if dynamic.
    let mut shape: Vec<i64> = dims.iter().map(|d| d.unwrap_or(1)).collect();
    if dims.last().copied().flatten().is_none() {
        let prefix_prod: usize = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d.max(1) as usize))
            .ok_or_else(|| "ONNX input shape overflow".to_string())?;
        if prefix_prod == 0 || !n_in.is_multiple_of(prefix_prod) {
            return Err(format!(
                "ONNX input length {n_in} is not divisible by leading shape product {prefix_prod}"
            ));
        }
        shape[dims.len() - 1] = (n_in / prefix_prod) as i64;
    }
    let total: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d.max(0) as usize))
        .ok_or_else(|| "ONNX input shape overflow".to_string())?;
    if total != n_in {
        return Err(format!(
            "ONNX input length mismatch: model expects {total} elements (shape {shape:?}), got {n_in}"
        ));
    }
    Ok(shape)
}

// -----------------------------------------------------------------------------------------
// Generic Policy / Surrogate Inference Session (ONNX Runtime + Pure-Rust JSON MLP Fallback)
// -----------------------------------------------------------------------------------------

/// Activation function supported by the pure-Rust JSON MLP policy format ([`JsonMlpSpec`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PolicyActivation {
    /// Identity / linear pass-through: $f(z) = z$.
    #[default]
    #[serde(alias = "none", alias = "identity", alias = "Linear", alias = "Identity")]
    Linear,
    /// Rectified linear unit: $f(z) = \max(0, z)$.
    #[serde(alias = "ReLU")]
    Relu,
    /// Hyperbolic tangent: $f(z) = \tanh(z)$.
    #[serde(alias = "Tanh")]
    Tanh,
    /// Logistic sigmoid: $f(z) = (1 + e^{-z})^{-1}$.
    #[serde(alias = "Sigmoid")]
    Sigmoid,
    /// SiLU / Swish: $f(z) = z \cdot (1 + e^{-z})^{-1}$.
    #[serde(alias = "SiLU", alias = "swish", alias = "Swish")]
    Silu,
    /// Exponential linear unit ($\alpha = 1$): $f(z) = z$ for $z \ge 0$, else $e^z - 1$.
    #[serde(alias = "ELU")]
    Elu,
    /// Gaussian error linear unit (tanh approximation):
    /// $f(z) = \tfrac{1}{2} z \bigl(1 + \tanh(\sqrt{2/\pi}\,(z + 0.044715\,z^3))\bigr)$.
    #[serde(alias = "GELU")]
    Gelu,
}

#[inline]
fn eval_policy_activation(z: f64, act: PolicyActivation) -> f64 {
    match act {
        PolicyActivation::Linear => z,
        PolicyActivation::Relu => z.max(0.0),
        PolicyActivation::Tanh => z.tanh(),
        PolicyActivation::Sigmoid => {
            if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            }
        }
        PolicyActivation::Silu => z * eval_policy_activation(z, PolicyActivation::Sigmoid),
        PolicyActivation::Elu => {
            if z >= 0.0 {
                z
            } else {
                z.exp_m1()
            }
        }
        PolicyActivation::Gelu => {
            const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
            0.5 * z * (1.0 + (SQRT_2_OVER_PI * (z + 0.044715 * z * z * z)).tanh())
        }
    }
}

/// Weight matrix JSON encoding: either 2D row-major `[[w_00, ...], ...]` (`[out_dim][in_dim]`,
/// matching PyTorch `Linear.weight`) or flat row-major `[w_00, ...]` of length `out_dim * in_dim`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WeightMatrix {
    Rows(Vec<Vec<f64>>),
    Flat(Vec<f64>),
}

/// Single dense layer specification for [`JsonMlpSpec`]: $y = f(W x + b)$.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonMlpLayerSpec {
    /// Weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
    pub weights: WeightMatrix,
    /// Bias vector $b \in \mathbb{R}^{d_{\text{out}}}$ (optional when `weights` is 2D; defaults to zeros).
    #[serde(default)]
    pub bias: Vec<f64>,
    /// Elementwise activation applied after $W x + b$ (defaults to `linear`).
    #[serde(default)]
    pub activation: PolicyActivation,
}

/// Pure-Rust JSON MLP policy/surrogate specification.
///
/// Evaluated without `libonnxruntime` as:
/// 1. Optional observation standardization: $\tilde{x}_j = (x_j - \mu_j) / \sigma_j$.
/// 2. Sequential dense layers: $h^{(l+1)} = f_l(W^{(l)} h^{(l)} + b^{(l)})$.
/// 3. Optional output affine scaling: $y_k = s_k h^{(L)}_k + c_k$.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonMlpSpec {
    /// Optional observation mean vector $\mu \in \mathbb{R}^{d_{\text{in}}}$.
    #[serde(default)]
    pub obs_mean: Option<Vec<f64>>,
    /// Optional observation standard deviation vector $\sigma \in \mathbb{R}^{d_{\text{in}}}$ ($\sigma_j > 0$).
    #[serde(default)]
    pub obs_std: Option<Vec<f64>>,
    /// Optional action/output multiplicative scale $s \in \mathbb{R}^{d_{\text{out}}}$.
    #[serde(default)]
    pub act_scale: Option<Vec<f64>>,
    /// Optional action/output additive bias $c \in \mathbb{R}^{d_{\text{out}}}$.
    #[serde(default)]
    pub act_bias: Option<Vec<f64>>,
    /// Ordered list of dense layers.
    pub layers: Vec<JsonMlpLayerSpec>,
}

#[derive(Clone, Debug)]
struct RustMlpLayer {
    in_dim: usize,
    out_dim: usize,
    /// Row-major weights `[out_dim, in_dim]`.
    weights: Vec<f64>,
    bias: Vec<f64>,
    activation: PolicyActivation,
}

#[derive(Clone, Debug)]
struct RustMlpModel {
    in_dim: usize,
    out_dim: usize,
    obs_mean: Option<Vec<f64>>,
    obs_std: Option<Vec<f64>>,
    act_scale: Option<Vec<f64>>,
    act_bias: Option<Vec<f64>>,
    layers: Vec<RustMlpLayer>,
}

impl RustMlpModel {
    fn from_spec(spec: &JsonMlpSpec) -> Result<Self, String> {
        if spec.layers.is_empty() {
            return Err("JSON MLP spec must contain at least one layer".to_string());
        }
        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut expected_in: Option<usize> = None;

        for (idx, layer) in spec.layers.iter().enumerate() {
            let (in_dim, out_dim, weights, bias) = match &layer.weights {
                WeightMatrix::Rows(rows) => {
                    let out_dim = rows.len();
                    if out_dim == 0 {
                        return Err(format!("JSON MLP layer {idx} has empty weight matrix"));
                    }
                    let in_dim = rows[0].len();
                    if in_dim == 0 {
                        return Err(format!("JSON MLP layer {idx} has zero input columns"));
                    }
                    let mut flat = Vec::with_capacity(out_dim * in_dim);
                    for (r, row) in rows.iter().enumerate() {
                        if row.len() != in_dim {
                            return Err(format!(
                                "JSON MLP layer {idx} row {r} has {} cols, expected {in_dim}",
                                row.len()
                            ));
                        }
                        flat.extend_from_slice(row);
                    }
                    let bias = if layer.bias.is_empty() {
                        vec![0.0; out_dim]
                    } else if layer.bias.len() == out_dim {
                        layer.bias.clone()
                    } else {
                        return Err(format!(
                            "JSON MLP layer {idx} bias length {} != output dim {out_dim}",
                            layer.bias.len()
                        ));
                    };
                    (in_dim, out_dim, flat, bias)
                }
                WeightMatrix::Flat(vals) => {
                    let out_dim = layer.bias.len();
                    if out_dim == 0 {
                        return Err(format!(
                            "JSON MLP layer {idx} with flat weights must specify non-empty bias"
                        ));
                    }
                    if vals.is_empty() || !vals.len().is_multiple_of(out_dim) {
                        return Err(format!(
                            "JSON MLP layer {idx} flat weight count {} is not a positive multiple of bias length {out_dim}",
                            vals.len()
                        ));
                    }
                    let in_dim = vals.len() / out_dim;
                    (in_dim, out_dim, vals.clone(), layer.bias.clone())
                }
            };

            if !weights.iter().all(|v| v.is_finite()) || !bias.iter().all(|v| v.is_finite()) {
                return Err(format!("JSON MLP layer {idx} contains non-finite weights or biases"));
            }
            if let Some(prev_out) = expected_in
                && in_dim != prev_out
            {
                return Err(format!(
                    "JSON MLP layer {idx} input dim {in_dim} does not match previous layer output dim {prev_out}"
                ));
            }
            expected_in = Some(out_dim);
            layers.push(RustMlpLayer {
                in_dim,
                out_dim,
                weights,
                bias,
                activation: layer.activation,
            });
        }

        let in_dim = layers[0].in_dim;
        let out_dim = layers.last().unwrap().out_dim;

        if let Some(m) = &spec.obs_mean {
            if m.len() != in_dim || !m.iter().all(|v| v.is_finite()) {
                return Err(format!("JSON MLP obs_mean must have {in_dim} finite values"));
            }
        }
        if let Some(s) = &spec.obs_std {
            if s.len() != in_dim || !s.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(format!("JSON MLP obs_std must have {in_dim} finite positive values"));
            }
        }
        if let Some(s) = &spec.act_scale {
            if s.len() != out_dim || !s.iter().all(|v| v.is_finite()) {
                return Err(format!("JSON MLP act_scale must have {out_dim} finite values"));
            }
        }
        if let Some(b) = &spec.act_bias {
            if b.len() != out_dim || !b.iter().all(|v| v.is_finite()) {
                return Err(format!("JSON MLP act_bias must have {out_dim} finite values"));
            }
        }

        Ok(Self {
            in_dim,
            out_dim,
            obs_mean: spec.obs_mean.clone(),
            obs_std: spec.obs_std.clone(),
            act_scale: spec.act_scale.clone(),
            act_bias: spec.act_bias.clone(),
            layers,
        })
    }

    fn eval(&self, inputs: &[f64]) -> Result<Vec<f64>, String> {
        let mut cur = Vec::with_capacity(self.in_dim);
        let mut next = Vec::new();
        let mut out = Vec::with_capacity(self.out_dim);
        self.eval_into(inputs, &mut cur, &mut next, &mut out)?;
        Ok(out)
    }

    fn eval_into(
        &self,
        inputs: &[f64],
        cur: &mut Vec<f64>,
        next: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), String> {
        if inputs.len() != self.in_dim {
            return Err(format!(
                "MLP policy input length mismatch: expected {}, got {}",
                self.in_dim,
                inputs.len()
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err("MLP policy received non-finite input".to_string());
        }

        cur.clear();
        cur.extend_from_slice(inputs);
        if let Some(mean) = &self.obs_mean {
            for (x, &m) in cur.iter_mut().zip(mean.iter()) {
                *x -= m;
            }
        }
        if let Some(std) = &self.obs_std {
            for (x, &s) in cur.iter_mut().zip(std.iter()) {
                *x /= s;
            }
        }

        for layer in &self.layers {
            next.clear();
            next.reserve(layer.out_dim);
            let fin = layer.in_dim;
            for r in 0..layer.out_dim {
                let row = &layer.weights[r * fin..(r + 1) * fin];
                let mut acc = layer.bias[r];
                for c in 0..fin {
                    acc += row[c] * cur[c];
                }
                next.push(eval_policy_activation(acc, layer.activation));
            }
            std::mem::swap(cur, next);
        }

        if let Some(scale) = &self.act_scale {
            for (y, &s) in cur.iter_mut().zip(scale.iter()) {
                *y *= s;
            }
        }
        if let Some(bias) = &self.act_bias {
            for (y, &b) in cur.iter_mut().zip(bias.iter()) {
                *y += b;
            }
        }
        if !cur.iter().all(|v| v.is_finite()) {
            return Err("MLP policy produced non-finite output".to_string());
        }
        out.clear();
        out.extend_from_slice(cur);
        Ok(())
    }
}

/// Encodes a [`JsonMlpSpec`] as an ONNX IR v8, opset 17 float32 `ModelProto` with input `"obs"`
/// (`["batch", in_dim]`) and output `"action"` (`["batch", out_dim]`).
///
/// Supports `Linear`, `Relu`, `Tanh`, `Sigmoid`, `Silu`, and `Elu` activations.
pub fn encode_json_mlp_onnx(spec: &JsonMlpSpec) -> Result<Vec<u8>, String> {
    let model = RustMlpModel::from_spec(spec)?;
    let mut initializers: Vec<Vec<u8>> = Vec::new();
    let mut nodes: Vec<Vec<u8>> = Vec::new();

    let mut prev = "obs".to_string();
    if let Some(mean) = &model.obs_mean {
        let neg_mean: Vec<f32> = mean.iter().map(|&v| (-v) as f32).collect();
        initializers.push(encode_tensor_f32("obs_neg_mean", &[model.in_dim as i64], &neg_mean));
        nodes.push(encode_node("Add", "obs_center", &[&prev, "obs_neg_mean"], &["obs_c"], &[]));
        prev = "obs_c".to_string();
    }
    if let Some(std) = &model.obs_std {
        let inv_std: Vec<f32> = std.iter().map(|&v| (1.0 / v) as f32).collect();
        initializers.push(encode_tensor_f32("obs_inv_std", &[model.in_dim as i64], &inv_std));
        nodes.push(encode_node("Mul", "obs_scale", &[&prev, "obs_inv_std"], &["obs_s"], &[]));
        prev = "obs_s".to_string();
    }

    let trans_b = encode_attr_int("transB", 1);
    let n_layers = model.layers.len();
    let has_post = model.act_scale.is_some() || model.act_bias.is_some();

    for (l, layer) in model.layers.iter().enumerate() {
        let w_name = format!("W{l}");
        let b_name = format!("b{l}");
        let w_f32: Vec<f32> = layer.weights.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = layer.bias.iter().map(|&v| v as f32).collect();
        initializers.push(encode_tensor_f32(
            &w_name,
            &[layer.out_dim as i64, layer.in_dim as i64],
            &w_f32,
        ));
        initializers.push(encode_tensor_f32(&b_name, &[layer.out_dim as i64], &b_f32));

        let is_final_tensor = l + 1 == n_layers && !has_post;
        let z_name = if is_final_tensor && layer.activation == PolicyActivation::Linear {
            "action".to_string()
        } else {
            format!("z{l}")
        };
        nodes.push(encode_node(
            "Gemm",
            &format!("gemm_{l}"),
            &[&prev, &w_name, &b_name],
            &[&z_name],
            std::slice::from_ref(&trans_b),
        ));

        let h_name = if is_final_tensor {
            "action".to_string()
        } else {
            format!("h{l}")
        };
        match layer.activation {
            PolicyActivation::Linear => {
                prev = z_name;
            }
            PolicyActivation::Relu => {
                nodes.push(encode_node("Relu", &format!("relu_{l}"), &[&z_name], &[&h_name], &[]));
                prev = h_name;
            }
            PolicyActivation::Tanh => {
                nodes.push(encode_node("Tanh", &format!("tanh_{l}"), &[&z_name], &[&h_name], &[]));
                prev = h_name;
            }
            PolicyActivation::Sigmoid => {
                nodes.push(encode_node(
                    "Sigmoid",
                    &format!("sigmoid_{l}"),
                    &[&z_name],
                    &[&h_name],
                    &[],
                ));
                prev = h_name;
            }
            PolicyActivation::Silu => {
                let sig = format!("sig{l}");
                nodes.push(encode_node(
                    "Sigmoid",
                    &format!("sigmoid_{l}"),
                    &[&z_name],
                    &[&sig],
                    &[],
                ));
                nodes.push(encode_node(
                    "Mul",
                    &format!("silu_{l}"),
                    &[&z_name, &sig],
                    &[&h_name],
                    &[],
                ));
                prev = h_name;
            }
            PolicyActivation::Elu => {
                nodes.push(encode_node("Elu", &format!("elu_{l}"), &[&z_name], &[&h_name], &[]));
                prev = h_name;
            }
            PolicyActivation::Gelu => {
                return Err("encode_json_mlp_onnx does not emit opset-17 Gelu (use pure-Rust JSON or export Gelu from opset 20+)".to_string());
            }
        }
    }

    if let Some(scale) = &model.act_scale {
        let s_f32: Vec<f32> = scale.iter().map(|&v| v as f32).collect();
        initializers.push(encode_tensor_f32("act_scale", &[model.out_dim as i64], &s_f32));
        let out_name = if model.act_bias.is_some() { "act_s" } else { "action" };
        nodes.push(encode_node("Mul", "act_mul", &[&prev, "act_scale"], &[out_name], &[]));
        prev = out_name.to_string();
    }
    if let Some(bias) = &model.act_bias {
        let b_f32: Vec<f32> = bias.iter().map(|&v| v as f32).collect();
        initializers.push(encode_tensor_f32("act_bias", &[model.out_dim as i64], &b_f32));
        nodes.push(encode_node("Add", "act_add", &[&prev, "act_bias"], &["action"], &[]));
    }

    let mut graph = Vec::with_capacity(1024);
    for node in &nodes {
        write_bytes_field(&mut graph, 1, node);
    }
    write_string_field(&mut graph, 2, "mlp_policy");
    for init in &initializers {
        write_bytes_field(&mut graph, 5, init);
    }
    write_bytes_field(
        &mut graph,
        11,
        &encode_value_info_2d_f32("obs", "batch", model.in_dim as i64),
    );
    write_bytes_field(
        &mut graph,
        12,
        &encode_value_info_2d_f32("action", "batch", model.out_dim as i64),
    );

    let mut opset = Vec::with_capacity(8);
    write_string_field(&mut opset, 1, "");
    write_varint_field(&mut opset, 2, 17);

    let mut out = Vec::with_capacity(graph.len() + 64);
    write_varint_field(&mut out, 1, 8);
    write_string_field(&mut out, 2, "OpenMultiPhysics");
    write_string_field(&mut out, 3, env!("CARGO_PKG_VERSION"));
    write_varint_field(&mut out, 5, 1);
    write_bytes_field(&mut out, 7, &graph);
    write_bytes_field(&mut out, 8, &opset);
    Ok(out)
}

struct OrtPolicySession {
    handle: OrtSessionHandle,
    meta: OnnxIoMeta,
    in_dim: Option<usize>,
    out_dim: Option<usize>,
    fixed_shape: Option<Vec<i64>>,
    input_is_f64: bool,
    output_is_f64: bool,
}

#[derive(Clone, Default)]
struct MlpScratch {
    cur: Vec<f64>,
    next: Vec<f64>,
}

#[derive(Clone)]
enum SessionBackend {
    Ort(Arc<OrtPolicySession>),
    RustMlp(Arc<RustMlpModel>),
}

/// Generic 1D vector inference session for arbitrary `.onnx` MLP/policy models (float32 or float64,
/// loaded dynamically via `libloading` ONNX Runtime) and pure-Rust `.json` MLP weights.
///
/// Designed for closed-loop control policies (`ctl_onnx`) and lightweight vector inference where
/// zero compile-time native dependencies and out-of-the-box pure-Rust fallback are required.
#[derive(Clone)]
pub struct OnnxModelSession {
    backend: SessionBackend,
    scratch: MlpScratch,
}

impl fmt::Debug for OnnxModelSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backend {
            SessionBackend::Ort(s) => f
                .debug_struct("OnnxModelSession::Ort")
                .field("provider", &s.handle.provider)
                .field("input", &s.meta.input.name)
                .field("output", &s.meta.output.name)
                .field("in_dim", &s.in_dim)
                .field("out_dim", &s.out_dim)
                .finish(),
            SessionBackend::RustMlp(m) => f
                .debug_struct("OnnxModelSession::RustMlp")
                .field("in_dim", &m.in_dim)
                .field("out_dim", &m.out_dim)
                .field("layers", &m.layers.len())
                .finish(),
        }
    }
}

impl OnnxModelSession {
    /// Loads a policy/MLP model from a `.onnx` file (via dynamically loaded ONNX Runtime,
    /// preferring low-latency CPU execution) or a pure-Rust `.json` MLP weights file.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        Self::load_file_with_backend(path, InferenceBackend::OnnxCpu)
    }

    /// Loads a model from `path` using the requested [`InferenceBackend`] for `.onnx` files
    /// (`.json` files always execute on the pure-Rust f64 MLP engine).
    pub fn load_file_with_backend(path: &Path, backend: InferenceBackend) -> Result<Self, String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("failed to read model file '{}': {e}", path.display()))?;
        let is_json_ext = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let first_non_ws = raw.iter().copied().find(|b| !b.is_ascii_whitespace());
        if is_json_ext || first_non_ws == Some(b'{') {
            let text = std::str::from_utf8(&raw)
                .map_err(|e| format!("JSON MLP file '{}' is not valid UTF-8: {e}", path.display()))?;
            Self::load_json_str(text)
        } else {
            Self::load_onnx_bytes(&raw, backend)
        }
    }

    /// Loads an arbitrary single-input/single-output float32 or float64 `.onnx` model from bytes
    /// via the dynamic `libloading` ONNX Runtime loader.
    pub fn load_onnx_bytes(model_bytes: &[u8], backend: InferenceBackend) -> Result<Self, String> {
        let meta = parse_onnx_io_meta(model_bytes)?;
        let rt = load_ort_runtime_explicit(None).map_err(|info| {
            format!(
                "ONNX Runtime shared library is not available ({}); set OMP_ONNXRUNTIME_LIB or use pure-Rust JSON MLP weights (.json / weights_json)",
                info.error.unwrap_or_else(|| "not found".to_string())
            )
        })?;

        let mut candidates = provider_candidates(backend, &rt.info);
        // Float64 tensors are universally supported on CPU EP; ensure CPU EP is always tried.
        let needs_f64 = meta.input.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64
            || meta.output.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64;
        if needs_f64 {
            candidates = vec![EpCandidate::Cpu];
        } else if candidates.is_empty() && rt.info.has_cpu {
            candidates.push(EpCandidate::Cpu);
        }
        if candidates.is_empty() {
            return Err("ONNX Runtime reported no usable execution providers".to_string());
        }

        let mut last_err = "no ONNX Runtime execution provider succeeded".to_string();
        for cand in candidates {
            match try_create_ort_session_named(
                &rt,
                model_bytes,
                cand,
                &meta.input.name,
                &meta.output.name,
            ) {
                Ok(handle) => {
                    let in_dim = static_feature_dim(&meta.input.dims);
                    let out_dim = static_feature_dim(&meta.output.dims);
                    let fixed_shape = in_dim.and_then(|d| resolve_input_shape(&meta.input.dims, d).ok());
                    let input_is_f64 =
                        meta.input.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64;
                    let output_is_f64 =
                        meta.output.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64;
                    return Ok(Self {
                        backend: SessionBackend::Ort(Arc::new(OrtPolicySession {
                            handle,
                            meta,
                            in_dim,
                            out_dim,
                            fixed_shape,
                            input_is_f64,
                            output_is_f64,
                        })),
                        scratch: MlpScratch::default(),
                    });
                }
                Err(e) => last_err = e,
            }
        }
        Err(format!("failed to create ONNX Runtime session: {last_err}"))
    }

    /// Parses and validates a pure-Rust JSON MLP weights string (`{"layers": [...]}`).
    pub fn load_json_str(json: &str) -> Result<Self, String> {
        let spec: JsonMlpSpec = serde_json::from_str(json.trim())
            .map_err(|e| format!("invalid JSON MLP weights: {e}"))?;
        Self::from_json_spec(&spec)
    }

    /// Builds a pure-Rust MLP inference session directly from a [`JsonMlpSpec`].
    pub fn from_json_spec(spec: &JsonMlpSpec) -> Result<Self, String> {
        let model = RustMlpModel::from_spec(spec)?;
        Ok(Self {
            backend: SessionBackend::RustMlp(Arc::new(model)),
            scratch: MlpScratch {
                cur: Vec::with_capacity(64),
                next: Vec::with_capacity(64),
            },
        })
    }

    /// Evaluates the model on a 1D input vector `inputs`, writing outputs into `out` and reusing
    /// cached session scratch buffers (zero heap allocations after warmup).
    pub fn eval_into(&mut self, inputs: &[f64], out: &mut Vec<f64>) -> Result<(), String> {
        match &self.backend {
            SessionBackend::RustMlp(model) => {
                model.eval_into(inputs, &mut self.scratch.cur, &mut self.scratch.next, out)
            }
            SessionBackend::Ort(sess) => {
                if !inputs.iter().all(|v| v.is_finite()) {
                    return Err("ONNX policy received non-finite input".to_string());
                }
                if let (Some(expected), Some(shape)) = (sess.in_dim, sess.fixed_shape.as_ref())
                    && inputs.len() == expected
                {
                    sess.handle.run_vector_into(
                        inputs,
                        shape,
                        sess.input_is_f64,
                        sess.output_is_f64,
                        out,
                    )?;
                } else {
                    let shape = resolve_input_shape(&sess.meta.input.dims, inputs.len())?;
                    sess.handle.run_vector_into(
                        inputs,
                        &shape,
                        sess.input_is_f64,
                        sess.output_is_f64,
                        out,
                    )?;
                }
                if !out.iter().all(|v| v.is_finite()) {
                    return Err("ONNX policy produced non-finite output".to_string());
                }
                Ok(())
            }
        }
    }

    /// Evaluates the model on a 1D input vector `inputs` and returns the 1D output vector.
    pub fn eval(&mut self, inputs: &[f64]) -> Result<Vec<f64>, String> {
        let mut out = Vec::new();
        self.eval_into(inputs, &mut out)?;
        Ok(out)
    }

    /// Shared-reference variant of [`Self::eval`] (ONNX Runtime execution is mutex-synchronized).
    pub fn eval_ref(&self, inputs: &[f64]) -> Result<Vec<f64>, String> {
        match &self.backend {
            SessionBackend::RustMlp(model) => model.eval(inputs),
            SessionBackend::Ort(sess) => {
                if !inputs.iter().all(|v| v.is_finite()) {
                    return Err("ONNX policy received non-finite input".to_string());
                }
                let out = if let (Some(expected), Some(shape)) = (sess.in_dim, sess.fixed_shape.as_ref())
                    && inputs.len() == expected
                {
                    sess.handle.run_vector(inputs, shape, sess.input_is_f64, sess.output_is_f64)?
                } else {
                    let shape = resolve_input_shape(&sess.meta.input.dims, inputs.len())?;
                    sess.handle.run_vector(inputs, &shape, sess.input_is_f64, sess.output_is_f64)?
                };
                if !out.iter().all(|v| v.is_finite()) {
                    return Err("ONNX policy produced non-finite output".to_string());
                }
                Ok(out)
            }
        }
    }

    /// Static input feature dimension if known (`Some` for JSON MLPs and static-shape ONNX graphs).
    pub fn input_dim(&self) -> Option<usize> {
        match &self.backend {
            SessionBackend::RustMlp(m) => Some(m.in_dim),
            SessionBackend::Ort(s) => s.in_dim,
        }
    }

    /// Static output feature dimension if known.
    pub fn output_dim(&self) -> Option<usize> {
        match &self.backend {
            SessionBackend::RustMlp(m) => Some(m.out_dim),
            SessionBackend::Ort(s) => s.out_dim,
        }
    }

    /// Name of the active inference backend (`"RustMlp"` or ONNX Runtime EP name).
    pub fn backend_name(&self) -> &str {
        match &self.backend {
            SessionBackend::RustMlp(_) => "RustMlp",
            SessionBackend::Ort(s) => &s.handle.provider,
        }
    }

    /// Returns `true` when backed by a dynamically loaded ONNX Runtime session.
    pub fn is_ort(&self) -> bool {
        matches!(self.backend, SessionBackend::Ort(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::pinn::PinnConfig;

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

    #[test]
    fn onnx_model_session_json_mlp_and_onnx_roundtrip() {
        // 2-input -> 2-hidden (tanh) -> 2-output (linear) with obs standardization and act scaling.
        let json = r#"{
            "obs_mean": [1.0, -2.0],
            "obs_std": [2.0, 4.0],
            "act_scale": [3.0, 0.5],
            "act_bias": [0.25, -1.0],
            "layers": [
                {
                    "weights": [[1.0, -0.5], [0.25, 2.0]],
                    "bias": [0.1, -0.2],
                    "activation": "tanh"
                },
                {
                    "weights": [[0.8, -0.4], [-0.3, 1.2]],
                    "bias": [0.05, 0.15],
                    "activation": "linear"
                }
            ]
        }"#;

        let mut sess = OnnxModelSession::load_json_str(json).expect("load JSON MLP");
        assert!(!sess.is_ort());
        assert_eq!(sess.backend_name(), "RustMlp");
        assert_eq!(sess.input_dim(), Some(2));
        assert_eq!(sess.output_dim(), Some(2));

        let x = [3.0, 2.0];
        let y = sess.eval(&x).expect("eval JSON MLP");
        // Analytic forward pass:
        // x_norm = [(3-1)/2, (2-(-2))/4] = [1.0, 1.0]
        // h0 = tanh(1.0*1 - 0.5*1 + 0.1) = tanh(0.6)
        // h1 = tanh(0.25*1 + 2.0*1 - 0.2) = tanh(2.05)
        let h0 = 0.6_f64.tanh();
        let h1 = 2.05_f64.tanh();
        let y0_exp = (0.8 * h0 - 0.4 * h1 + 0.05) * 3.0 + 0.25;
        let y1_exp = (-0.3 * h0 + 1.2 * h1 + 0.15) * 0.5 - 1.0;
        assert_eq!(y.len(), 2);
        assert!((y[0] - y0_exp).abs() < 1e-12, "y0: {} vs {y0_exp}", y[0]);
        assert!((y[1] - y1_exp).abs() < 1e-12, "y1: {} vs {y1_exp}", y[1]);

        // Encode to ONNX bytes and verify protobuf metadata parsing.
        let spec: JsonMlpSpec = serde_json::from_str(json).unwrap();
        let onnx_bytes = encode_json_mlp_onnx(&spec).expect("encode ONNX");
        let meta = parse_onnx_io_meta(&onnx_bytes).expect("parse ONNX I/O metadata");
        assert_eq!(meta.input.name, "obs");
        assert_eq!(meta.output.name, "action");
        assert_eq!(static_feature_dim(&meta.input.dims), Some(2));
        assert_eq!(static_feature_dim(&meta.output.dims), Some(2));
        assert_eq!(static_feature_dim(&[Some(1), Some(2)]), Some(2));
        assert_eq!(static_feature_dim(&[Some(4), Some(2)]), None);
        assert_eq!(static_feature_dim(&[Some(0), Some(2)]), None);

        // If ONNX Runtime is present on host, verify exact parity within f32 tolerance.
        if probe_npu_runtime().available {
            let mut ort_sess =
                OnnxModelSession::load_onnx_bytes(&onnx_bytes, InferenceBackend::OnnxCpu)
                    .expect("load ONNX bytes");
            assert!(ort_sess.is_ort());
            let y_ort = ort_sess.eval(&x).expect("eval ONNX bytes");
            assert_eq!(y_ort.len(), 2);
            assert!((y_ort[0] - y0_exp).abs() < 1e-5);
            assert!((y_ort[1] - y1_exp).abs() < 1e-5);
        }
    }
}
