//! Capabilities report: what this build can do on this machine, what it will use, and why not the rest.
//!
//! The report is a serializable [`Capabilities`] value (`omp-capabilities-v1`). Every backend is a [`BackendStatus`] with
//! the same seven keys (`id`, `selected`, `available`, `fallback`, `reason`, `version`, `path`); related backends form a
//! [`Group`] that adds group-level fields (`requested`, `compiled`, `active`, `data_dir`, ...). The module only describes:
//! it never restricts a CPU or a GPU.
//!
//! [`probe_core`] fills everything `omp-core` can see itself. The graphics adapters and the denoiser live in
//! `omp-render`, so the `omp` crate adds them (`omp::capabilities::probe`). The operating-system probes are in
//! [`host`] (memory, cores) and [`sys`] (driver and tool versions).
//!
//! Schema rules: new optional fields and new array members may appear within v1; removing or renaming a key, or changing
//! its meaning, needs v2. A consumer ignores unknown keys.

use crate::hostprobe::{host, sys};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

mod summary;
pub use summary::SUMMARY_SECTIONS;

/// Schema identifier written to every report.
pub const SCHEMA: &str = "omp-capabilities-v1";
/// Integer form of [`SCHEMA`].
pub const SCHEMA_VERSION: u32 = 1;

/// The OpenMP standard environment variables. The OpenMP runtimes inside the process (Chrono Multicore, the Intel OpenMP
/// runtime next to oneMKL, `libomp`) read them, so they are never unknown project names and no project name may equal one.
pub const OPENMP_STANDARD_VARS: &[&str] = &[
    "OMP_AFFINITY_FORMAT",
    "OMP_ALLOCATOR",
    "OMP_CANCELLATION",
    "OMP_DEFAULT_DEVICE",
    "OMP_DISPLAY_AFFINITY",
    "OMP_DISPLAY_ENV",
    "OMP_DYNAMIC",
    "OMP_MAX_ACTIVE_LEVELS",
    "OMP_NESTED",
    "OMP_NUM_TEAMS",
    "OMP_NUM_THREADS",
    "OMP_PLACES",
    "OMP_PROC_BIND",
    "OMP_SCHEDULE",
    "OMP_STACKSIZE",
    "OMP_TARGET_OFFLOAD",
    "OMP_TEAMS_THREAD_LIMIT",
    "OMP_THREAD_LIMIT",
    "OMP_TOOL",
    "OMP_TOOL_LIBRARIES",
    "OMP_TOOL_VERBOSE_INIT",
    "OMP_WAIT_POLICY",
];

/// How much the probe may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Level {
    /// Cached, cheap probes only: no helper process is started.
    #[default]
    Default,
    /// Also asks the helpers for their compute devices (starts `omp-lbm`).
    ProbeHelpers,
}

impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Level::Default => "default",
            Level::ProbeHelpers => "probe_helpers",
        }
    }
}

/// One backend, library, helper or device. All seven keys are always present in the JSON (`null` when not applicable).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BackendStatus {
    /// Stable lower-case id (`faer`, `accelerate`, `mkl`, `cantera`, `omp_lbm`, ...).
    pub id: String,
    /// The next default run would use it (after environment variables and saved hardware settings).
    pub selected: bool,
    /// Present in the build and usable now on this machine.
    pub available: bool,
    /// Id of what takes over when this entry is not used; `None` when nothing does.
    pub fallback: Option<String>,
    /// One sentence: why it is not available or not selected; `None` when it is selected.
    pub reason: Option<String>,
    pub version: Option<String>,
    pub path: Option<String>,
}

impl BackendStatus {
    pub fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            selected: false,
            available: false,
            fallback: None,
            reason: None,
            version: None,
            path: None,
        }
    }

    /// An additive entry: selected exactly when available, with the reason `why_not` when it is not.
    pub fn additive(id: &str, available: bool, why_not: &str) -> Self {
        let mut e = Self::new(id);
        e.available = available;
        e.selected = available;
        if !available {
            e.reason = Some(why_not.to_string());
        }
        e
    }

    pub fn version(mut self, v: Option<String>) -> Self {
        self.version = v.filter(|s| !s.is_empty());
        self
    }

    pub fn path(mut self, p: Option<impl AsRef<Path>>) -> Self {
        self.path = p.map(|p| p.as_ref().display().to_string());
        self
    }

    pub fn fallback(mut self, f: Option<&str>) -> Self {
        self.fallback = f.map(str::to_string);
        self
    }
}

/// Related entries plus group-level fields (`requested`, `compiled`, `active`, `data_dir`, `devices`, ...).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Group {
    #[serde(flatten)]
    pub info: BTreeMap<String, Value>,
    pub entries: Vec<BackendStatus>,
}

impl Group {
    pub fn new(entries: Vec<BackendStatus>) -> Self {
        Self { info: BTreeMap::new(), entries }
    }

    pub fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.info.insert(key.to_string(), value.into());
        self
    }

    pub fn entry(&self, id: &str) -> Option<&BackendStatus> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Id of the first selected entry.
    pub fn selected_id(&self) -> Option<&str> {
        self.entries.iter().find(|e| e.selected).map(|e| e.id.as_str())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Generated {
    pub omp_version: String,
    pub build_profile: String,
    pub core_opt_level: String,
    pub chrono_ref: String,
    pub bridge_abi: i32,
    pub exe: Option<String>,
    pub time_utc: String,
    /// [`Level::label`].
    pub level: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Host {
    pub os: String,
    pub os_version: Option<String>,
    pub arch: String,
    pub cpu_brand: Option<String>,
    pub logical_cores: usize,
    pub performance_cores: usize,
    pub ram_bytes: Option<u64>,
    pub ram_available_bytes: Option<u64>,
}

/// One thread-policy variable: its value when set, and the name it was read by when that is an alias.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThreadOverride {
    pub var: String,
    pub value: Option<String>,
    pub via: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Threads {
    pub logical: usize,
    /// Performance cores after `OMP_PERF_CORES` / `OMP_USE_EFFICIENCY_CORES` / the saved settings.
    pub performance: usize,
    /// Performance cores the operating system reports (before any override).
    pub performance_detected: usize,
    pub use_efficiency_cores: bool,
    pub settings_default_threads: usize,
    pub max_parallel_cases: Option<usize>,
    pub overrides: Vec<ThreadOverride>,
    /// OpenMP standard variables that are set (they reach every OpenMP runtime of the process).
    pub openmp_standard_vars_set: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LibSubdir {
    pub name: String,
    pub present: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlatformInfo {
    pub lib_subdirs: Vec<LibSubdir>,
    pub config_dir: String,
    pub roots: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvSet {
    pub name: String,
    /// Only for names whose value is not a secret and is plain configuration; `None` otherwise.
    pub value: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvInfo {
    /// `OMP_*` / `WBM_*` names present in the environment (values only for [`PUBLIC_VALUE_VARS`]).
    pub set: Vec<EnvSet>,
    /// Names that look like project names but are not known. Filled once the variable registry exists; empty before.
    pub unknown: Vec<String>,
    /// Old names that are set. Their values are ignored (a warning names the current variable).
    pub deprecated_in_use: Vec<String>,
}

/// Variables whose value may appear in a report: plain configuration choices, never paths of the user or secrets.
pub const PUBLIC_VALUE_VARS: &[&str] = &[
    "OMP_RENDERER",
    "OMP_PDE_BACKEND",
    "WBM_SPARSE",
    "OMP_PDE_GPU",
    "OMP_PDE_GPU_PRECISION",
    "OMP_SPH_GPU",
    "OMP_RASTER",
    "OMP_THREADS",
    "OMP_NUM_THREADS",
    "OMP_PERF_CORES",
    "OMP_USE_EFFICIENCY_CORES",
    "OMP_MAX_PARALLEL_CASES",
    "OMP_MESHER",
    "OMP_SPARSE_PAR_THREADS",
    "OMP_OPT_THREADS",
];

/// The whole report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    pub schema: String,
    pub schema_version: u32,
    pub generated: Generated,
    pub host: Host,
    pub threads: Threads,
    /// Groups by id: `sparse_real`, `sparse_complex`, `dense`, `chrono`, `cantera`, `occt`, `ffmpeg`, `oidn`, `onnx`,
    /// `hdf5`, `fmu`, `helpers`, `gpu_render`, `gpu_pde`, `gpu_sph`.
    pub groups: BTreeMap<String, Group>,
    /// One element per graphics adapter: `{index, selected, caps, f64}` (added by the `omp` crate).
    pub gpu_adapters: Vec<Value>,
    pub platform: PlatformInfo,
    pub env: EnvInfo,
}

/// Groups of which exactly one entry is selected.
pub const EXCLUSIVE_GROUPS: &[&str] = &["sparse_real", "sparse_complex", "onnx"];

impl Capabilities {
    pub fn group(&self, id: &str) -> Option<&Group> {
        self.groups.get(id)
    }

    /// Entry `entry` of group `group`.
    pub fn entry(&self, group: &str, entry: &str) -> Option<&BackendStatus> {
        self.groups.get(group)?.entry(entry)
    }

    /// Whether a capability id is available. Ids: a group id whose entries are all additive-checked as a whole
    /// (`cantera`, `occt`, `ffmpeg`, `oidn`, `hdf5`, `fmu`), or an entry id of any group (`multicore`, `omp_lbm`, `mkl`, ...).
    /// Used by the test gates (`OMP_REQUIRE_<ID>`).
    pub fn is_available(&self, id: &str) -> Option<bool> {
        if let Some(g) = self.groups.get(id) {
            return Some(g.entries.iter().any(|e| e.available));
        }
        self.groups.values().find_map(|g| g.entry(id)).map(|e| e.available)
    }

    /// Why a capability id is not available (the `reason` of its first entry), when it is not.
    pub fn reason(&self, id: &str) -> Option<String> {
        if let Some(g) = self.groups.get(id) {
            if g.entries.iter().any(|e| e.available) {
                return None;
            }
            return g.entries.iter().find_map(|e| e.reason.clone());
        }
        self.groups.values().find_map(|g| g.entry(id)).and_then(|e| if e.available { None } else { e.reason.clone() })
    }

    /// The report as JSON; with `redact` the home folder and the package folders in paths are replaced by `~` and `<pkg>`
    /// and the executable path is dropped.
    pub fn to_value(&self, redact: bool) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if redact {
            if let Some(g) = v.get_mut("generated").and_then(Value::as_object_mut) {
                g.insert("exe".into(), Value::Null);
            }
            redact_value(&mut v, &redaction_prefixes());
        }
        v
    }

    /// Entries that the pinned-keys test and consumers can rely on: every `BackendStatus` of every group.
    pub fn all_entries(&self) -> impl Iterator<Item = (&str, &BackendStatus)> {
        self.groups.iter().flat_map(|(g, grp)| grp.entries.iter().map(move |e| (g.as_str(), e)))
    }
}

/// `(prefix, replacement)` pairs, longest prefix first.
pub fn redaction_prefixes() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for r in crate::platform::roots() {
        out.push((r.display().to_string(), "<pkg>".to_string()));
    }
    if let Some(h) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let h = PathBuf::from(h).display().to_string();
        if h.len() > 1 {
            out.push((h, "~".to_string()));
        }
    }
    out.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    out
}

/// Replaces every prefix of [`redaction_prefixes`] in every string of `v`.
pub fn redact_value(v: &mut Value, prefixes: &[(String, String)]) {
    match v {
        Value::String(s) => {
            for (p, r) in prefixes {
                if !p.is_empty() && s.contains(p.as_str()) {
                    *s = s.replace(p.as_str(), r);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| redact_value(x, prefixes)),
        Value::Object(o) => o.values_mut().for_each(|x| redact_value(x, prefixes)),
        _ => {}
    }
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// `YYYY-MM-DDTHH:MM:SSZ` of the current time, without a date library.
pub fn utc_now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // civil-from-days (proleptic Gregorian calendar)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

// --------------------------------------------------------------------------- probes

fn probe_host() -> Host {
    let total = host::os_mem::total_ram();
    Host {
        os: std::env::consts::OS.to_string(),
        os_version: host::os_version(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: host::cpu_brand(),
        logical_cores: host::logical_cores(),
        performance_cores: host::hw_performance_cores(),
        ram_bytes: total,
        ram_available_bytes: total.and_then(host::os_mem::available_ram),
    }
}

fn probe_threads() -> Threads {
    let hw = crate::exec::hardware_settings();
    let overrides = [
        "OMP_THREADS",
        "OMP_SPARSE_PAR_THREADS",
        "OMP_OPT_THREADS",
        "OMP_PERF_CORES",
        "OMP_USE_EFFICIENCY_CORES",
        crate::exec::MAX_PARALLEL_CASES_ENV,
    ]
    .iter()
    .map(|n| ThreadOverride { var: (*n).to_string(), value: env_nonempty(n), via: None })
    .collect();
    Threads {
        logical: host::logical_cores(),
        performance: crate::exec::performance_cores(),
        performance_detected: host::hw_performance_cores(),
        use_efficiency_cores: hw.use_efficiency_cores,
        settings_default_threads: hw.default_threads,
        max_parallel_cases: (hw.max_parallel_cases > 0).then_some(hw.max_parallel_cases),
        overrides,
        openmp_standard_vars_set: OPENMP_STANDARD_VARS
            .iter()
            .filter(|n| std::env::var_os(n).is_some())
            .map(|n| (*n).to_string())
            .collect(),
    }
}

/// Real sparse / dense linear algebra: the engine compiled into `omp-sparse-accel`, the one active after
/// `OMP_PDE_BACKEND`, and what each of the three engines needs.
fn probe_sparse_real() -> Group {
    use omp_sparse_accel::real::{CpuMatrixBackend, active_backend, compiled_backend};
    let compiled = compiled_backend();
    let active = active_backend();
    let requested = env_nonempty("OMP_PDE_BACKEND");
    let entries = [CpuMatrixBackend::Faer, CpuMatrixBackend::Accelerate, CpuMatrixBackend::Mkl]
        .into_iter()
        .map(|b| {
            let mut e = BackendStatus::new(b.as_str());
            e.available = b == CpuMatrixBackend::Faer || b == compiled;
            e.selected = b == active;
            if b != CpuMatrixBackend::Faer {
                e.fallback = Some(CpuMatrixBackend::Faer.as_str().to_string());
            }
            if !e.available {
                e.reason = Some(format!("not in this build (compiled backend: {})", compiled.as_str()));
            } else if !e.selected {
                e.reason = Some(match &requested {
                    Some(v) => format!("OMP_PDE_BACKEND={v} selects {}", active.as_str()),
                    None => format!("{} is active", active.as_str()),
                });
            }
            e.version = match b {
                CpuMatrixBackend::Accelerate => sys::accelerate_version(),
                CpuMatrixBackend::Mkl => option_env!("OMP_MKL_VERSION").filter(|v| !v.is_empty()).map(str::to_string),
                CpuMatrixBackend::Faer => None,
            };
            e
        })
        .collect();
    let mut g = Group::new(entries).with("compiled", compiled.as_str()).with("active", active.as_str());
    g.info.insert("requested".into(), requested.map(Value::from).unwrap_or(Value::Null));
    g
}

/// Complex-symmetric solver used by the frequency-domain FE paths (`WBM_SPARSE`).
fn probe_sparse_complex() -> Group {
    use omp_sparse_accel::complex_sym::Backend;
    let active = Backend::current();
    let requested = env_nonempty("WBM_SPARSE");
    let entries = [(Backend::Faer, "faer"), (Backend::Accelerate, "accelerate"), (Backend::Pardiso, "pardiso")]
        .into_iter()
        .map(|(b, id)| {
            let mut e = BackendStatus::new(id);
            e.available = b.available();
            e.selected = b == active;
            if b != Backend::Faer {
                e.fallback = Some("faer".to_string());
            }
            if !e.available {
                e.reason = Some("not in this build".to_string());
            } else if !e.selected {
                e.reason = Some(match &requested {
                    Some(v) => format!("WBM_SPARSE={v} selects another backend"),
                    None => "a faster backend is available".to_string(),
                });
            }
            e.version = match b {
                Backend::Accelerate => sys::accelerate_version(),
                Backend::Pardiso => option_env!("OMP_MKL_VERSION").filter(|v| !v.is_empty()).map(str::to_string),
                Backend::Faer => None,
            };
            e
        })
        .collect();
    let mut g = Group::new(entries);
    g.info.insert("requested".into(), requested.map(Value::from).unwrap_or(Value::Null));
    g.info.insert("active".into(), Value::from(match active {
        Backend::Faer => "faer",
        Backend::Accelerate => "accelerate",
        Backend::Pardiso => "pardiso",
    }));
    g
}

fn probe_chrono() -> Group {
    use crate::chrono as ch;
    let sensor = ch::sensor_available();
    let mut core = BackendStatus::additive("core", true, "").version(Some(ch::chrono_version()));
    core.path = Some(ch::data_dir());
    let entries = vec![
        core,
        BackendStatus::additive("multicore", ch::multicore_available(), "Chrono::Multicore is not in this build"),
        BackendStatus::additive("sensor_dynamic", sensor >= 1, "Chrono::Sensor is not in this build"),
        BackendStatus::additive("sensor_raytrace", sensor >= 2, "Chrono::Sensor has no ray-tracing backend in this build"),
        BackendStatus::additive("fsi_tdpf", ch::tdpf_available(), "Chrono::FSI-TDPF is not in this build"),
        BackendStatus::additive("pardiso_mkl", ch::solver_available(6), "Chrono PardisoMKL is not in this build"),
        BackendStatus::additive("mumps", ch::solver_available(7), "Chrono MUMPS is not in this build"),
        BackendStatus::additive("fmi", ch::fmi_available(), "the pure-Rust FMU import is used instead of Chrono::FMI"),
        BackendStatus::additive("cad_occt", ch::cad_available(), "the bridge was built without OpenCASCADE"),
    ];
    Group::new(entries).with("library_version", ch::chrono_library_version())
}

fn probe_cantera() -> Group {
    let ok = crate::gas::cantera::available();
    let mut e = BackendStatus::additive("cantera", ok, "Cantera is not in this build");
    let mut g = Group::new(Vec::new());
    if ok {
        e = e.version(Some(crate::gas::cantera::version()));
        g.info.insert("data_dir".into(), Value::from(crate::gas::cantera::data_dir()));
    }
    g.entries.push(e);
    g
}

fn probe_occt() -> Group {
    let ok = crate::chrono::cad_available();
    let e = BackendStatus::additive("occt", ok, "not in this build")
        .version(option_env!("OMP_OCCT_VERSION").map(str::to_string));
    Group::new(vec![e])
}

fn probe_ffmpeg() -> Group {
    let path = crate::versions::find_ffmpeg();
    let mut e = BackendStatus::additive("ffmpeg", path.is_some(), "ffmpeg was not found (MP4 export needs it)");
    if path.is_some() {
        e.version = sys::ffmpeg_version();
    }
    e.path = path.map(|p| p.display().to_string());
    Group::new(vec![e])
}

/// A dynamic-loader error without the list of paths it tried (macOS prints every candidate, a few kB for one library).
fn short_load_error(e: &str) -> String {
    match e.find(": tried:") {
        Some(i) => format!("{} (not found in the {} locations the loader tried)", &e[..i], e[i..].matches("(no such file").count()),
        None => e.to_string(),
    }
}

/// ONNX Runtime: the pure-Rust CPU path and every execution provider the loaded runtime offers.
fn probe_onnx() -> Group {
    let info = crate::opt::probe_npu_runtime();
    let sel = info.selected_provider.to_ascii_lowercase();
    let mut entries = Vec::new();
    let mut rust = BackendStatus::new("cpu_rust");
    rust.available = true;
    rust.selected = sel == "rustcpu";
    if !rust.selected {
        rust.reason = Some(format!("{} is selected", info.selected_provider));
    }
    entries.push(rust);
    for (id, has, key) in [
        ("coreml", info.has_coreml, "coreml"),
        ("openvino", info.has_openvino, "openvino"),
        ("qnn", info.has_qnn, "qnn"),
        ("directml", info.has_directml, "directml"),
        ("cpu_ort", info.has_cpu, "cpu"),
    ] {
        let mut e = BackendStatus::new(id);
        e.available = info.available && has;
        e.selected = e.available && sel.contains(key) && sel != "rustcpu";
        e.fallback = Some("cpu_rust".to_string());
        e.version = info.runtime_version.clone().filter(|_| e.available);
        e.path = info.library_path.clone().filter(|_| e.available);
        if !e.available {
            // the full loader message is in the group's `error`, once; each provider gets its first clause
            e.reason = Some(
                info.error
                    .as_deref()
                    .map(short_load_error)
                    .unwrap_or_else(|| "ONNX Runtime does not offer this provider".to_string()),
            );
        } else if !e.selected {
            e.reason = Some(format!("{} is selected", info.selected_provider));
        }
        entries.push(e);
    }
    let mut g = Group::new(entries).with("selected_provider", info.selected_provider.clone());
    g.info.insert("requested".into(), env_nonempty("OMP_ONNXRUNTIME_LIB").map(Value::from).unwrap_or(Value::Null));
    g.info.insert("runtime_version".into(), info.runtime_version.map(Value::from).unwrap_or(Value::Null));
    g.info.insert("error".into(), info.error.map(Value::from).unwrap_or(Value::Null));
    g
}

/// The HDF5 libraries are a dependency of Chrono::FSI-TDPF only; no version query exists, so `version` stays `None`.
fn probe_hdf5() -> Group {
    let ok = crate::chrono::tdpf_available();
    let mut e = BackendStatus::additive("hdf5", ok, "Chrono::FSI-TDPF (the only user of HDF5) is not in this build");
    if ok {
        'search: for lib_root in crate::platform::lib_roots() {
            for dir in [lib_root.join("chrono"), lib_root] {
                let Ok(rd) = std::fs::read_dir(&dir) else { continue };
                let mut names: Vec<PathBuf> = rd.flatten().map(|d| d.path()).collect();
                names.sort();
                for p in names {
                    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                    if n.contains("hdf5") && !n.contains("_hl") && !n.contains("_cpp") && p.is_file() {
                        e.path = Some(p.display().to_string());
                        break 'search;
                    }
                }
            }
        }
    }
    Group::new(vec![e])
}

fn probe_fmu() -> Group {
    use crate::fmu_export::{FmiVersion, locate_fmu_library, platform_dir};
    let lib = locate_fmu_library();
    let mut e = BackendStatus::additive("lib", lib.is_some(), "the omp-fmu library was not found (cargo build --release -p omp-fmu)");
    e.path = lib.map(|p| p.display().to_string());
    Group::new(vec![e]).with("platform_dir", json!({ "fmi2": platform_dir(FmiVersion::V2), "fmi3": platform_dir(FmiVersion::V3) }))
}

fn helper_version(v: Option<&'static str>) -> Option<String> {
    Some(v.filter(|s| !s.is_empty()).unwrap_or(crate::VERSION).to_string())
}

fn probe_helpers(level: Level) -> Group {
    let gpu = crate::cfd::helper::locate_gpu();
    let mut entries = Vec::new();
    let mut e = BackendStatus::additive("omp_gpu", gpu.is_some(), "the unified helper was not found (cargo build --release -p omp-gpu)");
    if gpu.is_some() {
        e.version = helper_version(option_env!("OMP_GPU_VERSION"));
    }
    e.path = gpu.as_ref().map(|p| p.display().to_string());
    entries.push(e);
    let rows: [(&str, Option<PathBuf>, Option<PathBuf>, Option<&'static str>, Option<&str>); 3] = [
        (
            "omp_lbm",
            crate::cfd::helper::locate_lbm_standalone(),
            crate::cfd::helper::locate_lbm(),
            option_env!("OMP_LBM_VERSION"),
            None,
        ),
        (
            "omp_mpm",
            crate::mpm::link::locate_mpm_standalone(),
            crate::mpm::link::locate_mpm(),
            option_env!("OMP_MPM_VERSION"),
            Some("cpu"),
        ),
        (
            "omp_vbd",
            crate::vbd::link::locate_vbd_standalone(),
            crate::vbd::link::locate_vbd(),
            option_env!("OMP_VBD_VERSION"),
            Some("cpu"),
        ),
    ];
    for (id, standalone, any, ver, cpu_fallback) in rows {
        let mut e = BackendStatus::new(id);
        e.available = any.is_some();
        e.selected = e.available;
        e.version = if e.available { helper_version(ver) } else { None };
        e.path = any.as_ref().map(|p| p.display().to_string());
        if standalone.is_none() && any.is_some() {
            e.reason = Some("served by the unified omp-gpu helper".to_string());
            e.fallback = None;
        } else if any.is_none() {
            e.reason = Some("helper not installed".to_string());
            e.fallback = cpu_fallback.map(str::to_string);
        }
        entries.push(e);
    }
    let mut g = Group::new(entries);
    if level == Level::ProbeHelpers {
        match crate::cfd::helper::device_infos() {
            Ok(v) => {
                let devs: Vec<Value> = v
                    .into_iter()
                    .map(|d| {
                        json!({ "id": d.id, "name": d.name, "mem_mb": d.mem_mb, "is_gpu": d.is_gpu,
                                "runtime": d.runtime, "backend": d.backend })
                    })
                    .collect();
                g.info.insert("devices".into(), Value::Array(devs));
            }
            Err(e) => {
                g.info.insert("devices".into(), Value::Null);
                g.info.insert("devices_error".into(), Value::from(e));
            }
        }
    }
    g
}

/// The GPU of the PDE path (registered by `omp-render`); not registered in a headless core.
fn probe_gpu_pde() -> Group {
    use crate::pde::gpu;
    match gpu::status() {
        Ok(info) => {
            let disabled = gpu::disabled_by_env();
            let mut e = BackendStatus::new("pde_gpu");
            e.available = true;
            e.selected = !disabled;
            e.fallback = Some("cpu".to_string());
            if disabled {
                e.reason = Some("OMP_PDE_GPU turns the GPU path off".to_string());
            }
            e.path = None;
            let precision = if info.has_f64 { "f64" } else { "f32+refine" };
            Group::new(vec![e])
                .with("name", info.name)
                .with("api", info.backend)
                .with("device_type", info.device_type)
                .with("f64", info.has_f64)
                .with("max_binding_bytes", info.max_binding_bytes)
                .with("min_nnz", gpu::auto_min_nnz() as u64)
                .with("precision", precision)
        }
        Err(err) => {
            let mut e = BackendStatus::new("pde_gpu");
            e.fallback = Some("cpu".to_string());
            e.reason = Some(err.to_string());
            Group::new(vec![e])
        }
    }
}

fn probe_gpu_sph() -> Group {
    let hw = crate::exec::hardware_settings();
    let ok = crate::sph::gpu::gpu_available();
    let mut e = BackendStatus::new("sph_gpu");
    e.available = ok;
    e.selected = ok;
    e.fallback = Some("cpu".to_string());
    if !ok {
        e.reason = Some("no GPU compute adapter is registered or OMP_SPH_GPU / the settings turn it off".to_string());
    }
    let mut g = Group::new(vec![e]).with("mode", hw.sph_gpu.label());
    if let Some(n) = crate::sph::gpu::gpu_device_name() {
        g.info.insert("name".into(), Value::from(n));
    }
    g
}

fn probe_platform() -> PlatformInfo {
    let roots = crate::platform::roots();
    let lib_roots = crate::platform::lib_roots();
    let lib_subdirs = crate::platform::LIB_SUBDIRS
        .iter()
        .map(|n| LibSubdir { name: (*n).to_string(), present: lib_roots.iter().any(|l| l.join(n).is_dir()) })
        .collect();
    PlatformInfo {
        lib_subdirs,
        config_dir: crate::platform::config_dir().display().to_string(),
        roots: roots.iter().map(|r| r.display().to_string()).collect(),
    }
}

fn probe_env() -> EnvInfo {
    let mut set: Vec<EnvSet> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.to_str()?.to_string();
            (k.starts_with("OMP_") || k.starts_with("WBM_")).then(|| EnvSet {
                value: PUBLIC_VALUE_VARS.contains(&k.as_str()).then(|| v.to_string_lossy().into_owned()),
                name: k,
            })
        })
        .collect();
    set.sort_by(|a, b| a.name.cmp(&b.name));
    let deprecated_in_use = set.iter().filter(|e| omp_env::find_alias(&e.name).is_some()).map(|e| e.name.clone()).collect();
    EnvInfo { set, unknown: Vec::new(), deprecated_in_use }
}

/// Everything `omp-core` can probe itself. The groups `gpu_render` and `oidn` and `gpu_adapters` are added by
/// `omp::capabilities::probe`; without it `gpu_pde` is reported unavailable ("backend not registered") in a headless core.
pub fn probe_core(level: Level) -> Capabilities {
    let sparse_real = probe_sparse_real();
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    groups.insert("dense".into(), sparse_real.clone());
    groups.insert("sparse_real".into(), sparse_real);
    groups.insert("sparse_complex".into(), probe_sparse_complex());
    groups.insert("chrono".into(), probe_chrono());
    groups.insert("cantera".into(), probe_cantera());
    groups.insert("occt".into(), probe_occt());
    groups.insert("ffmpeg".into(), probe_ffmpeg());
    groups.insert("onnx".into(), probe_onnx());
    groups.insert("hdf5".into(), probe_hdf5());
    groups.insert("fmu".into(), probe_fmu());
    groups.insert("helpers".into(), probe_helpers(level));
    groups.insert("gpu_pde".into(), probe_gpu_pde());
    groups.insert("gpu_sph".into(), probe_gpu_sph());
    Capabilities {
        schema: SCHEMA.to_string(),
        schema_version: SCHEMA_VERSION,
        generated: Generated {
            omp_version: crate::VERSION.to_string(),
            build_profile: crate::run::BUILD_PROFILE.to_string(),
            core_opt_level: crate::run::CORE_OPT_LEVEL.to_string(),
            chrono_ref: crate::chrono::chrono_version(),
            bridge_abi: crate::chrono::EXPECTED_BRIDGE_ABI_VERSION,
            exe: std::env::current_exe().ok().map(|p| p.display().to_string()),
            time_utc: utc_now_iso(),
            level: level.label().to_string(),
        },
        host: probe_host(),
        threads: probe_threads(),
        groups,
        gpu_adapters: Vec::new(),
        platform: probe_platform(),
        env: probe_env(),
    }
}

/// Default-level report of [`probe_core`], computed once per process.
pub fn probe_core_cached() -> &'static Capabilities {
    static CACHE: OnceLock<Capabilities> = OnceLock::new();
    CACHE.get_or_init(|| probe_core(Level::Default))
}

/// Name of the environment variable that turns a missing capability into a failure: `OMP_REQUIRE_<ID>`.
pub fn require_var(id: &str) -> String {
    format!("OMP_REQUIRE_{}", id.to_ascii_uppercase().replace('-', "_"))
}

/// Text that follows the test name in a skip line that names a capability: the line is
/// `OMP-SKIP <test> [cap=<id>]: <reason>`, so a log parser finds the capability without reading the reason.
pub fn skip_text(id: &str, reason: &str) -> String {
    format!("[cap={id}]: {reason}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additive_entry_follows_availability() {
        let a = BackendStatus::additive("x", true, "n/a");
        assert!(a.selected && a.available && a.reason.is_none());
        let b = BackendStatus::additive("y", false, "missing");
        assert!(!b.selected && !b.available && b.reason.as_deref() == Some("missing"));
    }

    #[test]
    fn backend_status_always_serializes_seven_keys() {
        let v = serde_json::to_value(BackendStatus::new("x")).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["available", "fallback", "id", "path", "reason", "selected", "version"]);
    }

    #[test]
    fn group_flattens_info_next_to_entries() {
        let g = Group::new(vec![BackendStatus::new("a")]).with("active", "a");
        let v = serde_json::to_value(&g).unwrap();
        assert_eq!(v["active"], "a");
        assert!(v["entries"].is_array());
    }

    #[test]
    fn redaction_replaces_prefixes_in_nested_strings() {
        let mut v = json!({ "a": "/home/u/pkg/lib/x", "b": ["/home/u/pkg", 3], "c": { "d": "/other" } });
        redact_value(&mut v, &[("/home/u/pkg".to_string(), "<pkg>".to_string())]);
        assert_eq!(v["a"], "<pkg>/lib/x");
        assert_eq!(v["b"][0], "<pkg>");
        assert_eq!(v["c"]["d"], "/other");
    }

    #[test]
    fn utc_time_has_iso_shape() {
        let s = utc_now_iso();
        assert_eq!(s.len(), 20);
        assert!(s.ends_with('Z') && s.as_bytes()[10] == b'T');
    }

    #[test]
    fn require_var_upper_cases_the_id() {
        assert_eq!(require_var("cantera"), "OMP_REQUIRE_CANTERA");
        assert_eq!(require_var("gpu-helper"), "OMP_REQUIRE_GPU_HELPER");
    }

    #[test]
    fn openmp_standard_names_are_sorted_and_unique() {
        let mut v = OPENMP_STANDARD_VARS.to_vec();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v, OPENMP_STANDARD_VARS);
    }

    #[test]
    fn core_report_has_exactly_one_selected_linalg_backend() {
        let c = probe_core(Level::Default);
        for id in ["sparse_real", "sparse_complex"] {
            let n = c.groups[id].entries.iter().filter(|e| e.selected).count();
            assert_eq!(n, 1, "{id}");
        }
        assert!(c.groups["sparse_real"].entry("faer").unwrap().available);
        assert!(c.all_entries().all(|(_, e)| !e.selected || e.available), "selected implies available");
        assert!(c.all_entries().all(|(_, e)| e.available || e.reason.is_some()), "unavailable has a reason");
    }
}
