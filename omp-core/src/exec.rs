//! Execution control, cancellation constants, CPU thread-budget scheduling, work-sized
//! parallelism helpers, explicit-parallelism `faer` sparse wrappers, and the global Chrono
//! assembly lock.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// GPU acceleration preference for DFSPH particle solves (`OMP_SPH_GPU`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SphGpuMode {
    #[default]
    Auto,
    Force,
    Disabled,
}

impl SphGpuMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Force, Self::Disabled];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (GPU when >= 1024 particles)",
            Self::Force => "Force GPU",
            Self::Disabled => "CPU only",
        }
    }
}

/// Process-wide local hardware and compute defaults applied when not overridden by
/// environment variables (`OMP_THREADS_OVERRIDE`, `OMP_USE_EFFICIENCY_CORES`,
/// `OMP_MAX_PARALLEL_CASES`, `OMP_SPH_GPU`, `OMP_WBM_MAX_GB`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HardwareSettings {
    /// Default CPU thread cap across solvers (`0` = automatic).
    pub default_threads: usize,
    /// Allow efficiency cores on hybrid CPUs (Apple Silicon, Intel hybrid, ARM big.LITTLE).
    pub use_efficiency_cores: bool,
    /// Maximum parametric cases executed concurrently (`0` = automatic).
    pub max_parallel_cases: usize,
    /// GPU compute mode for DFSPH particle solves.
    pub sph_gpu: SphGpuMode,
    /// Memory safety ceiling [GB] for WBM acoustic solves (`0.0` = automatic ~92% RAM).
    pub wbm_max_gb: f64,
    /// Show pre-run system capability warnings before heavy runs.
    pub preflight_warnings: bool,
}

impl Default for HardwareSettings {
    fn default() -> Self {
        Self {
            default_threads: 0,
            use_efficiency_cores: false,
            max_parallel_cases: 0,
            sph_gpu: SphGpuMode::Auto,
            wbm_max_gb: 0.0,
            preflight_warnings: true,
        }
    }
}

fn hw_settings_lock() -> &'static RwLock<HardwareSettings> {
    static LOCK: OnceLock<RwLock<HardwareSettings>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(HardwareSettings::default()))
}

/// Returns the active process-wide local hardware compute settings.
pub fn hardware_settings() -> HardwareSettings {
    hw_settings_lock().read().map(|g| *g).unwrap_or_default()
}

/// Updates the active process-wide local hardware compute settings immediately.
pub fn set_hardware_settings(next: HardwareSettings) {
    if let Ok(mut g) = hw_settings_lock().write() {
        *g = next;
    }
}

/// Canonical error message returned when a simulation or solver run is cancelled by the user.
pub const STOPPED: &str = "stopped by user";

/// Environment variable limiting the maximum number of cases executed in parallel.
pub const MAX_PARALLEL_CASES_ENV: &str = "OMP_MAX_PARALLEL_CASES";

/// Environment variable with the ids of the compute devices (comma separated, ids as listed by
/// `omp-cli cfd-devices`) that cases with CFD domains are spread over.
pub const CFD_DEVICES_ENV: &str = "OMP_CFD_DEVICES";

/// How much data a study evaluation records: `Full` produces all 3D animation frames, field
/// visualizations, schematics, and audio clips; `KpiOnly` skips those heavy visualization artifacts
/// while preserving all scalar metrics, channels, time/frequency histories, spectra, curves, and
/// modal frequencies/damping/effective masses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EvalMode {
    #[default]
    Full,
    KpiOnly,
}

thread_local! {
    /// Thread budget of the case running on this thread, see [`thread_budget`].
    pub(crate) static CASE_THREAD_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn logical_cores() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1))
}

fn hw_performance_cores() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let mut v: i32 = 0;
            let mut sz = std::mem::size_of::<i32>();
            // SAFETY: reads one i32 sysctl value into a local of the passed size.
            let r = unsafe {
                libc::sysctlbyname(
                    c"hw.perflevel0.physicalcpu".as_ptr(),
                    &mut v as *mut i32 as *mut libc::c_void,
                    &mut sz,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if r == 0 && v > 0 {
                return v as usize;
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(n) = linux_performance_cores() {
                return n;
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Some(n) = windows_performance_cores() {
                return n;
            }
        }
        logical_cores()
    })
}

#[cfg(target_os = "linux")]
fn parse_linux_cpulist(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for id in lo..=hi {
                    out.push(id);
                }
            }
        } else if let Ok(id) = part.parse::<usize>() {
            out.push(id);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn linux_physical_core_key(cpu: usize) -> (usize, usize) {
    let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
    let pkg = std::fs::read_to_string(format!("{base}/physical_package_id"))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let core = std::fs::read_to_string(format!("{base}/core_id"))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(cpu);
    (pkg, core)
}

#[cfg(target_os = "linux")]
fn linux_performance_cores() -> Option<usize> {
    use std::collections::BTreeSet;
    // Intel hybrid CPUs expose the P-core PMU cpulist at cpu_core/cpus.
    if let Ok(spec) = std::fs::read_to_string("/sys/devices/system/cpu/cpu_core/cpus") {
        let cpus = parse_linux_cpulist(&spec);
        if !cpus.is_empty() {
            let cores: BTreeSet<_> = cpus.into_iter().map(linux_physical_core_key).collect();
            if !cores.is_empty() {
                return Some(cores.len());
            }
        }
    }
    // ARM big.LITTLE and other heterogeneous SoCs expose per-CPU scheduler cpu_capacity.
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut caps: Vec<(usize, u64)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("cpu") else { continue };
        let Ok(cpu) = rest.parse::<usize>() else { continue };
        if let Ok(cap_s) = std::fs::read_to_string(entry.path().join("cpu_capacity"))
            && let Ok(cap) = cap_s.trim().parse::<u64>()
        {
            caps.push((cpu, cap));
        }
    }
    if caps.is_empty() {
        return None;
    }
    let min_cap = caps.iter().map(|&(_, c)| c).min()?;
    let max_cap = caps.iter().map(|&(_, c)| c).max()?;
    if max_cap > min_cap {
        let p_cores: BTreeSet<_> =
            caps.into_iter().filter(|&(_, c)| c == max_cap).map(|(cpu, _)| linux_physical_core_key(cpu)).collect();
        if !p_cores.is_empty() {
            return Some(p_cores.len());
        }
    }
    let all_cores: BTreeSet<_> = caps.into_iter().map(|(cpu, _)| linux_physical_core_key(cpu)).collect();
    (!all_cores.is_empty()).then_some(all_cores.len())
}

#[cfg(target_os = "windows")]
fn windows_performance_cores() -> Option<usize> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    #[link(name = "kernel32")]
    // SAFETY: Win32 ABI declaration for `kernel32!GetLogicalProcessorInformationEx`.
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }
    let mut len: u32 = 0;
    // SAFETY: passing null queries the required buffer size into `len`.
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` has capacity `len` bytes matching the queried buffer size.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return None;
    }
    let valid_len = (len as usize).min(buf.len());
    let mut offset = 0usize;
    let mut classes = Vec::new();
    while offset + 8 <= valid_len {
        let rel = u32::from_ne_bytes([buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]]);
        let size = u32::from_ne_bytes([buf[offset + 4], buf[offset + 5], buf[offset + 6], buf[offset + 7]]) as usize;
        if size < 8 || offset + size > valid_len {
            break;
        }
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: header (8 B), then PROCESSOR_RELATIONSHIP where
        // Flags is at offset 8 and EfficiencyClass is at offset 9 (identical on x64/ARM64/x86).
        if rel == RELATION_PROCESSOR_CORE && size >= 32 {
            classes.push(buf[offset + 9]);
        }
        offset += size;
    }
    if classes.is_empty() {
        return None;
    }
    let max_cls = *classes.iter().max()?;
    let min_cls = *classes.iter().min()?;
    let count = if max_cls > min_cls { classes.iter().filter(|&&c| c == max_cls).count() } else { classes.len() };
    (count > 0).then_some(count)
}

fn parse_env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

fn parse_env_opt_bool(name: &str) -> Option<bool> {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn resolve_performance_cores(
    hw_p_cores: usize,
    all_cores: usize,
    perf_override: Option<usize>,
    use_efficiency_cores: bool,
) -> usize {
    if let Some(n) = perf_override.filter(|&n| n > 0) {
        return n;
    }
    if use_efficiency_cores {
        return all_cores.max(1);
    }
    hw_p_cores.max(1)
}

/// Detected logical CPU count on the local host.
pub fn hw_logical_cores() -> usize {
    logical_cores()
}

/// Detected performance-core count on the local host (before env/settings overrides).
pub fn hw_perf_cores() -> usize {
    hw_performance_cores()
}

/// Performance cores available for compute-bound parallel passes.
///
/// On hybrid CPUs, efficiency cores can stall barrier-heavy parallel loops; this tuning default counts
/// the physical performance cores the operating system reports:
/// * macOS: `hw.perflevel0.physicalcpu`;
/// * Linux: the Intel hybrid `cpu_core` cpulist, else the highest per-CPU `cpu_capacity` (ARM big.LITTLE);
/// * Windows: the cores of the highest `EfficiencyClass`;
/// * otherwise (other platforms, or the query failed) `std::thread::available_parallelism()`.
///
/// On a CPU that is not hybrid the Linux and Windows queries return the physical core count. Override
/// explicitly with `OMP_PERF_CORES=<N>` or opt into all logical cores with `OMP_USE_EFFICIENCY_CORES=1`
/// (or [`HardwareSettings::use_efficiency_cores`]).
pub fn performance_cores() -> usize {
    static ENV_PERF: OnceLock<Option<usize>> = OnceLock::new();
    static ENV_EFF: OnceLock<Option<bool>> = OnceLock::new();
    let perf_override = *ENV_PERF.get_or_init(|| parse_env_usize("OMP_PERF_CORES"));
    let eff_env = *ENV_EFF.get_or_init(|| parse_env_opt_bool("OMP_USE_EFFICIENCY_CORES"));
    let use_eff = eff_env.unwrap_or_else(|| hardware_settings().use_efficiency_cores);
    resolve_performance_cores(hw_performance_cores(), logical_cores(), perf_override, use_eff)
}

/// Threads the case running on the calling thread may use for its own parallel work (the chunks of
/// a frequency sweep): the share of the cores that the case planner gives it while cases run at the
/// same time, else all cores.
pub fn thread_budget() -> usize {
    CASE_THREAD_BUDGET.with(|b| b.get()).unwrap_or_else(logical_cores).max(1)
}

/// Temporarily overrides [`CASE_THREAD_BUDGET`] on the calling thread for the duration of `f`,
/// restoring the previous value on return or unwind.
pub fn with_thread_budget<R>(budget: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CASE_THREAD_BUDGET.with(|b| b.set(self.0));
        }
    }
    let prev = CASE_THREAD_BUDGET.with(|b| {
        let old = b.get();
        b.set(budget);
        old
    });
    let _guard = Restore(prev);
    f()
}

fn resolve_threads_for(
    work_items: usize,
    items_per_thread: usize,
    budget: usize,
    perf_cores: usize,
    override_threads: Option<usize>,
) -> usize {
    if let Some(n) = override_threads {
        return n.max(1);
    }
    if items_per_thread == 0 || work_items < items_per_thread.saturating_mul(2) {
        return 1;
    }
    (work_items / items_per_thread).min(budget.max(1)).min(perf_cores.max(1)).max(1)
}

/// Sizes the thread count for a parallel pass over `work_items` with a target grain of
/// `items_per_thread`, bounded by [`thread_budget`] and [`performance_cores`].
///
/// Returns `1` when `items_per_thread == 0` or `work_items < 2 * items_per_thread` so small
/// workloads stay strictly serial without waking worker threads. Set `OMP_THREADS_OVERRIDE=<N>`
/// (clamped to `>= 1`) to force a fixed thread count for tuning or diagnostics.
pub fn threads_for(work_items: usize, items_per_thread: usize) -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let env_override = *OVERRIDE.get_or_init(|| parse_env_usize("OMP_THREADS_OVERRIDE"));
    let cfg_cap = hardware_settings().default_threads;
    let override_threads = env_override.or_else(|| (cfg_cap > 0).then_some(cfg_cap));
    resolve_threads_for(work_items, items_per_thread, thread_budget(), performance_cores(), override_threads)
}

fn resolve_faer_par(
    dim: usize,
    nnz: usize,
    budget: usize,
    perf_cores: usize,
    threads_override: Option<usize>,
    sparse_override: Option<usize>,
) -> faer::Par {
    if let Some(n) = sparse_override {
        return if n <= 1 { faer::Par::Seq } else { faer::Par::rayon(n) };
    }
    if dim < 3_000 && nnz < 60_000 {
        return faer::Par::Seq;
    }
    let n = if dim < 6_000 && nnz < 150_000 {
        resolve_threads_for(nnz, 15_000, budget, perf_cores, threads_override).min(4)
    } else {
        resolve_threads_for(nnz, 25_000, budget, perf_cores, threads_override)
    };
    if n <= 1 { faer::Par::Seq } else { faer::Par::rayon(n) }
}

/// Chooses explicit `faer::Par` parallelism for sparse factorization and solve operations of
/// dimension `dim` and stored nonzero count `nnz`.
///
/// Small matrices (`dim < 3_000 && nnz < 60_000`) always use `faer::Par::Seq` to avoid Rayon
/// synchronization overhead; medium systems cap at 4 threads; large systems scale with `nnz` up to
/// `performance_cores().min(thread_budget())`. Override explicitly with `OMP_SPARSE_PAR_THREADS`
/// (`1` = `Par::Seq`, `N > 1` = `Par::rayon(N)`).
pub fn faer_par_for(dim: usize, nnz: usize) -> faer::Par {
    static SPARSE_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    static THREADS_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let sparse_override = *SPARSE_OVERRIDE.get_or_init(|| parse_env_usize("OMP_SPARSE_PAR_THREADS"));
    let threads_override = *THREADS_OVERRIDE.get_or_init(|| parse_env_usize("OMP_THREADS_OVERRIDE"));
    resolve_faer_par(dim, nnz, thread_budget(), performance_cores(), threads_override, sparse_override)
}

/// Cached bounded Rayon thread pools keyed by thread count (`1..cores`) so multi-case sweeps and
/// concurrent co-simulation waves honor [`thread_budget`] without oversubscribing the global pool.
fn bounded_rayon_pool(n_threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&n_threads).cloned() {
        return Some(p);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .thread_name(move |i| format!("omp-budget-{n_threads}-{i}"))
        .build()
        .ok()
        .map(Arc::new)?;
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Some(guard.entry(n_threads).or_insert(pool).clone())
}

/// Runs `f` on a cached bounded Rayon thread pool of `n_threads`, propagating
/// `CASE_THREAD_BUDGET = Some(n_threads.max(1))` inside `f`.
///
/// * `n_threads <= 1` — installs `f` on a cached 1-thread pool (unless already inside a 1-thread
///   pool or on a 1-core host) so nested `par_iter` calls execute strictly serially.
/// * `2..cores` — installs `f` on a cached bounded pool of `n_threads` (or runs directly if
///   already inside a Rayon pool with `<= n_threads` threads).
/// * `>= available_parallelism` — runs `f` directly with `CASE_THREAD_BUDGET` updated.
pub fn run_with_threads<R: Send>(n_threads: usize, f: impl FnOnce() -> R + Send) -> R {
    let n = n_threads.max(1);
    let cores = logical_cores();
    if n >= cores {
        return with_thread_budget(Some(n), f);
    }
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() <= n {
        return with_thread_budget(Some(n), f);
    }
    match bounded_rayon_pool(n) {
        Some(pool) => pool.install(|| with_thread_budget(Some(n), f)),
        None => with_thread_budget(Some(n), f),
    }
}

/// Executes `f` under the calling thread's unified CPU [`thread_budget`]:
///
/// * `0` or `>= available_parallelism` — runs `f()` directly on the global Rayon pool.
/// * `1` — installs `f` on a cached 1-thread `rayon::ThreadPool` so inner `par_iter` calls execute
///   strictly single-threaded without touching the global Rayon pool.
/// * `2..cores` — installs `f` on a cached bounded `rayon::ThreadPool` of `budget` threads.
///
/// Propagates `CASE_THREAD_BUDGET` onto the pool worker thread so nested queries stay bounded.
pub fn run_with_budget<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let budget = thread_budget();
    let cores = logical_cores();
    if budget == 0 || budget >= cores {
        return f();
    }
    run_with_threads(budget, f)
}

static BLAS_SINGLE_DEPTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BLAS_SINGLE_HOOK: OnceLock<fn(bool)> = OnceLock::new();

/// Registers the backend callback used by [`BlasSingleThreadGuard`] to toggle BLAS threading
/// without introducing an upward dependency from `exec` into higher-level bridge modules.
pub(crate) fn register_blas_single_threaded_hook(f: fn(bool)) {
    let _ = BLAS_SINGLE_HOOK.set(f);
}

fn set_blas_single_threaded(single: bool) {
    if let Some(hook) = BLAS_SINGLE_HOOK.get() {
        hook(single);
    }
}

/// Ref-counted RAII guard forcing BLAS/Accelerate single-threaded while concurrent multi-worker
/// sweeps run with `inner_threads == 1` so nested thread pools do not oversubscribe cores.
pub(crate) struct BlasSingleThreadGuard;

impl BlasSingleThreadGuard {
    pub(crate) fn enter() -> Self {
        let prev = BLAS_SINGLE_DEPTH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if prev == 0 {
            set_blas_single_threaded(true);
        }
        Self
    }
}

impl Drop for BlasSingleThreadGuard {
    fn drop(&mut self) {
        let prev = BLAS_SINGLE_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        if prev == 1 {
            set_blas_single_threaded(false);
        }
    }
}

/// Runs `f` inside a cached bounded Rayon pool when `par` requests `n < logical_cores()` threads
/// so `faer` does not wake all global Rayon worker threads on medium sparse solves.
fn run_with_faer_par<R: Send>(par: faer::Par, f: impl FnOnce() -> R + Send) -> R {
    match par {
        faer::Par::Rayon(n) if n.get() < logical_cores() => run_with_threads(n.get(), f),
        _ => f(),
    }
}

/// Reference-counted symbolic sparse LU pattern for [`ParSparseLu`].
#[derive(Debug, Clone)]
pub struct ParSymbolicLu {
    inner: Arc<faer::sparse::linalg::lu::SymbolicLu<usize>>,
}

impl ParSymbolicLu {
    /// Computes the fill-reducing symbolic sparse LU structure of `mat`.
    pub fn try_new(mat: faer::sparse::SymbolicSparseColMatRef<'_, usize>) -> Result<Self, faer::sparse::FaerError> {
        let inner = faer::sparse::linalg::lu::factorize_symbolic_lu(mat, Default::default())?;
        Ok(Self { inner: Arc::new(inner) })
    }
}

/// Sparse LU factorization using explicit [`faer_par_for`] parallelism for numeric factorization
/// and triangular solves, avoiding `faer::get_global_parallelism()` contention on small systems.
#[derive(Debug, Clone)]
pub struct ParSparseLu<T> {
    symbolic: ParSymbolicLu,
    numeric: faer::sparse::linalg::lu::NumericLu<usize, T>,
    dim: usize,
    nnz: usize,
}

impl<T: faer::traits::ComplexField + Send + Sync> ParSparseLu<T> {
    /// Computes the numeric sparse LU factorization reusing `symbolic`, sized with [`faer_par_for`].
    pub fn try_new_with_symbolic(
        symbolic: ParSymbolicLu,
        mat: faer::sparse::SparseColMatRef<'_, usize, T>,
    ) -> Result<Self, faer::sparse::linalg::LuError> {
        let dim = mat.nrows();
        let nnz = mat.compute_nnz();
        let par = faer_par_for(dim, nnz);
        let numeric = run_with_faer_par(par, || -> Result<_, faer::sparse::linalg::LuError> {
            let mut numeric = faer::sparse::linalg::lu::NumericLu::new();
            let scratch = symbolic.inner.factorize_numeric_lu_scratch::<T>(par, Default::default());
            let mut buf =
                faer::dyn_stack::MemBuffer::try_new(scratch).map_err(|_| faer::sparse::FaerError::OutOfMemory)?;
            symbolic.inner.factorize_numeric_lu::<T>(
                &mut numeric,
                mat,
                par,
                faer::dyn_stack::MemStack::new(&mut buf),
                Default::default(),
            )?;
            Ok(numeric)
        })?;
        Ok(Self { symbolic, numeric, dim, nnz })
    }

    /// Solves `A x = rhs` in place using [`faer_par_for`] parallelism.
    pub fn solve_in_place(&self, rhs: faer::MatMut<'_, T>) {
        let par = faer_par_for(self.dim, self.nnz);
        run_with_faer_par(par, || {
            let scratch = self.symbolic.inner.solve_in_place_scratch::<T>(rhs.ncols(), par);
            let mut buf = faer::dyn_stack::MemBuffer::new(scratch);
            faer::sparse::linalg::lu::LuRef::new_unchecked(&self.symbolic.inner, &self.numeric)
                .solve_in_place_with_conj(faer::Conj::No, rhs, par, faer::dyn_stack::MemStack::new(&mut buf));
        });
    }

    /// Solves `A^T x = rhs` (unconjugated transpose) in place using [`faer_par_for`] parallelism.
    pub fn solve_transpose_in_place(&self, rhs: faer::MatMut<'_, T>) {
        let par = faer_par_for(self.dim, self.nnz);
        run_with_faer_par(par, || {
            let scratch = self.symbolic.inner.solve_transpose_in_place_scratch::<T>(rhs.ncols(), par);
            let mut buf = faer::dyn_stack::MemBuffer::new(scratch);
            faer::sparse::linalg::lu::LuRef::new_unchecked(&self.symbolic.inner, &self.numeric)
                .solve_transpose_in_place_with_conj(
                    faer::Conj::No,
                    rhs,
                    par,
                    faer::dyn_stack::MemStack::new(&mut buf),
                );
        });
    }

    /// Solves `A X = rhs` returning a newly allocated solution matrix.
    pub fn solve(&self, rhs: &faer::Mat<T>) -> faer::Mat<T> {
        let mut out = rhs.clone();
        self.solve_in_place(out.as_mut());
        out
    }
}

/// Reference-counted symbolic sparse LLᵀ pattern for [`ParSparseLlt`].
#[derive(Debug, Clone)]
pub struct ParSymbolicLlt {
    inner: Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
}

impl ParSymbolicLlt {
    /// Computes the fill-reducing symbolic sparse Cholesky structure of `mat`.
    pub fn try_new(
        mat: faer::sparse::SymbolicSparseColMatRef<'_, usize>,
        side: faer::Side,
    ) -> Result<Self, faer::sparse::FaerError> {
        let inner = faer::sparse::linalg::cholesky::factorize_symbolic_cholesky(
            mat,
            side,
            Default::default(),
            Default::default(),
        )?;
        Ok(Self { inner: Arc::new(inner) })
    }
}

/// Sparse LLᵀ factorization using explicit [`faer_par_for`] parallelism for numeric factorization
/// and triangular solves, avoiding `faer::get_global_parallelism()` contention on small systems.
#[derive(Debug, Clone)]
pub struct ParSparseLlt<T> {
    symbolic: ParSymbolicLlt,
    numeric: Vec<T>,
    dim: usize,
    nnz: usize,
}

impl<T: faer::traits::ComplexField + Send + Sync> ParSparseLlt<T> {
    /// Computes the numeric sparse LLᵀ factorization reusing `symbolic`, sized with [`faer_par_for`].
    pub fn try_new_with_symbolic(
        symbolic: ParSymbolicLlt,
        mat: faer::sparse::SparseColMatRef<'_, usize, T>,
        side: faer::Side,
    ) -> Result<Self, faer::sparse::linalg::LltError> {
        let dim = mat.nrows();
        let nnz = mat.compute_nnz();
        let par = faer_par_for(dim, nnz);
        let len_val = symbolic.inner.len_val();
        let numeric = run_with_faer_par(par, || -> Result<Vec<T>, faer::sparse::linalg::LltError> {
            let mut numeric = Vec::new();
            numeric.try_reserve_exact(len_val).map_err(|_| faer::sparse::FaerError::OutOfMemory)?;
            numeric.resize(len_val, T::zero_impl());
            let scratch = symbolic.inner.factorize_numeric_llt_scratch::<T>(par, Default::default());
            let mut buf =
                faer::dyn_stack::MemBuffer::try_new(scratch).map_err(|_| faer::sparse::FaerError::OutOfMemory)?;
            symbolic.inner.factorize_numeric_llt::<T>(
                &mut numeric,
                mat,
                side,
                Default::default(),
                par,
                faer::dyn_stack::MemStack::new(&mut buf),
                Default::default(),
            )?;
            Ok(numeric)
        })?;
        Ok(Self { symbolic, numeric, dim, nnz })
    }

    /// Solves `A x = rhs` in place using [`faer_par_for`] parallelism.
    pub fn solve_in_place(&self, rhs: faer::MatMut<'_, T>) {
        let par = faer_par_for(self.dim, self.nnz);
        run_with_faer_par(par, || {
            let scratch = self.symbolic.inner.solve_in_place_scratch::<T>(rhs.ncols(), par);
            let mut buf = faer::dyn_stack::MemBuffer::new(scratch);
            faer::sparse::linalg::cholesky::LltRef::new(&self.symbolic.inner, &self.numeric).solve_in_place_with_conj(
                faer::Conj::No,
                rhs,
                par,
                faer::dyn_stack::MemStack::new(&mut buf),
            );
        });
    }

    /// Solves `A X = rhs` returning a newly allocated solution matrix.
    pub fn solve(&self, rhs: &faer::Mat<T>) -> faer::Mat<T> {
        let mut out = rhs.clone();
        self.solve_in_place(out.as_mut());
        out
    }
}

/// The lock that lets only one model be assembled at a time (`assemble::assemble`). Chrono keeps
/// the default collision envelope and margin as process-wide values that every system constructor
/// resets and every new collision shape reads, so two models assembled at the same time (cases or
/// tests running in parallel threads) could take each other's settings.
///
/// The guard of the running assembly is kept in the thread, so a part of the assembly that creates
/// no Chrono collision shapes and takes long (starting a CFD helper) can let the other cases
/// assemble meanwhile: see [`release`].
pub mod assembly_lock {
    use std::cell::RefCell;
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());

    thread_local! {
        static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
    }

    fn take() -> bool {
        HELD.try_with(|h| h.borrow_mut().take().is_some()).unwrap_or(false)
    }

    fn hold() {
        let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = HELD.try_with(|h| *h.borrow_mut() = Some(g));
    }

    /// Scope of one assembly, see [`enter`].
    pub struct Assembly(bool);

    /// Waits for the lock and holds it until the returned value is dropped. A second call on a
    /// thread that holds the lock already returns at once (the outer scope keeps it).
    pub fn enter() -> Assembly {
        if HELD.try_with(|h| h.borrow().is_some()).unwrap_or(false) {
            return Assembly(false);
        }
        hold();
        Assembly(true)
    }

    impl Drop for Assembly {
        fn drop(&mut self) {
            if self.0 {
                take();
            }
        }
    }

    /// The lock given up for a stretch of the assembly, see [`release`].
    pub struct Released(bool);

    /// Gives the lock up until the returned value is dropped, which waits for it again. Without a
    /// running [`enter`] on this thread it does nothing. Only for work that does not create Chrono
    /// collision shapes or read the collision defaults, and that holds no other lock the assembling
    /// threads wait for.
    pub fn release() -> Released {
        Released(take())
    }

    impl Drop for Released {
        fn drop(&mut self) {
            if self.0 {
                hold();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::collections::HashSet;

    #[test]
    fn performance_cores_bounds_and_overrides() {
        let p = performance_cores();
        assert!(p >= 1);
        assert_eq!(resolve_performance_cores(10, 14, None, false), 10);
        assert_eq!(resolve_performance_cores(10, 14, None, true), 14);
        assert_eq!(resolve_performance_cores(10, 14, Some(6), true), 6);
        assert_eq!(resolve_performance_cores(0, 14, Some(0), false), 1);
    }

    #[test]
    fn threads_for_grain_budget_and_override() {
        assert_eq!(resolve_threads_for(0, 1024, 8, 8, None), 1);
        assert_eq!(resolve_threads_for(256, 1024, 8, 8, None), 1);
        assert_eq!(resolve_threads_for(2047, 1024, 8, 8, None), 1);
        assert_eq!(resolve_threads_for(2048, 1024, 8, 8, None), 2);
        assert_eq!(resolve_threads_for(10_000, 1024, 8, 4, None), 4);
        assert_eq!(resolve_threads_for(10_000, 1024, 3, 8, None), 3);
        assert_eq!(resolve_threads_for(10_000, 0, 8, 8, None), 1);
        assert_eq!(resolve_threads_for(10, 1024, 1, 1, Some(5)), 5);
        assert_eq!(resolve_threads_for(10_000, 1024, 8, 8, Some(0)), 1);

        let bounded = with_thread_budget(Some(1), || threads_for(1_000_000, 100));
        assert_eq!(bounded, 1);
    }

    #[test]
    fn run_with_threads_serial_and_bounded_pools() {
        let (pool_1, budget_1, distinct_1, sum_1) = run_with_threads(1, || {
            let ids: HashSet<_> = (0..128usize).into_par_iter().map(|_| std::thread::current().id()).collect();
            let s: usize = (0..128usize).into_par_iter().sum();
            (rayon::current_num_threads(), thread_budget(), ids.len(), s)
        });
        assert_eq!(pool_1, 1);
        assert_eq!(budget_1, 1);
        assert_eq!(distinct_1, 1);
        assert_eq!(sum_1, 128 * 127 / 2);

        // Zero clamps to 1 and nested run_with_threads(4, ..) inside a 1-thread pool does not deadlock.
        let nested_ok = run_with_threads(0, || run_with_threads(4, || rayon::current_num_threads()));
        assert_eq!(nested_ok, 1);

        let (pool_2, budget_2, distinct_2) = run_with_threads(2, || {
            let ids: HashSet<_> = (0..512usize).into_par_iter().map(|_| std::thread::current().id()).collect();
            (rayon::current_num_threads(), thread_budget(), ids.len())
        });
        assert!(pool_2 <= 2);
        assert_eq!(budget_2, 2);
        assert!(distinct_2 <= 2);
    }

    #[test]
    fn faer_par_for_sizing_and_overrides() {
        assert_eq!(resolve_faer_par(500, 8_000, 10, 10, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(799, 14_999, 10, 10, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(2_000, 20_000, 10, 10, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(2_000, 45_000, 10, 10, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(2_999, 59_999, 10, 10, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(3_000, 45_000, 10, 10, None, None), faer::Par::rayon(3));
        assert_eq!(resolve_faer_par(2_000, 60_000, 10, 10, None, None), faer::Par::rayon(4));
        assert_eq!(resolve_faer_par(2_000, 120_000, 10, 10, None, None), faer::Par::rayon(4));
        assert_eq!(resolve_faer_par(10_000, 250_000, 10, 8, None, None), faer::Par::rayon(8));
        assert_eq!(resolve_faer_par(10_000, 250_000, 3, 8, None, None), faer::Par::rayon(3));
        assert_eq!(resolve_faer_par(10_000, 250_000, 1, 8, None, None), faer::Par::Seq);
        assert_eq!(resolve_faer_par(100, 200, 10, 10, None, Some(6)), faer::Par::rayon(6));
        assert_eq!(resolve_faer_par(10_000, 250_000, 10, 10, None, Some(1)), faer::Par::Seq);
        assert_eq!(resolve_faer_par(10_000, 250_000, 10, 10, None, Some(0)), faer::Par::Seq);

        assert_eq!(faer_par_for(400, 5_000), faer::Par::Seq);
        assert_eq!(faer_par_for(2_500, 50_000), faer::Par::Seq);
        assert_eq!(with_thread_budget(Some(1), || faer_par_for(20_000, 400_000)), faer::Par::Seq);
    }

    #[test]
    fn par_sparse_lu_and_llt_solve_small_systems() {
        use faer::sparse::{SparseColMat, Triplet};
        use num_complex::Complex64;

        // 3x3 SPD tridiagonal: diag 4, off-diag -1
        let trips = vec![
            Triplet::new(0usize, 0usize, 4.0f64),
            Triplet::new(1, 0, -1.0),
            Triplet::new(0, 1, -1.0),
            Triplet::new(1, 1, 4.0),
            Triplet::new(2, 1, -1.0),
            Triplet::new(1, 2, -1.0),
            Triplet::new(2, 2, 4.0),
        ];
        let a = SparseColMat::<usize, f64>::try_new_from_triplets(3, 3, &trips).unwrap();
        let sym_llt = ParSymbolicLlt::try_new(a.symbolic(), faer::Side::Lower).unwrap();
        let llt = ParSparseLlt::try_new_with_symbolic(sym_llt, a.as_ref(), faer::Side::Lower).unwrap();
        let mut b = [3.0f64, 2.0, 3.0];
        llt.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut b, 3, 1));
        for v in b {
            assert!((v - 1.0).abs() < 1e-12);
        }

        // Non-symmetric complex 2x2: [[2, i], [0, 3]]
        let ctrips = vec![
            Triplet::new(0usize, 0usize, Complex64::new(2.0, 0.0)),
            Triplet::new(0, 1, Complex64::new(0.0, 1.0)),
            Triplet::new(1, 1, Complex64::new(3.0, 0.0)),
        ];
        let ca = SparseColMat::<usize, Complex64>::try_new_from_triplets(2, 2, &ctrips).unwrap();
        let csym = ParSymbolicLu::try_new(ca.symbolic()).unwrap();
        let clu = ParSparseLu::try_new_with_symbolic(csym, ca.as_ref()).unwrap();
        // A^T = [[2, 0], [i, 3]]; solve A^T x = [2, 3 + i] -> x = [1, 1]
        let mut cb = [Complex64::new(2.0, 0.0), Complex64::new(3.0, 1.0)];
        clu.solve_transpose_in_place(faer::MatMut::from_column_major_slice_mut(&mut cb, 2, 1));
        assert!((cb[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
        assert!((cb[1] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    }
}
