//! Execution control, cancellation constants, CPU thread-budget scheduling, and the global
//! Chrono assembly lock.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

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

/// Threads the case running on the calling thread may use for its own parallel work (the chunks of
/// a frequency sweep): the share of the cores that the case planner gives it while cases run at the
/// same time, else all cores.
pub fn thread_budget() -> usize {
    CASE_THREAD_BUDGET
        .with(|b| b.get())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1)
}

/// Temporarily overrides [`CASE_THREAD_BUDGET`] on the calling thread for the duration of `f`,
/// restoring the previous value on return or unwind.
pub(crate) fn with_thread_budget<R>(budget: Option<usize>, f: impl FnOnce() -> R) -> R {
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
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
    if budget == 0 || budget >= cores {
        return f();
    }
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() <= budget {
        return f();
    }
    match bounded_rayon_pool(budget) {
        Some(pool) => pool.install(|| with_thread_budget(Some(budget), f)),
        None => f(),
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
