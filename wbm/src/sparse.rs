//! Sparse direct solution of the complex symmetric FE matrix of the hybrid FE–WB method
//! (Bergen 2010, eq. 7.19–7.22): A X = R for the n + 1 right-hand sides [C_FE-WB | f_FE].
//!
//! Backends (environment variable `WBM_SPARSE` = `faer` | `accelerate` | `pardiso` overrides
//! the default, which is the first available of Pardiso, Accelerate, faer):
//! * **faer** (portable): sparse LU; the symbolic analysis (fill-reducing ordering, elimination
//!   structure) depends only on the sparsity pattern, which is the same at every frequency, so it
//!   is computed once per mesh and reused; the right-hand sides are solved in parallel blocks.
//! * **Apple Accelerate** (macOS): its sparse solvers are real-only, so A = Ar + i·Ai is solved as
//!   the real symmetric indefinite system [Ar Ai; Ai −Ar] [xr; −xi] = [br; bi] of twice the size
//!   with Accelerate's multithreaded LDLᵀ (threshold partial pivoting); the symbolic factorization
//!   is reused.
//! * **Intel oneMKL Pardiso** (x86_64 builds with `MKLROOT`): complex symmetric (mtype 6) direct
//!   solver, multithreaded.

use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::sync::Mutex;

/// Which sparse solver factorizes the FE matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Faer,
    Accelerate,
    Pardiso,
}

impl Backend {
    pub fn available(self) -> bool {
        match self {
            Backend::Faer => true,
            Backend::Accelerate => cfg!(wbm_accelerate),
            Backend::Pardiso => cfg!(wbm_mkl),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Backend::Faer => "faer sparse LU",
            Backend::Accelerate => "Apple Accelerate sparse LDLᵀ (real 2n system)",
            Backend::Pardiso => "Intel oneMKL Pardiso (complex symmetric)",
        }
    }
    /// The backend used: `WBM_SPARSE`, else the fastest available.
    pub fn current() -> Backend {
        let pick = match std::env::var("WBM_SPARSE").map(|s| s.to_lowercase()).as_deref() {
            Ok("faer") => Some(Backend::Faer),
            Ok("accelerate") => Some(Backend::Accelerate),
            Ok("pardiso") | Ok("mkl") => Some(Backend::Pardiso),
            _ => None,
        };
        match pick.filter(|b| b.available()) {
            Some(b) => b,
            None if Backend::Pardiso.available() => Backend::Pardiso,
            None if Backend::Accelerate.available() => Backend::Accelerate,
            None => Backend::Faer,
        }
    }
}

/// Number of frequencies currently being solved concurrently, summed over the sweeps running in the process
/// (0 outside a parallel sweep).
static PARALLEL_SOLVES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tells the native multithreaded solvers (MKL Pardiso) that `n` solves run at the same time, so
/// each uses about `cores / n` threads instead of all of them. Without it a parallel frequency sweep
/// starts one full-size OpenMP team per rayon worker, which oversubscribes the machine (OpenMP
/// threads busy-wait, so this is dramatically slow on Windows). Sweeps running at the same time (parallel
/// cases) add up, and dropping the guard takes its `n` out again, in any order.
pub fn parallel_solves(n: usize) -> ParallelSolves {
    let n = n.max(1);
    PARALLEL_SOLVES.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    ParallelSolves(n)
}

/// Guard returned by [`parallel_solves`].
pub struct ParallelSolves(usize);

impl Drop for ParallelSolves {
    fn drop(&mut self) {
        PARALLEL_SOLVES.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One-time setup of the OpenMP runtime that oneMKL uses (Intel `libiomp5md`); call it at program start,
/// before anything loads MKL (the runtime reads its environment once, when it initializes; the
/// solvers also call it before their first MKL call).
/// The Intel runtime busy-waits for `KMP_BLOCKTIME` (200 ms by default) after every parallel region;
/// next to rayon's threads and, in the application, another OpenMP runtime (Chrono's), that spinning
/// steals the cores from the useful work (worst on Windows). Variables the user set are kept.
pub fn init_runtime() {
    #[cfg(not(target_os = "macos"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            if std::env::var_os("KMP_BLOCKTIME").is_none() {
                // SAFETY: runs once, before the first MKL call that reads the environment
                unsafe { std::env::set_var("KMP_BLOCKTIME", "10") };
            }
        });
    }
}

/// Symbolic analyses reused from one frequency to the next (one cache per prepared model).
#[derive(Default)]
pub struct SolverCache {
    faer: Mutex<Option<(usize, usize, faer::sparse::linalg::solvers::SymbolicLu<usize>)>>,
    #[cfg(wbm_accelerate)]
    accel: Mutex<Vec<accel::Symbolic>>,
}

impl std::fmt::Debug for SolverCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SolverCache")
    }
}

/// Compressed sparse columns of a matrix given as triplets (duplicates summed).
struct Csc {
    colptr: Vec<usize>,
    rows: Vec<usize>,
    vals: Vec<C64>,
}

fn csc(n: usize, trips: &[(usize, usize, C64)], lower_only: bool) -> Csc {
    let mut t: Vec<(usize, usize, C64)> = trips.iter().filter(|(i, j, _)| !lower_only || i >= j).copied().collect();
    t.par_sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
    let mut colptr = vec![0usize; n + 1];
    let mut rows = Vec::with_capacity(t.len());
    let mut vals: Vec<C64> = Vec::with_capacity(t.len());
    let mut last = (usize::MAX, usize::MAX);
    for (i, j, v) in t {
        if (j, i) == last {
            *vals.last_mut().unwrap() += v;
        } else {
            rows.push(i);
            vals.push(v);
            colptr[j + 1] += 1;
            last = (j, i);
        }
    }
    for j in 0..n {
        colptr[j + 1] += colptr[j];
    }
    Csc { colptr, rows, vals }
}

/// Solves A X = R (A: n × n complex symmetric from triplets, R: n × m).
pub fn solve(cache: &SolverCache, n: usize, trips: &[(usize, usize, C64)], r: &Mat<C64>) -> Result<Mat<C64>, String> {
    match Backend::current() {
        #[cfg(wbm_mkl)]
        Backend::Pardiso => pardiso::solve(n, trips, r),
        #[cfg(wbm_accelerate)]
        Backend::Accelerate => accel::solve(cache, n, trips, r),
        _ => solve_faer(cache, n, trips, r),
    }
}

fn solve_faer(cache: &SolverCache, n: usize, trips: &[(usize, usize, C64)], r: &Mat<C64>) -> Result<Mat<C64>, String> {
    use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
    let t: Vec<faer::sparse::Triplet<usize, usize, C64>> = trips.iter().map(|(i, j, v)| faer::sparse::Triplet::new(*i, *j, *v)).collect();
    let a = faer::sparse::SparseColMat::<usize, C64>::try_new_from_triplets(n, n, &t).map_err(|e| format!("FE matrix: {e:?}"))?;
    let nnz = a.compute_nnz();
    // the symbolic LU depends only on the pattern: reuse it while the pattern is unchanged
    let sym = {
        let mut g = cache.faer.lock().unwrap();
        match g.as_ref() {
            Some((gn, gnnz, s)) if *gn == n && *gnnz == nnz => s.clone(),
            _ => {
                let s = SymbolicLu::try_new(a.symbolic()).map_err(|e| format!("FE symbolic factorisation: {e:?}"))?;
                *g = Some((n, nnz, s.clone()));
                s
            }
        }
    };
    let timing = std::env::var("WBM_TIMING").is_ok();
    let t0 = std::time::Instant::now();
    let lu = Lu::try_new_with_symbolic(sym, a.as_ref()).map_err(|e| format!("FE factorisation failed: {e:?}"))?;
    if timing {
        eprintln!("  faer numeric LU {:.3}s (n = {n}, nnz = {nnz})", t0.elapsed().as_secs_f64());
    }
    // right-hand sides in parallel blocks
    let m = r.ncols();
    let threads = rayon::current_num_threads().max(1);
    let bs = m.div_ceil(threads).max(1);
    let blocks: Vec<(usize, Mat<C64>)> = (0..m.div_ceil(bs))
        .into_par_iter()
        .map(|b| {
            let c0 = b * bs;
            let w = bs.min(m - c0);
            let rb = r.subcols(c0, w).to_owned();
            (c0, faer::linalg::solvers::Solve::solve(&lu, &rb))
        })
        .collect();
    if timing {
        eprintln!("  faer solves {:.3}s ({m} rhs in {} blocks)", t0.elapsed().as_secs_f64(), m.div_ceil(bs));
    }
    let mut x = Mat::<C64>::zeros(n, m);
    for (c0, xb) in blocks {
        for j in 0..xb.ncols() {
            for i in 0..n {
                x[(i, c0 + j)] = xb[(i, j)];
            }
        }
    }
    Ok(x)
}

#[cfg(wbm_accelerate)]
mod accel {
    use super::*;
    use std::os::raw::{c_int, c_long, c_void};

    unsafe extern "C" {
        fn wbm_accel_symbolic(n: c_int, colstarts: *mut c_long, rowind: *mut c_int, pivoted: c_int) -> *mut c_void;
        fn wbm_accel_free(h: *mut c_void);
        fn wbm_accel_solve(h: *mut c_void, n: c_int, colstarts: *mut c_long, rowind: *mut c_int, vals: *mut f64, nrhs: c_int, b: *mut f64) -> c_int;
    }

    /// A symbolic LDLᵀ factorization with the pattern it belongs to.
    pub struct Symbolic {
        h: *mut c_void,
        pivoted: bool,
        colstarts: Vec<c_long>,
        rowind: Vec<c_int>,
    }
    // the handle is used by one thread at a time (taken out of the pool while in use)
    unsafe impl Send for Symbolic {}
    impl Drop for Symbolic {
        fn drop(&mut self) {
            if !self.h.is_null() {
                unsafe { wbm_accel_free(self.h) }
            }
        }
    }

    /// Lower triangle of [Ar Ai; Ai −Ar] in CSC (pattern and values).
    fn real_system(n: usize, trips: &[(usize, usize, C64)]) -> (Vec<c_long>, Vec<c_int>, Vec<f64>) {
        let mut t: Vec<(usize, usize, C64)> = Vec::with_capacity(trips.len() * 2);
        for &(i, j, v) in trips {
            if i >= j {
                // Ar (top left) and −Ar (bottom right) through a marker on the column
                t.push((i, j, v));
                t.push((i + n, j + n, -v));
            }
            // Ai in the bottom-left block (all of it)
            t.push((i + n, j, C64::new(0.0, v.im)));
        }
        let m = csc(2 * n, &t, true);
        let colstarts: Vec<c_long> = m.colptr.iter().map(|x| *x as c_long).collect();
        let rowind: Vec<c_int> = m.rows.iter().map(|x| *x as c_int).collect();
        // top-left / bottom-right entries carry Re(±A), bottom-left entries Im(A)
        let vals: Vec<f64> = (0..2 * n)
            .flat_map(|j| {
                let (a, b) = (m.colptr[j], m.colptr[j + 1]);
                (a..b).map(move |k| (j, k))
            })
            .map(|(j, k)| if m.rows[k] >= n && j < n { m.vals[k].im } else { m.vals[k].re })
            .collect();
        (colstarts, rowind, vals)
    }

    /// One factorization + solve with a pooled symbolic factorization of the given kind.
    fn attempt(cache: &SolverCache, n: usize, cs: &mut Vec<c_long>, ri: &mut Vec<c_int>, vals: &mut [f64], b: &mut [f64], m: usize, pivoted: bool) -> Result<(), String> {
        let mut sym = {
            let mut pool = cache.accel.lock().unwrap();
            let k = pool.iter().position(|s| s.pivoted == pivoted && s.colstarts == *cs && s.rowind == *ri);
            k.map(|k| pool.swap_remove(k))
        };
        if sym.is_none() {
            // the factorization refers to the structure arrays it was built from: it owns them
            let mut s = Symbolic { h: std::ptr::null_mut(), pivoted, colstarts: cs.clone(), rowind: ri.clone() };
            s.h = unsafe { wbm_accel_symbolic((2 * n) as c_int, s.colstarts.as_mut_ptr(), s.rowind.as_mut_ptr(), pivoted as c_int) };
            if s.h.is_null() {
                return Err("Accelerate: symbolic factorisation of the FE matrix failed".into());
            }
            sym = Some(s);
        }
        let mut s = sym.unwrap();
        let st = unsafe { wbm_accel_solve(s.h, (2 * n) as c_int, s.colstarts.as_mut_ptr(), s.rowind.as_mut_ptr(), vals.as_mut_ptr(), m as c_int, b.as_mut_ptr()) };
        cache.accel.lock().unwrap().push(s);
        if st != 0 { Err(format!("Accelerate: FE factorisation failed ({st})")) } else { Ok(()) }
    }

    pub fn solve(cache: &SolverCache, n: usize, trips: &[(usize, usize, C64)], r: &Mat<C64>) -> Result<Mat<C64>, String> {
        let (mut colstarts, mut rowind, vals) = real_system(n, trips);
        let m = r.ncols();
        let mut rhs = vec![0.0f64; 2 * n * m];
        for j in 0..m {
            for i in 0..n {
                let v = r[(i, j)];
                rhs[j * 2 * n + i] = v.re;
                rhs[j * 2 * n + n + i] = v.im;
            }
        }
        let t0 = std::time::Instant::now();
        let timing = std::env::var("WBM_TIMING").is_ok();
        // unpivoted LDLᵀ first (about twice as fast); the 2n system is indefinite, so the result
        // is checked on the complex system and redone with pivoting if it is not accurate
        for pivoted in [false, true] {
            let mut b = rhs.clone();
            let mut v = vals.clone();
            if attempt(cache, n, &mut colstarts, &mut rowind, &mut v, &mut b, m, pivoted).is_err() && !pivoted {
                continue;
            }
            // y = [xr; −xi]
            let x = Mat::from_fn(n, m, |i, j| C64::new(b[j * 2 * n + i], -b[j * 2 * n + n + i]));
            let res = relative_residual(n, trips, &x, r);
            if timing {
                eprintln!("  accelerate {} LDLᵀ {:.3}s (2n = {}, residual {res:.1e})", if pivoted { "pivoted" } else { "unpivoted" }, t0.elapsed().as_secs_f64(), 2 * n);
            }
            if res < 1e-8 || pivoted {
                return Ok(x);
            }
        }
        Err("Accelerate: FE factorisation failed".into())
    }
}

/// max over columns of ‖A x − r‖ / ‖r‖ for A given by triplets.
#[allow(dead_code)]
fn relative_residual(n: usize, trips: &[(usize, usize, C64)], x: &Mat<C64>, r: &Mat<C64>) -> f64 {
    let m = r.ncols();
    (0..m)
        .into_par_iter()
        .map(|j| {
            let mut ax = vec![C64::new(0.0, 0.0); n];
            for &(i, k, v) in trips {
                ax[i] += v * x[(k, j)];
            }
            let (mut num, mut den) = (0.0, 0.0);
            for i in 0..n {
                num += (ax[i] - r[(i, j)]).norm_sqr();
                den += r[(i, j)].norm_sqr();
            }
            if den > 0.0 { (num / den).sqrt() } else { num.sqrt() }
        })
        .reduce(|| 0.0, f64::max)
}

#[cfg(wbm_mkl)]
mod pardiso {
    use super::*;
    use std::os::raw::{c_int, c_void};

    unsafe extern "C" {
        fn pardiso(
            pt: *mut *mut c_void,
            maxfct: *const c_int,
            mnum: *const c_int,
            mtype: *const c_int,
            phase: *const c_int,
            n: *const c_int,
            a: *const c_void,
            ia: *const c_int,
            ja: *const c_int,
            perm: *mut c_int,
            nrhs: *const c_int,
            iparm: *mut c_int,
            msglvl: *const c_int,
            b: *mut c_void,
            x: *mut c_void,
            error: *mut c_int,
        );
        fn mkl_get_max_threads() -> c_int;
        fn mkl_set_num_threads_local(nthreads: c_int) -> c_int;
    }

    /// Restores MKL's thread count of the calling thread when dropped.
    struct LocalThreads;
    impl Drop for LocalThreads {
        fn drop(&mut self) {
            unsafe { mkl_set_num_threads_local(0) };
        }
    }

    /// Complex symmetric solve (mtype 6) of the upper triangle in CSR (= lower triangle in CSC).
    pub fn solve(n: usize, trips: &[(usize, usize, C64)], r: &Mat<C64>) -> Result<Mat<C64>, String> {
        super::init_runtime();
        let m = csc(n, trips, true);
        // threads of this factorization: MKL's default shared among the concurrent solves of a frequency
        // sweep, and not more than the size of the matrix can use (small matrices lose to the thread
        // start-up and synchronization overhead)
        let concurrent = PARALLEL_SOLVES.load(std::sync::atomic::Ordering::Relaxed).max(1);
        let threads = (unsafe { mkl_get_max_threads() } as usize / concurrent).min((n / 2500).max(1)).max(1);
        unsafe { mkl_set_num_threads_local(threads as c_int) };
        let _restore = LocalThreads;
        // CSC of the lower triangle read as CSR is the upper triangle; zero-based indices
        let ia: Vec<c_int> = m.colptr.iter().map(|x| *x as c_int).collect();
        let ja: Vec<c_int> = m.rows.iter().map(|x| *x as c_int).collect();
        let nrhs = r.ncols();
        let mut b: Vec<C64> = Vec::with_capacity(n * nrhs);
        for j in 0..nrhs {
            for i in 0..n {
                b.push(r[(i, j)]);
            }
        }
        let mut x = vec![C64::new(0.0, 0.0); n * nrhs];
        let mut pt: [*mut c_void; 64] = [std::ptr::null_mut(); 64];
        let mut iparm = [0 as c_int; 64];
        iparm[0] = 1; // non-default parameters
        iparm[1] = 2; // METIS ordering
        iparm[9] = 8; // pivot perturbation 1e-8
        iparm[10] = 1; // scaling
        iparm[12] = 1; // weighted matching (symmetric indefinite)
        iparm[34] = 1; // zero-based indices
        let (maxfct, mnum, mtype, msglvl, nn, nr) = (1, 1, 6, 0, n as c_int, nrhs as c_int);
        let mut perm = vec![0 as c_int; n];
        let mut err: c_int = 0;
        let run = |phase: c_int, pt: &mut [*mut c_void; 64], iparm: &mut [c_int; 64], perm: &mut [c_int], b: &mut [C64], x: &mut [C64], err: &mut c_int| unsafe {
            pardiso(pt.as_mut_ptr(), &maxfct, &mnum, &mtype, &phase, &nn, m.vals.as_ptr() as *const c_void, ia.as_ptr(), ja.as_ptr(), perm.as_mut_ptr(), &nr, iparm.as_mut_ptr(), &msglvl, b.as_mut_ptr() as *mut c_void, x.as_mut_ptr() as *mut c_void, err);
        };
        run(13, &mut pt, &mut iparm, &mut perm, &mut b, &mut x, &mut err);
        let e = err;
        run(-1, &mut pt, &mut iparm, &mut perm, &mut b, &mut x, &mut err);
        if e != 0 {
            return Err(format!("Pardiso failed with error {e}"));
        }
        Ok(Mat::from_fn(n, nrhs, |i, j| x[j * n + i]))
    }
}
