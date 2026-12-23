//! Complex symmetric sparse direct solver for hybrid FE-WB systems: `A X = R`.
//!
//! Backends (selected by `WBM_SPARSE` = `faer` | `accelerate` | `pardiso`, defaulting to the
//! fastest compiled-in backend: Pardiso > Accelerate > `faer`):
//! * **faer** (portable): sparse LU with reusable symbolic pattern analysis.
//! * **Apple Accelerate** (macOS): solves `A = Ar + i Ai` as the real symmetric indefinite `2n`
//!   system `[Ar Ai; Ai -Ar] [xr; -xi] = [br; bi]` with reusable symbolic LDLᵀ and probe fallback
//!   from unpivoted to pivoted LDLᵀ.
//! * **Intel oneMKL Pardiso** (x86_64 with `MKLROOT`): complex symmetric `mtype = 6` direct solver
//!   with thread-local `mkl_set_num_threads_local`.

use crate::runtime::active_parallel_solves;
use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::marker::PhantomData;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Error message returned when an operation is aborted via a cancellation flag.
pub const CANCELLED: &str = "stopped by user";

/// Which sparse solver factorizes complex symmetric FE matrices.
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
            Backend::Accelerate => cfg!(omp_sparse_accelerate),
            Backend::Pardiso => cfg!(omp_sparse_mkl),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Backend::Faer => "faer sparse LU",
            Backend::Accelerate => "Apple Accelerate sparse LDLᵀ (real 2n system)",
            Backend::Pardiso => "Intel oneMKL Pardiso (complex symmetric)",
        }
    }

    /// The backend selected by `WBM_SPARSE`, else the fastest available.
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

/// Symbolic analyses reused across frequency sweeps (one cache per prepared model).
#[derive(Default)]
pub struct SolverCache {
    faer: Mutex<Option<(usize, usize, u64, faer::sparse::linalg::solvers::SymbolicLu<usize>)>>,
    #[cfg(omp_sparse_accelerate)]
    accel: Mutex<Vec<accel::Symbolic>>,
}

impl SolverCache {
    /// Releases cached symbolic factorizations immediately.
    pub fn clear(&self) {
        *self.faer.lock().unwrap_or_else(|e| e.into_inner()) = None;
        #[cfg(omp_sparse_accelerate)]
        self.accel.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl std::fmt::Debug for SolverCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SolverCache")
    }
}

struct Csc {
    colptr: Vec<usize>,
    rows: Vec<usize>,
    vals: Vec<C64>,
}

fn csc_from_vec(n: usize, mut t: Vec<(usize, usize, C64)>, lower_only: bool) -> Result<Csc, String> {
    if lower_only {
        t.retain(|(i, j, _)| i >= j);
    }
    for &(i, j, _) in &t {
        if i >= n || j >= n {
            return Err(format!("FE sparse matrix index ({i}, {j}) out of bounds for n = {n}"));
        }
    }
    if active_parallel_solves() <= 1 && t.len() >= 16_384 {
        t.par_sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
    } else {
        t.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
    }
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
    Ok(Csc { colptr, rows, vals })
}

fn pattern_hash(colptr: &[usize], rows: &[usize]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in colptr.iter().chain(rows.iter()) {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Reusable numeric factorization of a complex symmetric matrix `A`.
pub struct FactoredFe<'a> {
    inner: FactoredInner<'a>,
}

enum FactoredInner<'a> {
    Faer {
        n: usize,
        lu: faer::sparse::linalg::solvers::Lu<usize, C64>,
        _cache: PhantomData<&'a SolverCache>,
    },
    #[cfg(omp_sparse_accelerate)]
    Accelerate(accel::Factored<'a>),
    #[cfg(omp_sparse_mkl)]
    Pardiso(pardiso::Factored),
}

impl<'a> FactoredFe<'a> {
    /// Factorizes `A` (consuming `trips` before numeric factorization to minimize peak RAM).
    pub fn factor(
        cache: &'a SolverCache,
        n: usize,
        trips: Vec<(usize, usize, C64)>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self, String> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        let inner = match Backend::current() {
            #[cfg(omp_sparse_mkl)]
            Backend::Pardiso => FactoredInner::Pardiso(pardiso::Factored::factor(n, trips, cancel)?),
            #[cfg(omp_sparse_accelerate)]
            Backend::Accelerate => FactoredInner::Accelerate(accel::Factored::factor(cache, n, trips, cancel)?),
            _ => {
                let lu = factor_faer(cache, n, trips, cancel)?;
                FactoredInner::Faer { n, lu, _cache: PhantomData }
            }
        };
        Ok(FactoredFe { inner })
    }

    /// Solves `A X = R` in place into `rx` using the already-computed factorization.
    pub fn solve_in_place(&mut self, rx: &mut Mat<C64>, cancel: Option<&AtomicBool>) -> Result<(), String> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        match &mut self.inner {
            FactoredInner::Faer { n, lu, .. } => {
                if rx.nrows() != *n {
                    return Err(format!("FE RHS row count {} != matrix dimension {n}", rx.nrows()));
                }
                let m = rx.ncols();
                let col_chunk = 16usize;
                for c0 in (0..m).step_by(col_chunk) {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(CANCELLED.into());
                    }
                    let w = col_chunk.min(m - c0);
                    faer::linalg::solvers::Solve::solve_in_place(lu, rx.subcols_mut(c0, w));
                }
                Ok(())
            }
            #[cfg(omp_sparse_accelerate)]
            FactoredInner::Accelerate(f) => f.solve_in_place(rx, cancel),
            #[cfg(omp_sparse_mkl)]
            FactoredInner::Pardiso(f) => f.solve_in_place(rx, cancel),
        }
    }
}

/// Solves `A X = R` (`A`: `n x n` complex symmetric from triplets, `R`: `n x m`).
pub fn solve(cache: &SolverCache, n: usize, trips: &[(usize, usize, C64)], r: &Mat<C64>) -> Result<Mat<C64>, String> {
    let mut rx = r.clone();
    solve_in_place_cancel(cache, n, trips.to_vec(), &mut rx, None)?;
    Ok(rx)
}

/// Solves `A X = R` in-place into `rx` with optional cancellation check.
pub fn solve_in_place_cancel(
    cache: &SolverCache,
    n: usize,
    trips: Vec<(usize, usize, C64)>,
    rx: &mut Mat<C64>,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    if rx.nrows() != n {
        return Err(format!("FE RHS row count {} != matrix dimension {n}", rx.nrows()));
    }
    let mut fac = FactoredFe::factor(cache, n, trips, cancel)?;
    fac.solve_in_place(rx, cancel)
}

fn factor_faer(
    cache: &SolverCache,
    n: usize,
    trips: Vec<(usize, usize, C64)>,
    cancel: Option<&AtomicBool>,
) -> Result<faer::sparse::linalg::solvers::Lu<usize, C64>, String> {
    use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
    let m_csc = csc_from_vec(n, trips, false)?;
    let nnz = m_csc.vals.len();
    let pat_hash = pattern_hash(&m_csc.colptr, &m_csc.rows);
    let sym_mat = faer::sparse::SymbolicSparseColMat::new_checked(n, n, m_csc.colptr, None, m_csc.rows);
    let a = faer::sparse::SparseColMat::<usize, C64>::new(sym_mat, m_csc.vals);

    let sym = {
        let mut g = cache.faer.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_ref() {
            Some((gn, gnnz, gh, s)) if *gn == n && *gnnz == nnz && *gh == pat_hash => s.clone(),
            _ => {
                let s = SymbolicLu::try_new(a.symbolic()).map_err(|e| format!("FE symbolic factorisation: {e:?}"))?;
                *g = Some((n, nnz, pat_hash, s.clone()));
                s
            }
        }
    };
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CANCELLED.into());
    }
    let timing = std::env::var("WBM_TIMING").is_ok();
    let t0 = std::time::Instant::now();
    let lu = match Lu::try_new_with_symbolic(sym, a.as_ref()) {
        Ok(lu) => lu,
        Err(_) => {
            let s = SymbolicLu::try_new(a.symbolic()).map_err(|e| format!("FE symbolic factorisation: {e:?}"))?;
            *cache.faer.lock().unwrap_or_else(|e| e.into_inner()) = Some((n, nnz, pat_hash, s.clone()));
            Lu::try_new_with_symbolic(s, a.as_ref()).map_err(|e| format!("FE factorisation failed: {e:?}"))?
        }
    };
    drop(a);
    if timing {
        eprintln!("  faer numeric LU {:.3}s (n = {n}, nnz = {nnz})", t0.elapsed().as_secs_f64());
    }
    Ok(lu)
}

#[cfg(omp_sparse_accelerate)]
mod accel {
    use super::*;
    use std::os::raw::{c_int, c_long, c_void};

    // SAFETY: C symbols compiled from `native/accel.c` into `omp_sparse_accel_native` on macOS.
    unsafe extern "C" {
        fn omp_sa_sym_create(n: c_int, colstarts: *mut c_long, rowind: *mut c_int, pivoted: c_int) -> *mut c_void;
        fn omp_sa_sym_free(h: *mut c_void);
        fn omp_sa_sym_factor(
            sym_h: *mut c_void,
            n: c_int,
            colstarts: *mut c_long,
            rowind: *mut c_int,
            vals: *mut f64,
        ) -> *mut c_void;
        fn omp_sa_sym_solve_factored(fac_h: *mut c_void, n: c_int, nrhs: c_int, b: *mut f64) -> c_int;
        fn omp_sa_sym_free_factor(fac_h: *mut c_void);
    }

    pub struct Symbolic {
        h: *mut c_void,
        pivoted: bool,
        colstarts: Vec<c_long>,
        rowind: Vec<c_int>,
    }

    // SAFETY: pooled symbolic handles are checked out exclusively to one caller at a time.
    unsafe impl Send for Symbolic {}

    impl Drop for Symbolic {
        fn drop(&mut self) {
            if !self.h.is_null() {
                // SAFETY: handle returned by `omp_sa_sym_create` and freed once on drop.
                unsafe { omp_sa_sym_free(self.h) };
            }
        }
    }

    fn real_system_csc(
        n: usize,
        trips: Vec<(usize, usize, C64)>,
    ) -> Result<(Vec<c_long>, Vec<c_int>, Vec<f64>), String> {
        let mut t: Vec<(usize, usize, f64)> = Vec::with_capacity(trips.len() * 2);
        for (i, j, v) in trips {
            if i >= n || j >= n {
                return Err(format!("FE sparse matrix index ({i}, {j}) out of bounds for n = {n}"));
            }
            if i >= j {
                t.push((i, j, v.re));
                t.push((i + n, j + n, -v.re));
            }
            t.push((i + n, j, v.im));
        }
        if active_parallel_solves() <= 1 && t.len() >= 16_384 {
            t.par_sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
        } else {
            t.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
        }
        let mut colstarts = vec![0 as c_long; 2 * n + 1];
        let mut rowind = Vec::with_capacity(t.len());
        let mut vals = Vec::with_capacity(t.len());
        let mut last = (usize::MAX, usize::MAX);
        for (i, j, v) in t {
            if (j, i) == last {
                *vals.last_mut().unwrap() += v;
            } else {
                rowind.push(i as c_int);
                vals.push(v);
                colstarts[j + 1] += 1;
                last = (j, i);
            }
        }
        for j in 0..(2 * n) {
            colstarts[j + 1] += colstarts[j];
        }
        Ok((colstarts, rowind, vals))
    }

    fn sym_spmv_real(n2: usize, colstarts: &[c_long], rowind: &[c_int], vals: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; n2];
        for col in 0..n2 {
            let xc = x[col];
            let start = colstarts[col] as usize;
            let end = colstarts[col + 1] as usize;
            let mut sum_col = 0.0f64;
            for k in start..end {
                let row = rowind[k] as usize;
                let v = vals[k];
                if row == col {
                    y[col] += v * xc;
                } else {
                    y[row] += v * xc;
                    sum_col += v * x[row];
                }
            }
            y[col] += sum_col;
        }
        y
    }

    pub struct Factored<'a> {
        cache: &'a SolverCache,
        n: usize,
        sym: Option<Symbolic>,
        fac: *mut c_void,
    }

    impl Drop for Factored<'_> {
        fn drop(&mut self) {
            if !self.fac.is_null() {
                // SAFETY: numeric handle returned by `omp_sa_sym_factor`, freed before symbolic handle.
                unsafe { omp_sa_sym_free_factor(self.fac) };
                self.fac = std::ptr::null_mut();
            }
            if let Some(s) = self.sym.take() {
                self.cache.accel.lock().unwrap_or_else(|e| e.into_inner()).push(s);
            }
        }
    }

    impl<'a> Factored<'a> {
        pub fn factor(
            cache: &'a SolverCache,
            n: usize,
            trips: Vec<(usize, usize, C64)>,
            cancel: Option<&AtomicBool>,
        ) -> Result<Factored<'a>, String> {
            let (colstarts, rowind, mut vals) = real_system_csc(n, trips)?;
            let n2 = 2 * n;
            let t0 = std::time::Instant::now();
            let timing = std::env::var("WBM_TIMING").is_ok();
            for pivoted in [false, true] {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(CANCELLED.into());
                }
                let mut sym = {
                    let mut pool = cache.accel.lock().unwrap_or_else(|e| e.into_inner());
                    let k = pool.iter().position(|s| s.pivoted == pivoted && s.colstarts == colstarts && s.rowind == rowind);
                    k.map(|k| pool.swap_remove(k))
                };
                if sym.is_none() {
                    let mut s = Symbolic {
                        h: std::ptr::null_mut(),
                        pivoted,
                        colstarts: colstarts.clone(),
                        rowind: rowind.clone(),
                    };
                    // SAFETY: CSC pattern buffers are valid and owned by `s` for the symbolic handle lifetime.
                    s.h = unsafe {
                        omp_sa_sym_create(n2 as c_int, s.colstarts.as_mut_ptr(), s.rowind.as_mut_ptr(), pivoted as c_int)
                    };
                    if s.h.is_null() {
                        return Err("Accelerate: symbolic factorisation of the FE matrix failed".into());
                    }
                    sym = Some(s);
                }
                let mut s = sym.unwrap();
                let mut v = if !pivoted { vals.clone() } else { std::mem::take(&mut vals) };
                // SAFETY: `s.h` is a valid symbolic handle matching `(n2, s.colstarts, s.rowind)` and `v`.
                let fac = unsafe {
                    omp_sa_sym_factor(s.h, n2 as c_int, s.colstarts.as_mut_ptr(), s.rowind.as_mut_ptr(), v.as_mut_ptr())
                };
                drop(v);
                if fac.is_null() {
                    cache.accel.lock().unwrap_or_else(|e| e.into_inner()).push(s);
                    if pivoted {
                        return Err("Accelerate: FE factorisation failed".into());
                    }
                    continue;
                }
                let guard = Factored { cache, n, sym: Some(s), fac };
                if !pivoted && n2 > 0 {
                    let x_true: Vec<f64> = (0..n2)
                        .map(|i| (((i as u64).wrapping_mul(2_654_435_761) >> 16) % 2001) as f64 / 1000.0 - 1.0)
                        .collect();
                    let b_ref = sym_spmv_real(n2, &colstarts, &rowind, &vals, &x_true);
                    let mut b_sol = b_ref.clone();
                    // SAFETY: `guard.fac` is valid and `b_sol` has length `n2`.
                    let st = unsafe { omp_sa_sym_solve_factored(guard.fac, n2 as c_int, 1, b_sol.as_mut_ptr()) };
                    let res = if st == 0 && b_sol.iter().all(|val| val.is_finite()) {
                        let my = sym_spmv_real(n2, &colstarts, &rowind, &vals, &b_sol);
                        let (mut num, mut den) = (0.0f64, 0.0f64);
                        for i in 0..n2 {
                            let d = my[i] - b_ref[i];
                            num += d * d;
                            den += b_ref[i] * b_ref[i];
                        }
                        if den > 0.0 { (num / den).sqrt() } else { num.sqrt() }
                    } else {
                        f64::INFINITY
                    };
                    if timing {
                        eprintln!(
                            "  accelerate unpivoted LDLᵀ factor {:.3}s (2n = {n2}, probe residual {res:.1e})",
                            t0.elapsed().as_secs_f64()
                        );
                    }
                    if res < 1e-8 {
                        return Ok(guard);
                    }
                    drop(guard);
                    continue;
                }
                if timing {
                    eprintln!(
                        "  accelerate {} LDLᵀ factor {:.3}s (2n = {n2})",
                        if pivoted { "pivoted" } else { "unpivoted" },
                        t0.elapsed().as_secs_f64()
                    );
                }
                return Ok(guard);
            }
            Err("Accelerate: FE factorisation failed".into())
        }

        pub fn solve_in_place(&mut self, rx: &mut Mat<C64>, cancel: Option<&AtomicBool>) -> Result<(), String> {
            if rx.nrows() != self.n {
                return Err(format!("FE RHS row count {} != matrix dimension {}", rx.nrows(), self.n));
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(CANCELLED.into());
            }
            let n = self.n;
            let m = rx.ncols();
            if m == 0 || n == 0 {
                return Ok(());
            }
            let mut b = vec![0.0f64; 2 * n * m];
            for j in 0..m {
                for i in 0..n {
                    let v = rx[(i, j)];
                    b[j * 2 * n + i] = v.re;
                    b[j * 2 * n + n + i] = v.im;
                }
            }
            // SAFETY: `self.fac` is live and `b` holds `2 * n * m` contiguous column-major doubles.
            let st = unsafe { omp_sa_sym_solve_factored(self.fac, (2 * n) as c_int, m as c_int, b.as_mut_ptr()) };
            if st != 0 {
                return Err(format!("Accelerate: FE solve failed ({st})"));
            }
            for j in 0..m {
                for i in 0..n {
                    rx[(i, j)] = C64::new(b[j * 2 * n + i], -b[j * 2 * n + n + i]);
                }
            }
            Ok(())
        }
    }
}

#[cfg(omp_sparse_mkl)]
mod pardiso {
    use super::*;
    use crate::runtime::init_runtime;
    use std::os::raw::{c_int, c_void};

    // SAFETY: Intel oneMKL single dynamic library `mkl_rt` C ABI (LP64 / 32-bit MKL_INT).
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

    struct LocalThreads;
    impl Drop for LocalThreads {
        fn drop(&mut self) {
            // SAFETY: restores calling thread's oneMKL thread count to default.
            unsafe { mkl_set_num_threads_local(0) };
        }
    }

    pub struct Factored {
        n: usize,
        ia: Vec<c_int>,
        ja: Vec<c_int>,
        vals: Vec<C64>,
        pt: [*mut c_void; 64],
        iparm: [c_int; 64],
        perm: Vec<c_int>,
    }

    fn scoped_mkl_threads(n: usize) -> LocalThreads {
        let concurrent = active_parallel_solves().max(1);
        // SAFETY: side-effect-free query of MKL's max thread count.
        let threads = (unsafe { mkl_get_max_threads() } as usize / concurrent).min((n / 2500).max(1)).max(1);
        // SAFETY: thread-local oneMKL thread cap; restored when `LocalThreads` drops.
        unsafe { mkl_set_num_threads_local(threads as c_int) };
        LocalThreads
    }

    impl Drop for Factored {
        fn drop(&mut self) {
            let (maxfct, mnum, mtype, phase, nn, nr, msglvl) = (1, 1, 6, -1, self.n as c_int, 0, 0);
            let mut err: c_int = 0;
            // SAFETY: releases Pardiso internal storage for `self.pt`.
            unsafe {
                pardiso(
                    self.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &nn,
                    self.vals.as_ptr() as *const c_void,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nr,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            }
        }
    }

    impl Factored {
        pub fn factor(
            n: usize,
            trips: Vec<(usize, usize, C64)>,
            cancel: Option<&AtomicBool>,
        ) -> Result<Self, String> {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(CANCELLED.into());
            }
            init_runtime();
            let mut trips = trips;
            trips.extend((0..n).map(|i| (i, i, C64::new(0.0, 0.0))));
            let m = csc_from_vec(n, trips, true)?;
            let _restore = scoped_mkl_threads(n);
            let ia: Vec<c_int> = m.colptr.iter().map(|x| *x as c_int).collect();
            let ja: Vec<c_int> = m.rows.iter().map(|x| *x as c_int).collect();
            let pt: [*mut c_void; 64] = [std::ptr::null_mut(); 64];
            let mut iparm = [0 as c_int; 64];
            iparm[0] = 1;
            iparm[1] = 2;
            iparm[9] = 8;
            iparm[10] = 1;
            iparm[12] = 1;
            iparm[34] = 1;
            let perm = vec![0 as c_int; n];
            let mut f = Factored { n, ia, ja, vals: m.vals, pt, iparm, perm };
            let (maxfct, mnum, mtype, phase, nn, nr, msglvl) = (1, 1, 6, 12, n as c_int, 0, 0);
            let mut err: c_int = 0;
            // SAFETY: valid 0-based CSR upper-triangle complex symmetric matrix for Pardiso phase 12.
            unsafe {
                pardiso(
                    f.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &nn,
                    f.vals.as_ptr() as *const c_void,
                    f.ia.as_ptr(),
                    f.ja.as_ptr(),
                    f.perm.as_mut_ptr(),
                    &nr,
                    f.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            }
            if err != 0 {
                return Err(format!("Pardiso factorisation failed with error {err}"));
            }
            Ok(f)
        }

        pub fn solve_in_place(&mut self, rx: &mut Mat<C64>, cancel: Option<&AtomicBool>) -> Result<(), String> {
            if rx.nrows() != self.n {
                return Err(format!("FE RHS row count {} != matrix dimension {}", rx.nrows(), self.n));
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(CANCELLED.into());
            }
            let n = self.n;
            let nrhs = rx.ncols();
            if nrhs == 0 || n == 0 {
                return Ok(());
            }
            let _restore = scoped_mkl_threads(n);
            let mut b: Vec<C64> = Vec::with_capacity(n * nrhs);
            for j in 0..nrhs {
                for i in 0..n {
                    b.push(rx[(i, j)]);
                }
            }
            let mut x = vec![C64::new(0.0, 0.0); n * nrhs];
            let (maxfct, mnum, mtype, phase, nn, nr, msglvl) = (1, 1, 6, 33, n as c_int, nrhs as c_int, 0);
            let mut err: c_int = 0;
            // SAFETY: valid factorized `self.pt` and contiguous `n * nrhs` complex buffers.
            unsafe {
                pardiso(
                    self.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &nn,
                    self.vals.as_ptr() as *const c_void,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nr,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    b.as_mut_ptr() as *mut c_void,
                    x.as_mut_ptr() as *mut c_void,
                    &mut err,
                );
            }
            if err != 0 {
                return Err(format!("Pardiso solve failed with error {err}"));
            }
            for j in 0..nrhs {
                for i in 0..n {
                    rx[(i, j)] = x[j * n + i];
                }
            }
            Ok(())
        }
    }
}
