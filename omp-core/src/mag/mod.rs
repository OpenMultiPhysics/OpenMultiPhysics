//! Pure-Rust magnetics numerical core:
//!
//! * [`materials`] — nonlinear $B(H)$ PCHIP splines, material presets, permanent magnets & thermal laws
//! * [`loss`] — Steinmetz, iGSE, Bertotti 3-term core loss & scalar Jiles–Atherton hysteresis ODE
//! * [`reluctance`] — Tier 0 Modified Magnetic Nodal Analysis (MMNA) 0D reluctance networks
//! * [`fem2d`] — Tier 1 2D planar $A_z$ FEM (`Tri3`/`Tri6`, Newton-Raphson, harmonic/transient MQS, windings)
//! * [`axi`] — Tier 1 2D axisymmetric $u = r A_\phi$ singularity-free FEM
//! * [`sliding`] — fixed-topology circular & linear air-gap sliding-band mortar coupling
//! * [`force`] — stored energy, co-energy, Maxwell stress tensor, Arkkio torque, Coulomb–Eggs virtual work, inductance
//! * [`wrench`] — frames, reference points and reactions of the force and torque handed to the mechanics
//! * [`viz`] — compact `MagViz` / `Mag3dViz` results and harmonic `FieldResult` builders
//! * Tier 2 3D solvers: [`biotsavart`], [`fem3d_scalar`], [`gauge`], [`fem3d_edge`]
//!
//! All quantities are in SI units: $\mathbf{B}$ [T], $\mathbf{H}$ [A/m], $\mathbf{M}$ [A/m],
//! $A_z$ [Wb/m], $\Phi$ [Wb], $\mathcal{F}$ [A·turns], $\mathcal{R}$ [1/H], $\sigma$ [S/m].

pub mod axi;
pub mod biotsavart;
pub mod defs;
pub mod fem2d;
pub mod fem3d_edge;
pub mod fem3d_scalar;
pub mod force;
pub mod gauge;
pub mod link;
pub mod loss;
pub mod magnetostriction;
pub mod materials;
pub mod params;
pub mod reluctance;
pub mod sliding;
pub mod templates;
pub mod viz;
pub mod wrench;

pub use defs::{channel_notes, defs, notes, specific_help};
pub use link::validate;

/// Vacuum permeability $\mu_0 = 4\pi \times 10^{-7}$ [H/m].
pub const MU0: f64 = 4.0 * std::f64::consts::PI * 1e-7;

/// Vacuum reluctivity $\nu_0 = 1 / \mu_0$ [m/H].
pub const NU0: f64 = 1.0 / MU0;

/// Result channel behind the signal interface `out` of a magnetic probe, for the control blocks that read it:
/// the flux Φ [Wb] of a `mag_flux_probe`, the selected field quantity of a `mag_field_probe`.
pub fn signal_channel(kind: &str, interface: &str) -> Option<&'static str> {
    match (kind, interface) {
        ("mag_flux_probe", "out") => Some("flux"),
        ("mag_field_probe", "out") => Some("signal"),
        _ => None,
    }
}

/// Whether a component kind belongs to the magnetics domain (`mag_*`).
pub fn is_magnetic(kind: &str) -> bool {
    crate::library::is_kind_family(kind, "mag")
}

/// Memory- and CPU-bounded worker count for parallel frequency sweeps.
///
/// Caps workers at `performance_cores().min(thread_budget()).min(n_items)` and further bounds
/// concurrent sparse-LU workers so estimated peak factor memory stays within the process budget
/// (override with `OMP_SWEEP_MEM_BUDGET_MB=<MB>`; default 2048 MB).
pub(crate) fn sweep_worker_count(n_items: usize, est_bytes_per_worker: usize) -> usize {
    if n_items <= 1 {
        return 1;
    }
    let cpu_cap = crate::exec::performance_cores().min(crate::exec::thread_budget()).min(n_items).max(1);
    if cpu_cap <= 1 || est_bytes_per_worker == 0 {
        return cpu_cap;
    }
    let mem_budget_mb: usize = std::env::var("OMP_SWEEP_MEM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(2048);
    let mem_budget_bytes = mem_budget_mb.saturating_mul(1024 * 1024);
    let mem_cap = (mem_budget_bytes / est_bytes_per_worker).max(1);
    cpu_cap.min(mem_cap).max(1)
}

/// Shared `faer` 0.24 sparse direct linear algebra helpers with symbolic-pattern, symmetric LLᵀ,
/// native Apple Accelerate / Intel oneMKL sparse Cholesky / LDLᵀ / LU (with in-place refactorization),
/// CSC value-slot, and optional numeric-factor caching.
pub(crate) mod linalg {
    use crate::exec::{ParSparseLlt as Llt, ParSparseLu as Lu, ParSymbolicLlt as SymbolicLlt, ParSymbolicLu as SymbolicLu};
    use crate::pde::accel::{self, NativeSparseFactor, SparseKind};
    use faer::sparse::{SparseColMat, Triplet};
    use faer::{Mat, MatMut, Side};
    use num_complex::Complex64 as C64;

    /// Symmetry class of a real sparse linear system for selecting the cheapest direct factorization.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SolveSymmetry {
        /// Symmetric positive definite (Cholesky LLᵀ, falling back to LDLᵀ / LU if indefinite).
        Spd,
        /// Symmetric indefinite saddle-point matrix such as `[K, M^T; M, 0]` (native supernodal
        /// LDLᵀ with threshold partial pivoting, falling back to LU).
        SymIndef,
        /// General unsymmetric matrix (LU).
        General,
    }

    #[inline]
    fn find_row_pos(rows: &[usize], target: usize) -> Option<usize> {
        if rows.len() <= 16 {
            for (pos, &r) in rows.iter().enumerate() {
                if r == target {
                    return Some(pos);
                }
                if r > target {
                    return None;
                }
            }
            None
        } else {
            rows.binary_search(&target).ok()
        }
    }

    fn build_slot_map<T>(
        csc: &SparseColMat<usize, T>,
        triplets: &[(usize, usize, T)],
    ) -> (Vec<usize>, Vec<(usize, usize)>) {
        let symbolic = csc.symbolic();
        let mut slot_map = Vec::with_capacity(triplets.len());
        let mut slot_coords = Vec::with_capacity(triplets.len());
        for &(i, j, _) in triplets {
            let range = symbolic.col_range(j);
            let rows = &symbolic.row_idx()[range.clone()];
            let pos = find_row_pos(rows, i).expect("triplet present in freshly built CSC");
            slot_map.push(range.start + pos);
            slot_coords.push((i, j));
        }
        (slot_map, slot_coords)
    }

    /// Scatters `triplets` into a cached CSC value buffer in place (O(nnz_trips) linear pass over
    /// the matching prefix when assembly order is unchanged, falling back to per-column lookup for
    /// any reordered tail such as sliding-band mortar entries). Returns `false` if any triplet lies
    /// outside the cached sparsity pattern.
    fn scatter_into_csc<T: Copy + std::ops::AddAssign>(
        csc: &mut SparseColMat<usize, T>,
        zero: T,
        slot_map: &[usize],
        slot_coords: &[(usize, usize)],
        triplets: &[(usize, usize, T)],
    ) -> bool {
        let n = csc.nrows();
        let (symbolic, vals) = csc.parts_mut();
        vals.fill(zero);
        let prefix = triplets.len().min(slot_map.len());
        let mut start_fallback = prefix;
        for k in 0..prefix {
            let (i, j, v) = triplets[k];
            if (i, j) == slot_coords[k] {
                vals[slot_map[k]] += v;
            } else {
                start_fallback = k;
                break;
            }
        }
        if start_fallback == triplets.len() {
            return true;
        }
        for &(i, j, v) in &triplets[start_fallback..] {
            if i >= n || j >= n {
                return false;
            }
            let range = symbolic.col_range(j);
            let rows = &symbolic.row_idx()[range.clone()];
            let Some(pos) = find_row_pos(rows, i) else {
                return false;
            };
            vals[range.start + pos] += v;
        }
        true
    }

    enum CachedFactor {
        Llt(Llt<f64>),
        Lu(Lu<f64>),
    }

    impl CachedFactor {
        #[inline]
        fn solve_in_place_vec(&self, buf: &mut [f64], n: usize) {
            let view = MatMut::from_column_major_slice_mut(buf, n, 1);
            match self {
                CachedFactor::Llt(llt) => llt.solve_in_place(view),
                CachedFactor::Lu(lu) => lu.solve_in_place(view),
            }
        }

        #[inline]
        fn solve_mat(&self, rhs: &Mat<f64>) -> Mat<f64> {
            match self {
                CachedFactor::Llt(llt) => llt.solve(rhs),
                CachedFactor::Lu(lu) => lu.solve(rhs),
            }
        }
    }

    struct NativeCached {
        kind: SparseKind,
        factor: NativeSparseFactor,
        /// Maps each `faer` CSC value slot to its index in `vals` (`usize::MAX` for skipped upper-triangle entries).
        csc_to_native: Vec<usize>,
        vals: Vec<f64>,
    }

    enum ActiveNumeric {
        None,
        Native,
        Faer(CachedFactor),
    }

    fn build_native_from_csc(csc: &SparseColMat<usize, f64>, kind: SparseKind) -> Result<NativeCached, String> {
        let n = csc.nrows();
        let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
        let symbolic = csc.symbolic();
        let row_src = symbolic.row_idx();
        let val_src = csc.val();
        let total_src = val_src.len();

        let mut col_ptr = Vec::with_capacity(n + 1);
        col_ptr.push(0i64);
        let mut row_idx = Vec::with_capacity(if lower_only { total_src / 2 + n } else { total_src });
        let mut vals = Vec::with_capacity(if lower_only { total_src / 2 + n } else { total_src });
        let mut csc_to_native = vec![usize::MAX; total_src];

        for j in 0..n {
            let range = symbolic.col_range(j);
            let mut prev_r: i32 = -1;
            for k in range {
                let r = row_src[k];
                if lower_only && r < j {
                    continue;
                }
                let r_i32 = r as i32;
                if r_i32 <= prev_r {
                    return Err("native sparse factor: CSC column rows not strictly increasing".into());
                }
                prev_r = r_i32;
                csc_to_native[k] = vals.len();
                row_idx.push(r_i32);
                vals.push(val_src[k]);
            }
            col_ptr.push(vals.len() as i64);
        }
        if vals.is_empty() {
            return Err("native sparse factor: empty CSC matrix".into());
        }
        let factor = NativeSparseFactor::factor_from_csc_validated(n, &col_ptr, &row_idx, &vals, kind)?;
        Ok(NativeCached { kind, factor, csc_to_native, vals })
    }

    fn native_kind_accepts(sym: SolveSymmetry, kind: SparseKind) -> bool {
        match sym {
            SolveSymmetry::Spd => matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt | SparseKind::Lu),
            SolveSymmetry::SymIndef => matches!(kind, SparseKind::Ldlt | SparseKind::Lu),
            SolveSymmetry::General => matches!(kind, SparseKind::Lu),
        }
    }

    fn native_kinds_for(sym: SolveSymmetry) -> &'static [SparseKind] {
        match sym {
            SolveSymmetry::Spd => &[SparseKind::Cholesky, SparseKind::Ldlt, SparseKind::Lu],
            SolveSymmetry::SymIndef => &[SparseKind::Ldlt, SparseKind::Lu],
            SolveSymmetry::General => &[SparseKind::Lu],
        }
    }

    struct CachedReal {
        n: usize,
        epoch: u64,
        csc: SparseColMat<usize, f64>,
        sym_lu: Option<SymbolicLu>,
        sym_llt: Option<SymbolicLlt>,
        slot_map: Vec<usize>,
        slot_coords: Vec<(usize, usize)>,
        num_key: Option<u64>,
        native: Option<NativeCached>,
        active: ActiveNumeric,
    }

    impl Clone for CachedReal {
        fn clone(&self) -> Self {
            Self {
                n: self.n,
                epoch: self.epoch,
                csc: self.csc.clone(),
                sym_lu: self.sym_lu.clone(),
                sym_llt: self.sym_llt.clone(),
                slot_map: self.slot_map.clone(),
                slot_coords: self.slot_coords.clone(),
                num_key: None,
                native: None,
                active: ActiveNumeric::None,
            }
        }
    }

    /// Cached CSC matrix, value-slot map, symbolic LLᵀ / LU factorization, persistent native
    /// Accelerate / MKL handle (supporting zero-allocation in-place numeric refactorization), and
    /// optional cached numeric factor for real `f64` sparse systems. Invalidated when `(n, epoch)`
    /// changes or dynamic fill introduces an entry outside the cached sparsity pattern.
    #[derive(Clone, Default)]
    pub struct SparseRealCache {
        cached: Option<CachedReal>,
    }

    impl std::fmt::Debug for SparseRealCache {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SparseRealCache")
        }
    }

    impl SparseRealCache {
        #[allow(dead_code)]
        pub fn invalidate(&mut self) {
            self.cached = None;
        }

        #[allow(dead_code)]
        pub fn invalidate_numeric(&mut self) {
            if let Some(c) = self.cached.as_mut() {
                c.num_key = None;
                c.active = ActiveNumeric::None;
            }
        }

        /// Returns whether a numeric factor matching `(n, epoch, num_key)` is ready for direct backsolve.
        #[inline]
        pub fn has_numeric(&self, n: usize, epoch: u64, num_key: u64) -> bool {
            self.cached.as_ref().is_some_and(|c| {
                c.n == n && c.epoch == epoch && c.num_key == Some(num_key) && !matches!(c.active, ActiveNumeric::None)
            })
        }

        /// Solves `A x = rhs` directly using a previously cached numeric LLᵀ, LDLᵀ, or LU factor
        /// matching `(n, epoch, num_key)`, skipping triplet scatter and factorization entirely.
        pub fn solve_cached_numeric_only(&self, n: usize, epoch: u64, num_key: u64, rhs: &[f64]) -> Option<Vec<f64>> {
            if n == 0 {
                return Some(Vec::new());
            }
            let c = self.cached.as_ref()?;
            if c.n != n || c.epoch != epoch || c.num_key != Some(num_key) {
                return None;
            }
            match &c.active {
                ActiveNumeric::None => None,
                ActiveNumeric::Native => c.native.as_ref()?.factor.solve(rhs).ok(),
                ActiveNumeric::Faer(fac) => {
                    let mut out = rhs.to_vec();
                    fac.solve_in_place_vec(&mut out, n);
                    Some(out)
                }
            }
        }

        fn ensure_pattern_lazy<F>(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern_fn: F,
        ) -> Result<(), String>
        where
            F: FnOnce() -> Vec<(usize, usize)>,
        {
            let mut reused = false;
            if let Some(c) = self.cached.as_mut()
                && c.n == n
                && c.epoch == epoch
                && scatter_into_csc(&mut c.csc, 0.0, &c.slot_map, &c.slot_coords, triplets)
            {
                c.num_key = None;
                // Keep `c.native` alive so `factor_current` can refactorize in place without reallocation.
                c.active = ActiveNumeric::None;
                reused = true;
            }
            if !reused {
                let extra_pattern = extra_pattern_fn();
                let mut t: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(triplets.len() + extra_pattern.len());
                for &(i, j, v) in triplets {
                    t.push(Triplet::new(i, j, v));
                }
                for &(i, j) in &extra_pattern {
                    if i < n && j < n {
                        t.push(Triplet::new(i, j, 0.0));
                    }
                }
                let csc = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &t)
                    .map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
                let (slot_map, slot_coords) = build_slot_map(&csc, triplets);
                self.cached = Some(CachedReal {
                    n,
                    epoch,
                    csc,
                    sym_lu: None,
                    sym_llt: None,
                    slot_map,
                    slot_coords,
                    num_key: None,
                    native: None,
                    active: ActiveNumeric::None,
                });
            }
            Ok(())
        }

        fn factor_current(&mut self, sym: SolveSymmetry) -> Result<(), String> {
            let c = self.cached.as_mut().unwrap();
            if accel::should_use_native_sparse(c.n) {
                // Fast path: in-place numeric refactorization reusing existing symbolic & factor buffers.
                if let Some(nat) = c.native.as_mut()
                    && native_kind_accepts(sym, nat.kind)
                {
                    let src_vals = c.csc.val();
                    if nat.csc_to_native.len() == src_vals.len() {
                        for (k, &v) in src_vals.iter().enumerate() {
                            let dst = nat.csc_to_native[k];
                            if dst != usize::MAX {
                                nat.vals[dst] = v;
                            }
                        }
                        if nat.factor.refactor(&nat.vals).is_ok() {
                            c.active = ActiveNumeric::Native;
                            return Ok(());
                        }
                    }
                }
                // First factorization for this pattern/symmetry, or pivot structure changed during refactor.
                c.native = None;
                for &kind in native_kinds_for(sym) {
                    if let Ok(nat) = build_native_from_csc(&c.csc, kind) {
                        c.native = Some(nat);
                        c.active = ActiveNumeric::Native;
                        return Ok(());
                    }
                }
            }

            // Pure-Rust `faer` fallback (also used for small systems below native threshold).
            if sym == SolveSymmetry::Spd {
                if c.sym_llt.is_none() {
                    c.sym_llt = SymbolicLlt::try_new(c.csc.symbolic(), Side::Lower).ok();
                }
                if let Some(sym_llt) = c.sym_llt.as_ref()
                    && let Ok(llt) = Llt::try_new_with_symbolic(sym_llt.clone(), c.csc.as_ref(), Side::Lower)
                {
                    c.active = ActiveNumeric::Faer(CachedFactor::Llt(llt));
                    return Ok(());
                }
            }
            if c.sym_lu.is_none() {
                c.sym_lu =
                    Some(SymbolicLu::try_new(c.csc.symbolic()).map_err(|e| format!("symbolic LU failed: {e:?}"))?);
            }
            // faer 0.24 `Lu::try_new_with_symbolic` takes `SymbolicLu` by value (`Arc` refcount bump).
            let lu = Lu::try_new_with_symbolic(c.sym_lu.as_ref().unwrap().clone(), c.csc.as_ref())
                .map_err(|e| format!("numeric LU failed: {e:?}"))?;
            c.active = ActiveNumeric::Faer(CachedFactor::Lu(lu));
            Ok(())
        }

        fn solve_active_vec(&mut self, rhs: &[f64], n: usize) -> Result<Vec<f64>, String> {
            let c = self.cached.as_ref().unwrap();
            match &c.active {
                ActiveNumeric::Native => c.native.as_ref().unwrap().factor.solve(rhs),
                ActiveNumeric::Faer(fac) => {
                    let mut out = rhs.to_vec();
                    fac.solve_in_place_vec(&mut out, n);
                    Ok(out)
                }
                ActiveNumeric::None => Err("sparse cache has no active numeric factor".into()),
            }
        }

        fn solve_active_mat(&self, rhs: &Mat<f64>) -> Result<Mat<f64>, String> {
            let c = self.cached.as_ref().unwrap();
            match &c.active {
                ActiveNumeric::Native => c.native.as_ref().unwrap().factor.solve_mat(rhs),
                ActiveNumeric::Faer(fac) => Ok(fac.solve_mat(rhs)),
                ActiveNumeric::None => Err("sparse cache has no active numeric factor".into()),
            }
        }

        fn solve_impl_lazy<F>(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern_fn: F,
            rhs: &[f64],
            sym: SolveSymmetry,
            cache_key: Option<u64>,
        ) -> Result<Vec<f64>, String>
        where
            F: FnOnce() -> Vec<(usize, usize)>,
        {
            if n == 0 {
                return Ok(Vec::new());
            }
            self.ensure_pattern_lazy(n, epoch, triplets, extra_pattern_fn)?;
            self.factor_current(sym)?;
            let out = self.solve_active_vec(rhs, n)?;
            let c = self.cached.as_mut().unwrap();
            if let Some(key) = cache_key {
                c.num_key = Some(key);
            } else {
                c.num_key = None;
                if matches!(c.active, ActiveNumeric::Faer(_)) {
                    c.active = ActiveNumeric::None;
                }
            }
            Ok(out)
        }

        pub fn solve(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            self.solve_impl_lazy(n, epoch, triplets, Vec::new, rhs, SolveSymmetry::General, None)
        }

        /// Solves an SPD sparse system using symmetric Cholesky `Llt` (falling back to `Ldlt` / `Lu`).
        pub fn solve_spd(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            self.solve_impl_lazy(n, epoch, triplets, Vec::new, rhs, SolveSymmetry::Spd, None)
        }

        /// Solves a symmetric indefinite saddle-point system (e.g. mortar Lagrange multipliers)
        /// using native supernodal LDLᵀ with threshold partial pivoting when available, falling back to LU.
        pub fn solve_sym_indef(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            self.solve_impl_lazy(n, epoch, triplets, Vec::new, rhs, SolveSymmetry::SymIndef, None)
        }

        /// Factors and solves `A x = rhs`, retaining the numeric factor under `num_key` for
        /// subsequent O(nnz(L)) backsolves via [`Self::solve_cached_numeric_only`].
        pub fn solve_and_cache(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
            try_spd: bool,
            num_key: u64,
        ) -> Result<Vec<f64>, String> {
            let sym = if try_spd { SolveSymmetry::Spd } else { SolveSymmetry::General };
            self.solve_impl_lazy(n, epoch, triplets, Vec::new, rhs, sym, Some(num_key))
        }

        /// Variant of [`Self::solve_and_cache`] that pre-allocates zero-valued `extra_pattern`
        /// entries in the CSC sparsity structure only when rebuilding, avoiding symbolic rebuilds
        /// across small sliding-band motion steps and eliminating per-step pattern allocations.
        pub fn solve_and_cache_sym_with_pattern_lazy<F>(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern_fn: F,
            rhs: &[f64],
            sym: SolveSymmetry,
            num_key: u64,
        ) -> Result<Vec<f64>, String>
        where
            F: FnOnce() -> Vec<(usize, usize)>,
        {
            self.solve_impl_lazy(n, epoch, triplets, extra_pattern_fn, rhs, sym, Some(num_key))
        }

        pub fn solve_multi(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &Mat<f64>,
        ) -> Result<Mat<f64>, String> {
            if n == 0 {
                return Ok(Mat::<f64>::zeros(0, rhs.ncols()));
            }
            self.ensure_pattern_lazy(n, epoch, triplets, Vec::new)?;
            self.factor_current(SolveSymmetry::General)?;
            self.solve_active_mat(rhs)
        }

        /// Solves `A X = rhs` for an SPD matrix using symmetric Cholesky (falling back to `Ldlt` / `Lu`).
        pub fn solve_multi_spd(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &Mat<f64>,
        ) -> Result<Mat<f64>, String> {
            if n == 0 {
                return Ok(Mat::<f64>::zeros(0, rhs.ncols()));
            }
            self.ensure_pattern_lazy(n, epoch, triplets, Vec::new)?;
            self.factor_current(SolveSymmetry::Spd)?;
            self.solve_active_mat(rhs)
        }
    }

    #[derive(Clone)]
    struct CachedComplex {
        n: usize,
        epoch: u64,
        csc: SparseColMat<usize, C64>,
        sym: SymbolicLu,
        slot_map: Vec<usize>,
        slot_coords: Vec<(usize, usize)>,
    }

    /// Cached CSC matrix, value-slot map, and symbolic LU factorization for complex `C64` sparse systems.
    #[derive(Clone, Default)]
    pub struct SparseComplexCache {
        cached: Option<CachedComplex>,
    }

    impl std::fmt::Debug for SparseComplexCache {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SparseComplexCache")
        }
    }

    impl SparseComplexCache {
        #[allow(dead_code)]
        pub fn invalidate(&mut self) {
            self.cached = None;
        }

        pub fn solve(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, C64)],
            rhs: &[C64],
        ) -> Result<Vec<C64>, String> {
            if n == 0 {
                return Ok(vec![]);
            }
            let zero = C64::new(0.0, 0.0);
            let mut reused = false;
            if let Some(c) = self.cached.as_mut()
                && c.n == n
                && c.epoch == epoch
                && scatter_into_csc(&mut c.csc, zero, &c.slot_map, &c.slot_coords, triplets)
            {
                reused = true;
            }
            if !reused {
                let t: Vec<Triplet<usize, usize, C64>> =
                    triplets.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect();
                let csc = SparseColMat::<usize, C64>::try_new_from_triplets(n, n, &t)
                    .map_err(|e| format!("complex sparse matrix assembly failed: {e:?}"))?;
                let sym =
                    SymbolicLu::try_new(csc.symbolic()).map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
                let (slot_map, slot_coords) = build_slot_map(&csc, triplets);
                self.cached = Some(CachedComplex { n, epoch, csc, sym, slot_map, slot_coords });
            }
            let c = self.cached.as_ref().unwrap();
            let lu = Lu::try_new_with_symbolic(c.sym.clone(), c.csc.as_ref())
                .map_err(|e| format!("complex numeric LU failed: {e:?}"))?;
            let mut out = rhs.to_vec();
            lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::signal_channel;

    #[test]
    fn probe_signal_outputs_name_their_result_channel() {
        assert_eq!(signal_channel("mag_flux_probe", "out"), Some("flux"));
        assert_eq!(signal_channel("mag_field_probe", "out"), Some("signal"));
        assert_eq!(signal_channel("mag_flux_probe", "a"), None);
        assert_eq!(signal_channel("mag_winding", "out"), None);
    }
}
