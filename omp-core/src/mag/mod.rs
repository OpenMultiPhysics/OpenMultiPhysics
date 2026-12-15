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
pub mod fem2d;
pub mod fem3d_edge;
pub mod fem3d_scalar;
pub mod force;
pub mod gauge;
pub mod loss;
pub mod magnetostriction;
pub mod materials;
pub mod reluctance;
pub mod sliding;
pub mod templates;
pub mod viz;
pub mod wrench;
pub mod defs;
pub mod link;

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
    kind.starts_with("mag_")
}

/// Shared `faer` 0.24 sparse direct linear algebra helpers with symbolic-pattern, symmetric LLᵀ,
/// CSC value-slot, and optional numeric-factor caching.
pub(crate) mod linalg {
    use faer::linalg::solvers::Solve;
    use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
    use faer::sparse::{SparseColMat, Triplet};
    use faer::{Mat, MatMut, Side};
    use num_complex::Complex64 as C64;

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

    /// Scatters `triplets` into a cached CSC value buffer in place (O(nnz_trips) linear pass when
    /// assembly order is unchanged, falling back to per-column lookup if reordered). Returns
    /// `false` if any triplet lies outside the cached sparsity pattern.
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
        let mut start_fallback = 0usize;
        if triplets.len() == slot_map.len() {
            let mut matched = true;
            for k in 0..triplets.len() {
                let (i, j, v) = triplets[k];
                if (i, j) == slot_coords[k] {
                    vals[slot_map[k]] += v;
                } else {
                    start_fallback = k;
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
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
        Llt(Llt<usize, f64>),
        Lu(Lu<usize, f64>),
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
                CachedFactor::Llt(llt) => Solve::solve(llt, rhs),
                CachedFactor::Lu(lu) => Solve::solve(lu, rhs),
            }
        }
    }

    struct CachedReal {
        n: usize,
        epoch: u64,
        csc: SparseColMat<usize, f64>,
        sym_lu: Option<SymbolicLu<usize>>,
        sym_llt: Option<SymbolicLlt<usize>>,
        slot_map: Vec<usize>,
        slot_coords: Vec<(usize, usize)>,
        num_key: Option<u64>,
        num_factor: Option<CachedFactor>,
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
                num_factor: None,
            }
        }
    }

    /// Cached CSC matrix, value-slot map, symbolic LLᵀ / LU factorization, and optional numeric
    /// factor for real `f64` sparse systems. Invalidated when `(n, epoch)` changes or dynamic fill
    /// introduces an entry outside the cached sparsity pattern.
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
                c.num_factor = None;
            }
        }

        /// Returns whether a numeric factor matching `(n, epoch, num_key)` is ready for direct backsolve.
        #[inline]
        pub fn has_numeric(&self, n: usize, epoch: u64, num_key: u64) -> bool {
            self.cached.as_ref().is_some_and(|c| {
                c.n == n && c.epoch == epoch && c.num_key == Some(num_key) && c.num_factor.is_some()
            })
        }

        /// Solves `A x = rhs` directly using a previously cached numeric LLᵀ or LU factor matching
        /// `(n, epoch, num_key)`, skipping triplet scatter and factorization entirely.
        pub fn solve_cached_numeric_only(
            &self,
            n: usize,
            epoch: u64,
            num_key: u64,
            rhs: &[f64],
        ) -> Option<Vec<f64>> {
            if n == 0 {
                return Some(Vec::new());
            }
            let c = self.cached.as_ref()?;
            if c.n != n || c.epoch != epoch || c.num_key != Some(num_key) {
                return None;
            }
            let fac = c.num_factor.as_ref()?;
            let mut out = rhs.to_vec();
            fac.solve_in_place_vec(&mut out, n);
            Some(out)
        }

        fn ensure_pattern(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern: &[(usize, usize)],
        ) -> Result<(), String> {
            let mut reused = false;
            if let Some(c) = self.cached.as_mut()
                && c.n == n
                && c.epoch == epoch
                && scatter_into_csc(&mut c.csc, 0.0, &c.slot_map, &c.slot_coords, triplets)
            {
                c.num_key = None;
                c.num_factor = None;
                reused = true;
            }
            if !reused {
                let mut t: Vec<Triplet<usize, usize, f64>> =
                    Vec::with_capacity(triplets.len() + extra_pattern.len());
                for &(i, j, v) in triplets {
                    t.push(Triplet::new(i, j, v));
                }
                for &(i, j) in extra_pattern {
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
                    num_factor: None,
                });
            }
            Ok(())
        }

        fn factor_current(&mut self, try_spd: bool) -> Result<CachedFactor, String> {
            let c = self.cached.as_mut().unwrap();
            if try_spd {
                if c.sym_llt.is_none() {
                    c.sym_llt = SymbolicLlt::try_new(c.csc.symbolic(), Side::Lower).ok();
                }
                if let Some(sym_llt) = c.sym_llt.as_ref()
                    && let Ok(llt) =
                        Llt::try_new_with_symbolic(sym_llt.clone(), c.csc.as_ref(), Side::Lower)
                {
                    return Ok(CachedFactor::Llt(llt));
                }
            }
            if c.sym_lu.is_none() {
                c.sym_lu = Some(
                    SymbolicLu::try_new(c.csc.symbolic())
                        .map_err(|e| format!("symbolic LU failed: {e:?}"))?,
                );
            }
            // faer 0.24 `Lu::try_new_with_symbolic` takes `SymbolicLu` by value (`Arc` refcount bump).
            let lu = Lu::try_new_with_symbolic(c.sym_lu.as_ref().unwrap().clone(), c.csc.as_ref())
                .map_err(|e| format!("numeric LU failed: {e:?}"))?;
            Ok(CachedFactor::Lu(lu))
        }

        fn solve_impl(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern: &[(usize, usize)],
            rhs: &[f64],
            try_spd: bool,
            cache_key: Option<u64>,
        ) -> Result<Vec<f64>, String> {
            if n == 0 {
                return Ok(Vec::new());
            }
            self.ensure_pattern(n, epoch, triplets, extra_pattern)?;
            let fac = self.factor_current(try_spd)?;
            let mut out = rhs.to_vec();
            fac.solve_in_place_vec(&mut out, n);
            if let Some(key) = cache_key {
                let c = self.cached.as_mut().unwrap();
                c.num_key = Some(key);
                c.num_factor = Some(fac);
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
            self.solve_impl(n, epoch, triplets, &[], rhs, false, None)
        }

        /// Solves an SPD sparse system using symmetric `Llt` (falling back to general `Lu` if indefinite).
        pub fn solve_spd(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            self.solve_impl(n, epoch, triplets, &[], rhs, true, None)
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
            self.solve_impl(n, epoch, triplets, &[], rhs, try_spd, Some(num_key))
        }

        /// Variant of [`Self::solve_and_cache`] that pre-allocates zero-valued `extra_pattern`
        /// entries in the CSC sparsity structure when rebuilding, avoiding symbolic LU rebuilds
        /// across small sliding-band motion steps.
        pub fn solve_and_cache_with_pattern(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            extra_pattern: &[(usize, usize)],
            rhs: &[f64],
            try_spd: bool,
            num_key: u64,
        ) -> Result<Vec<f64>, String> {
            self.solve_impl(n, epoch, triplets, extra_pattern, rhs, try_spd, Some(num_key))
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
            self.ensure_pattern(n, epoch, triplets, &[])?;
            let fac = self.factor_current(false)?;
            Ok(fac.solve_mat(rhs))
        }
    }

    #[derive(Clone)]
    struct CachedComplex {
        n: usize,
        epoch: u64,
        csc: SparseColMat<usize, C64>,
        sym: SymbolicLu<usize>,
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
                let t: Vec<Triplet<usize, usize, C64>> = triplets
                    .iter()
                    .map(|&(i, j, v)| Triplet::new(i, j, v))
                    .collect();
                let csc = SparseColMat::<usize, C64>::try_new_from_triplets(n, n, &t)
                    .map_err(|e| format!("complex sparse matrix assembly failed: {e:?}"))?;
                let sym = SymbolicLu::try_new(csc.symbolic())
                    .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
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
