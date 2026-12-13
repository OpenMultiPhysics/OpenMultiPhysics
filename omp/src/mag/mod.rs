//! Pure-Rust magnetics numerical core:
//!
//! * [`materials`] — nonlinear $B(H)$ PCHIP splines, material presets, permanent magnets & thermal laws
//! * [`loss`] — Steinmetz, iGSE, Bertotti 3-term core loss & scalar Jiles–Atherton hysteresis ODE
//! * [`reluctance`] — Tier 0 Modified Magnetic Nodal Analysis (MMNA) 0D reluctance networks
//! * [`fem2d`] — Tier 1 2D planar $A_z$ FEM (`Tri3`/`Tri6`, Newton-Raphson, harmonic/transient MQS, windings)
//! * [`axi`] — Tier 1 2D axisymmetric $u = r A_\phi$ singularity-free FEM
//! * [`sliding`] — fixed-topology circular & linear air-gap sliding-band mortar coupling
//! * [`force`] — stored energy, co-energy, Maxwell stress tensor, Arkkio torque, Coulomb–Eggs virtual work, inductance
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
pub mod defs;
pub mod link;

/// Vacuum permeability $\mu_0 = 4\pi \times 10^{-7}$ [H/m].
pub const MU0: f64 = 4.0 * std::f64::consts::PI * 1e-7;

/// Vacuum reluctivity $\nu_0 = 1 / \mu_0$ [m/H].
pub const NU0: f64 = 1.0 / MU0;

/// Whether a component kind belongs to the magnetics domain (`mag_*`).
pub fn is_magnetic(kind: &str) -> bool {
    kind.starts_with("mag_")
}

/// Shared `faer` 0.24 sparse direct linear algebra helpers with symbolic-pattern and CSC value-slot caching.
pub(crate) mod linalg {
    use faer::linalg::solvers::Solve;
    use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
    use faer::sparse::{SparseColMat, Triplet};
    use faer::{Mat, MatMut};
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

    #[derive(Clone)]
    struct CachedReal {
        n: usize,
        epoch: u64,
        csc: SparseColMat<usize, f64>,
        sym: SymbolicLu<usize>,
        slot_map: Vec<usize>,
        slot_coords: Vec<(usize, usize)>,
    }

    /// Cached CSC matrix, value-slot map, and symbolic LU factorization for real `f64` sparse
    /// systems, invalidated when `(n, epoch)` changes or dynamic fill introduces a new entry.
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

        fn factor_cached(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
        ) -> Result<Lu<usize, f64>, String> {
            let mut reused = false;
            if let Some(c) = self.cached.as_mut()
                && c.n == n
                && c.epoch == epoch
                && scatter_into_csc(&mut c.csc, 0.0, &c.slot_map, &c.slot_coords, triplets)
            {
                reused = true;
            }
            if !reused {
                let t: Vec<Triplet<usize, usize, f64>> = triplets
                    .iter()
                    .map(|&(i, j, v)| Triplet::new(i, j, v))
                    .collect();
                let csc = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &t)
                    .map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
                let sym = SymbolicLu::try_new(csc.symbolic())
                    .map_err(|e| format!("symbolic LU failed: {e:?}"))?;
                let (slot_map, slot_coords) = build_slot_map(&csc, triplets);
                self.cached = Some(CachedReal { n, epoch, csc, sym, slot_map, slot_coords });
            }
            let c = self.cached.as_ref().unwrap();
            // faer 0.24 `Lu::try_new_with_symbolic` takes `SymbolicLu` by value (`Arc` refcount bump).
            Lu::try_new_with_symbolic(c.sym.clone(), c.csc.as_ref())
                .map_err(|e| format!("numeric LU failed: {e:?}"))
        }

        pub fn solve(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            if n == 0 {
                return Ok(Vec::new());
            }
            let lu = self.factor_cached(n, epoch, triplets)?;
            let mut out = rhs.to_vec();
            lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
            Ok(out)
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
            let lu = self.factor_cached(n, epoch, triplets)?;
            Ok(Solve::solve(&lu, rhs))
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
