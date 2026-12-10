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

/// Shared `faer` 0.24 sparse direct linear algebra helpers with symbolic-pattern caching.
pub(crate) mod linalg {
    use faer::Mat;
    use faer::linalg::solvers::Solve;
    use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
    use faer::sparse::{SparseColMat, Triplet};
    use num_complex::Complex64 as C64;

    /// Cached symbolic LU factorization for real `f64` sparse systems, invalidated when `(n, epoch)` changes.
    #[derive(Clone, Default)]
    pub struct SparseRealCache {
        cached: Option<(usize, u64, usize, SymbolicLu<usize>)>,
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

        pub fn solve(
            &mut self,
            n: usize,
            epoch: u64,
            triplets: &[(usize, usize, f64)],
            rhs: &[f64],
        ) -> Result<Vec<f64>, String> {
            let b = Mat::<f64>::from_fn(n, 1, |i, _| rhs[i]);
            let x = self.solve_multi(n, epoch, triplets, &b)?;
            Ok((0..n).map(|i| x[(i, 0)]).collect())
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
            let t: Vec<Triplet<usize, usize, f64>> = triplets
                .iter()
                .map(|&(i, j, v)| Triplet::new(i, j, v))
                .collect();
            let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &t)
                .map_err(|e| format!("sparse matrix assembly failed: {e:?}"))?;
            let nnz = a.compute_nnz();
            let sym = match &self.cached {
                Some((cn, cep, cnnz, s)) if *cn == n && *cep == epoch && *cnnz == nnz => s.clone(),
                _ => {
                    let s = SymbolicLu::try_new(a.symbolic())
                        .map_err(|e| format!("symbolic LU failed: {e:?}"))?;
                    self.cached = Some((n, epoch, nnz, s.clone()));
                    s
                }
            };
            let lu = Lu::try_new_with_symbolic(sym, a.as_ref())
                .map_err(|e| format!("numeric LU failed: {e:?}"))?;
            Ok(Solve::solve(&lu, rhs))
        }
    }

    /// Cached symbolic LU factorization for complex `C64` sparse systems.
    #[derive(Clone, Default)]
    pub struct SparseComplexCache {
        cached: Option<(usize, u64, usize, SymbolicLu<usize>)>,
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
            let t: Vec<Triplet<usize, usize, C64>> = triplets
                .iter()
                .map(|&(i, j, v)| Triplet::new(i, j, v))
                .collect();
            let a = SparseColMat::<usize, C64>::try_new_from_triplets(n, n, &t)
                .map_err(|e| format!("complex sparse matrix assembly failed: {e:?}"))?;
            let nnz = a.compute_nnz();
            let sym = match &self.cached {
                Some((cn, cep, cnnz, s)) if *cn == n && *cep == epoch && *cnnz == nnz => s.clone(),
                _ => {
                    let s = SymbolicLu::try_new(a.symbolic())
                        .map_err(|e| format!("complex symbolic LU failed: {e:?}"))?;
                    self.cached = Some((n, epoch, nnz, s.clone()));
                    s
                }
            };
            let lu = Lu::try_new_with_symbolic(sym, a.as_ref())
                .map_err(|e| format!("complex numeric LU failed: {e:?}"))?;
            let b = Mat::<C64>::from_fn(n, 1, |i, _| rhs[i]);
            let x = Solve::solve(&lu, &b);
            Ok((0..n).map(|i| x[(i, 0)]).collect())
        }
    }
}
