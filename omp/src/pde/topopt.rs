//! Pure-Rust SIMP (Solid Isotropic Material with Penalization) 2D/3D continuum compliance
//! topology optimization on structured Q4 / H8 grids.
//!
//! # Features
//!
//! * **Element grids**: 2D Q4 (plane stress / plane strain) and 3D H8 hexahedral voxel grids with
//!   arbitrary cell dimensions $(h_x, h_y[, h_z])$.
//! * **Modified SIMP interpolation** (Andreassen et al. 2011):
//!   $$E_e(\tilde{x}_e) = E_{\min} + \tilde{x}_e^p (E_0 - E_{\min})$$
//! * **Exact self-adjoint compliance sensitivity**:
//!   $$\frac{\partial c}{\partial \tilde{x}_e} = -p \tilde{x}_e^{p-1} (E_0 - E_{\min}) \, \mathbf{u}_e^T \hat{\mathbf{K}}_0 \mathbf{u}_e$$
//! * **Checkerboard & mesh-dependency suppression**:
//!   * Linear radial cone sensitivity filter (Sigmund 2001)
//!   * Linear radial cone density filter with exact chain-rule sensitivities (Bourdin 2001)
//!   * Helmholtz PDE density filter $-r^2\nabla^2 \tilde{x} + \tilde{x} = x$ solved via `faer`
//!     sparse Cholesky (Lazarov & Sigmund 2011)
//! * **Smoothed Heaviside projection & $\beta$-continuation** (Wang, Lazarov & Sigmund 2011):
//!   $$\bar{x}_e = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{x}_e - \eta))}{\tanh(\beta\eta) + \tanh(\beta(1 - \eta))}$$
//!   with exact chain-rule sensitivities through both compliance and volume constraints.
//! * **Optimizers**: Optimality Criteria (OC) bisection and Svanberg (1987) Method of Moving
//!   Asymptotes (MMA) move-limited convex separable dual solver.
//! * **Solvers**: `faer` sparse Cholesky (`Llt` with symbolic pattern reuse) and Jacobi-PCG.
//!
//! # References
//!
//! * O. Sigmund, "A 99 line topology optimization code written in MATLAB", Struct. Multidisc.
//!   Optim. 21:120–127, 2001.
//! * E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov, O. Sigmund, "Efficient topology
//!   optimization in MATLAB using 88 lines of code", Struct. Multidisc. Optim. 43:1–16, 2011.
//! * F. Wang, B. S. Lazarov, O. Sigmund, "On projection methods, convergence and robust
//!   formulations in topology optimization", Struct. Multidisc. Optim. 43:767–784, 2011.
//! * B. S. Lazarov, O. Sigmund, "Filters in topology optimization based on Helmholtz-type
//!   differential equations", Int. J. Numer. Meth. Eng. 86:765–781, 2011.
//! * K. Svanberg, "The method of moving asymptotes—a new method for structural optimization",
//!   Int. J. Numer. Meth. Eng. 24:359–373, 1987.

use super::direct::Reduction;
use super::krylov::{SolverOptions, cg};
use super::precond::Jacobi;
use super::sparse::CsrMatrix;
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::Side;

/// Plane elasticity assumption for 2D SIMP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneMode {
    PlaneStress,
    PlaneStrain,
}

/// Filter type for mesh-independent regularization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopOptFilter {
    /// Radial linear cone sensitivity filter (Sigmund 2001).
    ConeSensitivity,
    /// Radial linear cone density filter with exact chain rule (Bourdin 2001).
    ConeDensity,
    /// Helmholtz PDE density filter $-r^2 \nabla^2 \tilde{x} + \tilde{x} = x$ (Lazarov & Sigmund 2011).
    HelmholtzDensity,
}

/// Design variable update scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopOptUpdater {
    /// Classical Optimality Criteria bisection update.
    Oc,
    /// Method of Moving Asymptotes (Svanberg 1987) move-limited reciprocal dual solver.
    Mma,
}

/// Linear system solver for equilibrium equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopOptSolver {
    /// `faer` sparse Cholesky (`Llt`) reusing symbolic factorization across iterations.
    SparseCholesky,
    /// Jacobi-preconditioned Conjugate Gradient (`omp::pde::krylov::cg`).
    CgJacobi,
    /// Sparse Cholesky below 25 000 DOFs, CG + Jacobi above.
    Auto,
}

/// Problem specification for 2D Q4 or 3D H8 compliance topology optimization.
#[derive(Clone, Debug)]
pub struct TopOptProblem {
    pub nx: usize,
    pub ny: usize,
    /// Set `nz = 1` with `dim = 2` for 2D Q4; `nz >= 1` with `dim = 3` for 3D H8.
    pub nz: usize,
    pub dim: usize,
    /// Element dimensions $(h_x, h_y, h_z)$ [m] (for 2D, `hz` acts as out-of-plane thickness).
    pub h: [f64; 3],
    pub e0: f64,
    pub e_min: f64,
    pub nu: f64,
    pub plane: PlaneMode,
    /// Target volume fraction $V_f \in (0, 1)$.
    pub vol_frac: f64,
    /// SIMP penalty exponent $p \ge 1$ (typical 3.0).
    pub penal: f64,
    /// Filter radius $r_{\min}$ in units of elements (e.g. `1.5` or `2.0`).
    pub r_min: f64,
    pub filter: TopOptFilter,
    pub updater: TopOptUpdater,
    pub solver: TopOptSolver,
    pub move_limit: f64,
    pub max_iter: usize,
    pub tol_change: f64,
    /// Global fixed (Dirichlet = 0) DOF indices.
    pub fixed_dofs: Vec<usize>,
    /// Global nodal load vector (size `ndof`).
    pub loads: Vec<f64>,
    /// Optional passive solid (`Some(true)`) / void (`Some(false)`) element masks.
    pub passive: Option<Vec<Option<bool>>>,
    /// Optional maximum sharpness $\beta_{\max}$ for smoothed $\tanh$ Heaviside projection
    /// continuation ($\beta: 1 \to 2 \to 4 \to 8 \to \beta_{\max}$). `None` disables projection.
    pub heaviside_beta_max: Option<f64>,
    /// Smoothed Heaviside threshold $\eta \in (0, 1)$ (default `0.5`).
    pub heaviside_eta: f64,
}

/// Output of a SIMP optimization run.
#[derive(Clone, Debug)]
pub struct TopOptResult {
    /// Design densities $x \in [0, 1]$ per element.
    pub x: Vec<f64>,
    /// Physical (filtered/projected) densities $\bar{x} \in [0, 1]$ per element.
    pub x_phys: Vec<f64>,
    /// Final compliance $c = \mathbf{F}^T \mathbf{U}$ [J].
    pub compliance: f64,
    /// Initial compliance at uniform density $V_f$ [J].
    pub initial_compliance: f64,
    /// Final physical volume fraction over non-void domain elements.
    pub volume_fraction: f64,
    /// Iteration log: `(iter, compliance, max_dx)`.
    pub history: Vec<(usize, f64, f64)>,
    /// Morph frames `(iter, compliance, x_phys)` captured across optimization milestones.
    pub snapshots: Vec<(usize, f64, Vec<f64>)>,
    /// Final global nodal displacement vector [m].
    pub displacements: Vec<f64>,
    pub iterations: usize,
    pub max_change: f64,
}

impl TopOptProblem {
    pub fn n_elems(&self) -> usize {
        if self.dim == 2 { self.nx * self.ny } else { self.nx * self.ny * self.nz }
    }

    pub fn n_nodes(&self) -> usize {
        if self.dim == 2 {
            (self.nx + 1) * (self.ny + 1)
        } else {
            (self.nx + 1) * (self.ny + 1) * (self.nz + 1)
        }
    }

    pub fn ndof(&self) -> usize {
        self.dim * self.n_nodes()
    }

    pub fn node_idx_2d(&self, ix: usize, iy: usize) -> usize {
        ix * (self.ny + 1) + iy
    }

    pub fn node_idx_3d(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * (self.ny + 1) + iy) * (self.nz + 1) + iz
    }

    pub fn elem_idx_2d(&self, ix: usize, iy: usize) -> usize {
        ix * self.ny + iy
    }

    pub fn elem_idx_3d(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.ny + iy) * self.nz + iz
    }

    /// Classic half-MBB 2D beam benchmark ($L = n_x h_x, H = n_y h_y$, left symmetry $u_x=0$,
    /// bottom-right roller $u_y=0$, downward unit force at top-left $(0, H)$).
    pub fn mbb_beam_2d(nx: usize, ny: usize, vol_frac: f64, r_min: f64) -> Self {
        let n_nodes = (nx + 1) * (ny + 1);
        let ndof = 2 * n_nodes;
        let mut fixed_dofs = Vec::with_capacity(ny + 2);
        for iy in 0..=ny {
            fixed_dofs.push(2 * iy); // x = 0 symmetry u_x = 0
        }
        // bottom-right corner (ix = nx, iy = 0) u_y = 0
        let br_node = nx * (ny + 1);
        fixed_dofs.push(2 * br_node + 1);
        let mut loads = vec![0.0; ndof];
        // top-left corner (ix = 0, iy = ny) downward unit load
        loads[2 * ny + 1] = -1.0;

        Self {
            nx,
            ny,
            nz: 1,
            dim: 2,
            h: [1.0, 1.0, 1.0],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 80,
            tol_change: 1e-3,
            fixed_dofs,
            loads,
            passive: None,
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }

    /// Classic 2D cantilever bracket benchmark (left edge clamped $u_x = u_y = 0$, downward unit load
    /// at mid-right `(nx, ny / 2)`).
    pub fn cantilever_2d(nx: usize, ny: usize, vol_frac: f64, r_min: f64) -> Self {
        let n_nodes = (nx + 1) * (ny + 1);
        let ndof = 2 * n_nodes;
        let mut fixed_dofs = Vec::with_capacity(2 * (ny + 1));
        for iy in 0..=ny {
            fixed_dofs.push(2 * iy);
            fixed_dofs.push(2 * iy + 1);
        }
        let mut loads = vec![0.0; ndof];
        let load_node = nx * (ny + 1) + (ny / 2);
        loads[2 * load_node + 1] = -1.0;

        Self {
            nx,
            ny,
            nz: 1,
            dim: 2,
            h: [1.0, 1.0, 1.0],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 80,
            tol_change: 1e-3,
            fixed_dofs,
            loads,
            passive: None,
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }

    /// Pin-loaded 2D aerospace clevis / mounting bracket with two bolted left-flange mounting
    /// bosses (`PassiveSolid` ring + `PassiveVoid` bolt bore) and one right-tip loaded pin boss
    /// (`PassiveSolid` ring + `PassiveVoid` pin bore + distributed downward pin bearing load).
    pub fn clevis_bracket_2d(nx: usize, ny: usize, vol_frac: f64, r_min: f64) -> Self {
        let nx = nx.max(12);
        let ny = ny.max(8);
        let ne = nx * ny;
        let n_nodes = (nx + 1) * (ny + 1);
        let ndof = 2 * n_nodes;

        let b1 = (0.14 * nx as f64, 0.25 * ny as f64);
        let b2 = (0.14 * nx as f64, 0.75 * ny as f64);
        let r_bolt = (0.085 * ny as f64).clamp(1.0, 0.14 * ny as f64);
        let r_bolt_ring = (0.19 * ny as f64).max(r_bolt + 1.2);

        let pin = (0.85 * nx as f64, 0.50 * ny as f64);
        let r_pin = (0.135 * ny as f64).clamp(1.2, 0.20 * ny as f64);
        let r_pin_ring = (0.26 * ny as f64).max(r_pin + 1.5);

        let mut passive = vec![None; ne];
        for ix in 0..nx {
            let cx = ix as f64 + 0.5;
            for iy in 0..ny {
                let cy = iy as f64 + 0.5;
                let e = ix * ny + iy;
                let d1 = (cx - b1.0).hypot(cy - b1.1);
                let d2 = (cx - b2.0).hypot(cy - b2.1);
                let dp = (cx - pin.0).hypot(cy - pin.1);
                if d1 < r_bolt || d2 < r_bolt || dp < r_pin {
                    passive[e] = Some(false);
                } else if d1 < r_bolt_ring || d2 < r_bolt_ring || dp < r_pin_ring {
                    passive[e] = Some(true);
                } else if cx > pin.0 && dp > r_pin_ring + 0.5 {
                    passive[e] = Some(false);
                }
            }
        }

        let mut fixed_dofs = Vec::new();
        for ix in 0..=nx {
            let x = ix as f64;
            for iy in 0..=ny {
                let y = iy as f64;
                let d1 = (x - b1.0).hypot(y - b1.1);
                let d2 = (x - b2.0).hypot(y - b2.1);
                if d1 <= r_bolt + 0.8 || d2 <= r_bolt + 0.8 {
                    let n = ix * (ny + 1) + iy;
                    fixed_dofs.push(2 * n);
                    fixed_dofs.push(2 * n + 1);
                }
            }
        }
        if fixed_dofs.is_empty() {
            for iy in 0..=ny {
                fixed_dofs.push(2 * iy);
                fixed_dofs.push(2 * iy + 1);
            }
        }

        let mut loads = vec![0.0; ndof];
        let mut pin_nodes: Vec<(usize, f64)> = Vec::new();
        for ix in 0..=nx {
            let x = ix as f64;
            for iy in 0..=ny {
                let y = iy as f64;
                let dp = (x - pin.0).hypot(y - pin.1);
                if dp >= r_pin - 0.5 && dp <= r_pin + 1.2 && y <= pin.1 + 0.1 {
                    let n = ix * (ny + 1) + iy;
                    let w = ((pin.1 - y) / dp.max(1.0)).max(0.1);
                    pin_nodes.push((n, w));
                }
            }
        }
        if pin_nodes.is_empty() {
            let ix_p = (pin.0.round() as usize).min(nx);
            let iy_p = (pin.1 - r_pin).floor().max(0.0) as usize;
            pin_nodes.push((ix_p * (ny + 1) + iy_p.min(ny), 1.0));
        }
        let w_sum: f64 = pin_nodes.iter().map(|&(_, w)| w).sum::<f64>().max(1e-12);
        for (n, w) in pin_nodes {
            loads[2 * n + 1] = -w / w_sum;
        }

        Self {
            nx,
            ny,
            nz: 1,
            dim: 2,
            h: [1.0, 1.0, 1.0],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 80,
            tol_change: 1e-3,
            fixed_dofs,
            loads,
            passive: Some(passive),
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }

    /// Classic 2D L-shaped bracket benchmark (`PassiveVoid` upper-right quadrant `[0.4*nx..nx] x
    /// [0.4*ny..ny]`, fixed top edge `iy = ny`, distributed downward tip load near mid-height of the
    /// horizontal right leg, with passive solid rims at the top mount and load tip).
    pub fn l_bracket_2d(nx: usize, ny: usize, vol_frac: f64, r_min: f64) -> Self {
        let nx = nx.max(10);
        let ny = ny.max(10);
        let ne = nx * ny;
        let n_nodes = (nx + 1) * (ny + 1);
        let ndof = 2 * n_nodes;

        let cut_x = ((0.4 * nx as f64).round() as usize).clamp(2, nx - 2);
        let cut_y = ((0.4 * ny as f64).round() as usize).clamp(2, ny - 2);
        let iy_mid = cut_y / 2;
        let iy_lo = iy_mid.saturating_sub(1);
        let iy_hi = (iy_mid + 1).min(cut_y - 1);

        let mut passive = vec![None; ne];
        for ix in 0..nx {
            for iy in 0..ny {
                let e = ix * ny + iy;
                if ix >= cut_x && iy >= cut_y {
                    passive[e] = Some(false);
                } else if iy + 1 == ny && ix < cut_x {
                    passive[e] = Some(true);
                } else if ix + 2 >= nx && iy >= iy_lo && iy <= iy_hi {
                    passive[e] = Some(true);
                }
            }
        }

        let mut fixed_dofs = Vec::with_capacity(2 * (cut_x + 1));
        for ix in 0..=cut_x {
            let n = ix * (ny + 1) + ny;
            fixed_dofs.push(2 * n);
            fixed_dofs.push(2 * n + 1);
        }

        let mut loads = vec![0.0; ndof];
        let load_ys: Vec<usize> = (iy_lo..=iy_hi.max(iy_lo)).collect();
        let f_node = -1.0 / load_ys.len().max(1) as f64;
        for iy in load_ys {
            let n = nx * (ny + 1) + iy;
            loads[2 * n + 1] = f_node;
        }

        Self {
            nx,
            ny,
            nz: 1,
            dim: 2,
            h: [1.0, 1.0, 1.0],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 80,
            tol_change: 1e-3,
            fixed_dofs,
            loads,
            passive: Some(passive),
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }

    /// Builds a 2D continuum SIMP problem directly from a rasterized CAD domain mask
    /// ([`crate::topopt::CadDomainMask2D`]), preserving keep-in/keep-out passive regions,
    /// fixed mount cells, and distributed downward loads.
    pub fn from_cad_mask_2d(
        mask: &crate::topopt::CadDomainMask2D,
        vol_frac: f64,
        r_min: f64,
    ) -> Self {
        let nx = mask.nx.max(4);
        let ny = mask.ny.max(2);
        let ne = nx * ny;
        let n_nodes = (nx + 1) * (ny + 1);
        let ndof = 2 * n_nodes;

        let hx = ((mask.bbox.1[0] - mask.bbox.0[0]).abs() / nx as f64).max(1e-6);
        let hy = ((mask.bbox.1[1] - mask.bbox.0[1]).abs() / ny as f64).max(1e-6);
        let hz = hx.min(hy);

        let mut passive = vec![None; ne];
        for (dst, src) in passive.iter_mut().zip(mask.passive.iter()) {
            *dst = *src;
        }

        let mut fixed_dofs = Vec::new();
        for &(ix, iy) in &mask.fixed_cells {
            if ix < nx && iy < ny {
                let ns = [
                    ix * (ny + 1) + iy,
                    (ix + 1) * (ny + 1) + iy,
                    (ix + 1) * (ny + 1) + iy + 1,
                    ix * (ny + 1) + iy + 1,
                ];
                for n in ns {
                    fixed_dofs.push(2 * n);
                    fixed_dofs.push(2 * n + 1);
                }
            }
        }
        if fixed_dofs.is_empty() {
            // Fallback: clamp leftmost non-void column cells (or ix = 0)
            let mut found = false;
            'outer: for ix in 0..nx {
                for iy in 0..ny {
                    if passive[ix * ny + iy] != Some(false) {
                        for iy2 in 0..ny {
                            if passive[ix * ny + iy2] != Some(false) {
                                let n0 = ix * (ny + 1) + iy2;
                                let n1 = ix * (ny + 1) + iy2 + 1;
                                fixed_dofs.extend([2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1]);
                            }
                        }
                        found = true;
                        break 'outer;
                    }
                }
            }
            if !found {
                for iy in 0..=ny {
                    fixed_dofs.push(2 * iy);
                    fixed_dofs.push(2 * iy + 1);
                }
            }
        }
        fixed_dofs.sort_unstable();
        fixed_dofs.dedup();

        let mut fixed_node = vec![false; n_nodes];
        for &d in &fixed_dofs {
            if d / 2 < n_nodes {
                fixed_node[d / 2] = true;
            }
        }

        let mut load_nodes = Vec::new();
        for &(ix, iy) in &mask.load_cells {
            if ix < nx && iy < ny {
                let ns = [
                    ix * (ny + 1) + iy,
                    (ix + 1) * (ny + 1) + iy,
                    (ix + 1) * (ny + 1) + iy + 1,
                    ix * (ny + 1) + iy + 1,
                ];
                for n in ns {
                    if !fixed_node[n] {
                        load_nodes.push(n);
                    }
                }
            }
        }
        load_nodes.sort_unstable();
        load_nodes.dedup();
        if load_nodes.is_empty() {
            // Fallback: load rightmost non-void cell at mid-height
            'right: for ix in (0..nx).rev() {
                let mut ys = Vec::new();
                for iy in 0..ny {
                    if passive[ix * ny + iy] != Some(false) {
                        ys.push(iy);
                    }
                }
                if !ys.is_empty() {
                    let ym = ys[ys.len() / 2];
                    for n in [(ix + 1) * (ny + 1) + ym, (ix + 1) * (ny + 1) + ym + 1] {
                        if !fixed_node[n] {
                            load_nodes.push(n);
                        }
                    }
                    if !load_nodes.is_empty() {
                        break 'right;
                    }
                }
            }
            if load_nodes.is_empty() {
                let n = nx * (ny + 1) + (ny / 2);
                load_nodes.push(n);
            }
        }

        let mut loads = vec![0.0; ndof];
        let f_node = -1.0 / load_nodes.len().max(1) as f64;
        for n in load_nodes {
            loads[2 * n + 1] = f_node;
        }

        Self {
            nx,
            ny,
            nz: 1,
            dim: 2,
            h: [hx, hy, hz],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 80,
            tol_change: 1e-3,
            fixed_dofs,
            loads,
            passive: Some(passive),
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }

    /// 3D H8 cantilever beam benchmark (clamped at $x = 0$, downward unit line load along
    /// $x = L, z = 0$).
    pub fn cantilever_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64, r_min: f64) -> Self {
        let n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
        let ndof = 3 * n_nodes;
        let mut fixed_dofs = Vec::new();
        for iy in 0..=ny {
            for iz in 0..=nz {
                let n = iy * (nz + 1) + iz;
                fixed_dofs.push(3 * n);
                fixed_dofs.push(3 * n + 1);
                fixed_dofs.push(3 * n + 2);
            }
        }
        let mut loads = vec![0.0; ndof];
        let f_node = 1.0 / (ny + 1) as f64;
        for iy in 0..=ny {
            let n = (nx * (ny + 1) + iy) * (nz + 1);
            loads[3 * n + 2] = -f_node;
        }

        Self {
            nx,
            ny,
            nz,
            dim: 3,
            h: [1.0, 1.0, 1.0],
            e0: 1.0,
            e_min: 1e-9,
            nu: 0.3,
            plane: PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 60,
            tol_change: 2e-3,
            fixed_dofs,
            loads,
            passive: None,
            heaviside_beta_max: None,
            heaviside_eta: 0.5,
        }
    }
}

/// Unit-modulus 2D Q4 element stiffness matrix (8 × 8, node order `(0,0),(hx,0),(hx,hy),(0,hy)`).
fn unit_q4_stiffness(hx: f64, hy: f64, t: f64, nu: f64, mode: PlaneMode) -> Vec<f64> {
    let d = match mode {
        PlaneMode::PlaneStress => {
            let c = 1.0 / (1.0 - nu * nu);
            [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * (1.0 - nu) * 0.5]]
        }
        PlaneMode::PlaneStrain => {
            let c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu));
            [[c * (1.0 - nu), c * nu, 0.0], [c * nu, c * (1.0 - nu), 0.0], [0.0, 0.0, c * (1.0 - 2.0 * nu) * 0.5]]
        }
    };
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut k = vec![0.0; 64];
    let det_j = 0.25 * hx * hy;
    for &xi in &gp {
        for &eta in &gp {
            let mut b = [[0.0; 8]; 3];
            for (a, c) in corners.iter().enumerate() {
                let dnx = 0.25 * c[0] * (1.0 + c[1] * eta) * (2.0 / hx);
                let dny = 0.25 * c[1] * (1.0 + c[0] * xi) * (2.0 / hy);
                b[0][2 * a] = dnx;
                b[1][2 * a + 1] = dny;
                b[2][2 * a] = dny;
                b[2][2 * a + 1] = dnx;
            }
            for i in 0..8 {
                for j in 0..8 {
                    let mut sum = 0.0;
                    for r in 0..3 {
                        for s in 0..3 {
                            sum += b[r][i] * d[r][s] * b[s][j];
                        }
                    }
                    k[i * 8 + j] += sum * det_j * t;
                }
            }
        }
    }
    k
}

/// Unit-modulus 3D H8 hexahedral stiffness matrix (24 × 24).
fn unit_h8_stiffness(hx: f64, hy: f64, hz: f64, nu: f64) -> Vec<f64> {
    let lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = 0.5 / (1.0 + nu);
    let mut c = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = lam;
        }
        c[i][i] = lam + 2.0 * mu;
        c[i + 3][i + 3] = mu;
    }
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let corners: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let mut k = vec![0.0; 24 * 24];
    let det_j = 0.125 * hx * hy * hz;
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut b = [[0.0; 24]; 6];
                for (n, cn) in corners.iter().enumerate() {
                    let sx = 1.0 + cn[0] * xi;
                    let sy = 1.0 + cn[1] * eta;
                    let sz = 1.0 + cn[2] * zeta;
                    let dx = 0.125 * cn[0] * sy * sz * (2.0 / hx);
                    let dy = 0.125 * cn[1] * sx * sz * (2.0 / hy);
                    let dz = 0.125 * cn[2] * sx * sy * (2.0 / hz);
                    let col = 3 * n;
                    b[0][col] = dx;
                    b[1][col + 1] = dy;
                    b[2][col + 2] = dz;
                    b[3][col + 1] = dz;
                    b[3][col + 2] = dy;
                    b[4][col] = dz;
                    b[4][col + 2] = dx;
                    b[5][col] = dy;
                    b[5][col + 1] = dx;
                }
                for i in 0..24 {
                    for j in 0..24 {
                        let mut sum = 0.0;
                        for r in 0..6 {
                            for s in 0..6 {
                                sum += b[r][i] * c[r][s] * b[s][j];
                            }
                        }
                        k[i * 24 + j] += sum * det_j;
                    }
                }
            }
        }
    }
    k
}

fn elem_dofs_table(p: &TopOptProblem) -> Vec<Vec<usize>> {
    let ne = p.n_elems();
    let mut out = Vec::with_capacity(ne);
    if p.dim == 2 {
        for ix in 0..p.nx {
            for iy in 0..p.ny {
                let n00 = p.node_idx_2d(ix, iy);
                let n10 = p.node_idx_2d(ix + 1, iy);
                let n11 = p.node_idx_2d(ix + 1, iy + 1);
                let n01 = p.node_idx_2d(ix, iy + 1);
                out.push(vec![
                    2 * n00,
                    2 * n00 + 1,
                    2 * n10,
                    2 * n10 + 1,
                    2 * n11,
                    2 * n11 + 1,
                    2 * n01,
                    2 * n01 + 1,
                ]);
            }
        }
    } else {
        for ix in 0..p.nx {
            for iy in 0..p.ny {
                for iz in 0..p.nz {
                    let ns = [
                        p.node_idx_3d(ix, iy, iz),
                        p.node_idx_3d(ix + 1, iy, iz),
                        p.node_idx_3d(ix + 1, iy + 1, iz),
                        p.node_idx_3d(ix, iy + 1, iz),
                        p.node_idx_3d(ix, iy, iz + 1),
                        p.node_idx_3d(ix + 1, iy, iz + 1),
                        p.node_idx_3d(ix + 1, iy + 1, iz + 1),
                        p.node_idx_3d(ix, iy + 1, iz + 1),
                    ];
                    let mut d = Vec::with_capacity(24);
                    for n in ns {
                        d.push(3 * n);
                        d.push(3 * n + 1);
                        d.push(3 * n + 2);
                    }
                    out.push(d);
                }
            }
        }
    }
    out
}

/// Filter abstraction supporting cone filtering and Helmholtz PDE filtering.
enum FilterOp {
    None,
    Cone {
        row_ptr: Vec<usize>,
        cols: Vec<usize>,
        weights: Vec<f64>,
        row_sums: Vec<f64>,
    },
    Helmholtz {
        n_nodes: usize,
        elem_nodes: Vec<Vec<usize>>,
        elem_vol: f64,
        llt: Llt<usize, f64>,
    },
}

impl FilterOp {
    fn build(p: &TopOptProblem) -> Result<Self, String> {
        if p.r_min <= 1.0 && p.filter != TopOptFilter::HelmholtzDensity {
            return Ok(FilterOp::None);
        }
        if p.filter == TopOptFilter::HelmholtzDensity {
            let r_pde = p.r_min.max(0.5) / (2.0 * 3.0_f64.sqrt());
            let r2 = r_pde * r_pde * (p.h[0] * p.h[0]); // scaled consistently if uniform, wait: physical length!
            let _ = r2;
            // Use physical length r_phys = r_min * mean(h) / (2 * sqrt(3))
            let h_mean = if p.dim == 2 { 0.5 * (p.h[0] + p.h[1]) } else { (p.h[0] + p.h[1] + p.h[2]) / 3.0 };
            let r = (p.r_min * h_mean) / (2.0 * 3.0_f64.sqrt());
            let r2_phys = r * r;
            let nn = p.n_nodes();
            let mut trips = Vec::new();
            let mut elem_nodes = Vec::with_capacity(p.n_elems());
            let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
            if p.dim == 2 {
                let (hx, hy) = (p.h[0], p.h[1]);
                let det_j = 0.25 * hx * hy;
                let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                let mut kf_e = [0.0_f64; 16];
                for &xi in &gp {
                    for &eta in &gp {
                        let mut n = [0.0; 4];
                        let mut gx = [0.0; 4];
                        let mut gy = [0.0; 4];
                        for (a, c) in corners.iter().enumerate() {
                            n[a] = 0.25 * (1.0 + c[0] * xi) * (1.0 + c[1] * eta);
                            gx[a] = 0.25 * c[0] * (1.0 + c[1] * eta) * (2.0 / hx);
                            gy[a] = 0.25 * c[1] * (1.0 + c[0] * xi) * (2.0 / hy);
                        }
                        for a in 0..4 {
                            for b in 0..4 {
                                kf_e[a * 4 + b] += (r2_phys * (gx[a] * gx[b] + gy[a] * gy[b]) + n[a] * n[b]) * det_j;
                            }
                        }
                    }
                }
                for ix in 0..p.nx {
                    for iy in 0..p.ny {
                        let ns = vec![
                            p.node_idx_2d(ix, iy),
                            p.node_idx_2d(ix + 1, iy),
                            p.node_idx_2d(ix + 1, iy + 1),
                            p.node_idx_2d(ix, iy + 1),
                        ];
                        for a in 0..4 {
                            for b in 0..4 {
                                trips.push(Triplet::new(ns[a], ns[b], kf_e[a * 4 + b]));
                            }
                        }
                        elem_nodes.push(ns);
                    }
                }
                let mat = SparseColMat::<usize, f64>::try_new_from_triplets(nn, nn, &trips).map_err(|e| format!("Helmholtz matrix: {e:?}"))?;
                let sym = SymbolicLlt::try_new(mat.symbolic(), Side::Lower).map_err(|e| format!("Helmholtz symbolic: {e:?}"))?;
                let llt = Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower).map_err(|e| format!("Helmholtz Llt: {e:?}"))?;
                return Ok(FilterOp::Helmholtz { n_nodes: nn, elem_nodes, elem_vol: hx * hy, llt });
            } else {
                let (hx, hy, hz) = (p.h[0], p.h[1], p.h[2]);
                let det_j = 0.125 * hx * hy * hz;
                let corners: [[f64; 3]; 8] = [
                    [-1.0, -1.0, -1.0],
                    [1.0, -1.0, -1.0],
                    [1.0, 1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                ];
                let mut kf_e = [0.0_f64; 64];
                for &xi in &gp {
                    for &eta in &gp {
                        for &zeta in &gp {
                            let mut n = [0.0; 8];
                            let mut gx = [0.0; 8];
                            let mut gy = [0.0; 8];
                            let mut gz = [0.0; 8];
                            for (a, c) in corners.iter().enumerate() {
                                let sx = 1.0 + c[0] * xi;
                                let sy = 1.0 + c[1] * eta;
                                let sz = 1.0 + c[2] * zeta;
                                n[a] = 0.125 * sx * sy * sz;
                                gx[a] = 0.125 * c[0] * sy * sz * (2.0 / hx);
                                gy[a] = 0.125 * c[1] * sx * sz * (2.0 / hy);
                                gz[a] = 0.125 * c[2] * sx * sy * (2.0 / hz);
                            }
                            for a in 0..8 {
                                for b in 0..8 {
                                    kf_e[a * 8 + b] += (r2_phys * (gx[a] * gx[b] + gy[a] * gy[b] + gz[a] * gz[b]) + n[a] * n[b]) * det_j;
                                }
                            }
                        }
                    }
                }
                for ix in 0..p.nx {
                    for iy in 0..p.ny {
                        for iz in 0..p.nz {
                            let ns = vec![
                                p.node_idx_3d(ix, iy, iz),
                                p.node_idx_3d(ix + 1, iy, iz),
                                p.node_idx_3d(ix + 1, iy + 1, iz),
                                p.node_idx_3d(ix, iy + 1, iz),
                                p.node_idx_3d(ix, iy, iz + 1),
                                p.node_idx_3d(ix + 1, iy, iz + 1),
                                p.node_idx_3d(ix + 1, iy + 1, iz + 1),
                                p.node_idx_3d(ix, iy + 1, iz + 1),
                            ];
                            for a in 0..8 {
                                for b in 0..8 {
                                    trips.push(Triplet::new(ns[a], ns[b], kf_e[a * 8 + b]));
                                }
                            }
                            elem_nodes.push(ns);
                        }
                    }
                }
                let mat = SparseColMat::<usize, f64>::try_new_from_triplets(nn, nn, &trips).map_err(|e| format!("Helmholtz matrix: {e:?}"))?;
                let sym = SymbolicLlt::try_new(mat.symbolic(), Side::Lower).map_err(|e| format!("Helmholtz symbolic: {e:?}"))?;
                let llt = Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower).map_err(|e| format!("Helmholtz Llt: {e:?}"))?;
                return Ok(FilterOp::Helmholtz { n_nodes: nn, elem_nodes, elem_vol: hx * hy * hz, llt });
            }
        }

        // Linear radial cone matrix in element-index space (Sigmund 2001 / Andreassen 2011)
        let ne = p.n_elems();
        let rad = p.r_min.ceil() as isize;
        let mut row_ptr = Vec::with_capacity(ne + 1);
        row_ptr.push(0);
        let mut cols = Vec::new();
        let mut weights = Vec::new();
        let mut row_sums = vec![0.0; ne];
        if p.dim == 2 {
            for ix1 in 0..p.nx {
                for iy1 in 0..p.ny {
                    let e1 = p.elem_idx_2d(ix1, iy1);
                    let mut sum = 0.0;
                    let x0 = ix1.saturating_sub(rad as usize);
                    let x1 = (ix1 + rad as usize).min(p.nx - 1);
                    let y0 = iy1.saturating_sub(rad as usize);
                    let y1 = (iy1 + rad as usize).min(p.ny - 1);
                    for ix2 in x0..=x1 {
                        for iy2 in y0..=y1 {
                            let d = ((ix1 as f64 - ix2 as f64).powi(2) + (iy1 as f64 - iy2 as f64).powi(2)).sqrt();
                            let w = p.r_min - d;
                            if w > 0.0 {
                                cols.push(p.elem_idx_2d(ix2, iy2));
                                weights.push(w);
                                sum += w;
                            }
                        }
                    }
                    row_sums[e1] = sum;
                    row_ptr.push(cols.len());
                }
            }
        } else {
            for ix1 in 0..p.nx {
                for iy1 in 0..p.ny {
                    for iz1 in 0..p.nz {
                        let e1 = p.elem_idx_3d(ix1, iy1, iz1);
                        let mut sum = 0.0;
                        let x0 = ix1.saturating_sub(rad as usize);
                        let x1 = (ix1 + rad as usize).min(p.nx - 1);
                        let y0 = iy1.saturating_sub(rad as usize);
                        let y1 = (iy1 + rad as usize).min(p.ny - 1);
                        let z0 = iz1.saturating_sub(rad as usize);
                        let z1 = (iz1 + rad as usize).min(p.nz - 1);
                        for ix2 in x0..=x1 {
                            for iy2 in y0..=y1 {
                                for iz2 in z0..=z1 {
                                    let d = ((ix1 as f64 - ix2 as f64).powi(2) + (iy1 as f64 - iy2 as f64).powi(2) + (iz1 as f64 - iz2 as f64).powi(2)).sqrt();
                                    let w = p.r_min - d;
                                    if w > 0.0 {
                                        cols.push(p.elem_idx_3d(ix2, iy2, iz2));
                                        weights.push(w);
                                        sum += w;
                                    }
                                }
                            }
                        }
                        row_sums[e1] = sum;
                        row_ptr.push(cols.len());
                    }
                }
            }
        }
        Ok(FilterOp::Cone { row_ptr, cols, weights, row_sums })
    }

    /// Maps design densities `x` -> physical densities `x_phys`.
    fn forward_density(&self, kind: TopOptFilter, x: &[f64]) -> Vec<f64> {
        match (kind, self) {
            (TopOptFilter::ConeDensity, FilterOp::Cone { row_ptr, cols, weights, row_sums }) => {
                let ne = x.len();
                let mut out = vec![0.0; ne];
                for i in 0..ne {
                    let mut s = 0.0;
                    for p in row_ptr[i]..row_ptr[i + 1] {
                        s += weights[p] * x[cols[p]];
                    }
                    out[i] = s / row_sums[i].max(1e-30);
                }
                out
            }
            (TopOptFilter::HelmholtzDensity, FilterOp::Helmholtz { n_nodes, elem_nodes, elem_vol, llt }) => {
                let ne = x.len();
                let npe = elem_nodes.first().map(|v| v.len()).unwrap_or(4);
                let w = elem_vol / npe as f64;
                let mut rhs = vec![0.0; *n_nodes];
                for (e, ns) in elem_nodes.iter().enumerate() {
                    let v = w * x[e];
                    for &n in ns {
                        rhs[n] += v;
                    }
                }
                let bm = Mat::<f64>::from_fn(*n_nodes, 1, |i, _| rhs[i]);
                let sol = llt.solve(&bm);
                let mut out = vec![0.0; ne];
                for (e, ns) in elem_nodes.iter().enumerate() {
                    let mut s = 0.0;
                    for &n in ns {
                        s += sol[(n, 0)];
                    }
                    out[e] = (s / npe as f64).clamp(0.0, 1.0);
                }
                out
            }
            _ => x.to_vec(),
        }
    }

    /// Maps physical sensitivities `df/dx_phys` -> design sensitivities `df/dx`.
    fn backward_sensitivity(&self, kind: TopOptFilter, x: &[f64], df_phys: &[f64]) -> Vec<f64> {
        match (kind, self) {
            (TopOptFilter::ConeSensitivity, FilterOp::Cone { row_ptr, cols, weights, row_sums }) => {
                let ne = x.len();
                let mut out = vec![0.0; ne];
                for i in 0..ne {
                    let mut s = 0.0;
                    for p in row_ptr[i]..row_ptr[i + 1] {
                        let j = cols[p];
                        s += weights[p] * x[j] * df_phys[j];
                    }
                    out[i] = s / (x[i].max(1e-3) * row_sums[i].max(1e-30));
                }
                out
            }
            (TopOptFilter::ConeDensity, FilterOp::Cone { row_ptr, cols, weights, row_sums }) => {
                let ne = x.len();
                let mut out = vec![0.0; ne];
                for i in 0..ne {
                    let coeff = df_phys[i] / row_sums[i].max(1e-30);
                    for p in row_ptr[i]..row_ptr[i + 1] {
                        out[cols[p]] += weights[p] * coeff;
                    }
                }
                out
            }
            (TopOptFilter::HelmholtzDensity, FilterOp::Helmholtz { n_nodes, elem_nodes, elem_vol, llt }) => {
                let ne = x.len();
                let npe = elem_nodes.first().map(|v| v.len()).unwrap_or(4);
                let mut rhs = vec![0.0; *n_nodes];
                for (e, ns) in elem_nodes.iter().enumerate() {
                    let v = df_phys[e] / npe as f64;
                    for &n in ns {
                        rhs[n] += v;
                    }
                }
                let bm = Mat::<f64>::from_fn(*n_nodes, 1, |i, _| rhs[i]);
                let sol = llt.solve(&bm);
                let w = elem_vol / npe as f64;
                let mut out = vec![0.0; ne];
                for (e, ns) in elem_nodes.iter().enumerate() {
                    let mut s = 0.0;
                    for &n in ns {
                        s += sol[(n, 0)];
                    }
                    out[e] = s * w;
                }
                out
            }
            _ => df_phys.to_vec(),
        }
    }
}

/// Evaluates compliance $c(\tilde{x}) = \mathbf{F}^T \mathbf{U}$, displacements $\mathbf{U}$, and exact
/// physical sensitivity $\frac{\partial c}{\partial \tilde{x}_e} = -p \tilde{x}_e^{p-1} (E_0 - E_{\min}) \mathbf{u}_e^T \hat{\mathbf{K}}_0 \mathbf{u}_e$
/// at given physical densities `x_phys`.
pub fn evaluate_compliance(
    p: &TopOptProblem,
    x_phys: &[f64],
    red: &Reduction,
    edofs: &[Vec<usize>],
    ke0: &[f64],
    sym_cache: &mut Option<SymbolicLlt<usize>>,
) -> Result<(f64, Vec<f64>, Vec<f64>), String> {
    let ne = p.n_elems();
    let ndof = p.ndof();
    let n_edof = if p.dim == 2 { 8 } else { 24 };
    let n_free = red.n_free();

    let mut trips: Vec<(u32, u32, f64)> = Vec::with_capacity(ne * n_edof * n_edof);
    let mut ee = Vec::with_capacity(ne);
    for e in 0..ne {
        let xp = x_phys[e].clamp(0.0, 1.0);
        let modulus = p.e_min + xp.powf(p.penal) * (p.e0 - p.e_min);
        ee.push(modulus);
        let dofs = &edofs[e];
        for r in 0..n_edof {
            let dr = red.map[dofs[r]];
            if dr == u32::MAX {
                continue;
            }
            for c in 0..n_edof {
                let dc = red.map[dofs[c]];
                if dc == u32::MAX {
                    continue;
                }
                let val = modulus * ke0[r * n_edof + c];
                if val != 0.0 {
                    trips.push((dr, dc, val));
                }
            }
        }
    }

    let f_free = red.gather(&p.loads);
    let use_cg = match p.solver {
        TopOptSolver::SparseCholesky => false,
        TopOptSolver::CgJacobi => true,
        TopOptSolver::Auto => n_free > 25_000,
    };

    let u_free = if !use_cg {
        let f_trips: Vec<Triplet<usize, usize, f64>> = trips.iter().map(|&(i, j, v)| Triplet::new(i as usize, j as usize, v)).collect();
        let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &f_trips).map_err(|e| format!("SIMP K assembly: {e:?}"))?;
        if sym_cache.is_none() {
            *sym_cache = Some(SymbolicLlt::try_new(mat.symbolic(), Side::Lower).map_err(|e| format!("SIMP symbolic LLT: {e:?}"))?);
        }
        let llt = Llt::try_new_with_symbolic(sym_cache.as_ref().unwrap().clone(), mat.as_ref(), Side::Lower)
            .map_err(|e| format!("SIMP numeric LLT: {e:?}"))?;
        let bm = Mat::<f64>::from_fn(n_free, 1, |i, _| f_free[i]);
        let sol = llt.solve(&bm);
        (0..n_free).map(|i| sol[(i, 0)]).collect::<Vec<f64>>()
    } else {
        let u_trips: Vec<(usize, usize, f64)> = trips.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect();
        let csr = CsrMatrix::<f64>::from_triplets(n_free, n_free, &u_trips)?;
        let pre = Jacobi::new(&csr)?;
        let mut x_cg = vec![0.0; n_free];
        let opts = SolverOptions { rtol: 1e-8, atol: 1e-14, max_iter: 20_000, restart: 50, history: false };
        let stats = cg(&csr, &f_free, &mut x_cg, &pre, &opts);
        if !stats.converged && stats.relative_residual > 1e-4 {
            return Err(format!("SIMP CG did not converge (rel_res={})", stats.relative_residual));
        }
        x_cg
    };

    let mut u = vec![0.0; ndof];
    red.scatter(&u_free, &mut u);

    let mut compliance = 0.0;
    let mut dc = vec![0.0; ne];
    let mut ue = vec![0.0; n_edof];
    for e in 0..ne {
        let dofs = &edofs[e];
        for r in 0..n_edof {
            ue[r] = u[dofs[r]];
        }
        let mut ce = 0.0;
        for r in 0..n_edof {
            let mut row_s = 0.0;
            for c in 0..n_edof {
                row_s += ke0[r * n_edof + c] * ue[c];
            }
            ce += ue[r] * row_s;
        }
        compliance += ee[e] * ce;
        let xp = x_phys[e].clamp(0.0, 1.0);
        let d_e = if p.penal == 1.0 {
            p.e0 - p.e_min
        } else {
            p.penal * xp.powf(p.penal - 1.0) * (p.e0 - p.e_min)
        };
        dc[e] = -d_e * ce;
    }

    Ok((compliance, u, dc))
}

/// Smoothed $\tanh$ Heaviside projection (Wang, Lazarov & Sigmund 2011):
/// $$\bar{x}_e = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{x}_e - \eta))}{\tanh(\beta\eta) + \tanh(\beta(1 - \eta))}.$$
#[inline]
fn heaviside_eval(x_tilde: f64, beta: f64, eta: f64) -> (f64, f64) {
    if !(beta > 1e-8 && beta.is_finite()) {
        return (x_tilde, 1.0);
    }
    let eta = eta.clamp(1e-4, 1.0 - 1e-4);
    let t0 = (beta * eta).tanh();
    let den = (t0 + (beta * (1.0 - eta)).tanh()).max(1e-30);
    let u = beta * (x_tilde - eta);
    let x_bar = ((t0 + u.tanh()) / den).clamp(0.0, 1.0);
    let sech2 = if u.abs() > 300.0 {
        0.0
    } else {
        let c = u.cosh();
        1.0 / (c * c)
    };
    let deriv = (beta * sech2) / den;
    (x_bar, deriv)
}

fn apply_heaviside_slice(x_tilde: &[f64], beta: f64, eta: f64) -> (Vec<f64>, Vec<f64>) {
    let mut x_bar = Vec::with_capacity(x_tilde.len());
    let mut d_bar = Vec::with_capacity(x_tilde.len());
    for &xt in x_tilde {
        let (xb, db) = heaviside_eval(xt, beta, eta);
        x_bar.push(xb);
        d_bar.push(db);
    }
    (x_bar, d_bar)
}

fn heaviside_beta_at(iter: usize, max_iter: usize, beta_max: f64) -> f64 {
    if !(beta_max > 0.0 && beta_max.is_finite()) {
        return 0.0;
    }
    if beta_max <= 1.0 {
        return beta_max;
    }
    let start = 10.min((max_iter / 4).max(3));
    if iter < start {
        return 1.0;
    }
    let n_doublings = (beta_max.log2().ceil() as usize).max(1);
    let avail = max_iter.saturating_sub(start + 6).max(n_doublings);
    let step = (avail / n_doublings).clamp(5, 14);
    let k = ((iter - start) / step + 1).min(20) as i32;
    (1.0 * 2.0_f64.powi(k)).min(beta_max)
}

/// Measure of non-discreteness (grayness indicator, Sigmund 2007):
/// $M_{nd} = \frac{1}{|A|} \sum_{e \in A} 4 x_e (1 - x_e) \in [0, 1]$ (`0` = purely binary 0/1).
pub fn measure_non_discreteness(x_phys: &[f64], passive: Option<&[Option<bool>]>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (i, &xp) in x_phys.iter().enumerate() {
        let active = passive.and_then(|m| m.get(i)).is_none_or(|v| v.is_none());
        if active {
            let v = xp.clamp(0.0, 1.0);
            sum += 4.0 * v * (1.0 - v);
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn thin_snapshots(
    raw: Vec<(usize, f64, Vec<f64>)>,
    max_frames: usize,
) -> Vec<(usize, f64, Vec<f64>)> {
    if raw.len() <= max_frames || max_frames < 2 {
        return raw;
    }
    let n = raw.len();
    let mut pick = Vec::with_capacity(max_frames);
    for k in 0..max_frames {
        let idx = (k * (n - 1) + (max_frames - 1) / 2) / (max_frames - 1);
        if pick.last().copied() != Some(idx) {
            pick.push(idx);
        }
    }
    if pick.last().copied() != Some(n - 1) {
        pick.push(n - 1);
    }
    let mut raw_opt: Vec<Option<(usize, f64, Vec<f64>)>> = raw.into_iter().map(Some).collect();
    pick.into_iter().filter_map(|idx| raw_opt[idx].take()).collect()
}

/// Computes per-element elastic strain energy $W_e = \frac{1}{2} E_e \mathbf{u}_e^T \hat{\mathbf{K}}_0 \mathbf{u}_e$ [J]
/// for a solved displacement field `u`.
pub fn elem_strain_energies(p: &TopOptProblem, x_phys: &[f64], u: &[f64]) -> Vec<f64> {
    let ne = p.n_elems();
    if x_phys.len() != ne || u.len() != p.ndof() {
        return vec![0.0; ne];
    }
    let ke0 = if p.dim == 2 {
        unit_q4_stiffness(p.h[0], p.h[1], p.h[2], p.nu, p.plane)
    } else {
        unit_h8_stiffness(p.h[0], p.h[1], p.h[2], p.nu)
    };
    let edofs = elem_dofs_table(p);
    let n_edof = if p.dim == 2 { 8 } else { 24 };
    let mut out = vec![0.0; ne];
    let mut ue = vec![0.0; n_edof];
    for e in 0..ne {
        let xp = x_phys[e].clamp(0.0, 1.0);
        let modulus = p.e_min + xp.powf(p.penal) * (p.e0 - p.e_min);
        let dofs = &edofs[e];
        for r in 0..n_edof {
            ue[r] = u[dofs[r]];
        }
        let mut ce = 0.0;
        for r in 0..n_edof {
            let mut row_s = 0.0;
            for c in 0..n_edof {
                row_s += ke0[r * n_edof + c] * ue[c];
            }
            ce += ue[r] * row_s;
        }
        out[e] = 0.5 * modulus * ce;
    }
    out
}

/// Evaluates compliance and filtered design sensitivity $\frac{\partial c}{\partial x_e}$ at design
/// variables `x` (convenience entry point for finite-difference sensitivity verification).
pub fn eval_compliance_and_sensitivity(p: &TopOptProblem, x: &[f64]) -> Result<(f64, Vec<f64>), String> {
    let ne = p.n_elems();
    if x.len() != ne {
        return Err(format!("design vector length {} != element count {ne}", x.len()));
    }
    let ke0 = if p.dim == 2 {
        unit_q4_stiffness(p.h[0], p.h[1], p.h[2], p.nu, p.plane)
    } else {
        unit_h8_stiffness(p.h[0], p.h[1], p.h[2], p.nu)
    };
    let edofs = elem_dofs_table(p);
    let mut fixed_mask = vec![false; p.ndof()];
    for &d in &p.fixed_dofs {
        if d < fixed_mask.len() {
            fixed_mask[d] = true;
        }
    }
    let red = Reduction::new(&fixed_mask);
    let filter = FilterOp::build(p)?;
    let x_tilde = filter.forward_density(p.filter, x);
    let (mut x_phys, d_bar) = match p.heaviside_beta_max.filter(|&b| b > 0.0 && b.is_finite()) {
        Some(beta) => apply_heaviside_slice(&x_tilde, beta, p.heaviside_eta),
        None => (x_tilde, vec![1.0; ne]),
    };
    apply_passive(p, &mut x_phys);

    let mut sym_cache = None;
    let (c, _u, mut dc_phys) = evaluate_compliance(p, &x_phys, &red, &edofs, &ke0, &mut sym_cache)?;
    if let Some(mask) = &p.passive {
        for (dc, m) in dc_phys.iter_mut().zip(mask) {
            if m.is_some() {
                *dc = 0.0;
            }
        }
    }
    let dc_tilde: Vec<f64> = dc_phys.iter().zip(&d_bar).map(|(a, b)| a * b).collect();
    let dc_x = filter.backward_sensitivity(p.filter, x, &dc_tilde);
    Ok((c, dc_x))
}

fn apply_passive(p: &TopOptProblem, x_phys: &mut [f64]) {
    if let Some(mask) = &p.passive {
        for (xp, m) in x_phys.iter_mut().zip(mask) {
            match m {
                Some(true) => *xp = 1.0,
                Some(false) => *xp = 0.0,
                None => {}
            }
        }
    }
}

/// Runs SIMP topology optimization to convergence or `p.max_iter`.
pub fn solve_topopt(p: &TopOptProblem) -> Result<TopOptResult, String> {
    let ne = p.n_elems();
    if ne == 0 || p.loads.len() != p.ndof() {
        return Err("invalid TopOptProblem dimensions or load vector length".into());
    }
    let ke0 = if p.dim == 2 {
        unit_q4_stiffness(p.h[0], p.h[1], p.h[2], p.nu, p.plane)
    } else {
        unit_h8_stiffness(p.h[0], p.h[1], p.h[2], p.nu)
    };
    let edofs = elem_dofs_table(p);
    let mut fixed_mask = vec![false; p.ndof()];
    for &d in &p.fixed_dofs {
        if d < fixed_mask.len() {
            fixed_mask[d] = true;
        }
    }
    let red = Reduction::new(&fixed_mask);
    if red.n_free() == 0 {
        return Err("all DOFs are constrained".into());
    }
    let filter = FilterOp::build(p)?;

    let mut is_solid = vec![false; ne];
    let mut is_void = vec![false; ne];
    let mut is_active = vec![true; ne];
    let mut n_solid = 0usize;
    let mut n_void = 0usize;
    if let Some(mask) = &p.passive {
        for (i, m) in mask.iter().enumerate().take(ne) {
            match m {
                Some(true) => {
                    is_solid[i] = true;
                    is_active[i] = false;
                    n_solid += 1;
                }
                Some(false) => {
                    is_void[i] = true;
                    is_active[i] = false;
                    n_void += 1;
                }
                None => {}
            }
        }
    }
    let n_domain = (ne - n_void).max(1);
    let n_active = ne - n_void - n_solid;
    let target_vol = (p.vol_frac * n_domain as f64)
        .max(n_solid as f64 + 1e-3 * n_active as f64)
        .min(n_domain as f64);
    let target_vf = target_vol / n_domain as f64;
    let x0_active = ((target_vol - n_solid as f64) / (n_active.max(1) as f64)).clamp(1e-3, 1.0);

    let mut x = vec![x0_active; ne];
    for i in 0..ne {
        if is_solid[i] {
            x[i] = 1.0;
        } else if is_void[i] {
            x[i] = 0.0;
        }
    }

    let beta_max_opt = p.heaviside_beta_max.filter(|&b| b > 0.0 && b.is_finite());

    // MMA moving asymptote state (Svanberg 1987)
    let mut x_prev1 = x.clone();
    let mut x_prev2 = x.clone();
    let mut low_asym = vec![0.0_f64; ne];
    let mut upp_asym = vec![1.0_f64; ne];
    let s_init = 0.5;
    let s_incr = 1.2;
    let s_decr = 0.7;

    let mut sym_cache: Option<SymbolicLlt<usize>> = None;
    let mut history = Vec::with_capacity(p.max_iter);
    let snap_stride = (p.max_iter / 18).max(1);
    let mut raw_snaps: Vec<(usize, f64, Vec<f64>)> = Vec::with_capacity(20);
    let mut initial_compliance = 0.0;
    let mut last_compliance = 0.0;
    let mut last_u = Vec::new();
    let mut max_change = 1.0;
    let mut prev_beta = 0.0_f64;
    let mut x_phys = vec![0.0_f64; ne];

    for iter in 0..p.max_iter {
        let beta = beta_max_opt
            .map(|bmax| heaviside_beta_at(iter, p.max_iter, bmax))
            .unwrap_or(0.0);
        let beta_changed = iter > 0 && (beta - prev_beta).abs() > 1e-9;
        prev_beta = beta;

        let x_tilde = filter.forward_density(p.filter, &x);
        let (mut cur_phys, d_bar) = if beta > 0.0 {
            apply_heaviside_slice(&x_tilde, beta, p.heaviside_eta)
        } else {
            (x_tilde, vec![1.0; ne])
        };
        apply_passive(p, &mut cur_phys);
        x_phys = cur_phys;

        let (c, u, mut dc_phys) = evaluate_compliance(p, &x_phys, &red, &edofs, &ke0, &mut sym_cache)?;
        if iter == 0 {
            initial_compliance = c;
            raw_snaps.push((0, c, x_phys.clone()));
        } else if iter % snap_stride == 0 {
            raw_snaps.push((iter, c, x_phys.clone()));
        }
        last_compliance = c;
        last_u = u;

        let mut dv_phys = vec![0.0_f64; ne];
        for i in 0..ne {
            if is_active[i] {
                dv_phys[i] = 1.0;
            } else {
                dc_phys[i] = 0.0;
            }
        }
        let dc_tilde: Vec<f64> = dc_phys.iter().zip(&d_bar).map(|(a, b)| a * b).collect();
        let dv_tilde: Vec<f64> = dv_phys.iter().zip(&d_bar).map(|(a, b)| a * b).collect();
        let dc_x = filter.backward_sensitivity(p.filter, &x, &dc_tilde);
        let dv_x = if p.filter == TopOptFilter::ConeSensitivity {
            dv_tilde
        } else {
            filter.backward_sensitivity(p.filter, &x, &dv_tilde)
        };

        // Scale move limit and OC damping exponent smoothly as beta sharpens to prevent 2-cycles.
        let (move_eff, oc_exp) = if beta > 1.0 {
            (
                (p.move_limit / (1.0 + 0.12 * (beta - 1.0))).max(0.04),
                (0.5 / (1.0 + 0.08 * (beta - 1.0))).max(0.25),
            )
        } else {
            (p.move_limit, 0.5)
        };

        let x_new = match p.updater {
            TopOptUpdater::Oc => {
                let eval_oc = |lmid: f64| -> (Vec<f64>, f64) {
                    let mut cand = vec![0.0; ne];
                    for i in 0..ne {
                        if is_solid[i] {
                            cand[i] = 1.0;
                        } else if is_void[i] {
                            cand[i] = 0.0;
                        } else if dv_x[i] <= 1e-18 {
                            // Saturated Heaviside plateau: hold current design density to preserve interior struts.
                            cand[i] = x[i];
                        } else {
                            let ratio = (-dc_x[i] / (lmid * dv_x[i])).max(1e-30);
                            let b_val = if (oc_exp - 0.5).abs() < 1e-12 {
                                ratio.sqrt()
                            } else {
                                ratio.powf(oc_exp)
                            };
                            cand[i] = (x[i] * b_val)
                                .min(x[i] + move_eff)
                                .min(1.0)
                                .max(x[i] - move_eff)
                                .max(0.0);
                        }
                    }
                    let cand_tilde = filter.forward_density(p.filter, &cand);
                    let mut cand_phys = if beta > 0.0 {
                        cand_tilde
                            .into_iter()
                            .map(|xt| heaviside_eval(xt, beta, p.heaviside_eta).0)
                            .collect()
                    } else {
                        cand_tilde
                    };
                    apply_passive(p, &mut cand_phys);
                    let dom_sum: f64 = cand_phys
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !is_void[i])
                        .map(|(_, &v)| v)
                        .sum();
                    (cand, dom_sum / n_domain as f64)
                };

                let mut l1 = 0.0_f64;
                let mut l2 = 1.0e9_f64;
                while eval_oc(l2).1 > target_vf && l2 < 1.0e24 {
                    l2 *= 10.0;
                }
                let mut cand = x.clone();
                for _ in 0..60 {
                    let lmid = 0.5 * (l1 + l2);
                    if (l2 - l1) / (l1 + l2 + 1e-30) < 1e-6 {
                        break;
                    }
                    let (c_try, vf) = eval_oc(lmid);
                    cand = c_try;
                    if vf > target_vf {
                        l1 = lmid;
                    } else {
                        l2 = lmid;
                    }
                }
                cand
            }
            TopOptUpdater::Mma => {
                // Update moving asymptotes (Svanberg 1987, Eqs. 3.1-3.4); reset when beta steps.
                for j in 0..ne {
                    if iter < 2 || beta_changed {
                        low_asym[j] = x[j] - s_init;
                        upp_asym[j] = x[j] + s_init;
                    } else {
                        let sgn = (x[j] - x_prev1[j]) * (x_prev1[j] - x_prev2[j]);
                        let fac = if sgn < 0.0 {
                            s_decr
                        } else if sgn > 0.0 {
                            s_incr
                        } else {
                            1.0
                        };
                        let dl = (x[j] - low_asym[j]) * fac;
                        let du = (upp_asym[j] - x[j]) * fac;
                        low_asym[j] = (x[j] - dl.clamp(0.01, 10.0)).min(x[j] - 1e-4);
                        upp_asym[j] = (x[j] + du.clamp(0.01, 10.0)).max(x[j] + 1e-4);
                    }
                }
                // Reciprocal convex approximation coefficients for compliance f0 and linear volume constraint g1 <= 0
                // Normalize compliance gradient by its peak active magnitude so MMA regularization
                // and dual bisection are strictly scale-invariant with respect to E0 and F.
                let dc_scale = dc_x
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| is_active[j])
                    .map(|(_, &v)| v.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1e-30);
                let mut alpha_b = vec![0.0_f64; ne];
                let mut beta_b = vec![1.0_f64; ne];
                let mut p0 = vec![0.0_f64; ne];
                let mut q0 = vec![0.0_f64; ne];
                let mut p1 = vec![0.0_f64; ne];
                let mut q1 = vec![0.0_f64; ne];
                for j in 0..ne {
                    let u_d = upp_asym[j] - x[j];
                    let l_d = x[j] - low_asym[j];
                    alpha_b[j] = (x[j] - move_eff).max(0.0).max(low_asym[j] + 0.1 * l_d);
                    beta_b[j] = (x[j] + move_eff).min(1.0).min(upp_asym[j] - 0.1 * u_d);
                    let df = dc_x[j] / dc_scale;
                    let eps_reg = 1e-5 * df.abs().max(1.0 / ne as f64);
                    if df >= 0.0 {
                        p0[j] = (u_d * u_d) * (1.001 * df + eps_reg);
                        q0[j] = (l_d * l_d) * (0.001 * df + eps_reg);
                    } else {
                        p0[j] = (u_d * u_d) * (0.001 * (-df) + eps_reg);
                        q0[j] = (l_d * l_d) * (1.001 * (-df) + eps_reg);
                    }
                    p1[j] = if is_active[j] { (u_d * u_d) * dv_x[j].max(0.0) } else { 0.0 };
                    q1[j] = 0.0;
                }
                let dom_sum: f64 = x_phys
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| !is_void[j])
                    .map(|(_, &v)| v)
                    .sum();
                let g_const: f64 = dom_sum - target_vol
                    - (0..ne)
                        .filter(|&j| is_active[j])
                        .map(|j| p1[j] / (upp_asym[j] - x[j]).max(1e-12))
                        .sum::<f64>();

                let eval_dual = |lam: f64| -> (f64, Vec<f64>) {
                    let mut x_cand = vec![0.0; ne];
                    let mut g_val = g_const;
                    for j in 0..ne {
                        if is_solid[j] {
                            x_cand[j] = 1.0;
                            continue;
                        }
                        if is_void[j] {
                            x_cand[j] = 0.0;
                            continue;
                        }
                        let pj = (p0[j] + lam * p1[j]).max(0.0);
                        let qj = (q0[j] + lam * q1[j]).max(0.0);
                        let sp = pj.sqrt();
                        let sq = qj.sqrt();
                        let x_star = (sp * low_asym[j] + sq * upp_asym[j]) / (sp + sq).max(1e-30);
                        let xc = x_star.clamp(alpha_b[j], beta_b[j]);
                        x_cand[j] = xc;
                        g_val += p1[j] / (upp_asym[j] - xc).max(1e-12);
                    }
                    (g_val, x_cand)
                };

                let (g0, mut cand) = eval_dual(0.0);
                if g0 > 0.0 {
                    let mut lam_lo = 0.0_f64;
                    let mut lam_hi = 1.0_f64;
                    while eval_dual(lam_hi).0 > 0.0 && lam_hi < 1e18 {
                        lam_hi *= 4.0;
                    }
                    for _ in 0..60 {
                        let lam_mid = 0.5 * (lam_lo + lam_hi);
                        if (lam_hi - lam_lo) / (lam_lo + lam_hi + 1e-30) < 1e-7 {
                            break;
                        }
                        let (gm, xc) = eval_dual(lam_mid);
                        cand = xc;
                        if gm > 0.0 {
                            lam_lo = lam_mid;
                        } else {
                            lam_hi = lam_mid;
                        }
                    }
                }
                cand
            }
        };

        max_change = x_new.iter().zip(&x).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        x_prev2 = std::mem::replace(&mut x_prev1, x);
        x = x_new;

        history.push((iter + 1, c, max_change));
        let reached_beta_max = beta_max_opt.is_none_or(|bmax| beta >= bmax - 1e-9);
        if iter >= 5 && !beta_changed && reached_beta_max && max_change <= p.tol_change {
            break;
        }
    }

    // Project and evaluate the final design so compliance, displacements, volume_fraction, and final
    // snapshot are strictly consistent with the returned `x_phys`.
    let beta_final = beta_max_opt
        .map(|bmax| heaviside_beta_at(history.len().saturating_sub(1), p.max_iter, bmax))
        .unwrap_or(0.0);
    let x_tilde_final = filter.forward_density(p.filter, &x);
    let (mut final_phys, _) = if beta_final > 0.0 {
        apply_heaviside_slice(&x_tilde_final, beta_final, p.heaviside_eta)
    } else {
        (x_tilde_final, Vec::new())
    };
    apply_passive(p, &mut final_phys);
    x_phys = final_phys;
    if let Ok((c_fin, u_fin, _)) = evaluate_compliance(p, &x_phys, &red, &edofs, &ke0, &mut sym_cache) {
        last_compliance = c_fin;
        last_u = u_fin;
    }

    let final_iter = history.len();
    if raw_snaps.last().is_some_and(|s| s.0 == final_iter) {
        raw_snaps.pop();
    }
    raw_snaps.push((final_iter, last_compliance, x_phys.clone()));
    let snapshots = thin_snapshots(raw_snaps, 11);

    let dom_sum: f64 = x_phys
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_void[i])
        .map(|(_, &v)| v)
        .sum();
    let volume_fraction = dom_sum / n_domain as f64;

    Ok(TopOptResult {
        x,
        x_phys,
        compliance: last_compliance,
        initial_compliance,
        volume_fraction,
        iterations: history.len(),
        history,
        snapshots,
        displacements: last_u,
        max_change,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heaviside_projection_reduces_grayness_hits_volume_and_cuts_compliance() {
        // 1. Half-MBB beam (36x12) with Heaviside beta_max = 16.0 (OC + ConeDensity)
        let mut prob_mbb = TopOptProblem::mbb_beam_2d(36, 12, 0.50, 1.6);
        prob_mbb.max_iter = 45;
        prob_mbb.heaviside_beta_max = Some(16.0);
        let res_mbb = solve_topopt(&prob_mbb).expect("MBB Heaviside OC solve");
        let mnd_mbb = measure_non_discreteness(&res_mbb.x_phys, prob_mbb.passive.as_deref());
        assert!(
            mnd_mbb < 0.15,
            "expected M_nd < 0.15 with Heaviside on MBB, got {mnd_mbb:.4}"
        );
        assert!(
            (res_mbb.volume_fraction - 0.50).abs() < 0.01,
            "MBB volume fraction drifted: {:.4}",
            res_mbb.volume_fraction
        );
        assert!(
            res_mbb.compliance < 0.30 * res_mbb.initial_compliance,
            "MBB compliance did not drop sufficiently: {} -> {}",
            res_mbb.initial_compliance,
            res_mbb.compliance
        );
        assert!(
            res_mbb.snapshots.len() >= 5,
            "expected >= 5 morph snapshots, got {}",
            res_mbb.snapshots.len()
        );
        assert_eq!(res_mbb.snapshots.first().unwrap().0, 0);
        assert_eq!(res_mbb.snapshots.last().unwrap().0, res_mbb.iterations);

        // 2. Pin-loaded clevis bracket (48x24) with Heaviside beta_max = 16.0 (MMA + ConeDensity)
        let mut prob_clevis = TopOptProblem::clevis_bracket_2d(48, 24, 0.45, 1.6);
        prob_clevis.max_iter = 45;
        prob_clevis.updater = TopOptUpdater::Mma;
        prob_clevis.heaviside_beta_max = Some(16.0);
        let res_clevis = solve_topopt(&prob_clevis).expect("Clevis Heaviside MMA solve");
        let mnd_clevis =
            measure_non_discreteness(&res_clevis.x_phys, prob_clevis.passive.as_deref());
        assert!(
            mnd_clevis < 0.15,
            "expected M_nd < 0.15 with Heaviside on clevis, got {mnd_clevis:.4}"
        );
        assert!(
            (res_clevis.volume_fraction - 0.45).abs() < 0.01,
            "Clevis volume fraction drifted: {:.4}",
            res_clevis.volume_fraction
        );
        assert!(
            res_clevis.compliance < 0.25 * res_clevis.initial_compliance,
            "Clevis compliance did not drop sufficiently: {} -> {}",
            res_clevis.initial_compliance,
            res_clevis.compliance
        );

        // 3. L-bracket (30x30) with Heaviside beta_max = 16.0 (OC + HelmholtzDensity)
        let mut prob_l = TopOptProblem::l_bracket_2d(30, 30, 0.40, 1.5);
        prob_l.max_iter = 45;
        prob_l.filter = TopOptFilter::HelmholtzDensity;
        prob_l.heaviside_beta_max = Some(16.0);
        let res_l = solve_topopt(&prob_l).expect("L-bracket Heaviside solve");
        let mnd_l = measure_non_discreteness(&res_l.x_phys, prob_l.passive.as_deref());
        assert!(mnd_l < 0.15, "expected M_nd < 0.15 on L-bracket, got {mnd_l:.4}");
        assert!(
            (res_l.volume_fraction - 0.40).abs() < 0.01,
            "L-bracket volume fraction drifted: {:.4}",
            res_l.volume_fraction
        );
        assert!(res_l.compliance < 0.25 * res_l.initial_compliance);
    }

    #[test]
    fn heaviside_passive_adjoint_matches_centered_fd() {
        let mut prob = TopOptProblem::l_bracket_2d(10, 10, 0.45, 1.5);
        // Use moderate void stiffness (1e-4 vs 1e-9) so centered FD at eps = 1e-6 does not suffer
        // ill-conditioned Cholesky cancellation in the passive void cutout.
        prob.e_min = 1e-4;
        prob.heaviside_beta_max = Some(4.0);
        prob.heaviside_eta = 0.45;
        let ne = prob.n_elems();
        let mut x = vec![0.45; ne];
        if let Some(mask) = &prob.passive {
            for (i, m) in mask.iter().enumerate() {
                match m {
                    Some(true) => x[i] = 1.0,
                    Some(false) => x[i] = 0.0,
                    None => x[i] = 0.35 + 0.35 * ((i * 7 % 11) as f64) / 11.0,
                }
            }
        }
        let (_, dc) = eval_compliance_and_sensitivity(&prob, &x).expect("adjoint");
        // Optimal centered-FD step O((eps_mach * cond)^(1/3)) ~ 1e-4 avoids Cholesky cancellation
        // on low-strain-energy tip elements while keeping O(eps^2) truncation < 1e-8.
        let eps = 1e-4;
        let active_idx: Vec<usize> = prob
            .passive
            .as_ref()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.is_none().then_some(i))
            .collect();
        for &idx in &[active_idx[0], active_idx[active_idx.len() / 2], *active_idx.last().unwrap()] {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let (cp, _) = eval_compliance_and_sensitivity(&prob, &xp).unwrap();
            let (cm, _) = eval_compliance_and_sensitivity(&prob, &xm).unwrap();
            let fd = (cp - cm) / (2.0 * eps);
            let rel = (dc[idx] - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-5, "Heaviside+passive FD mismatch at {idx}: adj={}, fd={fd}, rel={rel}", dc[idx]);
        }
    }
}
