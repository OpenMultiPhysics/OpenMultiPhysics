//! Sharp-interface 2D two-phase incompressible Volume-of-Fluid (VOF) solver on structured
//! Cartesian MAC (staggered) grids.
//!
//! # Governing equations
//!
//! Fluid 1 (continuous heavy phase, volume fraction `α = 1`, density `ρ₁`, viscosity `μ₁`) and
//! fluid 2 (bubble/dispersed light phase, `α = 0`, density `ρ₂`, viscosity `μ₂`) satisfy:
//!
//! ```text
//!   ∂α/∂t + ∇·(u α) = 0,          ∇·u = 0
//!   ρ(α) (∂u/∂t + u·∇u) = −∇p + ∇·[μ(α) (∇u + ∇uᵀ)] + σ κ ∇α + ρ(α) g
//!   ρ(α) = α ρ₁ + (1 − α) ρ₂,     μ(α) = α μ₁ + (1 − α) μ₂
//! ```
//!
//! # Numerical scheme
//!
//! * **Interface advection**: unsplit bounded compressive CICSAM (Ubbink & Issa 1999,
//!   *J. Comput. Phys.* 153:26–50) blending HYPER-C and ULTIMATE-QUICKEST by the interface-to-face
//!   angle, limited with Zalesak's (1979, *J. Comput. Phys.* 31:335–362) multidimensional flux-
//!   corrected transport (FCT) limiter and subcycled at `CFL_α ≤ 0.25`. This preserves strict bounds
//!   `α ∈ [0, 1]` without clipping and conserves phase volume/mass to machine precision.
//! * **Surface tension (balanced-force CSF)**: Continuum Surface Force (Brackbill, Kothe & Zemach
//!   1992, *J. Comput. Phys.* 100:335–354; François et al. 2006, *J. Comput. Phys.* 213:141–173)
//!   with `n_smooth` passes of isotropic 9-point Laplacian smoothing (Lafaurie et al. 1994,
//!   *J. Comput. Phys.* 113:134–147) for vertex-normal curvature `κ = −∇·(∇α_s / |∇α_s|)`. Active
//!   interface cells weight face curvature `κ_f`, and `f_σ = σ κ_f (α_N − α_P) / d` is evaluated
//!   directly on the staggered velocity faces together with `ρ_f g_f` and `∇p`, making hydrostatic
//!   and constant-curvature Young–Laplace balances exact.
//! * **Viscosity & variable-density projection**: cell-centred linear `μ(α)` with harmonic vertex
//!   interpolation `μ_v = 4 / Σ(1/μ)` for shear stress `τ_xy`; semi-implicit full viscous stress
//!   tensor solved with DIC-PCG ([`super::linalg::Pcg`]); incremental variable-density projection
//!   `∇·((1/ρ_f) ∇Δp) = ∇·u* / Δt` solved with sparse direct Cholesky/LU ([`super::direct::DirectLu`])
//!   up to `15,000` cells or AMG-PCG ([`super::direct::AmgCg`]) above.
//! * **Benchmark metrics**: bubble area `A_b = ∫(1 − α) dV`, vertical centroid `y_c`, mean rise
//!   velocity `v_c`, and marching-squares `α = 0.5` circularity `c = 2 √(π A_b) / P_b` following
//!   Hysing et al. (2009, *Int. J. Numer. Methods Fluids* 60:1259–1288).

use super::direct::{AmgCg, DirectLu};
use super::linalg::{LduMatrix, LinearSolver, Pcg, SolverControl};
use super::mesh::{Mesh, V3, structured_2d};
use super::solver::AUTO_DIRECT_MAX_CELLS_2D;

/// Wall boundary condition preset for [`TwoPhaseVofSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VofWallBc {
    /// Free-slip on vertical walls (`x = 0, L_x`), no-slip on horizontal walls (`y = 0, L_y`),
    /// matching Hysing et al. (2009).
    Hysing,
    /// No-slip on all four walls.
    NoSlip,
    /// Free-slip on all four walls.
    FreeSlip,
}

/// Configuration of [`TwoPhaseVofSolver`].
#[derive(Clone, Debug)]
pub struct TwoPhaseVofConfig {
    /// Number of cells along `x`.
    pub nx: usize,
    /// Number of cells along `y`.
    pub ny: usize,
    /// Domain width `L_x` [m].
    pub lx: f64,
    /// Domain height `L_y` [m].
    pub ly: f64,
    /// Fluid 1 (`α = 1`, surrounding liquid) density `ρ₁` [kg/m³].
    pub rho1: f64,
    /// Fluid 2 (`α = 0`, bubble) density `ρ₂` [kg/m³].
    pub rho2: f64,
    /// Fluid 1 dynamic viscosity `μ₁` [Pa·s].
    pub mu1: f64,
    /// Fluid 2 dynamic viscosity `μ₂` [Pa·s].
    pub mu2: f64,
    /// Surface tension coefficient `σ` [N/m].
    pub sigma: f64,
    /// Gravity vector `[g_x, g_y]` [m/s²].
    pub g: [f64; 2],
    /// Number of isotropic 9-point Laplacian smoothing passes for CSF curvature (default 2).
    pub n_smooth: usize,
    /// Maximum convective CFL number for [`TwoPhaseVofSolver::recommended_dt`] (default 0.35).
    pub cfl_max: f64,
    /// Safety factor on Brackbill's capillary time-step limit (default 0.65).
    pub cap_factor: f64,
    /// Wall boundary condition preset (default [`VofWallBc::Hysing`]).
    pub wall_bc: VofWallBc,
    /// Pressure Poisson solver tolerance (default `1e-11`).
    pub p_tol: f64,
    /// Viscous momentum solver tolerance (default `1e-10`).
    pub u_tol: f64,
    /// Sub-grid sampling order per axis for smooth circle initialization (default 8).
    pub sub_sample: usize,
    /// Use 2nd-order van Leer TVD momentum convection (false: 1st-order upwind).
    pub use_tvd_momentum: bool,
}

impl Default for TwoPhaseVofConfig {
    fn default() -> Self {
        Self::hysing_case1(40, 80)
    }
}

impl TwoPhaseVofConfig {
    /// Hysing et al. (2009) rising-bubble Case 1 (`ρ₁/ρ₂ = 1000/100`, `μ₁/μ₂ = 10/1`, `σ = 24.5`,
    /// `g = [0, -0.98]`, `Re = 35`, `Eo = 10`).
    pub fn hysing_case1(nx: usize, ny: usize) -> Self {
        Self {
            nx,
            ny,
            lx: 1.0,
            ly: 2.0,
            rho1: 1000.0,
            rho2: 100.0,
            mu1: 10.0,
            mu2: 1.0,
            sigma: 24.5,
            g: [0.0, -0.98],
            n_smooth: 2,
            cfl_max: 0.35,
            cap_factor: 0.65,
            wall_bc: VofWallBc::Hysing,
            p_tol: 1e-11,
            u_tol: 1e-10,
            sub_sample: 8,
            use_tvd_momentum: true,
        }
    }

    /// Hysing et al. (2009) rising-bubble Case 2 (`ρ₁/ρ₂ = 1000/1`, `μ₁/μ₂ = 10/0.1`, `σ = 1.96`,
    /// `g = [0, -0.98]`, `Re = 35`, `Eo = 125`).
    pub fn hysing_case2(nx: usize, ny: usize) -> Self {
        Self {
            rho2: 1.0,
            mu2: 0.1,
            sigma: 1.96,
            ..Self::hysing_case1(nx, ny)
        }
    }
}

/// Summary metrics after a time step or advancement of [`TwoPhaseVofSolver`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoPhaseVofStepResult {
    /// Current simulation time [s].
    pub time: f64,
    /// Last step size taken [s].
    pub dt: f64,
    /// Total number of steps taken.
    pub n_steps: usize,
    /// Bubble area `A_b = ∫(1 − α) dV` [m²].
    pub bubble_area: f64,
    /// Bubble centroid `[x_c, y_c]` [m].
    pub bubble_centroid: [f64; 2],
    /// Vertical bubble centroid `y_c` [m] (alias of `bubble_centroid[1]`).
    pub y_c: f64,
    /// Mean bubble vertical rise velocity `v_c` [m/s].
    pub rise_velocity: f64,
    /// Mean bubble vertical rise velocity `v_c` [m/s] (alias of `rise_velocity`).
    pub v_c: f64,
    /// Circularity `c = 2 √(π A_b) / P_b` [-] from the marching-squares `α = 0.5` contour.
    pub circularity: f64,
    /// Relative bubble area/mass error `|A_b(t) − A_b(0)| / max(A_b(0), ε)` [-].
    pub mass_error_rel: f64,
    /// Minimum cell volume fraction `α` [-].
    pub alpha_min: f64,
    /// Maximum cell volume fraction `α` [-].
    pub alpha_max: f64,
    /// Maximum face velocity magnitude `max(|u|, |v|)` [m/s].
    pub max_speed: f64,
    /// Maximum cell velocity divergence `|∇·u|` [1/s].
    pub max_divergence: f64,
}

/// Structured 2D LDU topology for a rectangular `mx × my` grid (column-major `i * my + j`).
struct GridLdu {
    _mx: usize,
    my: usize,
    owner: Vec<usize>,
    neighbour: Vec<usize>,
    /// Face index of horizontal step `(i, j) -> (i+1, j)` (`i < mx - 1`).
    x_face: Vec<usize>,
    /// Face index of vertical step `(i, j) -> (i, j+1)` (`j < my - 1`).
    y_face: Vec<usize>,
    matrix: LduMatrix,
}

impl GridLdu {
    fn new(mx: usize, my: usize) -> Self {
        let n = mx * my;
        let mut owner = Vec::with_capacity(2 * n);
        let mut neighbour = Vec::with_capacity(2 * n);
        let mut x_face = vec![0usize; mx.saturating_sub(1) * my];
        let mut y_face = vec![0usize; mx * my.saturating_sub(1)];
        // Emit faces in strictly ascending `(owner, neighbour)` order required by DIC preconditioner.
        for i in 0..mx {
            for j in 0..my {
                let p = i * my + j;
                if j + 1 < my {
                    let f = owner.len();
                    owner.push(p);
                    neighbour.push(p + 1);
                    y_face[i * (my - 1) + j] = f;
                }
                if i + 1 < mx {
                    let f = owner.len();
                    owner.push(p);
                    neighbour.push(p + my);
                    x_face[i * my + j] = f;
                }
            }
        }
        let nf = owner.len();
        Self { _mx: mx, my, owner, neighbour, x_face, y_face, matrix: LduMatrix::zeros(n, nf) }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        i * self.my + j
    }

    #[inline]
    fn add_x_pair(&mut self, i: usize, j: usize, coeff: f64) {
        let p = self.idx(i, j);
        let n = self.idx(i + 1, j);
        let f = self.x_face[i * self.my + j];
        self.matrix.diag[p] += coeff;
        self.matrix.diag[n] += coeff;
        self.matrix.upper[f] -= coeff;
        self.matrix.lower[f] -= coeff;
    }

    #[inline]
    fn add_y_pair(&mut self, i: usize, j: usize, coeff: f64) {
        let p = self.idx(i, j);
        let n = self.idx(i, j + 1);
        let f = self.y_face[i * (self.my - 1) + j];
        self.matrix.diag[p] += coeff;
        self.matrix.diag[n] += coeff;
        self.matrix.upper[f] -= coeff;
        self.matrix.lower[f] -= coeff;
    }
}

/// 2D sharp-interface two-phase incompressible VOF solver on a structured Cartesian MAC grid.
pub struct TwoPhaseVofSolver {
    cfg: TwoPhaseVofConfig,
    dx: f64,
    dy: f64,
    /// Cell-centred fluid-1 volume fraction `α`, length `nx * ny`, layout `i * ny + j`.
    alpha: Vec<f64>,
    /// Cell-centred mixture density `ρ(α)` [kg/m³].
    rho: Vec<f64>,
    /// Cell-centred mixture viscosity `μ(α)` [Pa·s].
    mu: Vec<f64>,
    /// Cell-centred pressure `p` [Pa].
    p: Vec<f64>,
    /// Cell-centred CSF curvature `κ` [1/m].
    kappa: Vec<f64>,
    /// Cell-centred smoothed `|∇α_s|` [1/m] for active-interface curvature weighting.
    grad_alpha_s_mag: Vec<f64>,
    /// Optional prescribed cell-centred curvature for exact-curvature verification tests.
    kappa_override: Option<Vec<f64>>,
    /// Staggered x-velocity at vertical faces `(i, j)`, layout `i * ny + j`, size `(nx + 1) * ny`.
    u: Vec<f64>,
    /// Staggered y-velocity at horizontal faces `(i, j)`, layout `i * (ny + 1) + j`, size `nx * (ny + 1)`.
    v: Vec<f64>,
    /// Initial bubble area `A_b(0)` [m²].
    area0: f64,
    time: f64,
    n_steps: usize,
    // Pre-built sparse topologies & solvers (Pcg for momentum avoids thrashing DirectLu's cache).
    p_grid: GridLdu,
    u_grid: GridLdu,
    v_grid: GridLdu,
    p_solver: Box<dyn LinearSolver>,
    u_solver: Pcg,
    // Reusable scratch buffers.
    alpha_s: Vec<f64>,
    alpha_s_tmp: Vec<f64>,
    mu_vtx: Vec<f64>,
    dudy_vtx: Vec<f64>,
    dvdx_vtx: Vec<f64>,
    rhs_u: Vec<f64>,
    rhs_v: Vec<f64>,
    rhs_p: Vec<f64>,
    u_star: Vec<f64>,
    v_star: Vec<f64>,
    dp: Vec<f64>,
}

#[inline]
fn van_leer(r: f64) -> f64 {
    if r <= 0.0 { 0.0 } else { (r + r.abs()) / (1.0 + r) }
}

/// Ubbink & Issa (1999) CICSAM face volume fraction blending HYPER-C and UQ by interface angle.
#[inline]
fn cicsam_face(ac: f64, ad: f64, au: f64, co: f64, cos_theta: f64) -> f64 {
    let denom = ad - au;
    if denom.abs() <= 1e-12 {
        return ac;
    }
    let ac_t = (ac - au) / denom;
    if ac_t <= 0.0 || ac_t >= 1.0 {
        return ac;
    }
    let co_s = co.max(1e-12);
    let hc = (ac_t / co_s).min(1.0);
    let uq = ((8.0 * co_s * ac_t + (1.0 - co_s) * (6.0 * ac_t + 3.0)) / 8.0).min(hc);
    let cos2 = 2.0 * cos_theta * cos_theta - 1.0;
    let gam = (0.5 * (cos2 + 1.0)).clamp(0.0, 1.0);
    let af_t = gam * hc + (1.0 - gam) * uq;
    au + af_t * denom
}

impl TwoPhaseVofSolver {
    /// Creates a solver initialized to pure fluid 1 (`α = 1`) at rest.
    pub fn new(cfg: TwoPhaseVofConfig) -> Result<Self, String> {
        if cfg.nx < 4 || cfg.ny < 4 {
            return Err("vof_two_phase: require nx >= 4 and ny >= 4".into());
        }
        if !(cfg.lx > 0.0 && cfg.ly > 0.0) {
            return Err("vof_two_phase: domain lengths must be positive".into());
        }
        if !(cfg.rho1 > 0.0 && cfg.rho2 > 0.0 && cfg.mu1 > 0.0 && cfg.mu2 > 0.0) {
            return Err("vof_two_phase: densities and viscosities must be positive".into());
        }
        if !(cfg.sigma >= 0.0) {
            return Err("vof_two_phase: surface tension must be non-negative".into());
        }
        if !(cfg.cfl_max > 0.0 && cfg.cap_factor > 0.0) {
            return Err("vof_two_phase: CFL and capillary time-step factors must be positive".into());
        }
        let (nx, ny) = (cfg.nx, cfg.ny);
        let nc = nx * ny;
        let nu = (nx - 1) * ny;
        let nv = nx * (ny - 1);
        let p_solver: Box<dyn LinearSolver> =
            if nc <= AUTO_DIRECT_MAX_CELLS_2D { Box::new(DirectLu) } else { Box::new(AmgCg::default()) };
        let mut s = Self {
            dx: cfg.lx / nx as f64,
            dy: cfg.ly / ny as f64,
            alpha: vec![1.0; nc],
            rho: vec![cfg.rho1; nc],
            mu: vec![cfg.mu1; nc],
            p: vec![0.0; nc],
            kappa: vec![0.0; nc],
            grad_alpha_s_mag: vec![0.0; nc],
            kappa_override: None,
            u: vec![0.0; (nx + 1) * ny],
            v: vec![0.0; nx * (ny + 1)],
            area0: 0.0,
            time: 0.0,
            n_steps: 0,
            p_grid: GridLdu::new(nx, ny),
            u_grid: GridLdu::new(nx - 1, ny),
            v_grid: GridLdu::new(nx, ny - 1),
            p_solver,
            u_solver: Pcg,
            alpha_s: vec![1.0; nc],
            alpha_s_tmp: vec![1.0; nc],
            mu_vtx: vec![cfg.mu1; (nx + 1) * (ny + 1)],
            dudy_vtx: vec![0.0; (nx + 1) * (ny + 1)],
            dvdx_vtx: vec![0.0; (nx + 1) * (ny + 1)],
            rhs_u: vec![0.0; nu],
            rhs_v: vec![0.0; nv],
            rhs_p: vec![0.0; nc],
            u_star: vec![0.0; (nx + 1) * ny],
            v_star: vec![0.0; nx * (ny + 1)],
            dp: vec![0.0; nc],
            cfg,
        };
        s.update_properties_and_curvature();
        Ok(s)
    }

    #[inline]
    fn c_idx(&self, i: usize, j: usize) -> usize {
        i * self.cfg.ny + j
    }

    #[inline]
    fn u_idx(&self, i: usize, j: usize) -> usize {
        i * self.cfg.ny + j
    }

    #[inline]
    fn v_idx(&self, i: usize, j: usize) -> usize {
        i * (self.cfg.ny + 1) + j
    }

    #[inline]
    fn vtx_idx(&self, i: usize, j: usize) -> usize {
        i * (self.cfg.ny + 1) + j
    }

    #[inline]
    fn alpha_clamped(&self, i: isize, j: isize) -> f64 {
        let ii = i.clamp(0, self.cfg.nx as isize - 1) as usize;
        let jj = j.clamp(0, self.cfg.ny as isize - 1) as usize;
        self.alpha[self.c_idx(ii, jj)]
    }

    #[inline]
    fn alpha_s_clamped(&self, i: isize, j: isize) -> f64 {
        let ii = i.clamp(0, self.cfg.nx as isize - 1) as usize;
        let jj = j.clamp(0, self.cfg.ny as isize - 1) as usize;
        self.alpha_s[self.c_idx(ii, jj)]
    }

    #[inline]
    fn inv_mu_clamped(&self, i: isize, j: isize) -> f64 {
        let ii = i.clamp(0, self.cfg.nx as isize - 1) as usize;
        let jj = j.clamp(0, self.cfg.ny as isize - 1) as usize;
        1.0 / self.mu[self.c_idx(ii, jj)].max(1e-30)
    }

    #[inline]
    fn no_slip_x_walls(&self) -> bool {
        matches!(self.cfg.wall_bc, VofWallBc::NoSlip)
    }

    #[inline]
    fn no_slip_y_walls(&self) -> bool {
        matches!(self.cfg.wall_bc, VofWallBc::Hysing | VofWallBc::NoSlip)
    }

    /// Initializes a circular fluid-2 bubble (`α = 0` inside, `α = 1` outside) using
    /// `sub_sample × sub_sample` sub-cell integration and builds the hydrostatic initial pressure.
    pub fn init_circle(&mut self, cx: f64, cy: f64, radius: f64) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let sub = self.cfg.sub_sample.max(1);
        let inv_sub = 1.0 / sub as f64;
        let r2 = radius * radius;
        for i in 0..nx {
            let x0 = i as f64 * self.dx;
            for j in 0..ny {
                let y0 = j as f64 * self.dy;
                let mut outside = 0usize;
                for si in 0..sub {
                    let xs = x0 + (si as f64 + 0.5) * inv_sub * self.dx;
                    let dx = xs - cx;
                    for sj in 0..sub {
                        let ys = y0 + (sj as f64 + 0.5) * inv_sub * self.dy;
                        let dy = ys - cy;
                        if dx * dx + dy * dy >= r2 {
                            outside += 1;
                        }
                    }
                }
                self.alpha[i * ny + j] = outside as f64 / (sub * sub) as f64;
            }
        }
        self.reset_state_after_init();
    }

    /// Initializes `α(x, y) ∈ [0, 1]` from a user closure evaluated at cell centres.
    pub fn init_alpha_fn(&mut self, f: impl Fn(f64, f64) -> f64) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        for i in 0..nx {
            let x = (i as f64 + 0.5) * self.dx;
            for j in 0..ny {
                let y = (j as f64 + 0.5) * self.dy;
                self.alpha[i * ny + j] = f(x, y).clamp(0.0, 1.0);
            }
        }
        self.reset_state_after_init();
    }

    /// Overrides the curvature field `κ` [1/m] (e.g. uniform `-1/R` for exact Young–Laplace tests).
    pub fn set_curvature_override(&mut self, kappa: Option<Vec<f64>>) -> Result<(), String> {
        if let Some(ref k) = kappa
            && k.len() != self.cfg.nx * self.cfg.ny
        {
            return Err("vof_two_phase: curvature override length does not match cell count".into());
        }
        self.kappa_override = kappa;
        self.update_properties_and_curvature();
        Ok(())
    }

    /// Initializes pressure hydrostatically (`∂p/∂y = ρ g_y`) from the top boundary downward.
    pub fn init_hydrostatic_pressure(&mut self) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let gy = self.cfg.g[1];
        for i in 0..nx {
            self.p[i * ny + (ny - 1)] = 0.0;
            for j in (0..ny - 1).rev() {
                let rf = 0.5 * (self.rho[i * ny + j] + self.rho[i * ny + (j + 1)]);
                self.p[i * ny + j] = self.p[i * ny + (j + 1)] - gy * rf * self.dy;
            }
        }
    }

    fn reset_state_after_init(&mut self) {
        self.u.fill(0.0);
        self.v.fill(0.0);
        self.time = 0.0;
        self.n_steps = 0;
        self.update_properties_and_curvature();
        self.init_hydrostatic_pressure();
        self.area0 = self.bubble_area();
    }

    /// Updates `ρ`, `μ`, harmonic vertex `μ_v`, and CSF smoothed-alpha curvature `κ`.
    fn update_properties_and_curvature(&mut self) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        for c in 0..nx * ny {
            let a = self.alpha[c];
            self.rho[c] = a * self.cfg.rho1 + (1.0 - a) * self.cfg.rho2;
            self.mu[c] = a * self.cfg.mu1 + (1.0 - a) * self.cfg.mu2;
        }
        // Harmonic vertex viscosity for discontinuous viscosity ratios (μ₁/μ₂ = 10..1000).
        for i in 0..=nx {
            let ii = i as isize;
            for j in 0..=ny {
                let jj = j as isize;
                let inv_sum = self.inv_mu_clamped(ii - 1, jj - 1)
                    + self.inv_mu_clamped(ii, jj - 1)
                    + self.inv_mu_clamped(ii - 1, jj)
                    + self.inv_mu_clamped(ii, jj);
                self.mu_vtx[i * (ny + 1) + j] = 4.0 / inv_sum.max(1e-30);
            }
        }
        if let Some(ref k_ov) = self.kappa_override {
            self.kappa.copy_from_slice(k_ov);
            self.grad_alpha_s_mag.fill(1.0);
            return;
        }
        // Isotropic 9-point Laplacian smoothing (Lafaurie et al. 1994): [1,2,1; 2,4,2; 1,2,1] / 16.
        self.alpha_s.copy_from_slice(&self.alpha);
        for _ in 0..self.cfg.n_smooth {
            for i in 0..nx {
                let ii = i as isize;
                for j in 0..ny {
                    let jj = j as isize;
                    let s = 4.0 * self.alpha_s_clamped(ii, jj)
                        + 2.0
                            * (self.alpha_s_clamped(ii - 1, jj)
                                + self.alpha_s_clamped(ii + 1, jj)
                                + self.alpha_s_clamped(ii, jj - 1)
                                + self.alpha_s_clamped(ii, jj + 1))
                        + (self.alpha_s_clamped(ii - 1, jj - 1)
                            + self.alpha_s_clamped(ii + 1, jj - 1)
                            + self.alpha_s_clamped(ii - 1, jj + 1)
                            + self.alpha_s_clamped(ii + 1, jj + 1));
                    self.alpha_s_tmp[i * ny + j] = s / 16.0;
                }
            }
            std::mem::swap(&mut self.alpha_s, &mut self.alpha_s_tmp);
        }
        // Unit normals at vertices (Brackbill et al. 1992).
        let eps = 1e-8 / self.dx.min(self.dy);
        let mut nx_v = vec![0.0; (nx + 1) * (ny + 1)];
        let mut ny_v = vec![0.0; (nx + 1) * (ny + 1)];
        for i in 0..=nx {
            let ii = i as isize;
            for j in 0..=ny {
                let jj = j as isize;
                let a00 = self.alpha_s_clamped(ii - 1, jj - 1);
                let a10 = self.alpha_s_clamped(ii, jj - 1);
                let a01 = self.alpha_s_clamped(ii - 1, jj);
                let a11 = self.alpha_s_clamped(ii, jj);
                let gx = ((a11 + a10) - (a01 + a00)) / (2.0 * self.dx);
                let gy = ((a11 + a01) - (a10 + a00)) / (2.0 * self.dy);
                let gm = (gx * gx + gy * gy).sqrt();
                if gm > eps {
                    let k = self.vtx_idx(i, j);
                    nx_v[k] = gx / gm;
                    ny_v[k] = gy / gm;
                }
            }
        }
        // Divergence of vertex normals -> cell curvature κ = -∇·n̂.
        for i in 0..nx {
            let ii = i as isize;
            for j in 0..ny {
                let jj = j as isize;
                let k00 = self.vtx_idx(i, j);
                let k10 = self.vtx_idx(i + 1, j);
                let k01 = self.vtx_idx(i, j + 1);
                let k11 = self.vtx_idx(i + 1, j + 1);
                let div_n = ((nx_v[k11] + nx_v[k10]) - (nx_v[k01] + nx_v[k00])) / (2.0 * self.dx)
                    + ((ny_v[k11] + ny_v[k01]) - (ny_v[k10] + ny_v[k00])) / (2.0 * self.dy);
                let c = self.c_idx(i, j);
                self.kappa[c] = -div_n;
                let gcx = (self.alpha_s_clamped(ii + 1, jj) - self.alpha_s_clamped(ii - 1, jj)) / (2.0 * self.dx);
                let gcy = (self.alpha_s_clamped(ii, jj + 1) - self.alpha_s_clamped(ii, jj - 1)) / (2.0 * self.dy);
                self.grad_alpha_s_mag[c] = (gcx * gcx + gcy * gcy).sqrt();
            }
        }
    }

    #[inline]
    fn face_kappa(&self, c0: usize, c1: usize, eps: f64) -> f64 {
        if self.kappa_override.is_some() {
            return 0.5 * (self.kappa[c0] + self.kappa[c1]);
        }
        let w0 = if self.grad_alpha_s_mag[c0] > eps { 1.0 } else { 0.0 };
        let w1 = if self.grad_alpha_s_mag[c1] > eps { 1.0 } else { 0.0 };
        let ws = w0 + w1;
        if ws > 0.0 { (w0 * self.kappa[c0] + w1 * self.kappa[c1]) / ws } else { 0.0 }
    }

    /// Brackbill capillary time-step limit combined with the current convective CFL limit.
    pub fn recommended_dt(&self) -> f64 {
        let h = self.dx.min(self.dy);
        let dt_cap = if self.cfg.sigma > 0.0 {
            self.cfg.cap_factor
                * ((self.cfg.rho1 + self.cfg.rho2) * h.powi(3) / (4.0 * std::f64::consts::PI * self.cfg.sigma)).sqrt()
        } else {
            f64::INFINITY
        };
        let umax = self.u.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        let vmax = self.v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        let dt_cfl = if umax > 1e-12 || vmax > 1e-12 {
            self.cfg.cfl_max / (umax / self.dx + vmax / self.dy)
        } else {
            f64::INFINITY
        };
        dt_cap.min(dt_cfl).min(0.05)
    }

    /// Bounded compressive CICSAM advection with Zalesak (1979) FCT limiting and subcycling.
    fn advect_alpha(&mut self, dt: f64) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let vol = self.dx * self.dy;
        let mut cfl_max = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                let fout = (self.u[self.u_idx(i + 1, j)] * self.dy).max(0.0)
                    + (-self.u[self.u_idx(i, j)] * self.dy).max(0.0)
                    + (self.v[self.v_idx(i, j + 1)] * self.dx).max(0.0)
                    + (-self.v[self.v_idx(i, j)] * self.dx).max(0.0);
                cfl_max = cfl_max.max(fout * dt / vol);
            }
        }
        let n_sub = ((cfl_max / 0.25).ceil() as usize).max(1);
        let dts = dt / n_sub as f64;
        let nc = nx * ny;
        let mut nx_c = vec![0.0; nc];
        let mut ny_c = vec![0.0; nc];
        let mut fx_lo = vec![0.0; (nx + 1) * ny];
        let mut fx_hi = vec![0.0; (nx + 1) * ny];
        let mut fy_lo = vec![0.0; nx * (ny + 1)];
        let mut fy_hi = vec![0.0; nx * (ny + 1)];
        let mut a_lo = vec![0.0; nc];
        let mut r_plus = vec![0.0; nc];
        let mut r_minus = vec![0.0; nc];
        for _ in 0..n_sub {
            for i in 0..nx {
                let ii = i as isize;
                for j in 0..ny {
                    let jj = j as isize;
                    let gx = (self.alpha_clamped(ii + 1, jj) - self.alpha_clamped(ii - 1, jj)) / (2.0 * self.dx);
                    let gy = (self.alpha_clamped(ii, jj + 1) - self.alpha_clamped(ii, jj - 1)) / (2.0 * self.dy);
                    let gm = (gx * gx + gy * gy).sqrt();
                    let c = self.c_idx(i, j);
                    if gm > 1e-12 {
                        nx_c[c] = gx / gm;
                        ny_c[c] = gy / gm;
                    } else {
                        nx_c[c] = 0.0;
                        ny_c[c] = 0.0;
                    }
                }
            }
            fx_lo.fill(0.0);
            fx_hi.fill(0.0);
            for i in 1..nx {
                for j in 0..ny {
                    let uf = self.u[self.u_idx(i, j)];
                    let fl = uf * self.dy;
                    let (ci, di, ui) = if uf >= 0.0 {
                        (i - 1, i, i.saturating_sub(2))
                    } else {
                        (i, i - 1, (i + 1).min(nx - 1))
                    };
                    let ac = self.alpha[self.c_idx(ci, j)];
                    let ad = self.alpha[self.c_idx(di, j)];
                    let au = self.alpha[self.c_idx(ui, j)];
                    let cth = nx_c[self.c_idx(ci, j)].abs();
                    let co = uf.abs() * dts / self.dx;
                    let k = self.u_idx(i, j);
                    fx_lo[k] = fl * ac;
                    fx_hi[k] = fl * cicsam_face(ac, ad, au, co, cth);
                }
            }
            fy_lo.fill(0.0);
            fy_hi.fill(0.0);
            for i in 0..nx {
                for j in 1..ny {
                    let vf = self.v[self.v_idx(i, j)];
                    let fl = vf * self.dx;
                    let (cj, dj, uj) = if vf >= 0.0 {
                        (j - 1, j, j.saturating_sub(2))
                    } else {
                        (j, j - 1, (j + 1).min(ny - 1))
                    };
                    let ac = self.alpha[self.c_idx(i, cj)];
                    let ad = self.alpha[self.c_idx(i, dj)];
                    let au = self.alpha[self.c_idx(i, uj)];
                    let cth = ny_c[self.c_idx(i, cj)].abs();
                    let co = vf.abs() * dts / self.dy;
                    let k = self.v_idx(i, j);
                    fy_lo[k] = fl * ac;
                    fy_hi[k] = fl * cicsam_face(ac, ad, au, co, cth);
                }
            }
            // Low-order upwind update (strictly inside [0, 1] since CFL <= 0.25).
            for i in 0..nx {
                for j in 0..ny {
                    let c = self.c_idx(i, j);
                    let df = (fx_lo[self.u_idx(i + 1, j)] - fx_lo[self.u_idx(i, j)])
                        + (fy_lo[self.v_idx(i, j + 1)] - fy_lo[self.v_idx(i, j)]);
                    a_lo[c] = self.alpha[c] - (dts / vol) * df;
                }
            }
            // Zalesak FCT anti-diffusive fluxes.
            for k in 0..fx_hi.len() {
                fx_hi[k] -= fx_lo[k];
            }
            for k in 0..fy_hi.len() {
                fy_hi[k] -= fy_lo[k];
            }
            for i in 0..nx {
                for j in 0..ny {
                    let c = self.c_idx(i, j);
                    let ax_r = fx_hi[self.u_idx(i + 1, j)];
                    let ax_l = fx_hi[self.u_idx(i, j)];
                    let ay_t = fy_hi[self.v_idx(i, j + 1)];
                    let ay_b = fy_hi[self.v_idx(i, j)];
                    let p_plus = (-ax_r).max(0.0) + ax_l.max(0.0) + (-ay_t).max(0.0) + ay_b.max(0.0);
                    let p_minus = ax_r.max(0.0) + (-ax_l).max(0.0) + ay_t.max(0.0) + (-ay_b).max(0.0);
                    let q_plus = (1.0 - a_lo[c]).max(0.0) * vol / dts;
                    let q_minus = a_lo[c].max(0.0) * vol / dts;
                    r_plus[c] = if p_plus > 1e-30 { (q_plus / p_plus).min(1.0) } else { 0.0 };
                    r_minus[c] = if p_minus > 1e-30 { (q_minus / p_minus).min(1.0) } else { 0.0 };
                }
            }
            for i in 1..nx {
                for j in 0..ny {
                    let k = self.u_idx(i, j);
                    let ax = fx_hi[k];
                    let c_l = self.c_idx(i - 1, j);
                    let c_r = self.c_idx(i, j);
                    let lam = if ax >= 0.0 { r_minus[c_l].min(r_plus[c_r]) } else { r_plus[c_l].min(r_minus[c_r]) };
                    fx_hi[k] = lam * ax;
                }
            }
            for i in 0..nx {
                for j in 1..ny {
                    let k = self.v_idx(i, j);
                    let ay = fy_hi[k];
                    let c_b = self.c_idx(i, j - 1);
                    let c_t = self.c_idx(i, j);
                    let lam = if ay >= 0.0 { r_minus[c_b].min(r_plus[c_t]) } else { r_plus[c_b].min(r_minus[c_t]) };
                    fy_hi[k] = lam * ay;
                }
            }
            for i in 0..nx {
                for j in 0..ny {
                    let c = self.c_idx(i, j);
                    let df = (fx_hi[self.u_idx(i + 1, j)] - fx_hi[self.u_idx(i, j)])
                        + (fy_hi[self.v_idx(i, j + 1)] - fy_hi[self.v_idx(i, j)]);
                    self.alpha[c] = a_lo[c] - (dts / vol) * df;
                }
            }
        }
    }

    #[inline]
    fn conv_1d_deriv(&self, qm2: f64, qm1: f64, qc: f64, qp1: f64, qp2: f64, vel: f64, h: f64) -> f64 {
        if !self.cfg.use_tvd_momentum {
            return if vel >= 0.0 { vel * (qc - qm1) / h } else { vel * (qp1 - qc) / h };
        }
        // Conservative van Leer MUSCL reconstruction on staggered velocity faces.
        let r_r = {
            let d = qp1 - qc;
            if d.abs() < 1e-30 { 0.0 } else { (qc - qm1) / d }
        };
        let r_l = {
            let d = qc - qm1;
            if d.abs() < 1e-30 { 0.0 } else { (qm1 - qm2) / d }
        };
        if vel >= 0.0 {
            let qr = qc + 0.5 * van_leer(r_r) * (qp1 - qc);
            let ql = qm1 + 0.5 * van_leer(r_l) * (qc - qm1);
            vel * (qr - ql) / h
        } else {
            let r_rp = {
                let d = qp1 - qc;
                if d.abs() < 1e-30 { 0.0 } else { (qp2 - qp1) / d }
            };
            let qr = qp1 - 0.5 * van_leer(r_rp) * (qp1 - qc);
            let ql = qc - 0.5 * van_leer(r_r) * (qp1 - qc);
            vel * (qr - ql) / h
        }
    }

    /// Advances the solver by one time step `dt` [s] (with internal VOF subcycling at `CFL_α ≤ 0.25`).
    pub fn step(&mut self, dt: f64) -> Result<TwoPhaseVofStepResult, String> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err("vof_two_phase: dt must be positive and finite".into());
        }
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let (dx, dy) = (self.dx, self.dy);
        let dx2 = dx * dx;
        let dy2 = dy * dy;
        let eps_k = 1e-8 / dx.min(dy);
        let no_slip_x = self.no_slip_x_walls();
        let no_slip_y = self.no_slip_y_walls();

        // 1. Advect volume fraction using the current divergence-free velocity field.
        self.advect_alpha(dt);
        self.update_properties_and_curvature();

        // 2. Precompute velocity cross-derivatives at vertices `(nx + 1) × (ny + 1)`.
        for i in 0..=nx {
            for j in 0..=ny {
                let k = self.vtx_idx(i, j);
                self.dudy_vtx[k] = if j == 0 {
                    if no_slip_y { 2.0 * self.u[self.u_idx(i, 0)] / dy } else { 0.0 }
                } else if j == ny {
                    if no_slip_y { -2.0 * self.u[self.u_idx(i, ny - 1)] / dy } else { 0.0 }
                } else {
                    (self.u[self.u_idx(i, j)] - self.u[self.u_idx(i, j - 1)]) / dy
                };
                self.dvdx_vtx[k] = if i == 0 {
                    if no_slip_x { 2.0 * self.v[self.v_idx(0, j)] / dx } else { 0.0 }
                } else if i == nx {
                    if no_slip_x { -2.0 * self.v[self.v_idx(nx - 1, j)] / dx } else { 0.0 }
                } else {
                    (self.v[self.v_idx(i, j)] - self.v[self.v_idx(i - 1, j)]) / dx
                };
            }
        }

        // 3. Implicit diagonal viscous momentum predictor for u* (interior vertical faces i = 1..nx).
        let u_ctrl = SolverControl { tol: self.cfg.u_tol, rel_tol: 0.0, max_iter: 400 };
        self.u_grid.matrix.clear();
        self.u_star.copy_from_slice(&self.u);
        let mut u_sol = vec![0.0; (nx - 1) * ny];
        for i in 1..nx {
            for j in 0..ny {
                let c_l = self.c_idx(i - 1, j);
                let c_r = self.c_idx(i, j);
                let rf = 0.5 * (self.rho[c_l] + self.rho[c_r]);
                let kf = self.face_kappa(c_l, c_r, eps_k);
                let fs = self.cfg.sigma * kf * (self.alpha[c_r] - self.alpha[c_l]) / dx;
                let gp = (self.p[c_r] - self.p[c_l]) / dx;
                let fg = rf * self.cfg.g[0];
                let cross = (self.mu_vtx[self.vtx_idx(i, j + 1)] * self.dvdx_vtx[self.vtx_idx(i, j + 1)]
                    - self.mu_vtx[self.vtx_idx(i, j)] * self.dvdx_vtx[self.vtx_idx(i, j)])
                    / dy;
                // Convective term (u du/dx + v du/dy).
                let uc = self.u[self.u_idx(i, j)];
                let vc = 0.25
                    * (self.v[self.v_idx(i - 1, j)]
                        + self.v[self.v_idx(i, j)]
                        + self.v[self.v_idx(i - 1, j + 1)]
                        + self.v[self.v_idx(i, j + 1)]);
                let um1 = self.u[self.u_idx(i - 1, j)];
                let up1 = self.u[self.u_idx(i + 1, j)];
                let um2 = if i >= 2 { self.u[self.u_idx(i - 2, j)] } else { -uc };
                let up2 = if i + 2 <= nx { self.u[self.u_idx(i + 2, j)] } else { -uc };
                let conv_x = self.conv_1d_deriv(um2, um1, uc, up1, up2, uc, dx);
                let b_sign = if no_slip_y { -1.0 } else { 1.0 };
                let vm1 = if j >= 1 { self.u[self.u_idx(i, j - 1)] } else { b_sign * uc };
                let vp1 = if j + 1 < ny { self.u[self.u_idx(i, j + 1)] } else { b_sign * uc };
                let vm2 = if j >= 2 { self.u[self.u_idx(i, j - 2)] } else { b_sign * self.u[self.u_idx(i, 0)] };
                let vp2 = if j + 2 < ny { self.u[self.u_idx(i, j + 2)] } else { b_sign * self.u[self.u_idx(i, ny - 1)] };
                let conv_y = self.conv_1d_deriv(vm2, vm1, uc, vp1, vp2, vc, dy);

                let row = self.u_grid.idx(i - 1, j);
                u_sol[row] = uc;
                self.rhs_u[row] = rf * (uc / dt - (conv_x + conv_y)) + cross + fs + fg - gp;
                self.u_grid.matrix.diag[row] += rf / dt;
                // x normal stress 2 μ ∂u/∂x
                let ce = 2.0 * self.mu[c_r] / dx2;
                let cw = 2.0 * self.mu[c_l] / dx2;
                if i + 1 < nx {
                    self.u_grid.add_x_pair(i - 1, j, ce);
                } else {
                    self.u_grid.matrix.diag[row] += ce;
                }
                if i == 1 {
                    self.u_grid.matrix.diag[row] += cw;
                }
                // y shear stress μ_v ∂u/∂y
                if j + 1 < ny {
                    let cn = self.mu_vtx[self.vtx_idx(i, j + 1)] / dy2;
                    self.u_grid.add_y_pair(i - 1, j, cn);
                } else if no_slip_y {
                    self.u_grid.matrix.diag[row] += 2.0 * self.mu_vtx[self.vtx_idx(i, ny)] / dy2;
                }
                if j == 0 && no_slip_y {
                    self.u_grid.matrix.diag[row] += 2.0 * self.mu_vtx[self.vtx_idx(i, 0)] / dy2;
                }
            }
        }
        self.u_solver.solve(
            &self.u_grid.matrix,
            &self.u_grid.owner,
            &self.u_grid.neighbour,
            &self.rhs_u,
            &mut u_sol,
            &u_ctrl,
        );
        for i in 1..nx {
            for j in 0..ny {
                let k = i * ny + j;
                let row = (i - 1) * ny + j;
                self.u_star[k] = u_sol[row];
            }
        }

        // 4. Implicit diagonal viscous momentum predictor for v* (interior horizontal faces j = 1..ny).
        self.v_grid.matrix.clear();
        self.v_star.copy_from_slice(&self.v);
        let mut v_sol = vec![0.0; nx * (ny - 1)];
        for i in 0..nx {
            for j in 1..ny {
                let c_b = self.c_idx(i, j - 1);
                let c_t = self.c_idx(i, j);
                let rf = 0.5 * (self.rho[c_b] + self.rho[c_t]);
                let kf = self.face_kappa(c_b, c_t, eps_k);
                let fs = self.cfg.sigma * kf * (self.alpha[c_t] - self.alpha[c_b]) / dy;
                let gp = (self.p[c_t] - self.p[c_b]) / dy;
                let fg = rf * self.cfg.g[1];
                let tau_r = if i + 1 < nx || no_slip_x {
                    self.mu_vtx[self.vtx_idx(i + 1, j)] * self.dudy_vtx[self.vtx_idx(i + 1, j)]
                } else {
                    0.0
                };
                let tau_l = if i > 0 || no_slip_x {
                    self.mu_vtx[self.vtx_idx(i, j)] * self.dudy_vtx[self.vtx_idx(i, j)]
                } else {
                    0.0
                };
                let cross = (tau_r - tau_l) / dx;
                let vc = self.v[self.v_idx(i, j)];
                let uc = 0.25
                    * (self.u[self.u_idx(i, j - 1)]
                        + self.u[self.u_idx(i, j)]
                        + self.u[self.u_idx(i + 1, j - 1)]
                        + self.u[self.u_idx(i + 1, j)]);
                let s_sign = if no_slip_x { -1.0 } else { 1.0 };
                let vm1 = if i >= 1 { self.v[self.v_idx(i - 1, j)] } else { s_sign * vc };
                let vp1 = if i + 1 < nx { self.v[self.v_idx(i + 1, j)] } else { s_sign * vc };
                let vm2 = if i >= 2 { self.v[self.v_idx(i - 2, j)] } else { s_sign * self.v[self.v_idx(0, j)] };
                let vp2 = if i + 2 < nx { self.v[self.v_idx(i + 2, j)] } else { s_sign * self.v[self.v_idx(nx - 1, j)] };
                let conv_x = self.conv_1d_deriv(vm2, vm1, vc, vp1, vp2, uc, dx);
                let bm1 = self.v[self.v_idx(i, j - 1)];
                let bp1 = self.v[self.v_idx(i, j + 1)];
                let bm2 = if j >= 2 { self.v[self.v_idx(i, j - 2)] } else { -vc };
                let bp2 = if j + 2 <= ny { self.v[self.v_idx(i, j + 2)] } else { -vc };
                let conv_y = self.conv_1d_deriv(bm2, bm1, vc, bp1, bp2, vc, dy);

                let row = self.v_grid.idx(i, j - 1);
                v_sol[row] = vc;
                self.rhs_v[row] = rf * (vc / dt - (conv_x + conv_y)) + cross + fs + fg - gp;
                self.v_grid.matrix.diag[row] += rf / dt;
                // y normal stress 2 μ ∂v/∂y
                let cn = 2.0 * self.mu[c_t] / dy2;
                let cs = 2.0 * self.mu[c_b] / dy2;
                if j + 1 < ny {
                    self.v_grid.add_y_pair(i, j - 1, cn);
                } else {
                    self.v_grid.matrix.diag[row] += cn;
                }
                if j == 1 {
                    self.v_grid.matrix.diag[row] += cs;
                }
                // x shear stress μ_v ∂v/∂x
                if i + 1 < nx {
                    let ce = self.mu_vtx[self.vtx_idx(i + 1, j)] / dx2;
                    self.v_grid.add_x_pair(i, j - 1, ce);
                } else if no_slip_x {
                    self.v_grid.matrix.diag[row] += 2.0 * self.mu_vtx[self.vtx_idx(nx, j)] / dx2;
                }
                if i == 0 && no_slip_x {
                    self.v_grid.matrix.diag[row] += 2.0 * self.mu_vtx[self.vtx_idx(0, j)] / dx2;
                }
            }
        }
        self.u_solver.solve(
            &self.v_grid.matrix,
            &self.v_grid.owner,
            &self.v_grid.neighbour,
            &self.rhs_v,
            &mut v_sol,
            &u_ctrl,
        );
        for i in 0..nx {
            for j in 1..ny {
                let k = i * (ny + 1) + j;
                let row = i * (ny - 1) + (j - 1);
                self.v_star[k] = v_sol[row];
            }
        }

        // 5. Variable-density pressure-correction Poisson solve: div((1/ρ_f) grad(Δp)) = div(u*) / Δt.
        self.p_grid.matrix.clear();
        for i in 0..nx {
            for j in 0..ny {
                let c = self.c_idx(i, j);
                let div_u = (self.u_star[self.u_idx(i + 1, j)] - self.u_star[self.u_idx(i, j)]) / dx
                    + (self.v_star[self.v_idx(i, j + 1)] - self.v_star[self.v_idx(i, j)]) / dy;
                self.rhs_p[c] = -div_u / dt;
                if i + 1 < nx {
                    let rf = 0.5 * (self.rho[c] + self.rho[self.c_idx(i + 1, j)]);
                    self.p_grid.add_x_pair(i, j, 1.0 / (rf * dx2));
                }
                if j + 1 < ny {
                    let rf = 0.5 * (self.rho[c] + self.rho[self.c_idx(i, j + 1)]);
                    self.p_grid.add_y_pair(i, j, 1.0 / (rf * dy2));
                }
            }
        }
        // Pin reference pressure in top-right cell (dp = 0).
        let pin = nx * ny - 1;
        self.p_grid.matrix.diag[pin] *= 2.0;
        self.dp.fill(0.0);
        let p_ctrl = SolverControl { tol: self.cfg.p_tol, rel_tol: 0.0, max_iter: 2000 };
        self.p_solver.solve(
            &self.p_grid.matrix,
            &self.p_grid.owner,
            &self.p_grid.neighbour,
            &self.rhs_p,
            &mut self.dp,
            &p_ctrl,
        );

        // 6. Velocity and pressure projection.
        for i in 1..nx {
            for j in 0..ny {
                let c_l = (i - 1) * ny + j;
                let c_r = i * ny + j;
                let k = i * ny + j;
                let rf = 0.5 * (self.rho[c_l] + self.rho[c_r]);
                self.u[k] = self.u_star[k] - dt * (self.dp[c_r] - self.dp[c_l]) / (dx * rf);
            }
        }
        for i in 0..nx {
            for j in 1..ny {
                let c_b = i * ny + (j - 1);
                let c_t = i * ny + j;
                let k = i * (ny + 1) + j;
                let rf = 0.5 * (self.rho[c_b] + self.rho[c_t]);
                self.v[k] = self.v_star[k] - dt * (self.dp[c_t] - self.dp[c_b]) / (dy * rf);
            }
        }
        for c in 0..nx * ny {
            self.p[c] += self.dp[c];
        }
        if !self.p.iter().all(|v| v.is_finite()) || !self.alpha.iter().all(|v| v.is_finite()) {
            return Err("vof_two_phase: non-finite state encountered".into());
        }
        self.time += dt;
        self.n_steps += 1;
        Ok(self.diagnostics(dt))
    }

    /// Advances the simulation to `t_end` [s] using [`Self::recommended_dt`].
    pub fn advance_to(&mut self, t_end: f64) -> Result<TwoPhaseVofStepResult, String> {
        if !(t_end >= self.time && t_end.is_finite()) {
            return Err("vof_two_phase: t_end must be finite and >= current time".into());
        }
        let mut last = self.diagnostics(0.0);
        while self.time < t_end - 1e-12 {
            let h = self.recommended_dt().min(t_end - self.time);
            last = self.step(h)?;
        }
        Ok(last)
    }

    /// Solves the static balanced-force pressure field `∇·((1/ρ_f) ∇p) = ∇·((1/ρ_f)(f_σ + ρ_f g))`
    /// at zero velocity, returning `(p_min_out, max_residual_accel)` for Laplace/hydrostatic checks.
    pub fn solve_static_pressure(&mut self) -> f64 {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let (dx, dy) = (self.dx, self.dy);
        let eps_k = 1e-8 / dx.min(dy);
        self.update_properties_and_curvature();
        self.p_grid.matrix.clear();
        self.rhs_p.fill(0.0);
        for i in 0..nx {
            for j in 0..ny {
                let c0 = self.c_idx(i, j);
                if i + 1 < nx {
                    let c1 = self.c_idx(i + 1, j);
                    let rf = 0.5 * (self.rho[c0] + self.rho[c1]);
                    let invr = 1.0 / rf;
                    self.p_grid.add_x_pair(i, j, invr / (dx * dx));
                    let kf = self.face_kappa(c0, c1, eps_k);
                    let fs = self.cfg.sigma * kf * (self.alpha[c1] - self.alpha[c0]) / dx;
                    let rhs = invr * (fs + rf * self.cfg.g[0]) / dx;
                    self.rhs_p[c0] -= rhs;
                    self.rhs_p[c1] += rhs;
                }
                if j + 1 < ny {
                    let c1 = self.c_idx(i, j + 1);
                    let rf = 0.5 * (self.rho[c0] + self.rho[c1]);
                    let invr = 1.0 / rf;
                    self.p_grid.add_y_pair(i, j, invr / (dy * dy));
                    let kf = self.face_kappa(c0, c1, eps_k);
                    let fs = self.cfg.sigma * kf * (self.alpha[c1] - self.alpha[c0]) / dy;
                    let rhs = invr * (fs + rf * self.cfg.g[1]) / dy;
                    self.rhs_p[c0] -= rhs;
                    self.rhs_p[c1] += rhs;
                }
            }
        }
        let pin = nx * ny - 1;
        self.p_grid.matrix.diag[pin] *= 2.0;
        self.p.fill(0.0);
        let p_ctrl = SolverControl { tol: 1e-14, rel_tol: 0.0, max_iter: 4000 };
        self.p_solver.solve(
            &self.p_grid.matrix,
            &self.p_grid.owner,
            &self.p_grid.neighbour,
            &self.rhs_p,
            &mut self.p,
            &p_ctrl,
        );
        let mut max_res = 0.0_f64;
        for i in 1..nx {
            for j in 0..ny {
                let c0 = self.c_idx(i - 1, j);
                let c1 = self.c_idx(i, j);
                let rf = 0.5 * (self.rho[c0] + self.rho[c1]);
                let kf = self.face_kappa(c0, c1, eps_k);
                let fs = self.cfg.sigma * kf * (self.alpha[c1] - self.alpha[c0]) / dx;
                let acc = (fs + rf * self.cfg.g[0] - (self.p[c1] - self.p[c0]) / dx) / rf;
                max_res = max_res.max(acc.abs());
            }
        }
        for i in 0..nx {
            for j in 1..ny {
                let c0 = self.c_idx(i, j - 1);
                let c1 = self.c_idx(i, j);
                let rf = 0.5 * (self.rho[c0] + self.rho[c1]);
                let kf = self.face_kappa(c0, c1, eps_k);
                let fs = self.cfg.sigma * kf * (self.alpha[c1] - self.alpha[c0]) / dy;
                let acc = (fs + rf * self.cfg.g[1] - (self.p[c1] - self.p[c0]) / dy) / rf;
                max_res = max_res.max(acc.abs());
            }
        }
        max_res
    }

    fn bubble_area(&self) -> f64 {
        let vol = self.dx * self.dy;
        self.alpha.iter().map(|&a| (1.0 - a) * vol).sum()
    }

    /// Computes marching-squares perimeter of the `α = 0.5` bubble contour.
    fn contour_perimeter(&self) -> f64 {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let coords = [(0.0, 0.0), (self.dx, 0.0), (self.dx, self.dy), (0.0, self.dy)];
        let mut per = 0.0;
        for i in 0..nx - 1 {
            for j in 0..ny - 1 {
                let vals = [
                    self.alpha[self.c_idx(i, j)] - 0.5,
                    self.alpha[self.c_idx(i + 1, j)] - 0.5,
                    self.alpha[self.c_idx(i + 1, j + 1)] - 0.5,
                    self.alpha[self.c_idx(i, j + 1)] - 0.5,
                ];
                let mut pts = [(0.0_f64, 0.0_f64); 4];
                let mut n_pts = 0usize;
                for e in 0..4 {
                    let e1 = (e + 1) % 4;
                    let (v0, v1) = (vals[e], vals[e1]);
                    if (v0 < 0.0) != (v1 < 0.0) {
                        let t = -v0 / (v1 - v0);
                        pts[n_pts] = (
                            coords[e].0 + t * (coords[e1].0 - coords[e].0),
                            coords[e].1 + t * (coords[e1].1 - coords[e].1),
                        );
                        n_pts += 1;
                    }
                }
                if n_pts >= 2 {
                    per += (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                }
                if n_pts == 4 {
                    per += (pts[3].0 - pts[2].0).hypot(pts[3].1 - pts[2].1);
                }
            }
        }
        per
    }

    /// Computes benchmark diagnostics for the current solver state.
    pub fn diagnostics(&self, dt_last: f64) -> TwoPhaseVofStepResult {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let vol = self.dx * self.dy;
        let (mut area, mut sx, mut sy, mut sv) = (0.0, 0.0, 0.0, 0.0);
        let (mut a_min, mut a_max, mut max_div) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for i in 0..nx {
            let x = (i as f64 + 0.5) * self.dx;
            for j in 0..ny {
                let y = (j as f64 + 0.5) * self.dy;
                let c = self.c_idx(i, j);
                let a = self.alpha[c];
                a_min = a_min.min(a);
                a_max = a_max.max(a);
                let pb = (1.0 - a) * vol;
                area += pb;
                sx += pb * x;
                sy += pb * y;
                let vc = 0.5 * (self.v[self.v_idx(i, j)] + self.v[self.v_idx(i, j + 1)]);
                sv += pb * vc;
                let div = (self.u[self.u_idx(i + 1, j)] - self.u[self.u_idx(i, j)]) / self.dx
                    + (self.v[self.v_idx(i, j + 1)] - self.v[self.v_idx(i, j)]) / self.dy;
                max_div = max_div.max(div.abs());
            }
        }
        let inv_a = if area > 1e-30 { 1.0 / area } else { 0.0 };
        let (xc, yc, vc) = (sx * inv_a, sy * inv_a, sv * inv_a);
        let per = self.contour_perimeter();
        let circ = if per > 1e-12 && area > 0.0 { 2.0 * (std::f64::consts::PI * area).sqrt() / per } else { 0.0 };
        let max_speed = self
            .u
            .iter()
            .chain(&self.v)
            .fold(0.0_f64, |m, &val| m.max(val.abs()));
        let mass_error_rel = if self.area0 > 1e-30 { (area - self.area0).abs() / self.area0 } else { 0.0 };
        TwoPhaseVofStepResult {
            time: self.time,
            dt: dt_last,
            n_steps: self.n_steps,
            bubble_area: area,
            bubble_centroid: [xc, yc],
            y_c: yc,
            rise_velocity: vc,
            v_c: vc,
            circularity: circ,
            mass_error_rel,
            alpha_min: a_min,
            alpha_max: a_max,
            max_speed,
            max_divergence: max_div,
        }
    }

    /// Exports the matching structured 2D [`Mesh`] with `left`, `right`, `bottom`, `top` patches.
    pub fn to_mesh(&self) -> Result<Mesh, String> {
        let xs: Vec<f64> = (0..=self.cfg.nx).map(|i| i as f64 * self.dx).collect();
        let ys: Vec<f64> = (0..=self.cfg.ny).map(|j| j as f64 * self.dy).collect();
        let e = 1e-9 * self.dx.min(self.dy);
        let (lx, ly) = (self.cfg.lx, self.cfg.ly);
        structured_2d(&xs, &ys, 1.0, &|_, _| true).build(
            &move |c: V3, _n: V3| {
                if c[0] < e {
                    "left".into()
                } else if c[0] > lx - e {
                    "right".into()
                } else if c[1] < e {
                    "bottom".into()
                } else if c[1] > ly - e {
                    "top".into()
                } else {
                    "wall".into()
                }
            },
            &[],
        )
    }

    pub fn config(&self) -> &TwoPhaseVofConfig {
        &self.cfg
    }
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }
    pub fn rho(&self) -> &[f64] {
        &self.rho
    }
    pub fn mu(&self) -> &[f64] {
        &self.mu
    }
    pub fn pressure(&self) -> &[f64] {
        &self.p
    }
    pub fn curvature(&self) -> &[f64] {
        &self.kappa
    }
    pub fn u_face(&self) -> &[f64] {
        &self.u
    }
    pub fn v_face(&self) -> &[f64] {
        &self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_curvature_laplace_jump_and_hydrostatic_balance() {
        let r = 0.25;
        let mut cfg = TwoPhaseVofConfig::hysing_case1(32, 32);
        cfg.lx = 1.0;
        cfg.ly = 1.0;
        cfg.g = [0.0, 0.0];
        let mut s = TwoPhaseVofSolver::new(cfg).unwrap();
        s.init_circle(0.5, 0.5, r);
        s.set_curvature_override(Some(vec![-1.0 / r; 32 * 32])).unwrap();
        let res = s.solve_static_pressure();
        assert!(res < 1e-10, "parasitic residual accel = {res:e}");
        let (mut pin, mut pout, mut nin, mut nout) = (0.0, 0.0, 0usize, 0usize);
        for i in 0..32 {
            let x = (i as f64 + 0.5) / 32.0;
            for j in 0..32 {
                let y = (j as f64 + 0.5) / 32.0;
                let dist = (x - 0.5).hypot(y - 0.5);
                let p = s.pressure()[i * 32 + j];
                if dist < 0.15 {
                    pin += p;
                    nin += 1;
                } else if dist > 0.35 {
                    pout += p;
                    nout += 1;
                }
            }
        }
        let dp = pin / nin as f64 - pout / nout as f64;
        let exact = 24.5 / r;
        assert!((dp - exact).abs() / exact < 1e-10, "dp={dp} vs exact={exact}");

        // Hydrostatic stratified interface.
        let mut hcfg = TwoPhaseVofConfig::hysing_case1(16, 32);
        hcfg.lx = 1.0;
        hcfg.ly = 1.0;
        hcfg.sigma = 0.0;
        let mut hs = TwoPhaseVofSolver::new(hcfg).unwrap();
        hs.init_alpha_fn(|_, y| if y >= 0.5 { 1.0 } else { 0.0 });
        let hres = hs.solve_static_pressure();
        assert!(hres < 1e-10, "hydrostatic residual accel = {hres:e}");
    }
}
