//! 2D Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization solver
//! with exact coupled discrete adjoints, supporting both Mode C continuum MMA/GCMMA optimization
//! and Mode A/B implicit channel SDF evaluation via [`TopOptPhysics`].
//!
//! # Discretization
//!
//! Uses a Marker-and-Cell (MAC) staggered finite-volume grid `(nx, ny)` over `[0, Lx] × [0, Ly]`
//! (with out-of-plane channel depth `depth_m` [m]):
//! * Cell pressures `p_{i,j}`, temperatures `T_{i,j}`, and physical densities `\bar{\rho}_{i,j}`
//!   live at cell centers `((i + 0.5) Δx, (j + 0.5) Δy)`.
//! * Horizontal velocities `u_{i,j}` live on vertical faces `(i Δx, (j + 0.5) Δy)` (`0 <= i <= nx`).
//! * Vertical velocities `v_{i,j}` live on horizontal faces `((i + 0.5) Δx, j Δy)` (`0 <= j <= ny`).
//!
//! This layout guarantees exact inf-sup stability without checkerboard pressure modes, cell-wise
//! discrete divergence-free continuity `\nabla \cdot \mathbf{u} = 0`, and global mass and energy
//! conservation to machine precision.
//!
//! # References
//!
//! * T. Borrvall, J. Petersson, "Topology optimization of fluids in Stokes flow",
//!   *Int. J. Numer. Meth. Fluids* 41(1):77–107, 2003.
//! * J. Alexandersen, N. Aage, C. S. Andreasen, O. Sigmund, "Topology optimisation for natural
//!   convection problems", *Int. J. Numer. Meth. Fluids* 76(10):699–721, 2014.
//! * F. H. Harlow, J. E. Welch, "Numerical calculation of time-dependent viscous incompressible flow
//!   of fluid with free surface", *Phys. Fluids* 8(12):2182–2189, 1965.
//! * S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere, 1980 (§4.2.3).
//! * K. Svanberg, "The method of moving asymptotes—a new method for structural optimization",
//!   *Int. J. Numer. Meth. Eng.* 24(2):359–373, 1987.
//! * F. Wang, B. S. Lazarov, O. Sigmund, "On projection methods, convergence and robust
//!   formulations in topology optimization", *Struct. Multidisc. Optim.* 43(6):767–784, 2011.
//! * G. Kreisselmeier, R. Steinhauser, "Systematic control design by optimizing a vector
//!   performance index", *IFAC Symp. Computer Aided Design of Control Systems*, 1979.

use std::any::Any;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use faer::sparse::Triplet;
use faer::sparse::linalg::solvers::Lu;

use crate::fe::{ElemShape, Mesh};
use crate::geom::implicit::{Implicit3D, cubic_bspline_weights, eval_bspline_tensor_2d, smin_cubic};
use crate::pde::amg::{Amg, AmgOptions};
use crate::pde::krylov::{Preconditioner, SolverOptions, bicgstab, cg, gmres};
use crate::pde::precond::{Ilu, Jacobi};
use crate::pde::sparse::CsrMatrix;
use crate::topopt::driver::{LuCache, lu_solve_col, lu_solve_multi_cols};
use crate::topopt::mma::{
    BetaSchedule, ConeFilter, DensityFilter, HeavisideProjection, MaterialLaw, MmaConfig,
    MmaSolver, UnstructuredHelmholtzFilter,
};
use crate::topopt::{
    ConstraintMargin, EvalStageSpec, StageOutcome, TopOptPhysics, TopologySnapshot, VolumeField3D,
};

// =================================================================================================
// Boundary Conditions, Interpolation Laws & Problem Specification
// =================================================================================================

/// Momentum boundary condition on a domain boundary cell face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlowBoundaryBc {
    /// No-slip stationary solid wall (`u = 0`).
    Wall,
    /// Prescribed velocity inlet: `u_n` [m/s] inward normal speed (`> 0` enters domain),
    /// `u_t` [m/s] tangential velocity along `+y` (West/East) or `+x` (South/North).
    Inlet { u_n: f64, u_t: f64 },
    /// Prescribed static pressure outlet `p_out_pa` [Pa] with zero normal velocity gradient.
    /// `group` identifies distinct outlet branches for multi-outlet flow uniformity objectives.
    Outlet { p_out_pa: f64, group: usize },
    /// Free-slip / symmetry plane (`u_n = 0`, `du_t/dn = 0`).
    Symmetry,
}

/// Thermal boundary condition on a domain boundary cell face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermalBoundaryBc {
    /// Zero normal conductive heat flux (`dT/dn = 0`); advective outflow carries cell temperature.
    Adiabatic,
    /// Fixed boundary temperature `temp_k` [K] (Dirichlet, including inlet coolant temperature).
    FixedTemp { temp_k: f64 },
    /// Prescribed heat flux `q_in_w_m2` [W/m²] entering the domain (`> 0` heats the domain).
    HeatFlux { q_in_w_m2: f64 },
    /// External convective Robin boundary `-k dT/dn = h_w_m2k * (T - t_amb_k)` (series half-cell).
    Robin { h_w_m2k: f64, t_amb_k: f64 },
}

/// Thermal conductivity interpolation law mapping fluid density `\bar{\rho} \in [0, 1]`
/// (`\bar{\rho} = 1` fluid, `\bar{\rho} = 0` solid) to `(k, dk/d\bar{\rho})` [W/(m·K)].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermalConductivityLaw {
    /// Linear mixing `k_solid + \bar{\rho} (k_fluid - k_solid)`.
    Linear,
    /// Fluid-exponent SIMP `k_solid + \bar{\rho}^p (k_fluid - k_solid)`.
    SimpFluid { p: f64 },
    /// Solid-exponent SIMP `k_fluid + (1 - \bar{\rho})^p (k_solid - k_fluid)`.
    SimpSolid { p: f64 },
    /// Solid-penalized RAMP `k_fluid + ((1 - \bar{\rho}) / (1 + q \bar{\rho})) (k_solid - k_fluid)`.
    RampSolid { q: f64 },
    /// Fluid-RAMP `k_solid + (\bar{\rho} / (1 + q (1 - \bar{\rho}))) (k_fluid - k_solid)`.
    RampFluid { q: f64 },
}

impl ThermalConductivityLaw {
    /// Evaluates `(k, dk/d\bar{\rho})` [W/(m·K)] at physical density `rho_bar` in `[0, 1]`.
    #[inline]
    pub fn eval(self, rho_bar: f64, k_solid: f64, k_fluid: f64) -> (f64, f64) {
        let r = rho_bar.clamp(0.0, 1.0);
        match self {
            ThermalConductivityLaw::Linear => {
                let span = k_fluid - k_solid;
                (k_solid + r * span, span)
            }
            ThermalConductivityLaw::SimpFluid { p } => {
                MaterialLaw::Simp { e0: k_fluid, e_min: k_solid, p }.eval(r)
            }
            ThermalConductivityLaw::SimpSolid { p } => {
                let s = 1.0 - r;
                let (v, dv_ds) = MaterialLaw::Simp { e0: k_solid, e_min: k_fluid, p }.eval(s);
                (v, -dv_ds)
            }
            ThermalConductivityLaw::RampSolid { q } => {
                let s = 1.0 - r;
                let (v, dv_ds) = MaterialLaw::Ramp { e0: k_solid, e_min: k_fluid, q }.eval(s);
                (v, -dv_ds)
            }
            ThermalConductivityLaw::RampFluid { q } => {
                MaterialLaw::Ramp { e0: k_fluid, e_min: k_solid, q }.eval(r)
            }
        }
    }
}

/// Objective functional minimized by [`solve_fluid_cht_topopt`] and [`eval_fluid_cht`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidChtObjective {
    /// Total viscous + Darcy–Brinkman power dissipation `\Phi` [W].
    PowerDissipation,
    /// Flux-weighted inlet-to-outlet static pressure drop `\Delta P = \bar{p}_{in} - \bar{p}_{out}` [Pa].
    PressureDrop,
    /// Area-averaged heated-region temperature `\bar{T}_{heat}` [K].
    MeanHeatedTemp,
    /// Smooth Kreisselmeier–Steinhauser peak temperature `T_{KS}` [K] on heated region.
    KsPeakTemp,
    /// Thermal compliance `C_T = \sum Q_c (T_c - T_{ref})` [W·K].
    ThermalCompliance,
    /// Multi-outlet flow uniformity `\sum_k (Q_k - Q_{target,k})^2` [(m³/s)²].
    OutletUniformity,
    /// Normalized multi-physics Pareto weighted scalar objective:
    /// `w_dp * (\Delta P / dp_ref) + w_tks * ((T_{KS} - t_ref) / dt_ref) + w_phi * (\Phi / phi_ref) + w_unif * (J_{unif} / unif_ref)`.
    WeightedPareto {
        w_dp: f64,
        w_tks: f64,
        dp_ref_pa: f64,
        dt_ref_k: f64,
        t_ref_k: f64,
        w_phi: f64,
        phi_ref_w: f64,
        w_unif: f64,
        unif_ref: f64,
    },
}

/// Numerical solver tolerances and discretization options for the MAC flow + CHT solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidChtSolverOptions {
    /// Relative Newton-Raphson residual convergence tolerance for Navier–Stokes (`Re > 0`).
    pub newton_tol: f64,
    /// Maximum Newton iterations per continuation stage.
    pub newton_max_iter: usize,
    /// Use exact 2nd-order quadratic wall tangential velocity gradient stencil when `nx, ny >= 2`.
    pub use_quadratic_wall: bool,
    /// Smooth upwind regularization `\epsilon / u_{ref}` (`\sqrt{u^2 + \epsilon^2} - \epsilon`).
    pub smooth_upwind_eps: f64,
    /// Kreisselmeier–Steinhauser aggregation exponent `\rho_{KS}` for `T_{KS}`.
    pub ks_rho: f64,
    /// Reference temperature scale [K] inside `T_{KS}`.
    pub ks_t_scale_k: f64,
}

impl Default for FluidChtSolverOptions {
    fn default() -> Self {
        Self {
            newton_tol: 1e-11,
            newton_max_iter: 30,
            use_quadratic_wall: true,
            smooth_upwind_eps: 1e-12,
            ks_rho: 16.0,
            ks_t_scale_k: 10.0,
        }
    }
}

/// Configuration for Mode C continuum density-based MMA optimization ([`solve_fluid_cht_topopt`]).
#[derive(Clone, Debug, PartialEq)]
pub struct FluidChtTopOptConfig {
    /// Maximum outer MMA iterations.
    pub max_iter: usize,
    /// Optional radial [`ConeFilter`] radius [m] (`None` uses `1.5 * max(dx, dy)`).
    pub filter_radius_m: Option<f64>,
    /// Enable smoothed `tanh` [`HeavisideProjection`] with `BetaSchedule` continuation.
    pub use_heaviside: bool,
    /// Heaviside sharpness continuation schedule.
    pub beta_schedule: BetaSchedule,
    /// Heaviside projection threshold `\eta \in [0, 1]`.
    pub heaviside_eta: f64,
    /// Optional Darcy–Brinkman `q_f` continuation stages `(start_iter, q_f)`.
    pub q_brinkman_stages: Vec<(usize, f64)>,
    /// MMA relative variable move limit per outer step.
    pub mma_move_limit: f64,
    /// Use Svanberg (2002) globally convergent conservative GCMMA inner damping (`step_gcmma`),
    /// preventing steep Brinkman drag / pressure-drop overshoots in coupled CHT runs.
    pub use_gcmma: bool,
    /// Maximum GCMMA conservative inner backtracking evaluations per outer step.
    pub gcmma_max_inner: usize,
    /// Design-change stopping tolerance `max_e |x_new - x_old|`.
    pub tol_change: f64,
}

impl Default for FluidChtTopOptConfig {
    fn default() -> Self {
        Self {
            max_iter: 80,
            filter_radius_m: None,
            use_heaviside: true,
            beta_schedule: BetaSchedule {
                beta_init: 1.0,
                beta_max: 8.0,
                factor: 2.0,
                step_iters: 15,
                start_iter: 10,
            },
            heaviside_eta: 0.5,
            q_brinkman_stages: vec![(0, 0.04), (12, 0.07), (22, 0.1)],
            mma_move_limit: 0.14,
            use_gcmma: true,
            gcmma_max_inner: 6,
            tol_change: 1e-4,
        }
    }
}

/// Cached sparse symbolic LU patterns and optional warm-start flow vector reused across
/// Newton and topology optimization iterations on a fixed MAC grid.
#[derive(Clone, Default)]
pub struct FluidChtSolverCache {
    sym_stokes: LuCache<f64>,
    sym_ns: LuCache<f64>,
    sym_temp: LuCache<f64>,
    warm_w: Option<Vec<f64>>,
}

impl fmt::Debug for FluidChtSolverCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FluidChtSolverCache")
            .field("sym_stokes", &self.sym_stokes.dims())
            .field("sym_ns", &self.sym_ns.dims())
            .field("sym_temp", &self.sym_temp.dims())
            .field("has_warm_w", &self.warm_w.is_some())
            .finish()
    }
}

impl FluidChtSolverCache {
    /// Clears cached symbolic patterns and warm-start state.
    pub fn clear(&mut self) {
        self.sym_stokes.invalidate();
        self.sym_ns.invalidate();
        self.sym_temp.invalidate();
        self.warm_w = None;
    }
}

/// Complete 2D Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) problem definition.
///
/// Cell index ordering is `c(i, j) = i * ny + j` (`0 <= i < nx` along `+x`, `0 <= j < ny` along `+y`).
#[derive(Clone, Debug, PartialEq)]
pub struct FluidChtProblem {
    pub nx: usize,
    pub ny: usize,
    /// Domain width along `x` [m].
    pub lx_m: f64,
    /// Domain height along `y` [m].
    pub ly_m: f64,
    /// Out-of-plane channel depth [m] (`1.0` for 2D per-unit-depth problems).
    pub depth_m: f64,
    /// Fluid mass density `\rho` [kg/m³] (set to `0.0` or `include_convection = false` for Stokes flow).
    pub rho_fluid_kg_m3: f64,
    /// Fluid dynamic viscosity `\mu` [Pa·s].
    pub mu_pa_s: f64,
    /// Fluid specific heat capacity `c_p` [J/(kg·K)].
    pub cp_j_kgk: f64,
    /// Enable nonlinear inertia term `\rho (\mathbf{u} \cdot \nabla)\mathbf{u}` (Navier–Stokes).
    pub include_convection: bool,
    /// Reference coolant temperature [K] used for thermal compliance, backflow, and shift conditioning.
    pub t_inlet_ref_k: f64,
    /// Minimum Brinkman impermeability in open fluid (`\bar{\rho} = 1`) [Pa·s/m²].
    pub alpha_min: f64,
    /// Maximum Brinkman impermeability in solid wall (`\bar{\rho} = 0`) [Pa·s/m²].
    pub alpha_max: f64,
    /// Borrvall–Petersson convexity penalty `q_f > 0`.
    pub q_brinkman: f64,
    /// Solid thermal conductivity `k_solid` [W/(m·K)].
    pub k_solid_w_mk: f64,
    /// Fluid thermal conductivity `k_fluid` [W/(m·K)].
    pub k_fluid_w_mk: f64,
    /// Smooth conductivity interpolation law.
    pub k_law: ThermalConductivityLaw,
    /// Base-plate surface heat flux `q_base''` [W/m²] applied over each cell's footprint `dx * dy`.
    pub q_base_w_m2: Vec<f64>,
    /// Solid-phase volumetric heat generation `q_solid` [W/m³].
    pub q_solid_w_m3: Vec<f64>,
    /// Fluid-phase volumetric heat generation `q_fluid` [W/m³].
    pub q_fluid_w_m3: Vec<f64>,
    /// Mask of heated cells included in `\bar{T}_{heat}` and `T_{KS}`.
    pub heated_mask: Vec<bool>,
    /// Momentum boundary conditions along West (`x = 0`, len `ny`), East (`x = Lx`, len `ny`),
    /// South (`y = 0`, len `nx`), and North (`y = Ly`, len `nx`).
    pub west_bc: Vec<FlowBoundaryBc>,
    pub east_bc: Vec<FlowBoundaryBc>,
    pub south_bc: Vec<FlowBoundaryBc>,
    pub north_bc: Vec<FlowBoundaryBc>,
    /// Thermal boundary conditions along West, East, South, and North walls.
    pub west_tbc: Vec<ThermalBoundaryBc>,
    pub east_tbc: Vec<ThermalBoundaryBc>,
    pub south_tbc: Vec<ThermalBoundaryBc>,
    pub north_tbc: Vec<ThermalBoundaryBc>,
    /// Upper bound on fluid volume fraction `V_f <= vol_frac_max`.
    pub vol_frac_max: f64,
    /// Optional lower bound on fluid volume fraction `V_f >= vol_frac_min`.
    pub vol_frac_min: Option<f64>,
    /// Optional fixed non-design densities per cell (`Some(val)` pins `rho_bar[c] = val`).
    pub fixed_density: Vec<Option<f64>>,
    /// Optional passive solid keep-out mask (empty when unused, else length `nx * ny`).
    /// Cells with `passive_solid[c] == true` are pinned to solid metal (`rho_bar = 0`,
    /// `alpha = alpha_max`, `k = k_solid`), e.g. mounting bolt bosses or manifold islands.
    pub passive_solid: Vec<bool>,
    /// Optional rectangular base heat-source die zones `([x_min, y_min, x_max, y_max], q_base_w_m2)`.
    pub heat_zones: Vec<([f64; 4], f64)>,
    /// Target volumetric flow rates `(group_id, Q_target)` [m³/s] for multi-outlet uniformity.
    pub outlet_targets_m3_s: Vec<(usize, f64)>,
    /// Objective functional for optimization.
    pub objective: FluidChtObjective,
    /// MAC primal/adjoint solver options.
    pub solver_opts: FluidChtSolverOptions,
    /// Mode C MMA optimization settings.
    pub topopt_cfg: FluidChtTopOptConfig,
}

impl FluidChtProblem {
    /// Creates a blank adiabatic wall-enclosed `[0, lx_m] × [0, ly_m]` domain.
    pub fn new(nx: usize, ny: usize, lx_m: f64, ly_m: f64) -> Self {
        let nc = nx * ny;
        Self {
            nx,
            ny,
            lx_m,
            ly_m,
            depth_m: 1.0,
            rho_fluid_kg_m3: 1000.0,
            mu_pa_s: 1e-3,
            cp_j_kgk: 4180.0,
            include_convection: true,
            t_inlet_ref_k: 300.0,
            alpha_min: 0.0,
            alpha_max: 1e6,
            q_brinkman: 0.1,
            k_solid_w_mk: 160.0,
            k_fluid_w_mk: 0.6,
            k_law: ThermalConductivityLaw::Linear,
            q_base_w_m2: vec![0.0; nc],
            q_solid_w_m3: vec![0.0; nc],
            q_fluid_w_m3: vec![0.0; nc],
            heated_mask: vec![true; nc],
            west_bc: vec![FlowBoundaryBc::Wall; ny],
            east_bc: vec![FlowBoundaryBc::Wall; ny],
            south_bc: vec![FlowBoundaryBc::Wall; nx],
            north_bc: vec![FlowBoundaryBc::Wall; nx],
            west_tbc: vec![ThermalBoundaryBc::Adiabatic; ny],
            east_tbc: vec![ThermalBoundaryBc::Adiabatic; ny],
            south_tbc: vec![ThermalBoundaryBc::Adiabatic; nx],
            north_tbc: vec![ThermalBoundaryBc::Adiabatic; nx],
            vol_frac_max: 0.4,
            vol_frac_min: None,
            fixed_density: vec![None; nc],
            passive_solid: Vec::new(),
            heat_zones: Vec::new(),
            outlet_targets_m3_s: Vec::new(),
            objective: FluidChtObjective::PowerDissipation,
            solver_opts: FluidChtSolverOptions::default(),
            topopt_cfg: FluidChtTopOptConfig::default(),
        }
    }

    #[inline]
    pub fn n_cells(&self) -> usize {
        self.nx * self.ny
    }

    #[inline]
    pub fn dx(&self) -> f64 {
        self.lx_m / self.nx as f64
    }

    #[inline]
    pub fn dy(&self) -> f64 {
        self.ly_m / self.ny as f64
    }

    #[inline]
    pub fn cell_idx(&self, i: usize, j: usize) -> usize {
        i * self.ny + j
    }

    #[inline]
    pub fn cell_center(&self, i: usize, j: usize) -> [f64; 2] {
        [(i as f64 + 0.5) * self.dx(), (j as f64 + 0.5) * self.dy()]
    }

    /// Classic Borrvall & Petersson (2003) 90° pipe bend benchmark on `[0, 1] × [0, 1] m`
    /// (`mu = 1 Pa·s`, Stokes flow, West inlet `[0.7, 0.9]`, South outlet `[0.7, 0.9]`,
    /// `alpha_max = 2.5e4`, `q_f: 0.01 -> 0.1`).
    pub fn pipe_bend_2d(nx: usize, ny: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, 1.0, 1.0);
        p.depth_m = 1.0;
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0;
        p.alpha_min = 0.0;
        p.alpha_max = 2.5e4;
        p.q_brinkman = 0.01;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.objective = FluidChtObjective::PowerDissipation;

        let dy = p.dy();
        let dx = p.dx();
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            if yc >= 0.7 && yc <= 0.9 {
                let s = (yc - 0.7) / 0.2;
                p.west_bc[j] = FlowBoundaryBc::Inlet {
                    u_n: 4.0 * s * (1.0 - s),
                    u_t: 0.0,
                };
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= 0.7 && xc <= 0.9 {
                p.south_bc[i] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
            }
        }
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 60,
            use_heaviside: false,
            q_brinkman_stages: vec![(0, 0.01), (25, 0.1)],
            mma_move_limit: 0.2,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// Classic Borrvall & Petersson (2003) diffuser/contraction benchmark on `[0, 1] × [0, 1] m`
    /// (`mu = 1 Pa·s`, Stokes flow, parabolic West inlet `[0, 1]`, centered East outlet `[1/3, 2/3]`).
    pub fn diffuser_2d(nx: usize, ny: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, 1.0, 1.0);
        p.depth_m = 1.0;
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0;
        p.alpha_min = 0.0;
        p.alpha_max = 2.5e4;
        p.q_brinkman = 0.01;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.objective = FluidChtObjective::PowerDissipation;

        let dy = p.dy();
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            p.west_bc[j] = FlowBoundaryBc::Inlet {
                u_n: 4.0 * yc * (1.0 - yc),
                u_t: 0.0,
            };
            if yc >= 1.0 / 3.0 && yc <= 2.0 / 3.0 {
                p.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
            }
        }
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 60,
            use_heaviside: false,
            q_brinkman_stages: vec![(0, 0.01), (25, 0.1)],
            mma_move_limit: 0.2,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// 2D liquid-cooled power-module cold plate (`100 mm × 60 mm × 5 mm`, water / Al6061)
    /// heated from below (`40 kW/m²` chip zone on `[25, 75] × [15, 45] mm`), minimizing
    /// normalized Pareto combination `0.3 * \Delta P / \Delta P_0 + 0.7 * (T_{KS} - T_{in}) / \Delta T_0`.
    pub fn cold_plate_cht_2d(nx: usize, ny: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, 0.10, 0.06);
        p.depth_m = 0.005;
        p.rho_fluid_kg_m3 = 1000.0;
        p.mu_pa_s = 1.0e-3;
        p.cp_j_kgk = 4180.0;
        p.include_convection = true;
        p.t_inlet_ref_k = 300.0;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e6;
        p.q_brinkman = 0.05;
        p.k_solid_w_mk = 160.0;
        p.k_fluid_w_mk = 0.6;
        p.k_law = ThermalConductivityLaw::Linear;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);

        let dy = p.dy();
        let dx = p.dx();
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            if yc >= 0.018 && yc <= 0.042 {
                let s = (yc - 0.018) / 0.024;
                p.west_bc[j] = FlowBoundaryBc::Inlet {
                    u_n: 0.02 * 4.0 * s * (1.0 - s),
                    u_t: 0.0,
                };
                p.west_tbc[j] = ThermalBoundaryBc::FixedTemp {
                    temp_k: p.t_inlet_ref_k,
                };
                p.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
            }
        }

        p.heat_zones = vec![([0.025, 0.015, 0.075, 0.045], 4.0e4)];
        p.heated_mask.fill(false);
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let yc = (j as f64 + 0.5) * dy;
                if xc >= 0.025 && xc <= 0.075 && yc >= 0.015 && yc <= 0.045 {
                    let c = p.cell_idx(i, j);
                    p.q_base_w_m2[c] = 4.0e4;
                    p.heated_mask[c] = true;
                }
            }
        }

        // Normalize reference scales automatically using uniform baseline if not overridden.
        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.3,
            w_tks: 0.7,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: p.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 45,
            use_heaviside: true,
            beta_schedule: BetaSchedule {
                beta_init: 1.0,
                beta_max: 4.0,
                factor: 2.0,
                step_iters: 12,
                start_iter: 10,
            },
            q_brinkman_stages: vec![(0, 0.05), (10, 0.075), (18, 0.1)],
            mma_move_limit: 0.14,
            use_gcmma: true,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// 2D liquid-cooled 3-phase SiC/IGBT traction-inverter cold plate (`140 mm × 80 mm × 6 mm`,
    /// water / Al6061) with 3 discrete power-semiconductor die footprints (`55 / 65 / 55 kW/m²`),
    /// 4 corner M6 mounting bolt keep-out bosses pinned via `passive_solid`, and open West/East
    /// inlet/outlet plenum ports.
    pub fn cold_plate_multi_die_cht_2d(nx: usize, ny: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, 0.14, 0.08);
        p.depth_m = 0.006;
        p.rho_fluid_kg_m3 = 1000.0;
        p.mu_pa_s = 1.0e-3;
        p.cp_j_kgk = 4180.0;
        p.include_convection = true;
        p.t_inlet_ref_k = 300.0;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e6;
        p.q_brinkman = 0.05;
        p.k_solid_w_mk = 160.0;
        p.k_fluid_w_mk = 0.6;
        p.k_law = ThermalConductivityLaw::Linear;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);

        let dx = p.dx();
        let dy = p.dy();
        let port_y0 = 0.028;
        let port_y1 = 0.052;
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            if yc >= port_y0 && yc <= port_y1 {
                let s = (yc - port_y0) / (port_y1 - port_y0);
                p.west_bc[j] = FlowBoundaryBc::Inlet {
                    u_n: 0.025 * 4.0 * s * (1.0 - s),
                    u_t: 0.0,
                };
                p.west_tbc[j] = ThermalBoundaryBc::FixedTemp {
                    temp_k: p.t_inlet_ref_k,
                };
                p.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
                // Keep 1-cell inlet and outlet manifold faces open as fluid.
                let c_in = p.cell_idx(0, j);
                let c_out = p.cell_idx(nx - 1, j);
                p.fixed_density[c_in] = Some(1.0);
                p.fixed_density[c_out] = Some(1.0);
            }
        }

        // Three discrete full-width SiC/IGBT inverter die zones (Phases U, V, W) spanning beyond
        // the centered 24 mm manifold ports so thermal-biased optimization branches coolant laterally
        // while pressure-biased optimization favors a direct low-dP core channel.
        p.heat_zones = vec![
            ([0.026, 0.010, 0.052, 0.070], 5.5e4),
            ([0.058, 0.010, 0.082, 0.070], 6.5e4),
            ([0.088, 0.010, 0.114, 0.070], 5.5e4),
        ];
        // Four corner M6 mounting bolt keep-out bosses pinned to solid aluminum.
        let bolt_centers = [
            [0.012, 0.012],
            [0.128, 0.012],
            [0.012, 0.068],
            [0.128, 0.068],
        ];
        let r_boss = 0.0085_f64;

        p.passive_solid = vec![false; p.n_cells()];
        p.heated_mask.fill(false);
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let yc = (j as f64 + 0.5) * dy;
                let c = p.cell_idx(i, j);
                for &([x0, y0, x1, y1], q_flux) in &p.heat_zones {
                    if xc >= x0 && xc <= x1 && yc >= y0 && yc <= y1 {
                        p.q_base_w_m2[c] = q_flux;
                        p.heated_mask[c] = true;
                    }
                }
                for &[bx, by] in &bolt_centers {
                    if (xc - bx).hypot(yc - by) <= r_boss {
                        p.passive_solid[c] = true;
                        p.fixed_density[c] = Some(0.0);
                    }
                }
            }
        }

        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.3,
            w_tks: 0.7,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: p.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 45,
            use_heaviside: true,
            beta_schedule: BetaSchedule {
                beta_init: 1.0,
                beta_max: 16.0,
                factor: 2.0,
                step_iters: 9,
                start_iter: 8,
            },
            q_brinkman_stages: vec![(0, 0.05), (10, 0.075), (18, 0.1)],
            mma_move_limit: 0.14,
            use_gcmma: true,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// Validates dimensions, material constants, boundary array lengths, and constraints.
    pub fn validate(&self) -> Result<(), String> {
        if self.nx < 2 || self.ny < 2 {
            return Err(format!(
                "MAC grid requires nx >= 2 and ny >= 2, got ({}, {})",
                self.nx, self.ny
            ));
        }
        if !(self.lx_m > 0.0 && self.lx_m.is_finite())
            || !(self.ly_m > 0.0 && self.ly_m.is_finite())
            || !(self.depth_m > 0.0 && self.depth_m.is_finite())
        {
            return Err("domain dimensions lx_m, ly_m, depth_m must be finite and > 0".into());
        }
        if !(self.mu_pa_s > 0.0 && self.mu_pa_s.is_finite()) {
            return Err(format!("dynamic viscosity mu_pa_s must be > 0, got {}", self.mu_pa_s));
        }
        if !(self.rho_fluid_kg_m3 >= 0.0 && self.rho_fluid_kg_m3.is_finite())
            || !(self.cp_j_kgk > 0.0 && self.cp_j_kgk.is_finite())
        {
            return Err("fluid density must be >= 0 and cp_j_kgk must be > 0".into());
        }
        if !(self.alpha_min >= 0.0
            && self.alpha_max >= self.alpha_min
            && self.q_brinkman > 0.0
            && self.alpha_max.is_finite())
        {
            return Err("invalid Darcy-Brinkman parameters (alpha_min, alpha_max, q_brinkman)".into());
        }
        if !(self.k_solid_w_mk > 0.0 && self.k_fluid_w_mk > 0.0) {
            return Err("thermal conductivities k_solid_w_mk and k_fluid_w_mk must be > 0".into());
        }
        let nc = self.n_cells();
        if self.q_base_w_m2.len() != nc
            || self.q_solid_w_m3.len() != nc
            || self.q_fluid_w_m3.len() != nc
            || self.heated_mask.len() != nc
            || self.fixed_density.len() != nc
        {
            return Err(format!("per-cell vectors must have length nc = {nc}"));
        }
        if !self.passive_solid.is_empty() && self.passive_solid.len() != nc {
            return Err(format!(
                "passive_solid length {} must be 0 or nc = {nc}",
                self.passive_solid.len()
            ));
        }
        if self.west_bc.len() != self.ny
            || self.east_bc.len() != self.ny
            || self.south_bc.len() != self.nx
            || self.north_bc.len() != self.nx
            || self.west_tbc.len() != self.ny
            || self.east_tbc.len() != self.ny
            || self.south_tbc.len() != self.nx
            || self.north_tbc.len() != self.nx
        {
            return Err("boundary condition vector length mismatch with (nx, ny)".into());
        }
        if !(0.0..=1.0).contains(&self.vol_frac_max) {
            return Err(format!("vol_frac_max {} must lie in [0, 1]", self.vol_frac_max));
        }
        if let Some(vmin) = self.vol_frac_min
            && (!(0.0..=1.0).contains(&vmin) || vmin > self.vol_frac_max)
        {
            return Err("vol_frac_min must lie in [0, vol_frac_max]".into());
        }
        Ok(())
    }

    fn has_outlet(&self) -> bool {
        self.west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .any(|bc| matches!(bc, FlowBoundaryBc::Outlet { .. }))
    }

    fn u_scale_ref(&self) -> f64 {
        let mut m = 0.0_f64;
        for bc in self
            .west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
        {
            if let FlowBoundaryBc::Inlet { u_n, u_t } = bc {
                m = m.max(u_n.abs()).max(u_t.abs());
            }
        }
        m.max(1e-6)
    }

    fn design_indices(&self) -> Vec<usize> {
        let mut idx = Vec::new();
        for (c, fd) in self.fixed_density.iter().enumerate() {
            let is_passive_solid = self.passive_solid.get(c).copied().unwrap_or(false);
            if fd.is_none() && !is_passive_solid {
                idx.push(c);
            }
        }
        if idx.is_empty() {
            (0..self.n_cells()).collect()
        } else {
            idx
        }
    }
}

// =================================================================================================
// Evaluation & Optimization Result Types
// =================================================================================================

/// Result of one primal (and optionally coupled discrete adjoint) MAC flow + CHT evaluation.
#[derive(Clone, Debug)]
pub struct FluidChtEval {
    /// Staggered horizontal face velocities `(nx + 1) * ny` [m/s].
    pub u_faces: Vec<f64>,
    /// Staggered vertical face velocities `nx * (ny + 1)` [m/s].
    pub v_faces: Vec<f64>,
    /// Cell-centered interpolated x-velocity `nx * ny` [m/s].
    pub u_cell: Vec<f64>,
    /// Cell-centered interpolated y-velocity `nx * ny` [m/s].
    pub v_cell: Vec<f64>,
    /// Cell-centered static pressure `nx * ny` [Pa].
    pub p_cell: Vec<f64>,
    /// Cell-centered temperature `nx * ny` [K].
    pub t_cell: Vec<f64>,
    /// Total viscous + Brinkman power dissipation `\Phi` [W].
    pub power_dissipation_w: f64,
    /// Flux-weighted inlet-to-outlet pressure drop `\Delta P` [Pa].
    pub pressure_drop_pa: f64,
    /// Mean temperature over `heated_mask` [K].
    pub mean_heated_temp_k: f64,
    /// Smooth KS peak temperature over `heated_mask` [K].
    pub ks_peak_temp_k: f64,
    /// Exact discrete maximum temperature over `heated_mask` [K].
    pub max_heated_temp_k: f64,
    /// Thermal compliance `\sum Q_c (T_c - t_inlet_ref_k)` [W·K].
    pub thermal_compliance_wk: f64,
    /// Volumetric flow rate [m³/s] exiting each outlet group id.
    pub outlet_flows_m3_s: BTreeMap<usize, f64>,
    /// Multi-outlet uniformity objective `\sum_k (Q_k - Q_{target,k})^2` [(m³/s)²].
    pub outlet_uniformity: f64,
    /// Total volumetric inflow rate [m³/s].
    pub mass_in_m3_s: f64,
    /// Total volumetric outflow rate [m³/s].
    pub mass_out_m3_s: f64,
    /// Relative discrete continuity imbalance `|Q_in - Q_out| / max(|Q_in|, 1e-30)`.
    pub mass_imbalance_rel: f64,
    /// Relative global first-law energy imbalance.
    pub energy_imbalance_rel: f64,
    /// Scalar objective value corresponding to `prob.objective`.
    pub objective_value: f64,
    /// Total Newton iterations used in the primal flow solve.
    pub newton_iters: usize,
    /// Final Euclidean residual norm of `\mathbf{R}_{flow}`.
    pub flow_residual_norm: f64,
    /// Coupled discrete adjoint sensitivities w.r.t. physical cell density `\bar{\rho}_e`
    /// (populated when `need_grads == true`).
    pub d_phi_drho: Vec<f64>,
    pub d_dp_drho: Vec<f64>,
    pub d_tmean_drho: Vec<f64>,
    pub d_tks_drho: Vec<f64>,
    pub d_thermal_compliance_drho: Vec<f64>,
    pub d_unif_drho: Vec<f64>,
    pub d_objective_drho: Vec<f64>,
}

/// Outcome of Mode C MMA continuum fluid / CHT topology optimization ([`solve_fluid_cht_topopt`]).
#[derive(Clone, Debug)]
pub struct FluidChtResult {
    /// Unfiltered design density variables `\rho` [0, 1].
    pub rho_design: Vec<f64>,
    /// Filtered & Heaviside-projected physical fluid density `\bar{\rho}` [0, 1].
    pub rho_phys: Vec<f64>,
    /// Final primal + adjoint evaluation on `rho_phys`.
    pub eval: FluidChtEval,
    /// Objective value at each outer iteration.
    pub objective_history: Vec<f64>,
    /// Design fluid volume fraction at each outer iteration.
    pub vol_frac_history: Vec<f64>,
    /// Final design fluid volume fraction.
    pub final_vol_frac: f64,
    /// Number of outer MMA iterations executed.
    pub iterations: usize,
    /// True if design change dropped below `tol_change` and volume constraints are satisfied.
    pub converged: bool,
    /// Up to 10 evenly spaced morph snapshots `(iter, objective, rho_phys)` across optimization.
    pub morph_snapshots: Vec<(usize, f64, Vec<f64>)>,
}

// =================================================================================================
// Internal MAC Indexing & Sparse Linear Algebra Helpers
// =================================================================================================

struct MacLayout {
    nx: usize,
    ny: usize,
    nu: usize,
    nv: usize,
    nc: usize,
    nw: usize,
}

impl MacLayout {
    fn new(nx: usize, ny: usize) -> Self {
        let nu = (nx + 1) * ny;
        let nv = nx * (ny + 1);
        let nc = nx * ny;
        Self {
            nx,
            ny,
            nu,
            nv,
            nc,
            nw: nu + nv + nc,
        }
    }

    #[inline]
    fn cid(&self, i: usize, j: usize) -> usize {
        i * self.ny + j
    }

    #[inline]
    fn uid(&self, i: usize, j: usize) -> usize {
        i * self.ny + j
    }

    #[inline]
    fn vid(&self, i: usize, j: usize) -> usize {
        self.nu + i * (self.ny + 1) + j
    }

    #[inline]
    fn pid(&self, i: usize, j: usize) -> usize {
        self.nu + self.nv + i * self.ny + j
    }
}

#[inline]
fn smooth_abs_and_deriv(x: f64, eps: f64) -> (f64, f64) {
    if eps <= 0.0 {
        if x >= 0.0 {
            (x, 1.0)
        } else {
            (-x, -1.0)
        }
    } else {
        let r = x.hypot(eps);
        (r - eps, x / r)
    }
}

/// Directional Do-Nothing (Braack & Mucha 2014) smooth effective outlet convective velocity.
///
/// For outward boundary normal `sign_out` (`+1.0` on East/North, `-1.0` on West/South), preserves
/// `vel` on outflow (`sign_out * vel > 0`) and damps to `0.5 * vel` on backflow (`sign_out * vel < 0`),
/// preventing unphysical boundary kinetic-energy influx while keeping the residual $C^1$-smooth.
#[inline]
fn ddn_outlet_vel_and_deriv(vel: f64, sign_out: f64, eps: f64) -> (f64, f64) {
    let (s, ds) = smooth_abs_and_deriv(sign_out * vel, eps);
    (0.75 * vel + 0.25 * sign_out * s, 0.75 + 0.25 * ds)
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

const LU_ERR_MSG: &str = "non-finite solution from sparse LU solve";

fn eval_alpha_and_faces(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    rho_bar: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let law = MaterialLaw::DarcyBrinkman {
        alpha_min: prob.alpha_min,
        alpha_max: prob.alpha_max,
        q: prob.q_brinkman,
    };
    let (alpha_c, dalpha_c) = law.eval_slice(rho_bar);
    let mut au = vec![0.0; lay.nu];
    for i in 0..=lay.nx {
        for j in 0..lay.ny {
            let val = if i == 0 {
                alpha_c[lay.cid(0, j)]
            } else if i == lay.nx {
                alpha_c[lay.cid(lay.nx - 1, j)]
            } else {
                0.5 * (alpha_c[lay.cid(i - 1, j)] + alpha_c[lay.cid(i, j)])
            };
            au[i * lay.ny + j] = val;
        }
    }
    let mut av = vec![0.0; lay.nv];
    for i in 0..lay.nx {
        for j in 0..=lay.ny {
            let val = if j == 0 {
                alpha_c[lay.cid(i, 0)]
            } else if j == lay.ny {
                alpha_c[lay.cid(i, lay.ny - 1)]
            } else {
                0.5 * (alpha_c[lay.cid(i, j - 1)] + alpha_c[lay.cid(i, j)])
            };
            av[i * (lay.ny + 1) + j] = val;
        }
    }
    (alpha_c, dalpha_c, au, av)
}

// =================================================================================================
// Flow Residual & Exact Analytical Sparse Jacobian
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn eval_flow_residual_and_jac(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    w: &[f64],
    au: &[f64],
    av: &[f64],
    conv_scale: f64,
    need_jac: bool,
) -> (Vec<f64>, Vec<Triplet<usize, usize, f64>>) {
    let nx = lay.nx;
    let ny = lay.ny;
    let dx = prob.dx();
    let dy = prob.dy();
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let inv_dx2 = inv_dx * inv_dx;
    let inv_dy2 = inv_dy * inv_dy;
    let mu = prob.mu_pa_s;
    let rho_f = if prob.include_convection {
        prob.rho_fluid_kg_m3 * conv_scale
    } else {
        0.0
    };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let use_quad_wall = prob.solver_opts.use_quadratic_wall;

    let sb = mu * (inv_dx2 + inv_dy2) + prob.alpha_min + inv_dx.max(inv_dy);
    let pin_pressure = !prob.has_outlet();

    let mut res = vec![0.0; lay.nw];
    let mut trips = if need_jac {
        Vec::with_capacity(lay.nw * 9)
    } else {
        Vec::new()
    };

    #[inline]
    fn push_j(
        need_jac: bool,
        trips: &mut Vec<Triplet<usize, usize, f64>>,
        r: usize,
        c: usize,
        v: f64,
    ) {
        if need_jac {
            trips.push(Triplet::new(r, c, v));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn add_tang_diff_side(
        res: &mut [f64],
        trips: &mut Vec<Triplet<usize, usize, f64>>,
        need_jac: bool,
        mu: f64,
        use_quad_wall: bool,
        bc_a: FlowBoundaryBc,
        bc_b: FlowBoundaryBc,
        u0: f64,
        u1: f64,
        idx0: usize,
        idx1: usize,
        row: usize,
        h_step: f64,
        n_cells: usize,
    ) {
        let inv_h2 = 1.0 / (h_step * h_step);
        for bc in [bc_a, bc_b] {
            match bc {
                FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                    let u_wall = match bc {
                        FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                        _ => 0.0,
                    };
                    let c = 0.5 * mu * inv_h2;
                    if use_quad_wall && n_cells >= 2 {
                        res[row] += c * (3.0 * u0 - (1.0 / 3.0) * u1 - (8.0 / 3.0) * u_wall);
                        push_j(need_jac, trips, row, idx0, 3.0 * c);
                        push_j(need_jac, trips, row, idx1, -(1.0 / 3.0) * c);
                    } else {
                        res[row] += c * 2.0 * (u0 - u_wall);
                        push_j(need_jac, trips, row, idx0, 2.0 * c);
                    }
                }
                FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
            }
        }
    }

    // 1. U-momentum equations
    for i in 0..=nx {
        for j in 0..ny {
            let row = lay.uid(i, j);
            let u_c = w[row];
            let au_ij = au[i * ny + j];

            if i == 0 || i == nx {
                let bc = if i == 0 { prob.west_bc[j] } else { prob.east_bc[j] };
                match bc {
                    FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                        res[row] = sb * u_c;
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Inlet { u_n, .. } => {
                        let u_target = if i == 0 { u_n } else { -u_n };
                        res[row] = sb * (u_c - u_target);
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                        let ci = if i == 0 { 0 } else { nx - 1 };
                        let p_cell_idx = lay.pid(ci, j);
                        let p_cell = w[p_cell_idx];
                        let u_nbr_idx = lay.uid(if i == 0 { 1 } else { nx - 1 }, j);
                        let u_nbr = w[u_nbr_idx];

                        if i == nx {
                            res[row] += (p_out_pa - p_cell) / (0.5 * dx);
                            push_j(need_jac, &mut trips, row, p_cell_idx, -1.0 / (0.5 * dx));
                        } else {
                            res[row] += (p_cell - p_out_pa) / (0.5 * dx);
                            push_j(need_jac, &mut trips, row, p_cell_idx, 1.0 / (0.5 * dx));
                        }
                        let cx = mu / (0.5 * dx * dx);
                        res[row] += cx * (u_c - u_nbr) + au_ij * u_c;
                        push_j(need_jac, &mut trips, row, row, cx + au_ij);
                        push_j(need_jac, &mut trips, row, u_nbr_idx, -cx);

                        let cy = mu * inv_dy2;
                        if j < ny - 1 {
                            let u_n_idx = lay.uid(i, j + 1);
                            res[row] += cy * (u_c - w[u_n_idx]);
                            push_j(need_jac, &mut trips, row, row, cy);
                            push_j(need_jac, &mut trips, row, u_n_idx, -cy);
                        } else {
                            let n_bc = prob.north_bc[ci];
                            let u_s_idx = lay.uid(i, j - 1);
                            add_tang_diff_side(&mut res, &mut trips, need_jac, mu, use_quad_wall, n_bc, n_bc, u_c, w[u_s_idx], row, u_s_idx, row, dy, ny);
                        }
                        if j > 0 {
                            let u_s_idx = lay.uid(i, j - 1);
                            res[row] += cy * (u_c - w[u_s_idx]);
                            push_j(need_jac, &mut trips, row, row, cy);
                            push_j(need_jac, &mut trips, row, u_s_idx, -cy);
                        } else {
                            let s_bc = prob.south_bc[ci];
                            let u_n_idx = lay.uid(i, j + 1);
                            add_tang_diff_side(&mut res, &mut trips, need_jac, mu, use_quad_wall, s_bc, s_bc, u_c, w[u_n_idx], row, u_n_idx, row, dy, ny);
                        }

                        if rho_f > 0.0 {
                            let u_mid = 0.5 * (u_nbr + u_c);
                            let (s_m, ds_m) = smooth_abs_and_deriv(u_mid, eps_u);
                            let up_m = 0.5 * (u_mid + s_m);
                            let um_m = 0.5 * (u_mid - s_m);
                            let dup_m = 0.5 * (1.0 + ds_m);
                            let dum_m = 0.5 * (1.0 - ds_m);
                            let inv_h = 1.0 / (0.5 * dx);
                            if i == nx {
                                let fm = rho_f * (up_m * u_nbr + um_m * u_c);
                                let dfm_dnbr = rho_f * (up_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                let dfm_dc = rho_f * (um_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(u_c, 1.0, eps_u);
                                let fe = rho_f * u_eff * u_c;
                                let dfe_dc = rho_f * (du_eff * u_c + u_eff);
                                res[row] += inv_h * (fe - fm);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfe_dc - dfm_dc));
                                push_j(need_jac, &mut trips, row, u_nbr_idx, -inv_h * dfm_dnbr);
                            } else {
                                let fm = rho_f * (up_m * u_c + um_m * u_nbr);
                                let dfm_dc = rho_f * (up_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                let dfm_dnbr = rho_f * (um_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(u_c, -1.0, eps_u);
                                let fw = rho_f * u_eff * u_c;
                                let dfw_dc = rho_f * (du_eff * u_c + u_eff);
                                res[row] += inv_h * (fm - fw);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfm_dc - dfw_dc));
                                push_j(need_jac, &mut trips, row, u_nbr_idx, inv_h * dfm_dnbr);
                            }
                        }
                    }
                }
                continue;
            }

            // Interior u(i, j): 1 <= i <= nx - 1
            let p_r_idx = lay.pid(i, j);
            let p_l_idx = lay.pid(i - 1, j);
            res[row] += (w[p_r_idx] - w[p_l_idx]) * inv_dx + au_ij * u_c;
            push_j(need_jac, &mut trips, row, p_r_idx, inv_dx);
            push_j(need_jac, &mut trips, row, p_l_idx, -inv_dx);
            push_j(need_jac, &mut trips, row, row, au_ij);

            let u_e_idx = lay.uid(i + 1, j);
            let u_w_idx = lay.uid(i - 1, j);
            let cx = mu * inv_dx2;
            res[row] += cx * (2.0 * u_c - w[u_e_idx] - w[u_w_idx]);
            push_j(need_jac, &mut trips, row, row, 2.0 * cx);
            push_j(need_jac, &mut trips, row, u_e_idx, -cx);
            push_j(need_jac, &mut trips, row, u_w_idx, -cx);

            let cy = mu * inv_dy2;
            if j < ny - 1 {
                let u_n_idx = lay.uid(i, j + 1);
                res[row] += cy * (u_c - w[u_n_idx]);
                push_j(need_jac, &mut trips, row, row, cy);
                push_j(need_jac, &mut trips, row, u_n_idx, -cy);
            } else {
                let u_s_idx = lay.uid(i, j - 1);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.north_bc[i - 1],
                    prob.north_bc[i],
                    u_c,
                    w[u_s_idx],
                    row,
                    u_s_idx,
                    row,
                    dy,
                    ny,
                );
            }
            if j > 0 {
                let u_s_idx = lay.uid(i, j - 1);
                res[row] += cy * (u_c - w[u_s_idx]);
                push_j(need_jac, &mut trips, row, row, cy);
                push_j(need_jac, &mut trips, row, u_s_idx, -cy);
            } else {
                let u_n_idx = lay.uid(i, j + 1);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.south_bc[i - 1],
                    prob.south_bc[i],
                    u_c,
                    w[u_n_idx],
                    row,
                    u_n_idx,
                    row,
                    dy,
                    ny,
                );
            }

            if rho_f > 0.0 {
                let u_e = w[u_e_idx];
                let ue_avg = 0.5 * (u_c + u_e);
                let (se, dse) = smooth_abs_and_deriv(ue_avg, eps_u);
                let uep = 0.5 * (ue_avg + se);
                let uem = 0.5 * (ue_avg - se);
                let duep = 0.5 * (1.0 + dse);
                let duem = 0.5 * (1.0 - dse);
                let fe = rho_f * (uep * u_c + uem * u_e);
                let dfe_dc = rho_f * (uep + 0.5 * (duep * u_c + duem * u_e));
                let dfe_de = rho_f * (uem + 0.5 * (duep * u_c + duem * u_e));

                let u_w = w[u_w_idx];
                let uw_avg = 0.5 * (u_w + u_c);
                let (sw, dsw) = smooth_abs_and_deriv(uw_avg, eps_u);
                let uwp = 0.5 * (uw_avg + sw);
                let uwm = 0.5 * (uw_avg - sw);
                let duwp = 0.5 * (1.0 + dsw);
                let duwm = 0.5 * (1.0 - dsw);
                let fw = rho_f * (uwp * u_w + uwm * u_c);
                let dfw_dw = rho_f * (uwp + 0.5 * (duwp * u_w + duwm * u_c));
                let dfw_dc = rho_f * (uwm + 0.5 * (duwp * u_w + duwm * u_c));

                res[row] += inv_dx * (fe - fw);
                push_j(need_jac, &mut trips, row, row, inv_dx * (dfe_dc - dfw_dc));
                push_j(need_jac, &mut trips, row, u_e_idx, inv_dx * dfe_de);
                push_j(need_jac, &mut trips, row, u_w_idx, -inv_dx * dfw_dw);

                let vl_n_idx = lay.vid(i - 1, j + 1);
                let vr_n_idx = lay.vid(i, j + 1);
                let vn_avg = 0.5 * (w[vl_n_idx] + w[vr_n_idx]);
                if j < ny - 1 {
                    let u_n_idx = lay.uid(i, j + 1);
                    let u_n = w[u_n_idx];
                    let (sn, dsn) = smooth_abs_and_deriv(vn_avg, eps_u);
                    let vnp = 0.5 * (vn_avg + sn);
                    let vnm = 0.5 * (vn_avg - sn);
                    let dvnp = 0.5 * (1.0 + dsn);
                    let dvnm = 0.5 * (1.0 - dsn);
                    let fn_v = rho_f * (vnp * u_c + vnm * u_n);
                    res[row] += inv_dy * fn_v;
                    push_j(need_jac, &mut trips, row, row, inv_dy * rho_f * vnp);
                    push_j(need_jac, &mut trips, row, u_n_idx, inv_dy * rho_f * vnm);
                    let dfn_dv = rho_f * 0.5 * (dvnp * u_c + dvnm * u_n);
                    push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * dfn_dv);
                    push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * dfn_dv);
                } else {
                    for bc_s in [prob.north_bc[i - 1], prob.north_bc[i]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(vn_avg, 1.0, eps_u);
                                let fn_v = 0.5 * rho_f * v_eff * u_c;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, row, inv_dy * 0.5 * rho_f * v_eff);
                                let dfn_dv = inv_dy * 0.25 * rho_f * dv_eff * u_c;
                                push_j(need_jac, &mut trips, row, vl_n_idx, dfn_dv);
                                push_j(need_jac, &mut trips, row, vr_n_idx, dfn_dv);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fn_v = 0.5 * rho_f * vn_avg * u_c;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, row, inv_dy * 0.5 * rho_f * vn_avg);
                                push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * 0.25 * rho_f * u_c);
                                push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * 0.25 * rho_f * u_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let u_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fn_v = 0.5 * rho_f * vn_avg * u_b;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * 0.25 * rho_f * u_b);
                                push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * 0.25 * rho_f * u_b);
                            }
                        }
                    }
                }

                let vl_s_idx = lay.vid(i - 1, j);
                let vr_s_idx = lay.vid(i, j);
                let vs_avg = 0.5 * (w[vl_s_idx] + w[vr_s_idx]);
                if j > 0 {
                    let u_s_idx = lay.uid(i, j - 1);
                    let u_s = w[u_s_idx];
                    let (ss, dss) = smooth_abs_and_deriv(vs_avg, eps_u);
                    let vsp = 0.5 * (vs_avg + ss);
                    let vsm = 0.5 * (vs_avg - ss);
                    let dvsp = 0.5 * (1.0 + dss);
                    let dvsm = 0.5 * (1.0 - dss);
                    let fs_v = rho_f * (vsp * u_s + vsm * u_c);
                    res[row] -= inv_dy * fs_v;
                    push_j(need_jac, &mut trips, row, row, -inv_dy * rho_f * vsm);
                    push_j(need_jac, &mut trips, row, u_s_idx, -inv_dy * rho_f * vsp);
                    let dfs_dv = rho_f * 0.5 * (dvsp * u_s + dvsm * u_c);
                    push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * dfs_dv);
                    push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * dfs_dv);
                } else {
                    for bc_s in [prob.south_bc[i - 1], prob.south_bc[i]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(vs_avg, -1.0, eps_u);
                                let fs_v = 0.5 * rho_f * v_eff * u_c;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, row, -inv_dy * 0.5 * rho_f * v_eff);
                                let dfs_dv = -inv_dy * 0.25 * rho_f * dv_eff * u_c;
                                push_j(need_jac, &mut trips, row, vl_s_idx, dfs_dv);
                                push_j(need_jac, &mut trips, row, vr_s_idx, dfs_dv);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fs_v = 0.5 * rho_f * vs_avg * u_c;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, row, -inv_dy * 0.5 * rho_f * vs_avg);
                                push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * 0.25 * rho_f * u_c);
                                push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * 0.25 * rho_f * u_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let u_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fs_v = 0.5 * rho_f * vs_avg * u_b;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * 0.25 * rho_f * u_b);
                                push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * 0.25 * rho_f * u_b);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. V-momentum equations
    for i in 0..nx {
        for j in 0..=ny {
            let row = lay.vid(i, j);
            let v_c = w[row];
            let av_ij = av[i * (ny + 1) + j];

            if j == 0 || j == ny {
                let bc = if j == 0 { prob.south_bc[i] } else { prob.north_bc[i] };
                match bc {
                    FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                        res[row] = sb * v_c;
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Inlet { u_n, .. } => {
                        let v_target = if j == 0 { u_n } else { -u_n };
                        res[row] = sb * (v_c - v_target);
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                        let cj = if j == 0 { 0 } else { ny - 1 };
                        let p_cell_idx = lay.pid(i, cj);
                        let p_cell = w[p_cell_idx];
                        let v_nbr_idx = lay.vid(i, if j == 0 { 1 } else { ny - 1 });
                        let v_nbr = w[v_nbr_idx];

                        if j == ny {
                            res[row] += (p_out_pa - p_cell) / (0.5 * dy);
                            push_j(need_jac, &mut trips, row, p_cell_idx, -1.0 / (0.5 * dy));
                        } else {
                            res[row] += (p_cell - p_out_pa) / (0.5 * dy);
                            push_j(need_jac, &mut trips, row, p_cell_idx, 1.0 / (0.5 * dy));
                        }
                        let cy = mu / (0.5 * dy * dy);
                        res[row] += cy * (v_c - v_nbr) + av_ij * v_c;
                        push_j(need_jac, &mut trips, row, row, cy + av_ij);
                        push_j(need_jac, &mut trips, row, v_nbr_idx, -cy);

                        let cx = mu * inv_dx2;
                        if i < nx - 1 {
                            let v_e_idx = lay.vid(i + 1, j);
                            res[row] += cx * (v_c - w[v_e_idx]);
                            push_j(need_jac, &mut trips, row, row, cx);
                            push_j(need_jac, &mut trips, row, v_e_idx, -cx);
                        } else {
                            let e_bc = prob.east_bc[cj];
                            let v_w_idx = lay.vid(i - 1, j);
                            add_tang_diff_side(&mut res, &mut trips, need_jac, mu, use_quad_wall, e_bc, e_bc, v_c, w[v_w_idx], row, v_w_idx, row, dx, nx);
                        }
                        if i > 0 {
                            let v_w_idx = lay.vid(i - 1, j);
                            res[row] += cx * (v_c - w[v_w_idx]);
                            push_j(need_jac, &mut trips, row, row, cx);
                            push_j(need_jac, &mut trips, row, v_w_idx, -cx);
                        } else {
                            let w_bc = prob.west_bc[cj];
                            let v_e_idx = lay.vid(i + 1, j);
                            add_tang_diff_side(&mut res, &mut trips, need_jac, mu, use_quad_wall, w_bc, w_bc, v_c, w[v_e_idx], row, v_e_idx, row, dx, nx);
                        }

                        if rho_f > 0.0 {
                            let v_mid = 0.5 * (v_nbr + v_c);
                            let (s_m, ds_m) = smooth_abs_and_deriv(v_mid, eps_u);
                            let vp_m = 0.5 * (v_mid + s_m);
                            let vm_m = 0.5 * (v_mid - s_m);
                            let dvp_m = 0.5 * (1.0 + ds_m);
                            let dvm_m = 0.5 * (1.0 - ds_m);
                            let inv_h = 1.0 / (0.5 * dy);
                            if j == ny {
                                let fm = rho_f * (vp_m * v_nbr + vm_m * v_c);
                                let dfm_dnbr = rho_f * (vp_m + 0.5 * (dvp_m * v_nbr + dvm_m * v_c));
                                let dfm_dc = rho_f * (vm_m + 0.5 * (dvp_m * v_nbr + dvm_m * v_c));
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(v_c, 1.0, eps_u);
                                let fn_v = rho_f * v_eff * v_c;
                                let dfn_dc = rho_f * (dv_eff * v_c + v_eff);
                                res[row] += inv_h * (fn_v - fm);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfn_dc - dfm_dc));
                                push_j(need_jac, &mut trips, row, v_nbr_idx, -inv_h * dfm_dnbr);
                            } else {
                                let fm = rho_f * (vp_m * v_c + vm_m * v_nbr);
                                let dfm_dc = rho_f * (vp_m + 0.5 * (dvp_m * v_c + dvm_m * v_nbr));
                                let dfm_dnbr = rho_f * (vm_m + 0.5 * (dvp_m * v_c + dvm_m * v_nbr));
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(v_c, -1.0, eps_u);
                                let fs_v = rho_f * v_eff * v_c;
                                let dfs_dc = rho_f * (dv_eff * v_c + v_eff);
                                res[row] += inv_h * (fm - fs_v);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfm_dc - dfs_dc));
                                push_j(need_jac, &mut trips, row, v_nbr_idx, inv_h * dfm_dnbr);
                            }
                        }
                    }
                }
                continue;
            }

            // Interior v(i, j): 1 <= j <= ny - 1
            let p_n_idx = lay.pid(i, j);
            let p_s_idx = lay.pid(i, j - 1);
            res[row] += (w[p_n_idx] - w[p_s_idx]) * inv_dy + av_ij * v_c;
            push_j(need_jac, &mut trips, row, p_n_idx, inv_dy);
            push_j(need_jac, &mut trips, row, p_s_idx, -inv_dy);
            push_j(need_jac, &mut trips, row, row, av_ij);

            let v_n_idx = lay.vid(i, j + 1);
            let v_s_idx = lay.vid(i, j - 1);
            let cy = mu * inv_dy2;
            res[row] += cy * (2.0 * v_c - w[v_n_idx] - w[v_s_idx]);
            push_j(need_jac, &mut trips, row, row, 2.0 * cy);
            push_j(need_jac, &mut trips, row, v_n_idx, -cy);
            push_j(need_jac, &mut trips, row, v_s_idx, -cy);

            let cx = mu * inv_dx2;
            if i < nx - 1 {
                let v_e_idx = lay.vid(i + 1, j);
                res[row] += cx * (v_c - w[v_e_idx]);
                push_j(need_jac, &mut trips, row, row, cx);
                push_j(need_jac, &mut trips, row, v_e_idx, -cx);
            } else {
                let v_w_idx = lay.vid(i - 1, j);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.east_bc[j - 1],
                    prob.east_bc[j],
                    v_c,
                    w[v_w_idx],
                    row,
                    v_w_idx,
                    row,
                    dx,
                    nx,
                );
            }
            if i > 0 {
                let v_w_idx = lay.vid(i - 1, j);
                res[row] += cx * (v_c - w[v_w_idx]);
                push_j(need_jac, &mut trips, row, row, cx);
                push_j(need_jac, &mut trips, row, v_w_idx, -cx);
            } else {
                let v_e_idx = lay.vid(i + 1, j);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.west_bc[j - 1],
                    prob.west_bc[j],
                    v_c,
                    w[v_e_idx],
                    row,
                    v_e_idx,
                    row,
                    dx,
                    nx,
                );
            }

            if rho_f > 0.0 {
                let v_n = w[v_n_idx];
                let vn_avg = 0.5 * (v_c + v_n);
                let (sn, dsn) = smooth_abs_and_deriv(vn_avg, eps_u);
                let vnp = 0.5 * (vn_avg + sn);
                let vnm = 0.5 * (vn_avg - sn);
                let dvnp = 0.5 * (1.0 + dsn);
                let dvnm = 0.5 * (1.0 - dsn);
                let fn_v = rho_f * (vnp * v_c + vnm * v_n);
                let dfn_dc = rho_f * (vnp + 0.5 * (dvnp * v_c + dvnm * v_n));
                let dfn_dn = rho_f * (vnm + 0.5 * (dvnp * v_c + dvnm * v_n));

                let v_s = w[v_s_idx];
                let vs_avg = 0.5 * (v_s + v_c);
                let (ss, dss) = smooth_abs_and_deriv(vs_avg, eps_u);
                let vsp = 0.5 * (vs_avg + ss);
                let vsm = 0.5 * (vs_avg - ss);
                let dvsp = 0.5 * (1.0 + dss);
                let dvsm = 0.5 * (1.0 - dss);
                let fs_v = rho_f * (vsp * v_s + vsm * v_c);
                let dfs_ds = rho_f * (vsp + 0.5 * (dvsp * v_s + dvsm * v_c));
                let dfs_dc = rho_f * (vsm + 0.5 * (dvsp * v_s + dvsm * v_c));

                res[row] += inv_dy * (fn_v - fs_v);
                push_j(need_jac, &mut trips, row, row, inv_dy * (dfn_dc - dfs_dc));
                push_j(need_jac, &mut trips, row, v_n_idx, inv_dy * dfn_dn);
                push_j(need_jac, &mut trips, row, v_s_idx, -inv_dy * dfs_ds);

                let ub_e_idx = lay.uid(i + 1, j - 1);
                let ut_e_idx = lay.uid(i + 1, j);
                let ue_avg = 0.5 * (w[ub_e_idx] + w[ut_e_idx]);
                if i < nx - 1 {
                    let v_e_idx = lay.vid(i + 1, j);
                    let v_e = w[v_e_idx];
                    let (se, dse) = smooth_abs_and_deriv(ue_avg, eps_u);
                    let uep = 0.5 * (ue_avg + se);
                    let uem = 0.5 * (ue_avg - se);
                    let duep = 0.5 * (1.0 + dse);
                    let duem = 0.5 * (1.0 - dse);
                    let fe = rho_f * (uep * v_c + uem * v_e);
                    res[row] += inv_dx * fe;
                    push_j(need_jac, &mut trips, row, row, inv_dx * rho_f * uep);
                    push_j(need_jac, &mut trips, row, v_e_idx, inv_dx * rho_f * uem);
                    let dfe_du = rho_f * 0.5 * (duep * v_c + duem * v_e);
                    push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * dfe_du);
                    push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * dfe_du);
                } else {
                    for bc_s in [prob.east_bc[j - 1], prob.east_bc[j]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(ue_avg, 1.0, eps_u);
                                let fe = 0.5 * rho_f * u_eff * v_c;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, row, inv_dx * 0.5 * rho_f * u_eff);
                                let dfe_du = inv_dx * 0.25 * rho_f * du_eff * v_c;
                                push_j(need_jac, &mut trips, row, ub_e_idx, dfe_du);
                                push_j(need_jac, &mut trips, row, ut_e_idx, dfe_du);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fe = 0.5 * rho_f * ue_avg * v_c;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, row, inv_dx * 0.5 * rho_f * ue_avg);
                                push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * 0.25 * rho_f * v_c);
                                push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * 0.25 * rho_f * v_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let v_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fe = 0.5 * rho_f * ue_avg * v_b;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * 0.25 * rho_f * v_b);
                                push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * 0.25 * rho_f * v_b);
                            }
                        }
                    }
                }

                let ub_w_idx = lay.uid(i, j - 1);
                let ut_w_idx = lay.uid(i, j);
                let uw_avg = 0.5 * (w[ub_w_idx] + w[ut_w_idx]);
                if i > 0 {
                    let v_w_idx = lay.vid(i - 1, j);
                    let v_w = w[v_w_idx];
                    let (sw, dsw) = smooth_abs_and_deriv(uw_avg, eps_u);
                    let uwp = 0.5 * (uw_avg + sw);
                    let uwm = 0.5 * (uw_avg - sw);
                    let duwp = 0.5 * (1.0 + dsw);
                    let duwm = 0.5 * (1.0 - dsw);
                    let fw = rho_f * (uwp * v_w + uwm * v_c);
                    res[row] -= inv_dx * fw;
                    push_j(need_jac, &mut trips, row, row, -inv_dx * rho_f * uwm);
                    push_j(need_jac, &mut trips, row, v_w_idx, -inv_dx * rho_f * uwp);
                    let dfw_du = rho_f * 0.5 * (duwp * v_w + duwm * v_c);
                    push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * dfw_du);
                    push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * dfw_du);
                } else {
                    for bc_s in [prob.west_bc[j - 1], prob.west_bc[j]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(uw_avg, -1.0, eps_u);
                                let fw = 0.5 * rho_f * u_eff * v_c;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, row, -inv_dx * 0.5 * rho_f * u_eff);
                                let dfw_du = -inv_dx * 0.25 * rho_f * du_eff * v_c;
                                push_j(need_jac, &mut trips, row, ub_w_idx, dfw_du);
                                push_j(need_jac, &mut trips, row, ut_w_idx, dfw_du);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fw = 0.5 * rho_f * uw_avg * v_c;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, row, -inv_dx * 0.5 * rho_f * uw_avg);
                                push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * 0.25 * rho_f * v_c);
                                push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * 0.25 * rho_f * v_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let v_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fw = 0.5 * rho_f * uw_avg * v_b;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * 0.25 * rho_f * v_b);
                                push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * 0.25 * rho_f * v_b);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Continuity equations (-div u = 0)
    for i in 0..nx {
        for j in 0..ny {
            let row = lay.pid(i, j);
            if pin_pressure && i == 0 && j == 0 {
                res[row] = inv_dx * w[row];
                push_j(need_jac, &mut trips, row, row, inv_dx);
                continue;
            }
            let ue = lay.uid(i + 1, j);
            let uw = lay.uid(i, j);
            let vn = lay.vid(i, j + 1);
            let vs = lay.vid(i, j);
            res[row] = -(w[ue] - w[uw]) * inv_dx - (w[vn] - w[vs]) * inv_dy;
            push_j(need_jac, &mut trips, row, ue, -inv_dx);
            push_j(need_jac, &mut trips, row, uw, inv_dx);
            push_j(need_jac, &mut trips, row, vn, -inv_dy);
            push_j(need_jac, &mut trips, row, vs, inv_dy);
        }
    }

    (res, trips)
}

#[allow(clippy::too_many_arguments)]
fn run_newton_at(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    au: &[f64],
    av: &[f64],
    w_init: &[f64],
    conv_scale: f64,
    tol: f64,
    max_iter: usize,
    max_ls: usize,
    r_base: f64,
    need_final_lu: bool,
    sym_ns: &mut LuCache<f64>,
    total_iters: &mut usize,
) -> Result<(Vec<f64>, Option<Lu<usize, f64>>, f64, bool, usize), String> {
    let mut wk = w_init.to_vec();
    let (rk0, _) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, false);
    let mut nr = l2_norm(&rk0);
    let r_ref = nr.max(r_base);
    if r_ref == 0.0 {
        let lu_opt = if need_final_lu {
            let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
            Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
        } else {
            None
        };
        return Ok((wk, lu_opt, nr, true, 0));
    }
    let abs_cap = if tol <= 1e-10 {
        1e-10_f64.max(1e-14 * r_ref)
    } else {
        f64::INFINITY
    };
    let target = (tol * r_ref).min(abs_cap);
    let mut iters_used = 0usize;
    for _ in 0..max_iter {
        if nr <= target || nr <= 1e-14 * r_ref {
            let lu_opt = if need_final_lu {
                let (_, jk) =
                    eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
                Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
            } else {
                None
            };
            return Ok((wk, lu_opt, nr, true, iters_used));
        }
        let (rk_j, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
        let lu_k = sym_ns.factor_triplets(lay.nw, 0, &jk)?;
        let dw = lu_solve_col(&lu_k, &rk_j, false, LU_ERR_MSG)?;
        *total_iters += 1;
        iters_used += 1;

        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut w_cand = vec![0.0; lay.nw];
        for _ls in 0..max_ls.max(1) {
            for k in 0..lay.nw {
                w_cand[k] = wk[k] - step * dw[k];
            }
            let (rc, _) = eval_flow_residual_and_jac(prob, lay, &w_cand, au, av, conv_scale, false);
            let nrc = l2_norm(&rc);
            if nrc.is_finite() && nrc < (1.0 - 1e-4 * step) * nr {
                wk.copy_from_slice(&w_cand);
                nr = nrc;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            let ok_stall = if (conv_scale - 1.0).abs() < 1e-12 {
                nr <= (tol * 10.0).max(1e-9) * r_ref
            } else {
                nr <= 1e-7 * r_ref
            };
            let lu_opt = if need_final_lu && ok_stall {
                let (_, jk) =
                    eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
                Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
            } else {
                None
            };
            return Ok((wk, lu_opt, nr, ok_stall, iters_used));
        }
    }
    let ok_fin = if (conv_scale - 1.0).abs() < 1e-12 {
        nr <= target || nr <= 1e-10 * r_ref
    } else {
        nr <= 1e-7 * r_ref
    };
    let lu_opt = if need_final_lu && ok_fin {
        let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
        Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
    } else {
        None
    };
    Ok((wk, lu_opt, nr, ok_fin, iters_used))
}

fn solve_primal_flow(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    au: &[f64],
    av: &[f64],
    need_flow_lu: bool,
    cache: &mut FluidChtSolverCache,
) -> Result<(Vec<f64>, Option<Lu<usize, f64>>, usize, f64), String> {
    let zeros = vec![0.0; lay.nw];

    if !prob.include_convection || prob.rho_fluid_kg_m3 <= 0.0 {
        let mut w = zeros;
        let (r0, j0) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, true);
        let lu0 = cache.sym_stokes.factor_triplets(lay.nw, 0, &j0)?;
        let dw0 = lu_solve_col(&lu0, &r0, false, LU_ERR_MSG)?;
        for k in 0..lay.nw {
            w[k] -= dw0[k];
        }
        let (r_fin, _) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, false);
        cache.warm_w = Some(w.clone());
        return Ok((w, need_flow_lu.then_some(lu0), 1, l2_norm(&r_fin)));
    }

    let (r_zero, _) = eval_flow_residual_and_jac(prob, lay, &zeros, au, av, 0.0, false);
    let r_base = l2_norm(&r_zero);
    let tol = prob.solver_opts.newton_tol.max(1e-13);
    let max_iter = prob.solver_opts.newton_max_iter.max(5);
    let mut total_iters = 0usize;

    // Try warm-start first before assembling/factoring Stokes.
    if let Some(warm_w) = cache.warm_w.clone()
        && warm_w.len() == lay.nw
    {
        if let Ok((w_ok, lu_ok, nr, true, _)) = run_newton_at(
            prob,
            lay,
            au,
            av,
            &warm_w,
            1.0,
            tol,
            max_iter,
            8,
            r_base,
            need_flow_lu,
            &mut cache.sym_ns,
            &mut total_iters,
        ) {
            cache.warm_w = Some(w_ok.clone());
            return Ok((w_ok, lu_ok, total_iters, nr));
        }
    }

    let mut w = zeros;
    let (r0, j0) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, true);
    let lu0 = cache.sym_stokes.factor_triplets(lay.nw, 0, &j0)?;
    let dw0 = lu_solve_col(&lu0, &r0, false, LU_ERR_MSG)?;
    for k in 0..lay.nw {
        w[k] -= dw0[k];
    }
    total_iters += 1;

    let (w_st, lu_st, nr_st, ok_st, _) = run_newton_at(
        prob,
        lay,
        au,
        av,
        &w,
        1.0,
        tol,
        max_iter,
        8,
        r_base,
        need_flow_lu,
        &mut cache.sym_ns,
        &mut total_iters,
    )?;
    if ok_st {
        cache.warm_w = Some(w_st.clone());
        return Ok((w_st, lu_st, total_iters, nr_st));
    }

    // Adaptive continuation step-halving from Stokes solution (rollback to w_prev on failure).
    let mut w_prev = w;
    let mut cs_cur = 0.0_f64;
    let mut step = 0.25_f64;
    let min_step = 1e-3_f64;
    while cs_cur < 1.0 - 1e-12 {
        let cs_next = (cs_cur + step).min(1.0);
        let is_final_stage = (cs_next - 1.0).abs() < 1e-12;
        // Use compact backtracking [1, 0.5, 0.25, 0.125, 0.0625] for continuation steps,
        // expanding line-search depth only when already at min_step.
        let max_ls = if step > 1.5 * min_step { 5 } else { 14 };
        let (wn, lun, nr, ok, iters_used) = run_newton_at(
            prob,
            lay,
            au,
            av,
            &w_prev,
            cs_next,
            tol,
            max_iter,
            max_ls,
            r_base,
            need_flow_lu && is_final_stage,
            &mut cache.sym_ns,
            &mut total_iters,
        )?;
        if ok {
            w_prev = wn;
            cs_cur = cs_next;
            if is_final_stage {
                cache.warm_w = Some(w_prev.clone());
                return Ok((w_prev, lun, total_iters, nr));
            }
            if iters_used <= 6 && step < 0.25 {
                step = (step * 2.0).min(0.5);
            }
        } else {
            step *= 0.5;
            if step < min_step {
                return Err(format!(
                    "Navier-Stokes Newton continuation failed at conv_scale={cs_next:.4} (res={nr:.3e})"
                ));
            }
        }
    }
    unreachable!()
}

// =================================================================================================
// Energy Equation Assembly & Primal Solve
// =================================================================================================

struct EnergyAssembly {
    t_cell: Vec<f64>,
    theta_t: Vec<f64>,
    lu_t: Option<Lu<usize, f64>>,
    kc: Vec<f64>,
    dkc: Vec<f64>,
    dq_vol: Vec<f64>,
    energy_imbalance_rel: f64,
}

#[inline]
fn objective_depends_on_temp(obj: FluidChtObjective) -> bool {
    match obj {
        FluidChtObjective::PowerDissipation
        | FluidChtObjective::PressureDrop
        | FluidChtObjective::OutletUniformity => false,
        FluidChtObjective::WeightedPareto { w_tks, .. } => w_tks != 0.0,
        FluidChtObjective::MeanHeatedTemp
        | FluidChtObjective::KsPeakTemp
        | FluidChtObjective::ThermalCompliance => true,
    }
}

fn is_problem_isothermal(prob: &FluidChtProblem) -> bool {
    let t_ref = prob.t_inlet_ref_k;
    let no_sources = prob.q_base_w_m2.iter().all(|&q| q == 0.0)
        && prob.q_solid_w_m3.iter().all(|&q| q == 0.0)
        && prob.q_fluid_w_m3.iter().all(|&q| q == 0.0);
    if !no_sources {
        return false;
    }
    prob.west_tbc
        .iter()
        .chain(&prob.east_tbc)
        .chain(&prob.south_tbc)
        .chain(&prob.north_tbc)
        .all(|&tbc| match tbc {
            ThermalBoundaryBc::Adiabatic => true,
            ThermalBoundaryBc::FixedTemp { temp_k } => temp_k == t_ref,
            ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => q_in_w_m2 == 0.0,
            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => h_w_m2k <= 0.0 || t_amb_k == t_ref,
        })
}

fn solve_primal_energy(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    w: &[f64],
    rho_bar: &[f64],
    cache: &mut FluidChtSolverCache,
) -> Result<EnergyAssembly, String> {
    let nx = lay.nx;
    let ny = lay.ny;
    let nc = lay.nc;
    let dx = prob.dx();
    let dy = prob.dy();
    let tz = prob.depth_m;
    let ax = dy * tz;
    let ay = dx * tz;
    let vcell = dx * dy * tz;
    let rcp = if prob.include_convection {
        prob.rho_fluid_kg_m3 * prob.cp_j_kgk
    } else {
        0.0
    };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let t_shift = prob.t_inlet_ref_k;

    let mut kc = Vec::with_capacity(nc);
    let mut dkc = Vec::with_capacity(nc);
    for &r in rho_bar {
        let (k, dk) = prob.k_law.eval(r, prob.k_solid_w_mk, prob.k_fluid_w_mk);
        kc.push(k);
        dkc.push(dk);
    }

    let mut diag = vec![0.0; nc];
    let mut rhs = vec![0.0; nc];
    let mut dq_vol = Vec::with_capacity(nc);
    let mut q_gen_total = 0.0;
    for c in 0..nc {
        let r = rho_bar[c];
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * r;
        dq_vol.push(prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]);
        let q_c = qv * vcell + prob.q_base_w_m2[c] * (dx * dy);
        rhs[c] += q_c;
        q_gen_total += q_c;
    }

    let mut trips = Vec::with_capacity(nc * 5);

    // Interior x-faces
    for i in 1..nx {
        for j in 0..ny {
            let cl = lay.cid(i - 1, j);
            let cr = lay.cid(i, j);
            let u = w[lay.uid(i, j)];
            let c_adv = rcp * ax * u;
            let eps_c = rcp * ax * eps_u;
            let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
            let cp = 0.5 * (c_adv + sc);
            let cm = 0.5 * (c_adv - sc);
            let kf = 2.0 * kc[cl] * kc[cr] / (kc[cl] + kc[cr]).max(1e-30);
            let g = kf * ax / dx;

            diag[cl] += cp + g;
            trips.push(Triplet::new(cl, cr, cm - g));
            diag[cr] += -cm + g;
            trips.push(Triplet::new(cr, cl, -cp - g));
        }
    }

    // Interior y-faces
    for i in 0..nx {
        for j in 1..ny {
            let cb = lay.cid(i, j - 1);
            let ct = lay.cid(i, j);
            let v = w[lay.vid(i, j)];
            let c_adv = rcp * ay * v;
            let eps_c = rcp * ay * eps_u;
            let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
            let cp = 0.5 * (c_adv + sc);
            let cm = 0.5 * (c_adv - sc);
            let kf = 2.0 * kc[cb] * kc[ct] / (kc[cb] + kc[ct]).max(1e-30);
            let g = kf * ay / dy;

            diag[cb] += cp + g;
            trips.push(Triplet::new(cb, ct, cm - g));
            diag[ct] += -cm + g;
            trips.push(Triplet::new(ct, cb, -cp - g));
        }
    }

    // Boundary thermal faces (using shifted temperature theta_T = T - t_shift)
    let mut add_bface = |c: usize, tbc: ThermalBoundaryBc, vel_out: f64, area_f: f64, dn: f64| {
        let c_adv = rcp * area_f * vel_out;
        let eps_c = rcp * area_f * eps_u;
        let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
        let cp = 0.5 * (c_adv + sc);
        let cm = 0.5 * (c_adv - sc);
        match tbc {
            ThermalBoundaryBc::FixedTemp { temp_k } => {
                let dtheta = temp_k - t_shift;
                let gb = 2.0 * kc[c] * area_f / dn;
                diag[c] += cp + gb;
                rhs[c] += -cm * dtheta + gb * dtheta;
            }
            ThermalBoundaryBc::Adiabatic => {
                diag[c] += cp;
                // Backflow temperature assumed at t_inlet_ref_k (dtheta = 0.0)
            }
            ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                diag[c] += cp;
                rhs[c] += q_in_w_m2 * area_f;
            }
            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                let gw = 2.0 * kc[c] / dn;
                let u_eff = if h_w_m2k <= 0.0 {
                    0.0
                } else {
                    (h_w_m2k * gw) / (h_w_m2k + gw).max(1e-30)
                };
                diag[c] += cp + u_eff * area_f;
                rhs[c] += u_eff * area_f * (t_amb_k - t_shift);
            }
        }
    };

    for j in 0..ny {
        add_bface(lay.cid(0, j), prob.west_tbc[j], -w[lay.uid(0, j)], ax, dx);
        add_bface(lay.cid(nx - 1, j), prob.east_tbc[j], w[lay.uid(nx, j)], ax, dx);
    }
    for i in 0..nx {
        add_bface(lay.cid(i, 0), prob.south_tbc[i], -w[lay.vid(i, 0)], ay, dy);
        add_bface(lay.cid(i, ny - 1), prob.north_tbc[i], w[lay.vid(i, ny)], ay, dy);
    }

    // Add tiny diagonal floor only if the thermal system is completely isolated (pure Neumann/adiabatic)
    let has_thermal_anchor = prob
        .west_tbc
        .iter()
        .chain(&prob.east_tbc)
        .chain(&prob.south_tbc)
        .chain(&prob.north_tbc)
        .any(|tbc| {
            matches!(
                tbc,
                ThermalBoundaryBc::FixedTemp { .. } | ThermalBoundaryBc::Robin { .. }
            )
        })
        || (rcp > 0.0 && prob.has_outlet());

    if !has_thermal_anchor {
        diag[0] += 1e-9;
    }

    for c in 0..nc {
        trips.push(Triplet::new(c, c, diag[c]));
    }

    let lu_t = cache.sym_temp.factor_triplets(nc, 0, &trips)?;
    let theta_t = lu_solve_col(&lu_t, &rhs, false, LU_ERR_MSG)?;
    let t_cell: Vec<f64> = theta_t.iter().map(|&d| d + t_shift).collect();

    // First-law energy conservation audit
    let mut net_out_e = 0.0;
    let mut flux_in_b = 0.0;
    let mut audit_bface = |c: usize, tbc: ThermalBoundaryBc, vel_out: f64, area_f: f64, dn: f64| {
        let c_adv = rcp * area_f * vel_out;
        let eps_c = rcp * area_f * eps_u;
        let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
        let cp = 0.5 * (c_adv + sc);
        let cm = 0.5 * (c_adv - sc);
        let tc = theta_t[c];
        match tbc {
            ThermalBoundaryBc::FixedTemp { temp_k } => {
                let dth = temp_k - t_shift;
                let gb = 2.0 * kc[c] * area_f / dn;
                net_out_e += cp * tc + cm * dth + gb * (tc - dth);
            }
            ThermalBoundaryBc::Adiabatic => {
                net_out_e += cp * tc;
            }
            ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                net_out_e += cp * tc;
                flux_in_b += q_in_w_m2 * area_f;
            }
            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                let gw = 2.0 * kc[c] / dn;
                let u_eff = if h_w_m2k <= 0.0 {
                    0.0
                } else {
                    (h_w_m2k * gw) / (h_w_m2k + gw).max(1e-30)
                };
                net_out_e += cp * tc + u_eff * area_f * (tc - (t_amb_k - t_shift));
            }
        }
    };
    for j in 0..ny {
        audit_bface(lay.cid(0, j), prob.west_tbc[j], -w[lay.uid(0, j)], ax, dx);
        audit_bface(lay.cid(nx - 1, j), prob.east_tbc[j], w[lay.uid(nx, j)], ax, dx);
    }
    for i in 0..nx {
        audit_bface(lay.cid(i, 0), prob.south_tbc[i], -w[lay.vid(i, 0)], ay, dy);
        audit_bface(lay.cid(i, ny - 1), prob.north_tbc[i], w[lay.vid(i, ny)], ay, dy);
    }
    let q_total_in = q_gen_total + flux_in_b;
    let energy_scale = q_total_in.abs().max(net_out_e.abs()).max(1e-12);
    let energy_imbalance_rel = (net_out_e - q_total_in).abs() / energy_scale;

    Ok(EnergyAssembly {
        t_cell,
        theta_t,
        lu_t: Some(lu_t),
        kc,
        dkc,
        dq_vol,
        energy_imbalance_rel,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvalGradMode {
    None,
    ObjectiveOnly,
    AllSensitivities,
    DpAndTks,
}

struct CachedFluidChtPrimal {
    rho_phys: Vec<f64>,
    q_brinkman: f64,
    energy_solved: bool,
    dalpha_c: Vec<f64>,
    au: Vec<f64>,
    av: Vec<f64>,
    w: Vec<f64>,
    lu_flow: Option<Lu<usize, f64>>,
    newton_iters: usize,
    flow_residual_norm: f64,
    energy: EnergyAssembly,
}

// =================================================================================================
// Primal Evaluation + Exact Coupled Discrete Adjoint
// =================================================================================================

/// Evaluates steady 2D MAC Darcy–Brinkman fluid flow and CHT energy equations on `rho_phys`,
/// optionally solving the exact coupled discrete adjoints (`d_objective_drho` and individual
/// functional sensitivities).
pub fn eval_fluid_cht(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    need_grads: bool,
    cache: &mut FluidChtSolverCache,
) -> Result<FluidChtEval, String> {
    let mode = if need_grads {
        EvalGradMode::ObjectiveOnly
    } else {
        EvalGradMode::None
    };
    eval_fluid_cht_inner(prob, rho_phys, mode, false, cache, None)
}

fn eval_fluid_cht_inner(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    mode: EvalGradMode,
    force_flow_lu: bool,
    cache: &mut FluidChtSolverCache,
    primal_cache: Option<&mut Option<CachedFluidChtPrimal>>,
) -> Result<FluidChtEval, String> {
    prob.validate()?;
    let nc = prob.n_cells();
    if rho_phys.len() != nc {
        return Err(format!(
            "rho_phys length {} != n_cells {nc}",
            rho_phys.len()
        ));
    }

    let lay = MacLayout::new(prob.nx, prob.ny);
    let nx = lay.nx;
    let ny = lay.ny;
    let dx = prob.dx();
    let dy = prob.dy();
    let tz = prob.depth_m;
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let ax = dy * tz;
    let ay = dx * tz;
    let vcell = dx * dy * tz;

    let need_grads = mode != EvalGradMode::None;
    let need_energy_solve = matches!(
        mode,
        EvalGradMode::AllSensitivities | EvalGradMode::DpAndTks
    ) || objective_depends_on_temp(prob.objective)
        || !is_problem_isothermal(prob);

    let mut local_slot: Option<CachedFluidChtPrimal> = None;
    let slot = primal_cache.unwrap_or(&mut local_slot);
    let cache_hit = slot.as_ref().is_some_and(|cp| {
        cp.q_brinkman == prob.q_brinkman
            && cp.rho_phys == rho_phys
            && (!need_energy_solve || cp.energy_solved)
    });

    if !cache_hit {
        let (_alpha_c, dalpha_c, au, av) = eval_alpha_and_faces(prob, &lay, rho_phys);
        let (w, lu_flow, newton_iters, flow_residual_norm) =
            solve_primal_flow(prob, &lay, &au, &av, need_grads || force_flow_lu, cache)?;
        let energy = if need_energy_solve {
            solve_primal_energy(prob, &lay, &w, rho_phys, cache)?
        } else {
            EnergyAssembly {
                t_cell: vec![prob.t_inlet_ref_k; nc],
                theta_t: vec![0.0; nc],
                lu_t: None,
                kc: Vec::new(),
                dkc: Vec::new(),
                dq_vol: vec![0.0; nc],
                energy_imbalance_rel: 0.0,
            }
        };
        *slot = Some(CachedFluidChtPrimal {
            rho_phys: rho_phys.to_vec(),
            q_brinkman: prob.q_brinkman,
            energy_solved: need_energy_solve,
            dalpha_c,
            au,
            av,
            w,
            lu_flow,
            newton_iters,
            flow_residual_norm,
            energy,
        });
    }

    let cp = slot.as_mut().expect("primal cache populated");
    if (need_grads || force_flow_lu) && cp.lu_flow.is_none() {
        let (_, j_fin) =
            eval_flow_residual_and_jac(prob, &lay, &cp.w, &cp.au, &cp.av, 1.0, true);
        let sym_slot = if !prob.include_convection || prob.rho_fluid_kg_m3 <= 0.0 {
            &mut cache.sym_stokes
        } else {
            &mut cache.sym_ns
        };
        cp.lu_flow = Some(sym_slot.factor_triplets(lay.nw, 0, &j_fin)?);
    }

    let w = &cp.w;
    let au = &cp.au;
    let av = &cp.av;
    let dalpha_c = &cp.dalpha_c;
    let energy = &cp.energy;
    let newton_iters = cp.newton_iters;
    let flow_residual_norm = cp.flow_residual_norm;

    let u_faces = w[0..lay.nu].to_vec();
    let v_faces = w[lay.nu..lay.nu + lay.nv].to_vec();
    let p_cell = w[lay.nu + lay.nv..lay.nw].to_vec();

    let mut u_cell = vec![0.0; nc];
    let mut v_cell = vec![0.0; nc];
    for i in 0..nx {
        for j in 0..ny {
            let c = lay.cid(i, j);
            u_cell[c] = 0.5 * (w[lay.uid(i, j)] + w[lay.uid(i + 1, j)]);
            v_cell[c] = 0.5 * (w[lay.vid(i, j)] + w[lay.vid(i, j + 1)]);
        }
    }

    // ---- Objective 1: Viscous + Brinkman Power Dissipation Phi [W] ----
    let mut phi_brink = 0.0_f64;
    let mut dphi_dw = vec![0.0; lay.nw];
    let mut dphi_drho_direct = vec![0.0; nc];

    for i in 0..=nx {
        for j in 0..ny {
            let idx = lay.uid(i, j);
            let u = w[idx];
            let wf = if i == 0 || i == nx { 0.5 } else { 1.0 };
            let au_ij = au[i * ny + j];
            phi_brink += wf * vcell * au_ij * u * u;
            dphi_dw[idx] += 2.0 * wf * vcell * au_ij * u;
            if i > 0 && i < nx {
                let c0 = lay.cid(i - 1, j);
                let c1 = lay.cid(i, j);
                dphi_drho_direct[c0] += 0.5 * wf * vcell * u * u * dalpha_c[c0];
                dphi_drho_direct[c1] += 0.5 * wf * vcell * u * u * dalpha_c[c1];
            } else if i == 0 {
                let c0 = lay.cid(0, j);
                dphi_drho_direct[c0] += wf * vcell * u * u * dalpha_c[c0];
            } else {
                let c0 = lay.cid(nx - 1, j);
                dphi_drho_direct[c0] += wf * vcell * u * u * dalpha_c[c0];
            }
        }
    }
    for i in 0..nx {
        for j in 0..=ny {
            let idx = lay.vid(i, j);
            let v = w[idx];
            let wf = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let av_ij = av[i * (ny + 1) + j];
            phi_brink += wf * vcell * av_ij * v * v;
            dphi_dw[idx] += 2.0 * wf * vcell * av_ij * v;
            if j > 0 && j < ny {
                let c0 = lay.cid(i, j - 1);
                let c1 = lay.cid(i, j);
                dphi_drho_direct[c0] += 0.5 * wf * vcell * v * v * dalpha_c[c0];
                dphi_drho_direct[c1] += 0.5 * wf * vcell * v * v * dalpha_c[c1];
            } else if j == 0 {
                let c0 = lay.cid(i, 0);
                dphi_drho_direct[c0] += wf * vcell * v * v * dalpha_c[c0];
            } else {
                let c0 = lay.cid(i, ny - 1);
                dphi_drho_direct[c0] += wf * vcell * v * v * dalpha_c[c0];
            }
        }
    }

    let mut phi_visc = 0.0_f64;
    let mu = prob.mu_pa_s;
    for i in 0..nx {
        for j in 0..ny {
            let ue = lay.uid(i + 1, j);
            let uw = lay.uid(i, j);
            let vn = lay.vid(i, j + 1);
            let vs = lay.vid(i, j);
            let ux = (w[ue] - w[uw]) * inv_dx;
            let vy = (w[vn] - w[vs]) * inv_dy;
            phi_visc += 2.0 * mu * vcell * (ux * ux + vy * vy);
            let dux = 4.0 * mu * vcell * ux * inv_dx;
            let dvy = 4.0 * mu * vcell * vy * inv_dy;
            dphi_dw[ue] += dux;
            dphi_dw[uw] -= dux;
            dphi_dw[vn] += dvy;
            dphi_dw[vs] -= dvy;
        }
    }

    let use_quad_wall = prob.solver_opts.use_quadratic_wall;
    let mut shear_terms: Vec<(usize, f64)> = Vec::with_capacity(6);
    for i in 0..=nx {
        for j in 0..=ny {
            let wx = if i == 0 || i == nx { 0.5 } else { 1.0 };
            let wy = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let area_v = wx * wy * vcell;
            shear_terms.clear();
            let mut const_g = 0.0;

            if j > 0 && j < ny {
                shear_terms.push((lay.uid(i, j), inv_dy));
                shear_terms.push((lay.uid(i, j - 1), -inv_dy));
            } else if j == 0 {
                let (b0, b1, count) = if i == 0 {
                    (prob.south_bc[0], prob.south_bc[0], 1)
                } else if i == nx {
                    (prob.south_bc[nx - 1], prob.south_bc[nx - 1], 1)
                } else {
                    (prob.south_bc[i - 1], prob.south_bc[i], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let uw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && ny >= 2 {
                                shear_terms.push((lay.uid(i, 0), frac * 3.0 * inv_dy));
                                shear_terms.push((lay.uid(i, 1), -frac * (1.0 / 3.0) * inv_dy));
                                const_g += -frac * (8.0 / 3.0) * uw * inv_dy;
                            } else {
                                shear_terms.push((lay.uid(i, 0), frac * 2.0 * inv_dy));
                                const_g += -frac * 2.0 * uw * inv_dy;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            } else {
                let (b0, b1, count) = if i == 0 {
                    (prob.north_bc[0], prob.north_bc[0], 1)
                } else if i == nx {
                    (prob.north_bc[nx - 1], prob.north_bc[nx - 1], 1)
                } else {
                    (prob.north_bc[i - 1], prob.north_bc[i], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let uw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && ny >= 2 {
                                shear_terms.push((lay.uid(i, ny - 1), -frac * 3.0 * inv_dy));
                                shear_terms
                                    .push((lay.uid(i, ny - 2), frac * (1.0 / 3.0) * inv_dy));
                                const_g += frac * (8.0 / 3.0) * uw * inv_dy;
                            } else {
                                shear_terms.push((lay.uid(i, ny - 1), -frac * 2.0 * inv_dy));
                                const_g += frac * 2.0 * uw * inv_dy;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }

            if i > 0 && i < nx {
                shear_terms.push((lay.vid(i, j), inv_dx));
                shear_terms.push((lay.vid(i - 1, j), -inv_dx));
            } else if i == 0 {
                let (b0, b1, count) = if j == 0 {
                    (prob.west_bc[0], prob.west_bc[0], 1)
                } else if j == ny {
                    (prob.west_bc[ny - 1], prob.west_bc[ny - 1], 1)
                } else {
                    (prob.west_bc[j - 1], prob.west_bc[j], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let vw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && nx >= 2 {
                                shear_terms.push((lay.vid(0, j), frac * 3.0 * inv_dx));
                                shear_terms.push((lay.vid(1, j), -frac * (1.0 / 3.0) * inv_dx));
                                const_g += -frac * (8.0 / 3.0) * vw * inv_dx;
                            } else {
                                shear_terms.push((lay.vid(0, j), frac * 2.0 * inv_dx));
                                const_g += -frac * 2.0 * vw * inv_dx;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            } else {
                let (b0, b1, count) = if j == 0 {
                    (prob.east_bc[0], prob.east_bc[0], 1)
                } else if j == ny {
                    (prob.east_bc[ny - 1], prob.east_bc[ny - 1], 1)
                } else {
                    (prob.east_bc[j - 1], prob.east_bc[j], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let vw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && nx >= 2 {
                                shear_terms.push((lay.vid(nx - 1, j), -frac * 3.0 * inv_dx));
                                shear_terms
                                    .push((lay.vid(nx - 2, j), frac * (1.0 / 3.0) * inv_dx));
                                const_g += frac * (8.0 / 3.0) * vw * inv_dx;
                            } else {
                                shear_terms.push((lay.vid(nx - 1, j), -frac * 2.0 * inv_dx));
                                const_g += frac * 2.0 * vw * inv_dx;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }

            let mut gval = const_g;
            for &(idx, c) in &shear_terms {
                gval += c * w[idx];
            }
            phi_visc += mu * area_v * gval * gval;
            let dg = 2.0 * mu * area_v * gval;
            for &(idx, c) in &shear_terms {
                dphi_dw[idx] += dg * c;
            }
        }
    }
    let power_dissipation_w = phi_brink + phi_visc;

    // ---- Objective 2: Flux-Weighted Pressure Drop \Delta P [Pa] ----
    let mut ddp_dw = vec![0.0; lay.nw];
    let mut in_entries: Vec<(usize, Option<usize>, f64)> = Vec::new();
    let mut in_weight_sum = 0.0_f64;
    let mut mass_in_m3_s = 0.0_f64;
    for j in 0..ny {
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.west_bc[j] {
            let qf = u_n.abs() * ax;
            mass_in_m3_s += w[lay.uid(0, j)] * ax;
            in_entries.push((lay.pid(0, j), (nx >= 2).then(|| lay.pid(1, j)), qf));
            in_weight_sum += qf;
        }
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.east_bc[j] {
            let qf = u_n.abs() * ax;
            mass_in_m3_s += -w[lay.uid(nx, j)] * ax;
            in_entries.push((
                lay.pid(nx - 1, j),
                (nx >= 2).then(|| lay.pid(nx - 2, j)),
                qf,
            ));
            in_weight_sum += qf;
        }
    }
    for i in 0..nx {
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.south_bc[i] {
            let qf = u_n.abs() * ay;
            mass_in_m3_s += w[lay.vid(i, 0)] * ay;
            in_entries.push((lay.pid(i, 0), (ny >= 2).then(|| lay.pid(i, 1)), qf));
            in_weight_sum += qf;
        }
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.north_bc[i] {
            let qf = u_n.abs() * ay;
            mass_in_m3_s += -w[lay.vid(i, ny)] * ay;
            in_entries.push((
                lay.pid(i, ny - 1),
                (ny >= 2).then(|| lay.pid(i, ny - 2)),
                qf,
            ));
            in_weight_sum += qf;
        }
    }
    let mut p_in = 0.0;
    if in_weight_sum > 0.0 {
        for &(p0, p1_opt, qf) in &in_entries {
            let wt = qf / in_weight_sum;
            if let Some(p1) = p1_opt {
                p_in += wt * (1.5 * w[p0] - 0.5 * w[p1]);
                ddp_dw[p0] += 1.5 * wt;
                ddp_dw[p1] -= 0.5 * wt;
            } else {
                p_in += wt * w[p0];
                ddp_dw[p0] += wt;
            }
        }
    }

    let mut out_p_num = 0.0;
    let mut out_a_den = 0.0;
    let mut mass_out_m3_s = 0.0_f64;
    let mut outlet_flows_m3_s: BTreeMap<usize, f64> = BTreeMap::new();
    let mut outlet_dw_map: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

    for j in 0..ny {
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.west_bc[j] {
            let idx = lay.uid(0, j);
            let qf = -w[idx] * ax;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ax;
            out_a_den += ax;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, -ax));
        }
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.east_bc[j] {
            let idx = lay.uid(nx, j);
            let qf = w[idx] * ax;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ax;
            out_a_den += ax;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, ax));
        }
    }
    for i in 0..nx {
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.south_bc[i] {
            let idx = lay.vid(i, 0);
            let qf = -w[idx] * ay;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ay;
            out_a_den += ay;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, -ay));
        }
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.north_bc[i] {
            let idx = lay.vid(i, ny);
            let qf = w[idx] * ay;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ay;
            out_a_den += ay;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, ay));
        }
    }
    let p_out = if out_a_den > 0.0 {
        out_p_num / out_a_den
    } else {
        0.0
    };
    let pressure_drop_pa = p_in - p_out;
    let mass_imbalance_rel =
        (mass_in_m3_s - mass_out_m3_s).abs() / mass_in_m3_s.abs().max(mass_out_m3_s.abs()).max(1e-30);

    // ---- Objective 3 & 4: Mean Heated Temperature & KS Peak Temperature + Thermal Compliance ----
    let heated_indices: Vec<usize> = {
        let mut h: Vec<usize> = prob
            .heated_mask
            .iter()
            .enumerate()
            .filter_map(|(c, &flag)| flag.then_some(c))
            .collect();
        if h.is_empty() {
            h = (0..nc).collect();
        }
        h
    };
    let inv_nh = 1.0 / heated_indices.len() as f64;
    let mut sum_t = 0.0;
    let mut max_heated_temp_k = f64::NEG_INFINITY;
    let mut dtmean_dt = vec![0.0; nc];
    for &c in &heated_indices {
        let tc = energy.t_cell[c];
        sum_t += tc;
        max_heated_temp_k = max_heated_temp_k.max(tc);
        dtmean_dt[c] = inv_nh;
    }
    let mean_heated_temp_k = sum_t * inv_nh;

    let ks_rho = prob.solver_opts.ks_rho.max(1e-6);
    let t_scale = prob.solver_opts.ks_t_scale_k.abs().max(1e-6);
    let m_hat = max_heated_temp_k / t_scale;
    let mut dtks_dt = vec![0.0; nc];
    let mut s_exp = 0.0;
    for &c in &heated_indices {
        let e = (ks_rho * (energy.t_cell[c] / t_scale - m_hat)).exp();
        dtks_dt[c] = e;
        s_exp += e;
    }
    let ks_peak_temp_k = t_scale * (m_hat + s_exp.ln() / ks_rho);
    if s_exp > 0.0 {
        for &c in &heated_indices {
            dtks_dt[c] /= s_exp;
        }
    }

    let mut thermal_compliance_wk = 0.0;
    let mut dcomp_dt = vec![0.0; nc];
    let mut dcomp_drho_direct = vec![0.0; nc];
    for c in 0..nc {
        let r = rho_phys[c];
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * r;
        let qc = qv * vcell + prob.q_base_w_m2[c] * (dx * dy);
        let dtemp = energy.theta_t[c];
        thermal_compliance_wk += qc * dtemp;
        dcomp_dt[c] = qc;
        dcomp_drho_direct[c] = energy.dq_vol[c] * vcell * dtemp;
    }

    // ---- Objective 5: Multi-Outlet Flow Uniformity ----
    let mut outlet_uniformity = 0.0;
    let mut dunif_dw = vec![0.0; lay.nw];
    for &(group, q_target) in &prob.outlet_targets_m3_s {
        let qg = outlet_flows_m3_s.get(&group).copied().unwrap_or(0.0);
        let diff = qg - q_target;
        outlet_uniformity += diff * diff;
        if let Some(entries) = outlet_dw_map.get(&group) {
            for &(idx, coef) in entries {
                dunif_dw[idx] += 2.0 * diff * coef;
            }
        }
    }

    let eval_obj_scalar = |obj: FluidChtObjective| -> f64 {
        match obj {
            FluidChtObjective::PowerDissipation => power_dissipation_w,
            FluidChtObjective::PressureDrop => pressure_drop_pa,
            FluidChtObjective::MeanHeatedTemp => mean_heated_temp_k,
            FluidChtObjective::KsPeakTemp => ks_peak_temp_k,
            FluidChtObjective::ThermalCompliance => thermal_compliance_wk,
            FluidChtObjective::OutletUniformity => outlet_uniformity,
            FluidChtObjective::WeightedPareto {
                w_dp,
                w_tks,
                dp_ref_pa,
                dt_ref_k,
                t_ref_k,
                w_phi,
                phi_ref_w,
                w_unif,
                unif_ref,
            } => {
                let dpr = dp_ref_pa.abs().max(1e-12);
                let dtr = dt_ref_k.abs().max(1e-12);
                let phr = phi_ref_w.abs().max(1e-12);
                let ur = unif_ref.abs().max(1e-24);
                w_dp * (pressure_drop_pa / dpr)
                    + w_tks * ((ks_peak_temp_k - t_ref_k) / dtr)
                    + w_phi * (power_dissipation_w / phr)
                    + w_unif * (outlet_uniformity / ur)
            }
        }
    };
    let objective_value = eval_obj_scalar(prob.objective);

    if !need_grads {
        return Ok(FluidChtEval {
            u_faces,
            v_faces,
            u_cell,
            v_cell,
            p_cell,
            t_cell: energy.t_cell.clone(),
            power_dissipation_w,
            pressure_drop_pa,
            mean_heated_temp_k,
            ks_peak_temp_k,
            max_heated_temp_k,
            thermal_compliance_wk,
            outlet_flows_m3_s,
            outlet_uniformity,
            mass_in_m3_s,
            mass_out_m3_s,
            mass_imbalance_rel,
            energy_imbalance_rel: energy.energy_imbalance_rel,
            objective_value,
            newton_iters,
            flow_residual_norm,
            d_phi_drho: Vec::new(),
            d_dp_drho: Vec::new(),
            d_tmean_drho: Vec::new(),
            d_tks_drho: Vec::new(),
            d_thermal_compliance_drho: Vec::new(),
            d_unif_drho: Vec::new(),
            d_objective_drho: Vec::new(),
        });
    }

    // ---- Coupled Discrete Adjoint Batch Helper ----
    let rcp = if prob.include_convection {
        prob.rho_fluid_kg_m3 * prob.cp_j_kgk
    } else {
        0.0
    };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let t_shift = prob.t_inlet_ref_k;
    let lu_flow_ref = cp
        .lu_flow
        .as_ref()
        .ok_or_else(|| "internal error: flow LU missing for adjoint solve".to_string())?;

    let compute_coupled_sensitivities_batch =
        |specs: &[(&[f64], &[f64], &[f64])]| -> Result<Vec<Vec<f64>>, String> {
            let n_specs = specs.len();
            let mut t_rhs_cols: Vec<&[f64]> = Vec::new();
            let mut t_slot_for_spec: Vec<Option<usize>> = vec![None; n_specs];
            if let Some(ref _lu_t) = energy.lu_t {
                for (si, &(_dj_dw, dj_dt, _dj_drho_direct)) in specs.iter().enumerate() {
                    if dj_dt.iter().any(|&v| v != 0.0) {
                        t_slot_for_spec[si] = Some(t_rhs_cols.len());
                        t_rhs_cols.push(dj_dt);
                    }
                }
            }
            let lam_t_cols = if let Some(ref lu_t) = energy.lu_t {
                lu_solve_multi_cols(lu_t, &t_rhs_cols, true, LU_ERR_MSG)?
            } else {
                Vec::new()
            };

            let mut rhs_w_cols: Vec<Vec<f64>> = Vec::with_capacity(n_specs);
            for (si, &(dj_dw, _dj_dt, _dj_drho_direct)) in specs.iter().enumerate() {
                let mut rhs_w = dj_dw.to_vec();
                if let Some(t_idx) = t_slot_for_spec[si]
                    && rcp > 0.0
                {
                    let lam_t = &lam_t_cols[t_idx];
                    // Subtract (dR_T / dw)^T lam_T using shifted temperature theta_T = T - t_shift
                    // so O(rho cp T_shift) modes do not degrade low-delta-T adjoint conditioning.
                    for i in 1..nx {
                        for j in 0..ny {
                            let cl = lay.cid(i - 1, j);
                            let cr = lay.cid(i, j);
                            let idx = lay.uid(i, j);
                            let c_adv = rcp * ax * w[idx];
                            let eps_c = rcp * ax * eps_u;
                            let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                            let dcp_du = 0.5 * rcp * ax * (1.0 + ds);
                            let dcm_du = 0.5 * rcp * ax * (1.0 - ds);
                            let df_du =
                                dcp_du * energy.theta_t[cl] + dcm_du * energy.theta_t[cr];
                            rhs_w[idx] -= (lam_t[cl] - lam_t[cr]) * df_du;
                        }
                    }
                    for i in 0..nx {
                        for j in 1..ny {
                            let cb = lay.cid(i, j - 1);
                            let ct = lay.cid(i, j);
                            let idx = lay.vid(i, j);
                            let c_adv = rcp * ay * w[idx];
                            let eps_c = rcp * ay * eps_u;
                            let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                            let dcp_dv = 0.5 * rcp * ay * (1.0 + ds);
                            let dcm_dv = 0.5 * rcp * ay * (1.0 - ds);
                            let df_dv =
                                dcp_dv * energy.theta_t[cb] + dcm_dv * energy.theta_t[ct];
                            rhs_w[idx] -= (lam_t[cb] - lam_t[ct]) * df_dv;
                        }
                    }

                    let mut add_bt_w =
                        |c: usize, tbc: ThermalBoundaryBc, idx: usize, sign_out: f64, area_f: f64| {
                            let dtheta_b = match tbc {
                                ThermalBoundaryBc::FixedTemp { temp_k } => temp_k - t_shift,
                                _ => 0.0,
                            };
                            let vel_out = sign_out * w[idx];
                            let c_adv = rcp * area_f * vel_out;
                            let eps_c = rcp * area_f * eps_u;
                            let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                            let dcp = sign_out * 0.5 * rcp * area_f * (1.0 + ds);
                            let dcm = sign_out * 0.5 * rcp * area_f * (1.0 - ds);
                            rhs_w[idx] -=
                                lam_t[c] * (dcp * energy.theta_t[c] + dcm * dtheta_b);
                        };

                    for j in 0..ny {
                        if matches!(prob.west_bc[j], FlowBoundaryBc::Outlet { .. }) {
                            add_bt_w(lay.cid(0, j), prob.west_tbc[j], lay.uid(0, j), -1.0, ax);
                        }
                        if matches!(prob.east_bc[j], FlowBoundaryBc::Outlet { .. }) {
                            add_bt_w(
                                lay.cid(nx - 1, j),
                                prob.east_tbc[j],
                                lay.uid(nx, j),
                                1.0,
                                ax,
                            );
                        }
                    }
                    for i in 0..nx {
                        if matches!(prob.south_bc[i], FlowBoundaryBc::Outlet { .. }) {
                            add_bt_w(lay.cid(i, 0), prob.south_tbc[i], lay.vid(i, 0), -1.0, ay);
                        }
                        if matches!(prob.north_bc[i], FlowBoundaryBc::Outlet { .. }) {
                            add_bt_w(
                                lay.cid(i, ny - 1),
                                prob.north_tbc[i],
                                lay.vid(i, ny),
                                1.0,
                                ay,
                            );
                        }
                    }
                }
                rhs_w_cols.push(rhs_w);
            }

            let w_rhs_refs: Vec<&[f64]> = rhs_w_cols.iter().map(|v| v.as_slice()).collect();
            let lam_w_cols = lu_solve_multi_cols(lu_flow_ref, &w_rhs_refs, true, LU_ERR_MSG)?;

            let mut grads_out = Vec::with_capacity(n_specs);
            for (si, &(_dj_dw, _dj_dt, dj_drho_direct)) in specs.iter().enumerate() {
                let lam_w = &lam_w_cols[si];
                let mut grad = dj_drho_direct.to_vec();

                // -lam_w^T * dR_flow / drho (only active momentum Brinkman DOFs)
                for i in 0..=nx {
                    for j in 0..ny {
                        if (i == 0 && !matches!(prob.west_bc[j], FlowBoundaryBc::Outlet { .. }))
                            || (i == nx
                                && !matches!(prob.east_bc[j], FlowBoundaryBc::Outlet { .. }))
                        {
                            continue;
                        }
                        let idx = lay.uid(i, j);
                        let term = -lam_w[idx] * w[idx];
                        if i > 0 && i < nx {
                            let c0 = lay.cid(i - 1, j);
                            let c1 = lay.cid(i, j);
                            grad[c0] += 0.5 * term * dalpha_c[c0];
                            grad[c1] += 0.5 * term * dalpha_c[c1];
                        } else if i == 0 {
                            let c0 = lay.cid(0, j);
                            grad[c0] += term * dalpha_c[c0];
                        } else {
                            let c0 = lay.cid(nx - 1, j);
                            grad[c0] += term * dalpha_c[c0];
                        }
                    }
                }
                for i in 0..nx {
                    for j in 0..=ny {
                        if (j == 0 && !matches!(prob.south_bc[i], FlowBoundaryBc::Outlet { .. }))
                            || (j == ny
                                && !matches!(prob.north_bc[i], FlowBoundaryBc::Outlet { .. }))
                        {
                            continue;
                        }
                        let idx = lay.vid(i, j);
                        let term = -lam_w[idx] * w[idx];
                        if j > 0 && j < ny {
                            let c0 = lay.cid(i, j - 1);
                            let c1 = lay.cid(i, j);
                            grad[c0] += 0.5 * term * dalpha_c[c0];
                            grad[c1] += 0.5 * term * dalpha_c[c1];
                        } else if j == 0 {
                            let c0 = lay.cid(i, 0);
                            grad[c0] += term * dalpha_c[c0];
                        } else {
                            let c0 = lay.cid(i, ny - 1);
                            grad[c0] += term * dalpha_c[c0];
                        }
                    }
                }

                // -lam_T^T * dR_T / drho
                if let Some(t_idx) = t_slot_for_spec[si] {
                    let lam_t = &lam_t_cols[t_idx];
                    for i in 1..nx {
                        for j in 0..ny {
                            let cl = lay.cid(i - 1, j);
                            let cr = lay.cid(i, j);
                            let den = (energy.kc[cl] + energy.kc[cr]).max(1e-30);
                            let dkf_dkl = 2.0 * energy.kc[cr] * energy.kc[cr] / (den * den);
                            let dkf_dkr = 2.0 * energy.kc[cl] * energy.kc[cl] / (den * den);
                            let factor = -(lam_t[cl] - lam_t[cr])
                                * (energy.theta_t[cl] - energy.theta_t[cr])
                                * (ax / dx);
                            grad[cl] += factor * dkf_dkl * energy.dkc[cl];
                            grad[cr] += factor * dkf_dkr * energy.dkc[cr];
                        }
                    }
                    for i in 0..nx {
                        for j in 1..ny {
                            let cb = lay.cid(i, j - 1);
                            let ct = lay.cid(i, j);
                            let den = (energy.kc[cb] + energy.kc[ct]).max(1e-30);
                            let dkf_dkb = 2.0 * energy.kc[ct] * energy.kc[ct] / (den * den);
                            let dkf_dkt = 2.0 * energy.kc[cb] * energy.kc[cb] / (den * den);
                            let factor = -(lam_t[cb] - lam_t[ct])
                                * (energy.theta_t[cb] - energy.theta_t[ct])
                                * (ay / dy);
                            grad[cb] += factor * dkf_dkb * energy.dkc[cb];
                            grad[ct] += factor * dkf_dkt * energy.dkc[ct];
                        }
                    }

                    let mut bface_sens =
                        |c: usize, tbc: ThermalBoundaryBc, area_f: f64, dn: f64| match tbc {
                            ThermalBoundaryBc::FixedTemp { temp_k } => {
                                grad[c] += -lam_t[c]
                                    * (energy.theta_t[c] - (temp_k - t_shift))
                                    * (2.0 * area_f / dn)
                                    * energy.dkc[c];
                            }
                            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                                if h_w_m2k > 0.0 {
                                    let gw = 2.0 * energy.kc[c] / dn;
                                    let du_dk = (h_w_m2k * h_w_m2k)
                                        / (h_w_m2k + gw).powi(2).max(1e-30)
                                        * (2.0 / dn);
                                    grad[c] += -lam_t[c]
                                        * (energy.theta_t[c] - (t_amb_k - t_shift))
                                        * area_f
                                        * du_dk
                                        * energy.dkc[c];
                                }
                            }
                            ThermalBoundaryBc::Adiabatic | ThermalBoundaryBc::HeatFlux { .. } => {}
                        };

                    for j in 0..ny {
                        bface_sens(lay.cid(0, j), prob.west_tbc[j], ax, dx);
                        bface_sens(lay.cid(nx - 1, j), prob.east_tbc[j], ax, dx);
                    }
                    for i in 0..nx {
                        bface_sens(lay.cid(i, 0), prob.south_tbc[i], ay, dy);
                        bface_sens(lay.cid(i, ny - 1), prob.north_tbc[i], ay, dy);
                    }

                    for c in 0..nc {
                        grad[c] += lam_t[c] * energy.dq_vol[c] * vcell;
                    }
                }

                grads_out.push(grad);
            }
            Ok(grads_out)
        };

    let zeros_t = vec![0.0; nc];
    let zeros_w = vec![0.0; lay.nw];
    let zeros_r = vec![0.0; nc];

    let (
        d_phi_drho,
        d_dp_drho,
        d_tmean_drho,
        d_tks_drho,
        d_thermal_compliance_drho,
        d_unif_drho,
        d_objective_drho,
    ) = match mode {
        EvalGradMode::None => unreachable!(),
        EvalGradMode::DpAndTks => {
            let mut grads = compute_coupled_sensitivities_batch(&[
                (&ddp_dw, &zeros_t, &zeros_r),
                (&zeros_w, &dtks_dt, &zeros_r),
            ])?;
            let g_tks = grads.pop().unwrap();
            let g_dp = grads.pop().unwrap();
            let g_obj = match prob.objective {
                FluidChtObjective::WeightedPareto {
                    w_dp,
                    w_tks,
                    dp_ref_pa,
                    dt_ref_k,
                    ..
                } => {
                    let dpr = dp_ref_pa.abs().max(1e-12);
                    let dtr = dt_ref_k.abs().max(1e-12);
                    (0..nc)
                        .map(|c| (w_dp / dpr) * g_dp[c] + (w_tks / dtr) * g_tks[c])
                        .collect()
                }
                FluidChtObjective::PressureDrop => g_dp.clone(),
                FluidChtObjective::KsPeakTemp => g_tks.clone(),
                _ => Vec::new(),
            };
            (vec![], g_dp, vec![], g_tks, vec![], vec![], g_obj)
        }
        EvalGradMode::AllSensitivities => {
            let mut grads = compute_coupled_sensitivities_batch(&[
                (&dphi_dw, &zeros_t, &dphi_drho_direct),
                (&ddp_dw, &zeros_t, &zeros_r),
                (&zeros_w, &dtmean_dt, &zeros_r),
                (&zeros_w, &dtks_dt, &zeros_r),
                (&zeros_w, &dcomp_dt, &dcomp_drho_direct),
                (&dunif_dw, &zeros_t, &zeros_r),
            ])?;
            let g_unif = grads.pop().unwrap();
            let g_comp = grads.pop().unwrap();
            let g_tks = grads.pop().unwrap();
            let g_tmean = grads.pop().unwrap();
            let g_dp = grads.pop().unwrap();
            let g_phi = grads.pop().unwrap();
            let g_obj = match prob.objective {
                FluidChtObjective::PowerDissipation => g_phi.clone(),
                FluidChtObjective::PressureDrop => g_dp.clone(),
                FluidChtObjective::MeanHeatedTemp => g_tmean.clone(),
                FluidChtObjective::KsPeakTemp => g_tks.clone(),
                FluidChtObjective::ThermalCompliance => g_comp.clone(),
                FluidChtObjective::OutletUniformity => g_unif.clone(),
                FluidChtObjective::WeightedPareto {
                    w_dp,
                    w_tks,
                    dp_ref_pa,
                    dt_ref_k,
                    w_phi,
                    phi_ref_w,
                    w_unif,
                    unif_ref,
                    ..
                } => {
                    let dpr = dp_ref_pa.abs().max(1e-12);
                    let dtr = dt_ref_k.abs().max(1e-12);
                    let phr = phi_ref_w.abs().max(1e-12);
                    let ur = unif_ref.abs().max(1e-24);
                    (0..nc)
                        .map(|c| {
                            (w_dp / dpr) * g_dp[c]
                                + (w_tks / dtr) * g_tks[c]
                                + (w_phi / phr) * g_phi[c]
                                + (w_unif / ur) * g_unif[c]
                        })
                        .collect()
                }
            };
            (g_phi, g_dp, g_tmean, g_tks, g_comp, g_unif, g_obj)
        }
        EvalGradMode::ObjectiveOnly => match prob.objective {
            FluidChtObjective::PowerDissipation => {
                let g = compute_coupled_sensitivities_batch(&[(
                    &dphi_dw,
                    &zeros_t,
                    &dphi_drho_direct,
                )])?
                .pop()
                .unwrap();
                (g.clone(), vec![], vec![], vec![], vec![], vec![], g)
            }
            FluidChtObjective::PressureDrop => {
                let g = compute_coupled_sensitivities_batch(&[(&ddp_dw, &zeros_t, &zeros_r)])?
                    .pop()
                    .unwrap();
                (vec![], g.clone(), vec![], vec![], vec![], vec![], g)
            }
            FluidChtObjective::MeanHeatedTemp => {
                let g = compute_coupled_sensitivities_batch(&[(&zeros_w, &dtmean_dt, &zeros_r)])?
                    .pop()
                    .unwrap();
                (vec![], vec![], g.clone(), vec![], vec![], vec![], g)
            }
            FluidChtObjective::KsPeakTemp => {
                let g = compute_coupled_sensitivities_batch(&[(&zeros_w, &dtks_dt, &zeros_r)])?
                    .pop()
                    .unwrap();
                (vec![], vec![], vec![], g.clone(), vec![], vec![], g)
            }
            FluidChtObjective::ThermalCompliance => {
                let g = compute_coupled_sensitivities_batch(&[(
                    &zeros_w,
                    &dcomp_dt,
                    &dcomp_drho_direct,
                )])?
                .pop()
                .unwrap();
                (vec![], vec![], vec![], vec![], g.clone(), vec![], g)
            }
            FluidChtObjective::OutletUniformity => {
                let g = compute_coupled_sensitivities_batch(&[(&dunif_dw, &zeros_t, &zeros_r)])?
                    .pop()
                    .unwrap();
                (vec![], vec![], vec![], vec![], vec![], g.clone(), g)
            }
            FluidChtObjective::WeightedPareto {
                w_dp,
                w_tks,
                dp_ref_pa,
                dt_ref_k,
                w_phi,
                phi_ref_w,
                w_unif,
                unif_ref,
                ..
            } => {
                let dpr = dp_ref_pa.abs().max(1e-12);
                let dtr = dt_ref_k.abs().max(1e-12);
                let phr = phi_ref_w.abs().max(1e-12);
                let ur = unif_ref.abs().max(1e-24);

                let mut dj_dw = vec![0.0; lay.nw];
                if w_dp != 0.0 {
                    let s = w_dp / dpr;
                    for k in 0..lay.nw {
                        dj_dw[k] += s * ddp_dw[k];
                    }
                }
                if w_phi != 0.0 {
                    let s = w_phi / phr;
                    for k in 0..lay.nw {
                        dj_dw[k] += s * dphi_dw[k];
                    }
                }
                if w_unif != 0.0 {
                    let s = w_unif / ur;
                    for k in 0..lay.nw {
                        dj_dw[k] += s * dunif_dw[k];
                    }
                }

                let mut dj_dt = vec![0.0; nc];
                if w_tks != 0.0 {
                    let s = w_tks / dtr;
                    for c in 0..nc {
                        dj_dt[c] += s * dtks_dt[c];
                    }
                }

                let mut dj_drho_direct = vec![0.0; nc];
                if w_phi != 0.0 {
                    let s = w_phi / phr;
                    for c in 0..nc {
                        dj_drho_direct[c] += s * dphi_drho_direct[c];
                    }
                }

                let g_obj = compute_coupled_sensitivities_batch(&[(
                    &dj_dw,
                    &dj_dt,
                    &dj_drho_direct,
                )])?
                .pop()
                .unwrap();
                (vec![], vec![], vec![], vec![], vec![], vec![], g_obj)
            }
        },
    };

    Ok(FluidChtEval {
        u_faces,
        v_faces,
        u_cell,
        v_cell,
        p_cell,
        t_cell: energy.t_cell.clone(),
        power_dissipation_w,
        pressure_drop_pa,
        mean_heated_temp_k,
        ks_peak_temp_k,
        max_heated_temp_k,
        thermal_compliance_wk,
        outlet_flows_m3_s,
        outlet_uniformity,
        mass_in_m3_s,
        mass_out_m3_s,
        mass_imbalance_rel,
        energy_imbalance_rel: energy.energy_imbalance_rel,
        objective_value,
        newton_iters,
        flow_residual_norm,
        d_phi_drho,
        d_dp_drho,
        d_tmean_drho,
        d_tks_drho,
        d_thermal_compliance_drho,
        d_unif_drho,
        d_objective_drho,
    })
}

/// Evaluates all individual sensitivities (`Phi`, `dP`, `T_mean`, `T_KS`, `C_T`, `J_unif`) in a
/// single primal factorization pass (for diagnostic verification and multi-objective evaluators).
pub fn eval_fluid_cht_all_sensitivities(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    cache: &mut FluidChtSolverCache,
) -> Result<FluidChtEval, String> {
    eval_fluid_cht_inner(prob, rho_phys, EvalGradMode::AllSensitivities, false, cache, None)
}

// =================================================================================================
// Mode C Continuum MMA Topology Optimization Driver
// =================================================================================================

fn project_fluid_density(
    filter: Option<&ConeFilter>,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_vec: &[f64],
    beta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let x_tilde = match filter {
        Some(f) => f.forward(x_vec),
        None => x_vec.to_vec(),
    };
    let mut rho_bar = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta)
            .map(|hp| hp.forward(&x_tilde))
            .unwrap_or_else(|_| x_tilde.clone())
    } else {
        x_tilde.clone()
    };
    for (c, fd) in fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            rho_bar[c] = val.clamp(0.0, 1.0);
        }
    }
    (x_tilde, rho_bar)
}

fn pullback_fluid_grad(
    filter: Option<&ConeFilter>,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_tilde: &[f64],
    grad_rho_bar: &[f64],
    beta: f64,
) -> Vec<f64> {
    let mut g_masked = grad_rho_bar.to_vec();
    for (c, fd) in fixed_density.iter().enumerate() {
        if fd.is_some() {
            g_masked[c] = 0.0;
        }
    }
    let g_tilde = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta)
            .map(|hp| hp.backward(x_tilde, &g_masked))
            .unwrap_or(g_masked)
    } else {
        g_masked
    };
    match filter {
        Some(f) => f.backward(&g_tilde),
        None => g_tilde,
    }
}

/// Subdivides coarse >1.8x Darcy-Brinkman `q_f` continuation jumps into smooth geometric
/// intermediate stages so neither flow drag nor MMA asymptotes shock mid-optimization.
fn expand_q_brinkman_stages(raw_stages: &[(usize, f64)]) -> BTreeMap<usize, f64> {
    let mut out = BTreeMap::new();
    if raw_stages.is_empty() {
        return out;
    }
    let mut sorted = raw_stages.to_vec();
    sorted.sort_by_key(|&(si, _)| si);
    for (idx, &(si, qv)) in sorted.iter().enumerate() {
        if idx > 0 {
            let (prev_si, prev_q) = sorted[idx - 1];
            let span = si.saturating_sub(prev_si);
            if span >= 4 && prev_q > 0.0 && qv > 0.0 {
                let ratio = (qv / prev_q).max(prev_q / qv);
                if ratio > 1.8 {
                    let n_sub = (span / 2).clamp(2, 6);
                    for k in 1..=n_sub {
                        let frac = k as f64 / n_sub as f64;
                        let offset = ((span as f64) * (0.2 + 0.8 * frac)).round() as usize;
                        let it_k = prev_si + offset.max(1);
                        let q_k = prev_q * (qv / prev_q).powf(frac);
                        out.insert(it_k, q_k);
                    }
                }
            }
        }
        out.insert(si, qv);
    }
    out
}

/// Solves a 2D Darcy–Brinkman fluid flow / CHT topology optimization problem using
/// [`ConeFilter`], smoothed [`HeavisideProjection`] (`BetaSchedule`), `q_f` continuation,
/// and [`MmaSolver`].
pub fn solve_fluid_cht_topopt(prob: &FluidChtProblem) -> Result<FluidChtResult, String> {
    prob.validate()?;
    let mut work_prob = prob.clone();
    let nc = work_prob.n_cells();
    for (c, &is_solid) in work_prob.passive_solid.iter().enumerate() {
        if is_solid {
            work_prob.fixed_density[c] = Some(0.0);
        }
    }
    let dx = work_prob.dx();
    let dy = work_prob.dy();
    let cell_area = dx * dy;

    let centroids: Vec<[f64; 3]> = (0..work_prob.nx)
        .flat_map(|i| {
            (0..work_prob.ny).map(move |j| {
                [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.0]
            })
        })
        .collect();
    let vols = vec![cell_area; nc];
    let r_min = work_prob
        .topopt_cfg
        .filter_radius_m
        .unwrap_or_else(|| 1.5 * dx.max(dy));
    let filter = if r_min > dx.min(dy) {
        Some(ConeFilter::new(&centroids, &vols, r_min)?)
    } else {
        None
    };

    let design_idx = work_prob.design_indices();
    let n_des = design_idx.len() as f64;

    let mut x_min = vec![0.0_f64; nc];
    let mut x_max = vec![1.0_f64; nc];
    let mut x = vec![work_prob.vol_frac_max; nc];
    for (c, fd) in work_prob.fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            let v = val.clamp(0.0, 1.0);
            x_min[c] = v;
            x_max[c] = v;
            x[c] = v;
        }
    }

    let has_vmin = work_prob.vol_frac_min.is_some();
    let m_con = if has_vmin { 2 } else { 1 };
    let mut mma_cfg = MmaConfig::with_bounds(x_min, x_max, m_con)?;
    mma_cfg.move_limit = work_prob.topopt_cfg.mma_move_limit.clamp(0.01, 1.0);
    mma_cfg.conservative = work_prob.topopt_cfg.use_gcmma;
    mma_cfg.max_inner_iter = work_prob.topopt_cfg.gcmma_max_inner.max(1);
    let mut mma = MmaSolver::new(mma_cfg)?;

    let q_schedule = expand_q_brinkman_stages(&work_prob.topopt_cfg.q_brinkman_stages);
    if let Some(&q0) = q_schedule.get(&0)
        && q0 > 0.0
    {
        work_prob.q_brinkman = q0;
    }

    let mut cache = FluidChtSolverCache::default();
    let mut primal_cache: Option<CachedFluidChtPrimal> = None;

    let beta0 = if !work_prob.topopt_cfg.use_heaviside
        || 0 < work_prob.topopt_cfg.beta_schedule.start_iter
    {
        0.0
    } else {
        work_prob.topopt_cfg.beta_schedule.beta_at(0)
    };
    let (_xt0, rb0) = project_fluid_density(
        filter.as_ref(),
        &work_prob.topopt_cfg,
        &work_prob.fixed_density,
        &x,
        beta0,
    );
    let init_matches_iter0 = work_prob.topopt_cfg.max_iter > 0 && rb0 == x;

    // Auto-populate zero reference scales in WeightedPareto (and reuse primal state for iter 0 + obj_scale)
    let init_eval = eval_fluid_cht_inner(
        &work_prob,
        &x,
        EvalGradMode::None,
        init_matches_iter0,
        &mut cache,
        Some(&mut primal_cache),
    )?;
    if let FluidChtObjective::WeightedPareto {
        ref mut dp_ref_pa,
        ref mut dt_ref_k,
        t_ref_k,
        ref mut phi_ref_w,
        ref mut unif_ref,
        ..
    } = work_prob.objective
    {
        if *dp_ref_pa <= 0.0 {
            *dp_ref_pa = init_eval.pressure_drop_pa.abs().max(1e-6);
        }
        if *dt_ref_k <= 0.0 {
            *dt_ref_k = (init_eval.ks_peak_temp_k - t_ref_k).abs().max(1e-3);
        }
        if *phi_ref_w <= 0.0 {
            *phi_ref_w = init_eval.power_dissipation_w.abs().max(1e-9);
        }
        if *unif_ref <= 0.0 {
            *unif_ref = init_eval.outlet_uniformity.abs().max(1e-18);
        }
    }
    let obj_scale = if matches!(work_prob.objective, FluidChtObjective::WeightedPareto { .. }) {
        1.0
    } else {
        init_eval.objective_value.abs().max(1e-9)
    };

    let mut objective_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut vol_frac_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut raw_morphs: Vec<(usize, f64, Vec<f64>)> =
        Vec::with_capacity(work_prob.topopt_cfg.max_iter + 1);
    let mut converged = false;
    let mut last_iter_ev: Option<(Vec<f64>, f64, FluidChtEval)> = None;

    let mut active_beta = 0.0_f64;
    for it in 0..work_prob.topopt_cfg.max_iter {
        let mut reset_needed = false;

        // Smooth q_brinkman continuation
        if let Some(&q_val) = q_schedule.get(&it)
            && q_val > 0.0
            && (work_prob.q_brinkman - q_val).abs() > 1e-14
        {
            let ratio = (work_prob.q_brinkman / q_val.max(1e-12))
                .max(q_val / work_prob.q_brinkman.max(1e-12));
            work_prob.q_brinkman = q_val;
            if ratio >= 2.2 {
                reset_needed = true;
            }
        }

        // Heaviside beta continuation
        let target_beta = if !work_prob.topopt_cfg.use_heaviside
            || it < work_prob.topopt_cfg.beta_schedule.start_iter
        {
            0.0
        } else {
            work_prob.topopt_cfg.beta_schedule.beta_at(it)
        };
        if (target_beta - active_beta).abs() > 1e-12 {
            if it > 0 && active_beta > 0.0 && target_beta / active_beta >= 2.2 {
                reset_needed = true;
            }
            active_beta = target_beta;
        }
        if reset_needed {
            mma.reset_asymptotes();
        }

        let (x_tilde, rho_bar) = project_fluid_density(
            filter.as_ref(),
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x,
            active_beta,
        );
        let ev = eval_fluid_cht_inner(
            &work_prob,
            &rho_bar,
            EvalGradMode::ObjectiveOnly,
            false,
            &mut cache,
            Some(&mut primal_cache),
        )?;

        let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
        objective_history.push(ev.objective_value);
        vol_frac_history.push(vf);
        raw_morphs.push((it, ev.objective_value, rho_bar.clone()));

        let f0 = ev.objective_value / obj_scale;
        let df0_raw: Vec<f64> = ev.d_objective_drho.iter().map(|&g| g / obj_scale).collect();
        let df0 = pullback_fluid_grad(
            filter.as_ref(),
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &df0_raw,
            active_beta,
        );

        let mut dvf_drho = vec![0.0; nc];
        for &c in &design_idx {
            dvf_drho[c] = 1.0 / n_des;
        }
        let dvf_dx = pullback_fluid_grad(
            filter.as_ref(),
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &dvf_drho,
            active_beta,
        );

        let mut g_vals = vec![vf - work_prob.vol_frac_max];
        let mut dg_vecs = vec![dvf_dx.clone()];
        if let Some(vmin) = work_prob.vol_frac_min {
            g_vals.push(vmin - vf);
            dg_vecs.push(dvf_dx.iter().map(|&v| -v).collect());
        }

        let x_new = if work_prob.topopt_cfg.use_gcmma {
            let filter_ref = filter.as_ref();
            let cfg_ref = &work_prob.topopt_cfg;
            let fixed_ref = &work_prob.fixed_density;
            let prob_ref = &work_prob;
            let design_ref = &design_idx;
            let cache_mut = &mut cache;
            let primal_cache_mut = &mut primal_cache;
            mma.step_gcmma(&x, f0, &df0, &g_vals, &dg_vecs, |x_cand| {
                let (_xt_c, rb_c) =
                    project_fluid_density(filter_ref, cfg_ref, fixed_ref, x_cand, active_beta);
                let ev_c = eval_fluid_cht_inner(
                    prob_ref,
                    &rb_c,
                    EvalGradMode::None,
                    false,
                    cache_mut,
                    Some(primal_cache_mut),
                )?;
                let vf_c: f64 =
                    design_ref.iter().map(|&c| rb_c[c]).sum::<f64>() / n_des;
                let mut g_c = vec![vf_c - prob_ref.vol_frac_max];
                if let Some(vmin) = prob_ref.vol_frac_min {
                    g_c.push(vmin - vf_c);
                }
                Ok((ev_c.objective_value / obj_scale, g_c))
            })?
        } else {
            mma.step(&x, f0, &df0, &g_vals, &dg_vecs)?
        };
        let dx_max = x
            .iter()
            .zip(&x_new)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        x = x_new;

        let settled_continuation = it >= work_prob.topopt_cfg.beta_schedule.start_iter
            && q_schedule.keys().all(|&si| it > si);
        if settled_continuation
            && it >= 10
            && dx_max <= work_prob.topopt_cfg.tol_change
            && g_vals.iter().all(|&gv| gv <= 1e-4)
        {
            if dx_max == 0.0 {
                last_iter_ev = Some((rho_bar, work_prob.q_brinkman, ev));
            }
            converged = true;
            break;
        }
        if it + 1 == work_prob.topopt_cfg.max_iter && dx_max == 0.0 {
            last_iter_ev = Some((rho_bar, work_prob.q_brinkman, ev));
        }
    }

    let (_x_tilde, rho_phys) = project_fluid_density(
        filter.as_ref(),
        &work_prob.topopt_cfg,
        &work_prob.fixed_density,
        &x,
        active_beta,
    );
    let eval = match last_iter_ev {
        Some((rb, qb, ev)) if qb == work_prob.q_brinkman && rb == rho_phys => ev,
        _ => eval_fluid_cht_inner(
            &work_prob,
            &rho_phys,
            EvalGradMode::ObjectiveOnly,
            false,
            &mut cache,
            Some(&mut primal_cache),
        )?,
    };
    let final_vol_frac: f64 = design_idx.iter().map(|&c| rho_phys[c]).sum::<f64>() / n_des;

    let iterations = objective_history.len();
    let mut morph_snapshots = Vec::new();
    const MAX_MORPH_FRAMES: usize = 10;
    if !raw_morphs.is_empty() {
        let n_raw = raw_morphs.len();
        let target_pre = MAX_MORPH_FRAMES.saturating_sub(1);
        if n_raw <= target_pre {
            morph_snapshots.extend(raw_morphs);
        } else {
            for k in 0..target_pre {
                let idx = (k * (n_raw - 1)) / target_pre.max(1);
                if morph_snapshots.last().is_none_or(|(it, _, _)| *it != raw_morphs[idx].0) {
                    morph_snapshots.push(raw_morphs[idx].clone());
                }
            }
        }
    }
    let final_iter_id = iterations.max(1);
    if morph_snapshots
        .last()
        .is_some_and(|(it, _, _)| *it == final_iter_id)
    {
        morph_snapshots.pop();
    }
    morph_snapshots.push((final_iter_id, eval.objective_value, rho_phys.clone()));

    Ok(FluidChtResult {
        rho_design: x,
        rho_phys,
        eval,
        objective_history,
        vol_frac_history,
        final_vol_frac,
        iterations,
        converged,
        morph_snapshots,
    })
}

// =================================================================================================
// Mode A / B Implicit Channel SDF Physics (`TopOptPhysics` for cEHVI / NSGA-II / Polish)
// =================================================================================================

/// Mode A / Mode B channel SDF parameterization for [`ImplicitChannelChtPhysics`].
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelParametrization {
    /// Mode A single continuous capsule polyline `inlet -> wp_0 -> ... -> wp_{M-1} -> outlet`.
    /// Design vector `theta`: `[x_0, y_0, ..., x_{M-1}, y_{M-1}, r_0, ..., r_M]`.
    SingleChannelCapsules {
        n_waypoints: usize,
        inlet: [f64; 2],
        outlet: [f64; 2],
        r_min: f64,
        r_max: f64,
        smooth_k: f64,
    },
    /// Mode A symmetric or free dual-branch cooling manifold splitting after `inlet` into two
    /// multi-segment capsule branches (`upper`, `lower`) that recombine at `outlet`.
    /// Design vector `theta`: `[x_{0,0}, y_{0,0}, ..., x_{1,0}, y_{1,0}, ..., r_{0,0}, ..., r_{1,0}, ...]`.
    DualBranchCapsules {
        n_waypoints_per_branch: usize,
        inlet: [f64; 2],
        outlet: [f64; 2],
        r_min: f64,
        r_max: f64,
        smooth_k: f64,
    },
    /// Mode B free-form 2D cubic B-spline level-set channel field (`nu × nv` control weights)
    /// smoothly unioned with fixed inlet/outlet port capsules (`(a, b, radius)`).
    BSplineLevelSet {
        nu: usize,
        nv: usize,
        smooth_k: f64,
        port_capsules: Vec<([f64; 2], [f64; 2], f64)>,
    },
}

/// Cascaded Mode A / Mode B implicit channel CHT evaluator implementing [`TopOptPhysics`].
///
/// * **Stage 0 (`gate = true`):** Rasterizes the channel SDF `\phi(\mathbf{x}, \theta)` onto the
///   MAC cell grid, checks fluid volume fraction `V_f <= vol_frac_max` and inlet/outlet port fluid
///   coverage `cov_{port} >= min_port_coverage`, and emits exact constraint gradients.
/// * **Stage 1 (`gate = false`):** Solves steady 2D Darcy–Brinkman Navier–Stokes + CHT energy and
///   coupled discrete adjoints, returning `pressure_drop_pa` and `peak_temp_k` (`T_{KS}`) plus
///   exact chain-rule gradients `d(obj)/dtheta` for multi-objective `cEHVI` / `NSGA-II` + Tier-2
///   local gradient polish.
#[derive(Clone, Debug)]
pub struct ImplicitChannelChtPhysics {
    pub name: String,
    pub problem: FluidChtProblem,
    pub param: ChannelParametrization,
    /// Smooth SDF-to-density half-width `h_sdf` [m].
    pub sdf_half_width_m: f64,
    /// Minimum required smooth-minimum fluid coverage across inlet/outlet boundary ports.
    pub min_port_coverage: f64,
    /// Waypoint clearance from West/East boundaries [m] in Mode A.
    pub x_margin_m: f64,
    /// Waypoint clearance from South/North boundaries [m] in Mode A.
    pub y_margin_m: f64,
}

#[derive(Clone)]
struct CachedStage0Channel {
    theta: Vec<f64>,
    rho_bar: Vec<f64>,
    drho_dtheta: Option<Vec<f64>>, // row-major nc x n_theta
    solver_cache: FluidChtSolverCache,
}

impl ImplicitChannelChtPhysics {
    /// Creates an implicit Mode A/B channel CHT evaluator from an existing [`FluidChtProblem`].
    pub fn new(
        name: impl Into<String>,
        problem: FluidChtProblem,
        param: ChannelParametrization,
    ) -> Result<Self, String> {
        problem.validate()?;
        let h_sdf = 1.35 * problem.dx().max(problem.dy());
        let margin_x = (0.08 * problem.lx_m).min(0.4 * problem.lx_m);
        let margin_y = (0.10 * problem.ly_m).min(0.4 * problem.ly_m);
        Ok(Self {
            name: name.into(),
            problem,
            param,
            sdf_half_width_m: h_sdf,
            min_port_coverage: 0.40,
            x_margin_m: margin_x,
            y_margin_m: margin_y,
        })
    }

    /// Ready-to-use Mode A dual-branch capsule cold plate benchmark (`100 × 60 mm`, water/Al6061)
    /// for multi-objective `(pressure_drop_pa, peak_temp_k)` optimization.
    pub fn cold_plate_capsules(
        nx: usize,
        ny: usize,
        vol_frac: f64,
        n_waypoints_per_branch: usize,
    ) -> Result<Self, String> {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac);
        prob.q_brinkman = 0.1;
        let param = ChannelParametrization::DualBranchCapsules {
            n_waypoints_per_branch: n_waypoints_per_branch.max(1),
            inlet: [0.0, 0.5 * prob.ly_m],
            outlet: [prob.lx_m, 0.5 * prob.ly_m],
            r_min: 0.003,
            r_max: 0.012,
            smooth_k: 0.006,
        };
        Self::new("cold_plate_cht_capsules_2d", prob, param)
    }

    /// Ready-to-use Mode B cubic B-spline level-set cold plate benchmark (`100 × 60 mm`).
    pub fn cold_plate_bspline(
        nx: usize,
        ny: usize,
        vol_frac: f64,
        nu: usize,
        nv: usize,
    ) -> Result<Self, String> {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac);
        prob.q_brinkman = 0.1;
        let ym = 0.5 * prob.ly_m;
        let port_capsules = vec![
            ([0.0, ym], [0.012, ym], 0.008),
            ([prob.lx_m - 0.012, ym], [prob.lx_m, ym], 0.008),
        ];
        let param = ChannelParametrization::BSplineLevelSet {
            nu: nu.max(4),
            nv: nv.max(4),
            smooth_k: 0.005,
            port_capsules,
        };
        Self::new("cold_plate_cht_bspline_2d", prob, param)
    }

    /// Evaluates channel SDF `\phi`, projected fluid density `\bar{\rho} \in [0, 1]`, and
    /// optionally the exact Jacobian `d\bar{\rho}/d\theta` (`nc * n_theta` row-major).
    pub fn eval_sdf_and_density(
        &self,
        theta: &[f64],
        need_grads: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Option<Vec<f64>>), String> {
        let expected_dim = self.var_bounds().len();
        if theta.len() != expected_dim {
            return Err(format!(
                "ImplicitChannelChtPhysics theta length {} != expected {expected_dim}",
                theta.len()
            ));
        }

        let nx = self.problem.nx;
        let ny = self.problem.ny;
        let nc = nx * ny;
        let h = self.sdf_half_width_m.max(1e-6);

        let mut phis = vec![0.0; nc];
        let mut rho_bar = vec![0.0; nc];
        let mut drho_dtheta = if need_grads {
            Some(vec![0.0; nc * expected_dim])
        } else {
            None
        };

        // Smooth minimum over a slice of `(val, local_grad)` with exact chain rule.
        let smooth_union_vals = |items: &[(f64, Vec<f64>)], k: f64| -> (f64, Vec<f64>) {
            let mut acc_v = items[0].0;
            let mut acc_g = items[0].1.clone();
            for (v, g) in items.iter().skip(1) {
                let next_v = smin_cubic(acc_v, *v, k);
                let diff = (acc_v - *v).abs();
                let (wa, wb) = if k <= 0.0 || diff >= k {
                    if acc_v <= *v { (1.0, 0.0) } else { (0.0, 1.0) }
                } else {
                    let hb = (k - diff) / k;
                    if acc_v <= *v {
                        (1.0 - 0.5 * hb * hb, 0.5 * hb * hb)
                    } else {
                        (0.5 * hb * hb, 1.0 - 0.5 * hb * hb)
                    }
                };
                for idx in 0..acc_g.len() {
                    acc_g[idx] = wa * acc_g[idx] + wb * g[idx];
                }
                acc_v = next_v;
            }
            (acc_v, acc_g)
        };

        for i in 0..nx {
            for j in 0..ny {
                let c = self.problem.cell_idx(i, j);
                let p = self.problem.cell_center(i, j);
                let (phi, dphi_dth) = match &self.param {
                    ChannelParametrization::SingleChannelCapsules {
                        n_waypoints,
                        inlet,
                        outlet,
                        smooth_k,
                        ..
                    } => {
                        let m = *n_waypoints;
                        let n_seg = m + 1;
                        let mut pts = Vec::with_capacity(m + 2);
                        pts.push(*inlet);
                        for k in 0..m {
                            pts.push([theta[2 * k], theta[2 * k + 1]]);
                        }
                        pts.push(*outlet);
                        let r_base = 2 * m;

                        let mut seg_vals = Vec::with_capacity(n_seg);
                        for s in 0..n_seg {
                            let a = pts[s];
                            let b = pts[s + 1];
                            let r = theta[r_base + s];
                            let (d, ga, gb, gr) = capsule_sdf_and_grad(p, a, b, r);
                            let mut g = if need_grads {
                                vec![0.0; expected_dim]
                            } else {
                                Vec::new()
                            };
                            if need_grads {
                                if s > 0 {
                                    g[2 * (s - 1)] += ga[0];
                                    g[2 * (s - 1) + 1] += ga[1];
                                }
                                if s < m {
                                    g[2 * s] += gb[0];
                                    g[2 * s + 1] += gb[1];
                                }
                                g[r_base + s] += gr;
                            }
                            seg_vals.push((d, g));
                        }
                        smooth_union_vals(&seg_vals, *smooth_k)
                    }
                    ChannelParametrization::DualBranchCapsules {
                        n_waypoints_per_branch,
                        inlet,
                        outlet,
                        smooth_k,
                        ..
                    } => {
                        let m = *n_waypoints_per_branch;
                        let n_seg = m + 1;
                        let r_base = 4 * m;
                        let mut seg_vals = Vec::with_capacity(2 * n_seg);

                        for br in 0..2usize {
                            let wp_off = br * 2 * m;
                            let r_off = r_base + br * n_seg;
                            let mut pts = Vec::with_capacity(m + 2);
                            pts.push(*inlet);
                            for k in 0..m {
                                pts.push([theta[wp_off + 2 * k], theta[wp_off + 2 * k + 1]]);
                            }
                            pts.push(*outlet);
                            for s in 0..n_seg {
                                let (d, ga, gb, gr) =
                                    capsule_sdf_and_grad(p, pts[s], pts[s + 1], theta[r_off + s]);
                                let mut g = if need_grads {
                                    vec![0.0; expected_dim]
                                } else {
                                    Vec::new()
                                };
                                if need_grads {
                                    if s > 0 {
                                        g[wp_off + 2 * (s - 1)] += ga[0];
                                        g[wp_off + 2 * (s - 1) + 1] += ga[1];
                                    }
                                    if s < m {
                                        g[wp_off + 2 * s] += gb[0];
                                        g[wp_off + 2 * s + 1] += gb[1];
                                    }
                                    g[r_off + s] += gr;
                                }
                                seg_vals.push((d, g));
                            }
                        }
                        smooth_union_vals(&seg_vals, *smooth_k)
                    }
                    ChannelParametrization::BSplineLevelSet {
                        nu,
                        nv,
                        smooth_k,
                        port_capsules,
                    } => {
                        let u = p[0] / self.problem.lx_m;
                        let v = p[1] / self.problem.ly_m;
                        let phi_bs = eval_bspline_tensor_2d(*nu, *nv, theta, u, v);
                        let mut g_bs = if need_grads {
                            bspline_tensor_2d_grad(*nu, *nv, u, v)
                        } else {
                            Vec::new()
                        };
                        if port_capsules.is_empty() {
                            (phi_bs, g_bs)
                        } else {
                            let mut phi_port = f64::INFINITY;
                            for &(a, b, r) in port_capsules {
                                let (d, _, _, _) = capsule_sdf_and_grad(p, a, b, r);
                                phi_port = if phi_port.is_infinite() {
                                    d
                                } else {
                                    smin_cubic(phi_port, d, *smooth_k)
                                };
                            }
                            let comb = smin_cubic(phi_bs, phi_port, *smooth_k);
                            if need_grads {
                                let diff = (phi_bs - phi_port).abs();
                                let wa = if *smooth_k <= 0.0 || diff >= *smooth_k {
                                    if phi_bs <= phi_port { 1.0 } else { 0.0 }
                                } else {
                                    let hb = (*smooth_k - diff) / *smooth_k;
                                    if phi_bs <= phi_port {
                                        1.0 - 0.5 * hb * hb
                                    } else {
                                        0.5 * hb * hb
                                    }
                                };
                                for g in &mut g_bs {
                                    *g *= wa;
                                }
                            }
                            (comb, g_bs)
                        }
                    }
                };

                phis[c] = phi;
                let rho = 0.5 * (1.0 - (phi / h).tanh());
                rho_bar[c] = rho;
                if let Some(ref mut drho) = drho_dtheta {
                    let drho_dphi = -2.0 * rho * (1.0 - rho) / h;
                    let row_off = c * expected_dim;
                    for k in 0..expected_dim {
                        drho[row_off + k] = drho_dphi * dphi_dth[k];
                    }
                }
            }
        }

        // Enforce any explicit non-design fixed cells and passive solid keep-out bosses
        for (c, fd) in self.problem.fixed_density.iter().enumerate() {
            let forced = if self.problem.passive_solid.get(c).copied().unwrap_or(false) {
                Some(0.0)
            } else {
                *fd
            };
            if let Some(val) = forced {
                rho_bar[c] = val.clamp(0.0, 1.0);
                if let Some(ref mut drho) = drho_dtheta {
                    let row_off = c * expected_dim;
                    drho[row_off..row_off + expected_dim].fill(0.0);
                }
            }
        }

        Ok((phis, rho_bar, drho_dtheta))
    }

    fn port_coverage_and_grad(
        &self,
        rho_bar: &[f64],
        drho_dtheta: Option<&[f64]>,
        n_theta: usize,
    ) -> (f64, Option<Vec<f64>>) {
        let nx = self.problem.nx;
        let ny = self.problem.ny;
        let mut in_cells = Vec::new();
        let mut out_cells = Vec::new();

        for j in 0..ny {
            match self.problem.west_bc[j] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(0, j)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(0, j)),
                _ => {}
            }
            match self.problem.east_bc[j] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(nx - 1, j)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(nx - 1, j)),
                _ => {}
            }
        }
        for i in 0..nx {
            match self.problem.south_bc[i] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(i, 0)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(i, 0)),
                _ => {}
            }
            match self.problem.north_bc[i] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(i, ny - 1)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(i, ny - 1)),
                _ => {}
            }
        }

        let mut port_groups = Vec::new();
        if !in_cells.is_empty() {
            port_groups.push(in_cells);
        }
        if !out_cells.is_empty() {
            port_groups.push(out_cells);
        }
        if port_groups.is_empty() {
            return (1.0, drho_dtheta.map(|_| vec![0.0; n_theta]));
        }

        let avgs: Vec<f64> = port_groups
            .iter()
            .map(|grp| grp.iter().map(|&c| rho_bar[c]).sum::<f64>() / grp.len() as f64)
            .collect();

        // Smooth KS lower bound across inlet & outlet average coverages
        let rho_ks = 16.0;
        let m = avgs.iter().copied().fold(f64::INFINITY, f64::min);
        let exps: Vec<f64> = avgs.iter().map(|&a| (-rho_ks * (a - m)).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let cov = m - sum_e.ln() / rho_ks;

        let grad = drho_dtheta.map(|drho| {
            let mut g = vec![0.0; n_theta];
            for (gi, grp) in port_groups.iter().enumerate() {
                let w_grp = (exps[gi] / sum_e) / grp.len() as f64;
                for &c in grp {
                    let off = c * n_theta;
                    for k in 0..n_theta {
                        g[k] += w_grp * drho[off + k];
                    }
                }
            }
            g
        });
        (cov, grad)
    }
}

impl TopOptPhysics for ImplicitChannelChtPhysics {
    fn name(&self) -> &str {
        &self.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec {
                name: "channel_sdf_geometry_gate".into(),
                nominal_ms: 0.2,
                gate: true,
            },
            EvalStageSpec {
                name: "coupled_brinkman_cht_solve".into(),
                nominal_ms: 15.0,
                gate: false,
            },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("pressure_drop_pa".into(), true, "Pa".into()),
            ("peak_temp_k".into(), true, "K".into()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        let lx = self.problem.lx_m;
        let ly = self.problem.ly_m;
        let x_lo = self.x_margin_m.min(0.45 * lx);
        let x_hi = (lx - self.x_margin_m).max(x_lo + 1e-6);
        let y_lo = self.y_margin_m.min(0.45 * ly);
        let y_hi = (ly - self.y_margin_m).max(y_lo + 1e-6);

        match &self.param {
            ChannelParametrization::SingleChannelCapsules {
                n_waypoints,
                r_min,
                r_max,
                ..
            } => {
                let m = *n_waypoints;
                let mut out = Vec::with_capacity(2 * m + m + 1);
                for k in 0..m {
                    out.push((format!("wp_{k}_x_m"), x_lo, x_hi));
                    out.push((format!("wp_{k}_y_m"), y_lo, y_hi));
                }
                for s in 0..=m {
                    out.push((format!("seg_{s}_r_m"), *r_min, *r_max));
                }
                out
            }
            ChannelParametrization::DualBranchCapsules {
                n_waypoints_per_branch,
                r_min,
                r_max,
                ..
            } => {
                let m = *n_waypoints_per_branch;
                let mut out = Vec::with_capacity(2 * (2 * m + m + 1));
                for br in 0..2usize {
                    let tag = if br == 0 { "top" } else { "bot" };
                    for k in 0..m {
                        out.push((format!("{tag}_wp_{k}_x_m"), x_lo, x_hi));
                        out.push((format!("{tag}_wp_{k}_y_m"), y_lo, y_hi));
                    }
                }
                for br in 0..2usize {
                    let tag = if br == 0 { "top" } else { "bot" };
                    for s in 0..=m {
                        out.push((format!("{tag}_seg_{s}_r_m"), *r_min, *r_max));
                    }
                }
                out
            }
            ChannelParametrization::BSplineLevelSet { nu, nv, .. } => {
                let scale = 0.5 * lx.min(ly);
                let mut out = Vec::with_capacity(nu * nv);
                for i in 0..*nu {
                    for j in 0..*nv {
                        out.push((format!("bspline_c_{i}_{j}"), -scale, scale));
                    }
                }
                out
            }
        }
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        let lx = self.problem.lx_m;
        let ly = self.problem.ly_m;
        match &self.param {
            ChannelParametrization::SingleChannelCapsules {
                n_waypoints,
                inlet,
                outlet,
                r_min,
                r_max,
                ..
            } => {
                let m = *n_waypoints;
                let mut th = Vec::with_capacity(3 * m + 1);
                for k in 0..m {
                    let t = (k + 1) as f64 / (m + 1) as f64;
                    th.push(inlet[0] + t * (outlet[0] - inlet[0]));
                    th.push(inlet[1] + t * (outlet[1] - inlet[1]));
                }
                let r0 = 0.5 * (r_min + r_max);
                th.resize(3 * m + 1, r0);
                Some(th)
            }
            ChannelParametrization::DualBranchCapsules {
                n_waypoints_per_branch,
                inlet,
                outlet,
                r_min,
                r_max,
                ..
            } => {
                let m = *n_waypoints_per_branch;
                let mut th = Vec::with_capacity(2 * (3 * m + 1));
                let y_hi = (ly - self.y_margin_m).min(0.74 * ly);
                let y_lo = self.y_margin_m.max(0.26 * ly);
                for (br, y_target) in [(0usize, y_hi), (1usize, y_lo)] {
                    let _ = br;
                    for k in 0..m {
                        let t = (k + 1) as f64 / (m + 1) as f64;
                        let arch = (PI * t).sin();
                        th.push(inlet[0] + t * (outlet[0] - inlet[0]));
                        let y_mid = 0.5 * (inlet[1] + outlet[1]);
                        th.push(y_mid + arch * (y_target - y_mid));
                    }
                }
                let r0 = (r_min + 0.35 * (r_max - r_min)).clamp(*r_min, *r_max);
                th.resize(2 * (3 * m + 1), r0);
                Some(th)
            }
            ChannelParametrization::BSplineLevelSet { nu, nv, .. } => {
                let scale = 0.15 * lx.min(ly);
                let mut th = Vec::with_capacity(nu * nv);
                for i in 0..*nu {
                    let u = if *nu > 1 { i as f64 / (*nu - 1) as f64 } else { 0.5 };
                    for j in 0..*nv {
                        let v = if *nv > 1 { j as f64 / (*nv - 1) as f64 } else { 0.5 };
                        // Negative along middle horizontal corridor (`v ~ 0.5`), positive near walls.
                        let d_mid = (v - 0.5).abs();
                        let end_pin = 0.05 * ((u - 0.5).abs() - 0.5);
                        th.push(scale * (d_mid - 0.22 + end_pin));
                    }
                }
                Some(th)
            }
        }
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("evaluation cancelled".into());
        }
        let t0 = Instant::now();
        let n_theta = theta.len();
        let design_idx = self.problem.design_indices();
        let n_des = design_idx.len() as f64;

        match stage_idx {
            0 => {
                let (_phis, rho_bar, drho_dtheta) = self.eval_sdf_and_density(theta, need_grads)?;
                let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
                let (port_cov, port_cov_grad) =
                    self.port_coverage_and_grad(&rho_bar, drho_dtheta.as_deref(), n_theta);

                let vf_grad = drho_dtheta.as_ref().map(|drho| {
                    let mut g = vec![0.0; n_theta];
                    for &c in &design_idx {
                        let off = c * n_theta;
                        for k in 0..n_theta {
                            g[k] += drho[off + k] / n_des;
                        }
                    }
                    g
                });

                let mut constraints = vec![
                    ConstraintMargin::le(
                        "fluid_volume_fraction",
                        vf,
                        self.problem.vol_frac_max,
                        "-",
                    ),
                    ConstraintMargin::ge(
                        "port_fluid_coverage",
                        port_cov,
                        self.min_port_coverage,
                        "-",
                    ),
                ];
                let mut constraint_grads = vec![
                    vf_grad.clone(),
                    port_cov_grad.map(|g| g.into_iter().map(|v| -v).collect()),
                ];
                if let Some(vmin) = self.problem.vol_frac_min {
                    constraints.push(ConstraintMargin::ge(
                        "fluid_volume_fraction_min",
                        vf,
                        vmin,
                        "-",
                    ));
                    constraint_grads.push(vf_grad.map(|g| g.into_iter().map(|v| -v).collect()));
                }

                let mut metrics = BTreeMap::new();
                metrics.insert("exact_build".into(), 1.0);
                metrics.insert("fluid_volume_fraction".into(), vf);
                metrics.insert("port_fluid_coverage".into(), port_cov);

                let snapshot = Some(TopologySnapshot {
                    bbox_2d: ([0.0, 0.0], [self.problem.lx_m, self.problem.ly_m]),
                    grid_nx: self.problem.nx,
                    grid_ny: self.problem.ny,
                    primary_field: rho_bar.clone(),
                    primary_label: "fluid_density".into(),
                    overlay_fields: BTreeMap::new(),
                    contours: Vec::new(),
                    summary_metrics: BTreeMap::from([("fluid_volume_fraction".into(), vf)]),
                    ..Default::default()
                });

                *state = Box::new(CachedStage0Channel {
                    theta: theta.to_vec(),
                    rho_bar,
                    drho_dtheta,
                    solver_cache: FluidChtSolverCache::default(),
                });

                Ok(StageOutcome {
                    objectives: BTreeMap::new(),
                    objective_grads: BTreeMap::new(),
                    constraints,
                    constraint_grads,
                    metrics,
                    snapshot,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            1 => {
                if state.downcast_ref::<CachedStage0Channel>().is_none() {
                    let (_phis, rho_bar, drho_dtheta) =
                        self.eval_sdf_and_density(theta, need_grads)?;
                    *state = Box::new(CachedStage0Channel {
                        theta: theta.to_vec(),
                        rho_bar,
                        drho_dtheta,
                        solver_cache: FluidChtSolverCache::default(),
                    });
                }
                let cached = state
                    .downcast_mut::<CachedStage0Channel>()
                    .ok_or_else(|| "internal state type mismatch".to_string())?;
                if cached.theta.as_slice() != theta {
                    let (_phis, rho_bar, drho_dtheta) =
                        self.eval_sdf_and_density(theta, need_grads)?;
                    cached.theta.clear();
                    cached.theta.extend_from_slice(theta);
                    cached.rho_bar = rho_bar;
                    cached.drho_dtheta = drho_dtheta;
                } else if need_grads && cached.drho_dtheta.is_none() {
                    let (_, _, dg) = self.eval_sdf_and_density(theta, true)?;
                    cached.drho_dtheta = dg;
                }

                let grad_mode = if need_grads {
                    EvalGradMode::DpAndTks
                } else {
                    EvalGradMode::None
                };
                let ev = eval_fluid_cht_inner(
                    &self.problem,
                    &cached.rho_bar,
                    grad_mode,
                    false,
                    &mut cached.solver_cache,
                    None,
                )?;

                let mut objectives = BTreeMap::new();
                objectives.insert("pressure_drop_pa".into(), ev.pressure_drop_pa);
                objectives.insert("peak_temp_k".into(), ev.ks_peak_temp_k);

                let mut objective_grads = BTreeMap::new();
                if need_grads && let Some(ref drho) = cached.drho_dtheta {
                    let nc = self.problem.n_cells();
                    let mut g_dp = vec![0.0; n_theta];
                    let mut g_tks = vec![0.0; n_theta];
                    for c in 0..nc {
                        let off = c * n_theta;
                        let s_dp = ev.d_dp_drho[c];
                        let s_tk = ev.d_tks_drho[c];
                        for k in 0..n_theta {
                            let drc = drho[off + k];
                            g_dp[k] += s_dp * drc;
                            g_tks[k] += s_tk * drc;
                        }
                    }
                    objective_grads.insert("pressure_drop_pa".into(), g_dp);
                    objective_grads.insert("peak_temp_k".into(), g_tks);
                }

                let mut metrics = BTreeMap::new();
                metrics.insert("power_dissipation_w".into(), ev.power_dissipation_w);
                metrics.insert("mean_heated_temp_k".into(), ev.mean_heated_temp_k);
                metrics.insert("max_heated_temp_k".into(), ev.max_heated_temp_k);
                metrics.insert("mass_imbalance_rel".into(), ev.mass_imbalance_rel);
                metrics.insert("energy_imbalance_rel".into(), ev.energy_imbalance_rel);

                let u_mag: Vec<f64> = ev
                    .u_cell
                    .iter()
                    .zip(&ev.v_cell)
                    .map(|(u, v)| u.hypot(*v))
                    .collect();
                let mut overlays = BTreeMap::new();
                overlays.insert("velocity_mag_m_s".into(), u_mag);
                overlays.insert("pressure_pa".into(), ev.p_cell);
                overlays.insert("temperature_k".into(), ev.t_cell);

                let snapshot = Some(TopologySnapshot {
                    bbox_2d: ([0.0, 0.0], [self.problem.lx_m, self.problem.ly_m]),
                    grid_nx: self.problem.nx,
                    grid_ny: self.problem.ny,
                    primary_field: cached.rho_bar.clone(),
                    primary_label: "fluid_density".into(),
                    overlay_fields: overlays,
                    contours: Vec::new(),
                    summary_metrics: BTreeMap::from([
                        ("pressure_drop_pa".into(), ev.pressure_drop_pa),
                        ("peak_temp_k".into(), ev.ks_peak_temp_k),
                    ]),
                    ..Default::default()
                });

                Ok(StageOutcome {
                    objectives,
                    objective_grads,
                    constraints: Vec::new(),
                    constraint_grads: Vec::new(),
                    metrics,
                    snapshot,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            other => Err(format!(
                "ImplicitChannelChtPhysics::eval_stage invalid stage index {other}"
            )),
        }
    }
}

/// Exact capsule signed distance and partial derivatives w.r.t. `(a, b, r)`.
#[inline]
fn capsule_sdf_and_grad(p: [f64; 2], a: [f64; 2], b: [f64; 2], r: f64) -> (f64, [f64; 2], [f64; 2], f64) {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let l2 = bax * bax + bay * bay;
    let t = if l2 > 1e-30 {
        ((pax * bax + pay * bay) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = pax - t * bax;
    let dy = pay - t * bay;
    let dist = dx.hypot(dy);
    let (nx, ny) = if dist > 1e-15 {
        (dx / dist, dy / dist)
    } else {
        (0.0, 0.0)
    };
    (
        dist - r,
        [-(1.0 - t) * nx, -(1.0 - t) * ny],
        [-t * nx, -t * ny],
        -1.0,
    )
}

/// Exact basis weights `d(eval_bspline_tensor_2d)/d(coeffs)` at normalized `(u, v) in [0, 1]^2`.
fn bspline_tensor_2d_grad(nu: usize, nv: usize, u: f64, v: f64) -> Vec<f64> {
    let mut g = vec![0.0; nu * nv];
    if nu == 0 || nv == 0 {
        return g;
    }
    if nu == 1 && nv == 1 {
        g[0] = 1.0;
        return g;
    }
    let su = u.clamp(0.0, 1.0) * nu.saturating_sub(1) as f64;
    let sv = v.clamp(0.0, 1.0) * nv.saturating_sub(1) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let tu = (su - iu as f64).clamp(0.0, 1.0);
    let tv = (sv - iv as f64).clamp(0.0, 1.0);
    let wu = cubic_bspline_weights(tu);
    let wv = cubic_bspline_weights(tv);
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            g[ci * nv + cj] += wa * wv[b as usize];
        }
    }
    g
}

// =================================================================================================
// 3D Staggered MAC Fluid Flow & Conjugate Heat Transfer (CHT) Topology Optimization
// =================================================================================================

/// Linear system solver backend for 3D staggered MAC Darcy–Brinkman flow and energy systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidChtSolverBackend3D {
    /// Uses `faer` sparse LU below `20_000` flow DOFs (`nu + nv + nw + np`), switching automatically
    /// to Block-SIMPLE preconditioned GMRES (`Ilu(0)` on `F` + SA-AMG-PCG on SPD pressure Schur
    /// `B D_F^{-1} B^T`, plus `Ilu(0)`-BiCGStab/GMRES for 3D thermal) above that cutoff.
    #[default]
    Auto,
    /// `faer` sparse LU with symbolic pattern caching (`LuCache`).
    SparseLu,
    /// Matrix-splitting Block-SIMPLE right/left-preconditioned GMRES (`omp::pde::krylov::gmres`).
    GmresSimple,
}

/// Spatial density filter used by [`solve_fluid_cht_topopt_3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FluidChtFilter3D {
    /// Radial linear cone filter (`ConeFilter`).
    #[default]
    Cone,
    /// 3D `Hex8` Helmholtz PDE filter (`UnstructuredHelmholtzFilter` with Cholesky / SA-AMG-PCG).
    Helmholtz,
}

/// 3D steady Darcy–Brinkman Navier–Stokes + Conjugate Heat Transfer problem over `[0, Lx] x [0, Ly] x [0, Lz]`.
///
/// Cell index ordering is `(i * ny + j) * nz + k`, matching `Implicit3D::DensityGrid3D` and
/// `VolumeField3D`. Physical cell density `\bar{\rho} = 1` represents open fluid and `\bar{\rho} = 0`
/// represents solid conducting material.
#[derive(Clone, Debug)]
pub struct FluidChtProblem3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lx_m: f64,
    pub ly_m: f64,
    pub lz_m: f64,
    pub mu_pa_s: f64,
    pub rho_fluid_kg_m3: f64,
    pub cp_fluid_j_kgk: f64,
    pub k_fluid_w_mk: f64,
    pub k_solid_w_mk: f64,
    pub alpha_min: f64,
    pub alpha_max: f64,
    pub q_brinkman: f64,
    pub k_law: ThermalConductivityLaw,
    pub include_convection: bool,
    pub t_inlet_ref_k: f64,
    pub q_solid_w_m3: Vec<f64>,
    pub q_fluid_w_m3: Vec<f64>,
    pub heated_mask: Vec<bool>,
    /// West (`x = 0`, `ny * nz` in `j * nz + k` order).
    pub west_bc: Vec<FlowBoundaryBc>,
    /// East (`x = Lx`, `ny * nz` in `j * nz + k` order).
    pub east_bc: Vec<FlowBoundaryBc>,
    /// South (`y = 0`, `nx * nz` in `i * nz + k` order).
    pub south_bc: Vec<FlowBoundaryBc>,
    /// North (`y = Ly`, `nx * nz` in `i * nz + k` order).
    pub north_bc: Vec<FlowBoundaryBc>,
    /// Bottom (`z = 0`, `nx * ny` in `i * ny + j` order).
    pub bottom_bc: Vec<FlowBoundaryBc>,
    /// Top (`z = Lz`, `nx * ny` in `i * ny + j` order).
    pub top_bc: Vec<FlowBoundaryBc>,
    pub west_tbc: Vec<ThermalBoundaryBc>,
    pub east_tbc: Vec<ThermalBoundaryBc>,
    pub south_tbc: Vec<ThermalBoundaryBc>,
    pub north_tbc: Vec<ThermalBoundaryBc>,
    pub bottom_tbc: Vec<ThermalBoundaryBc>,
    pub top_tbc: Vec<ThermalBoundaryBc>,
    pub vol_frac_max: f64,
    pub vol_frac_min: Option<f64>,
    pub fixed_density: Vec<Option<f64>>,
    pub passive_solid: Vec<bool>,
    pub outlet_targets_m3_s: Vec<(usize, f64)>,
    pub objective: FluidChtObjective,
    pub solver_opts: FluidChtSolverOptions,
    pub topopt_cfg: FluidChtTopOptConfig,
    pub solver_backend: FluidChtSolverBackend3D,
    pub filter_kind: FluidChtFilter3D,
}

impl FluidChtProblem3D {
    /// Creates an empty 3D duct/CHT grid with all-wall adiabatic boundaries (`(nx, ny, nz)`).
    pub fn new(nx: usize, ny: usize, nz: usize, lx_m: f64, ly_m: f64, lz_m: f64) -> Self {
        let nc = nx * ny * nz;
        Self {
            nx,
            ny,
            nz,
            lx_m,
            ly_m,
            lz_m,
            mu_pa_s: 1.0e-3,
            rho_fluid_kg_m3: 997.0,
            cp_fluid_j_kgk: 4184.0,
            k_fluid_w_mk: 0.6,
            k_solid_w_mk: 200.0,
            alpha_min: 0.0,
            alpha_max: 1.0e6,
            q_brinkman: 0.05,
            k_law: ThermalConductivityLaw::SimpSolid { p: 3.0 },
            include_convection: true,
            t_inlet_ref_k: 300.0,
            q_solid_w_m3: vec![0.0; nc],
            q_fluid_w_m3: vec![0.0; nc],
            heated_mask: vec![true; nc],
            west_bc: vec![FlowBoundaryBc::Wall; ny * nz],
            east_bc: vec![FlowBoundaryBc::Wall; ny * nz],
            south_bc: vec![FlowBoundaryBc::Wall; nx * nz],
            north_bc: vec![FlowBoundaryBc::Wall; nx * nz],
            bottom_bc: vec![FlowBoundaryBc::Wall; nx * ny],
            top_bc: vec![FlowBoundaryBc::Wall; nx * ny],
            west_tbc: vec![ThermalBoundaryBc::Adiabatic; ny * nz],
            east_tbc: vec![ThermalBoundaryBc::Adiabatic; ny * nz],
            south_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * nz],
            north_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * nz],
            bottom_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * ny],
            top_tbc: vec![ThermalBoundaryBc::Adiabatic; nx * ny],
            vol_frac_max: 0.4,
            vol_frac_min: None,
            fixed_density: vec![None; nc],
            passive_solid: Vec::new(),
            outlet_targets_m3_s: Vec::new(),
            objective: FluidChtObjective::PowerDissipation,
            solver_opts: FluidChtSolverOptions::default(),
            topopt_cfg: FluidChtTopOptConfig::default(),
            solver_backend: FluidChtSolverBackend3D::Auto,
            filter_kind: FluidChtFilter3D::Cone,
        }
    }

    #[inline]
    pub fn n_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    pub fn dx(&self) -> f64 {
        self.lx_m / self.nx as f64
    }

    #[inline]
    pub fn dy(&self) -> f64 {
        self.ly_m / self.ny as f64
    }

    #[inline]
    pub fn dz(&self) -> f64 {
        self.lz_m / self.nz as f64
    }

    #[inline]
    pub fn cell_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            (i as f64 + 0.5) * self.dx(),
            (j as f64 + 0.5) * self.dy(),
            (k as f64 + 0.5) * self.dz(),
        ]
    }

    /// Classic 3D Stokes 90-degree pipe bend benchmark on `[0, 1]^3` m
    /// (`mu = 1 Pa*s`, West centered port -> South centered port, `alpha_max = 2.5e4`).
    pub fn pipe_bend_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 1.0, 1.0, 1.0);
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0;
        p.alpha_min = 0.0;
        p.alpha_max = 2.5e4;
        p.q_brinkman = 0.01;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.objective = FluidChtObjective::PowerDissipation;

        let (dx, dy, dz) = (p.dx(), p.dy(), p.dz());
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy;
            if yc >= 0.65 && yc <= 0.90 {
                let sy = (yc - 0.65) / 0.25;
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz;
                    if zc >= 0.35 && zc <= 0.65 {
                        let sz = (zc - 0.35) / 0.30;
                        p.west_bc[j * nz + k] = FlowBoundaryBc::Inlet {
                            u_n: 16.0 * sy * (1.0 - sy) * sz * (1.0 - sz),
                            u_t: 0.0,
                        };
                    }
                }
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= 0.65 && xc <= 0.90 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz;
                    if zc >= 0.35 && zc <= 0.65 {
                        p.south_bc[i * nz + k] = FlowBoundaryBc::Outlet {
                            p_out_pa: 0.0,
                            group: 0,
                        };
                    }
                }
            }
        }
        p.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 45,
            use_heaviside: false,
            q_brinkman_stages: vec![(0, 0.01), (18, 0.1)],
            mma_move_limit: 0.2,
            ..FluidChtTopOptConfig::default()
        };
        p
    }

    /// 3D microchannel cold plate CHT benchmark on `60 x 40 x 20 mm^3` aluminum heat sink with
    /// bottom uniform heat flux `5.0e4 W/m^2`, West coolant inlet (`300 K`), and East outlet.
    pub fn cold_plate_cht_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 0.06, 0.04, 0.02);
        p.mu_pa_s = 8.9e-4;
        p.rho_fluid_kg_m3 = 997.0;
        p.cp_fluid_j_kgk = 4184.0;
        p.k_fluid_w_mk = 0.6;
        p.k_solid_w_mk = 200.0;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e8;
        p.q_brinkman = 0.05;
        p.include_convection = true;
        p.t_inlet_ref_k = 300.0;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);
        p.k_law = ThermalConductivityLaw::SimpSolid { p: 3.0 };

        let (dy, dz) = (p.dy(), p.dz());
        let u_mean = 0.15;
        for j in 0..ny {
            let sy = (j as f64 + 0.5) * dy / p.ly_m;
            if sy >= 0.2 && sy <= 0.8 {
                let fy = (sy - 0.2) / 0.6;
                for k in 0..nz {
                    let sz = (k as f64 + 0.5) * dz / p.lz_m;
                    if sz >= 0.2 && sz <= 0.9 {
                        let fz = (sz - 0.2) / 0.7;
                        p.west_bc[j * nz + k] = FlowBoundaryBc::Inlet {
                            u_n: 2.25 * u_mean * 4.0 * fy * (1.0 - fy) * 4.0 * fz * (1.0 - fz),
                            u_t: 0.0,
                        };
                        p.west_tbc[j * nz + k] = ThermalBoundaryBc::FixedTemp { temp_k: 300.0 };
                    }
                }
            }
        }
        for j in 0..ny {
            let sy = (j as f64 + 0.5) * dy / p.ly_m;
            if sy >= 0.2 && sy <= 0.8 {
                for k in 0..nz {
                    let sz = (k as f64 + 0.5) * dz / p.lz_m;
                    if sz >= 0.2 && sz <= 0.9 {
                        p.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
                    }
                }
            }
        }
        for i in 0..nx {
            for j in 0..ny {
                p.bottom_tbc[i * ny + j] = ThermalBoundaryBc::HeatFlux { q_in_w_m2: 5.0e4 };
            }
        }
        p.heated_mask = vec![false; p.n_cells()];
        for i in 0..nx {
            for j in 0..ny {
                let idx = p.cell_idx(i, j, 0);
                p.heated_mask[idx] = true;
            }
        }
        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.25,
            w_tks: 0.75,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: 300.0,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        p
    }

    /// 3D 1-to-2 flow manifold splitter (`West` single inlet -> `East` & `North` equal-flow outlets)
    /// targeting both minimum power dissipation and equal flow-rate split across outlets.
    pub fn manifold_splitter_3d(nx: usize, ny: usize, nz: usize, vol_frac: f64) -> Self {
        let mut p = Self::new(nx, ny, nz, 0.08, 0.06, 0.04);
        p.rho_fluid_kg_m3 = 0.0;
        p.include_convection = false;
        p.mu_pa_s = 1.0e-2;
        p.alpha_min = 0.0;
        p.alpha_max = 1.0e7;
        p.q_brinkman = 0.02;
        p.vol_frac_max = vol_frac.clamp(0.05, 0.95);

        let (dx, dy, dz) = (p.dx(), p.dy(), p.dz());
        let mut q_in_total = 0.0;
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy / p.ly_m;
            if yc >= 0.35 && yc <= 0.65 {
                let sy = (yc - 0.35) / 0.30;
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        let sz = (zc - 0.30) / 0.40;
                        let u_n = 0.5 * 16.0 * sy * (1.0 - sy) * sz * (1.0 - sz);
                        p.west_bc[j * nz + k] = FlowBoundaryBc::Inlet { u_n, u_t: 0.0 };
                        q_in_total += u_n * dy * dz;
                    }
                }
            }
        }
        // Outlet group 0 on East lower branch, Outlet group 1 on North upper branch
        for j in 0..ny {
            let yc = (j as f64 + 0.5) * dy / p.ly_m;
            if yc >= 0.20 && yc <= 0.50 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        p.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
                    }
                }
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx / p.lx_m;
            if xc >= 0.55 && xc <= 0.85 {
                for k in 0..nz {
                    let zc = (k as f64 + 0.5) * dz / p.lz_m;
                    if zc >= 0.30 && zc <= 0.70 {
                        p.north_bc[i * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 1 };
                    }
                }
            }
        }
        let q_each = 0.5 * q_in_total.max(1e-12);
        p.outlet_targets_m3_s = vec![(0, q_each), (1, q_each)];
        p.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.0,
            w_tks: 0.0,
            dp_ref_pa: 1.0,
            dt_ref_k: 1.0,
            t_ref_k: 300.0,
            w_phi: 0.3,
            phi_ref_w: 0.0,
            w_unif: 0.7,
            unif_ref: 0.0,
        };
        p
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err("FluidChtProblem3D requires nx, ny, nz >= 1".into());
        }
        if !(self.lx_m > 0.0 && self.ly_m > 0.0 && self.lz_m > 0.0) {
            return Err("FluidChtProblem3D requires positive dimensions lx_m, ly_m, lz_m".into());
        }
        if !(self.mu_pa_s > 0.0 && self.mu_pa_s.is_finite()) {
            return Err("mu_pa_s must be finite and > 0".into());
        }
        let nc = self.n_cells();
        if self.q_solid_w_m3.len() != nc
            || self.q_fluid_w_m3.len() != nc
            || self.heated_mask.len() != nc
            || self.fixed_density.len() != nc
        {
            return Err("cell-field vector length mismatch with nx * ny * nz".into());
        }
        if !self.passive_solid.is_empty() && self.passive_solid.len() != nc {
            return Err(format!("passive_solid len {} != nc {nc}", self.passive_solid.len()));
        }
        if self.west_bc.len() != self.ny * self.nz
            || self.east_bc.len() != self.ny * self.nz
            || self.south_bc.len() != self.nx * self.nz
            || self.north_bc.len() != self.nx * self.nz
            || self.bottom_bc.len() != self.nx * self.ny
            || self.top_bc.len() != self.nx * self.ny
            || self.west_tbc.len() != self.ny * self.nz
            || self.east_tbc.len() != self.ny * self.nz
            || self.south_tbc.len() != self.nx * self.nz
            || self.north_tbc.len() != self.nx * self.nz
            || self.bottom_tbc.len() != self.nx * self.ny
            || self.top_tbc.len() != self.nx * self.ny
        {
            return Err("3D boundary slice length mismatch with grid face dimensions".into());
        }
        if !(0.0..=1.0).contains(&self.vol_frac_max) {
            return Err("vol_frac_max must lie in [0, 1]".into());
        }
        Ok(())
    }

    fn has_outlet(&self) -> bool {
        self.west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .chain(&self.bottom_bc)
            .chain(&self.top_bc)
            .any(|bc| matches!(bc, FlowBoundaryBc::Outlet { .. }))
    }

    fn u_scale_ref(&self) -> f64 {
        let mut m = 0.0_f64;
        for bc in self
            .west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .chain(&self.bottom_bc)
            .chain(&self.top_bc)
        {
            if let FlowBoundaryBc::Inlet { u_n, u_t } = bc {
                m = m.max(u_n.abs()).max(u_t.abs());
            }
        }
        m.max(1e-6)
    }

    fn design_indices(&self) -> Vec<usize> {
        let mut idx = Vec::new();
        for (c, fd) in self.fixed_density.iter().enumerate() {
            let is_passive_solid = self.passive_solid.get(c).copied().unwrap_or(false);
            if fd.is_none() && !is_passive_solid {
                idx.push(c);
            }
        }
        if idx.is_empty() {
            (0..self.n_cells()).collect()
        } else {
            idx
        }
    }

    #[inline]
    fn bc_at(&self, axis: usize, is_max: bool, c1: usize, c2: usize) -> FlowBoundaryBc {
        match (axis, is_max) {
            (0, false) => self.west_bc[c1 * self.nz + c2],
            (0, true) => self.east_bc[c1 * self.nz + c2],
            (1, false) => self.south_bc[c1 * self.nz + c2],
            (1, true) => self.north_bc[c1 * self.nz + c2],
            (2, false) => self.bottom_bc[c1 * self.ny + c2],
            _ => self.top_bc[c1 * self.ny + c2],
        }
    }

    #[inline]
    fn tbc_at(&self, axis: usize, is_max: bool, c1: usize, c2: usize) -> ThermalBoundaryBc {
        match (axis, is_max) {
            (0, false) => self.west_tbc[c1 * self.nz + c2],
            (0, true) => self.east_tbc[c1 * self.nz + c2],
            (1, false) => self.south_tbc[c1 * self.nz + c2],
            (1, true) => self.north_tbc[c1 * self.nz + c2],
            (2, false) => self.bottom_tbc[c1 * self.ny + c2],
            _ => self.top_tbc[c1 * self.ny + c2],
        }
    }

    #[inline]
    fn bc_at_cell(&self, axis: usize, is_max: bool, cell: [usize; 3]) -> FlowBoundaryBc {
        match axis {
            0 => self.bc_at(0, is_max, cell[1], cell[2]),
            1 => self.bc_at(1, is_max, cell[0], cell[2]),
            _ => self.bc_at(2, is_max, cell[0], cell[1]),
        }
    }
}

/// Cached sparse symbolic LU patterns and warm-start vector for 3D MAC evaluations.
#[derive(Clone, Default)]
pub struct FluidChtSolverCache3D {
    sym_stokes: LuCache<f64>,
    sym_ns: LuCache<f64>,
    sym_temp: LuCache<f64>,
    warm_w: Option<Vec<f64>>,
}

impl FluidChtSolverCache3D {
    pub fn clear(&mut self) {
        self.sym_stokes = LuCache::default();
        self.sym_ns = LuCache::default();
        self.sym_temp = LuCache::default();
        self.warm_w = None;
    }
}

/// Output of one 3D MAC Darcy–Brinkman fluid flow + CHT evaluation.
#[derive(Clone, Debug)]
pub struct FluidChtEval3D {
    pub u_faces: Vec<f64>,
    pub v_faces: Vec<f64>,
    pub w_faces: Vec<f64>,
    pub u_cell: Vec<f64>,
    pub v_cell: Vec<f64>,
    pub w_cell: Vec<f64>,
    pub p_cell: Vec<f64>,
    pub t_cell: Vec<f64>,
    pub power_dissipation_w: f64,
    pub pressure_drop_pa: f64,
    pub mean_heated_temp_k: f64,
    pub ks_peak_temp_k: f64,
    pub max_heated_temp_k: f64,
    pub thermal_compliance_wk: f64,
    pub outlet_flows_m3_s: BTreeMap<usize, f64>,
    pub outlet_uniformity: f64,
    pub mass_in_m3_s: f64,
    pub mass_out_m3_s: f64,
    pub mass_imbalance_rel: f64,
    pub energy_imbalance_rel: f64,
    pub objective_value: f64,
    pub newton_iters: usize,
    pub flow_residual_norm: f64,
    pub solver_backend_used: String,
    pub d_phi_drho: Vec<f64>,
    pub d_dp_drho: Vec<f64>,
    pub d_tmean_drho: Vec<f64>,
    pub d_tks_drho: Vec<f64>,
    pub d_thermal_compliance_drho: Vec<f64>,
    pub d_unif_drho: Vec<f64>,
    pub d_objective_drho: Vec<f64>,
}

/// Output of 3D continuum fluid/CHT topology optimization ([`solve_fluid_cht_topopt_3d`]).
#[derive(Clone, Debug)]
pub struct FluidChtResult3D {
    pub rho_design: Vec<f64>,
    pub rho_phys: Vec<f64>,
    pub eval: FluidChtEval3D,
    pub objective_history: Vec<f64>,
    pub vol_frac_history: Vec<f64>,
    pub final_vol_frac: f64,
    pub iterations: usize,
    pub converged: bool,
    pub morph_snapshots: Vec<(usize, f64, Vec<f64>)>,
}

impl FluidChtResult3D {
    /// Converts the optimized 3D fluid channel density (`1.0` = fluid, `0.0` = solid) to an
    /// [`Implicit3D::DensityGrid3D`] centered on the staggered MAC cell centers for CAD export
    /// and Marching Tetrahedra fluid-channel surface extraction.
    pub fn to_density_implicit_3d(&self, prob: &FluidChtProblem3D, iso: f64) -> Implicit3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        Implicit3D::DensityGrid3D {
            origin: [0.5 * dx, 0.5 * dy, 0.5 * dz],
            dx,
            dy,
            dz,
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            rho: self.rho_phys.clone(),
            iso,
        }
    }

    /// Converts the complement solid wall field `1.0 - rho_phys` (`1.0` = solid wall/fins) to an
    /// [`Implicit3D::DensityGrid3D`] for heat-sink solid geometry extraction.
    pub fn to_solid_implicit_3d(&self, prob: &FluidChtProblem3D, iso: f64) -> Implicit3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        let solid: Vec<f64> = self.rho_phys.iter().map(|&r| (1.0 - r).clamp(0.0, 1.0)).collect();
        Implicit3D::DensityGrid3D {
            origin: [0.5 * dx, 0.5 * dy, 0.5 * dz],
            dx,
            dy,
            dz,
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            rho: solid,
            iso,
        }
    }

    /// Exports volumetric density, velocity magnitude, components, pressure, and temperature into
    /// a [`VolumeField3D`] ready for 3D visualization and isosurface extraction.
    pub fn to_volume_fields(&self, prob: &FluidChtProblem3D) -> VolumeField3D {
        let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
        let nc = prob.n_cells();
        let mut extra_fields = BTreeMap::new();
        let fluid_f32: Vec<f32> = self.rho_phys.iter().map(|&v| v as f32).collect();
        let solid_f32: Vec<f32> = self.rho_phys.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0) as f32).collect();
        let mut vmag = Vec::with_capacity(nc);
        for c in 0..nc {
            let (u, v, w) = (self.eval.u_cell[c], self.eval.v_cell[c], self.eval.w_cell[c]);
            vmag.push((u * u + v * v + w * w).sqrt() as f32);
        }
        extra_fields.insert("solid_density".into(), (solid_f32, "-".into()));
        extra_fields.insert("velocity_mag".into(), (vmag, "m/s".into()));
        extra_fields.insert(
            "vx".into(),
            (self.eval.u_cell.iter().map(|&x| x as f32).collect(), "m/s".into()),
        );
        extra_fields.insert(
            "vy".into(),
            (self.eval.v_cell.iter().map(|&x| x as f32).collect(), "m/s".into()),
        );
        extra_fields.insert(
            "vz".into(),
            (self.eval.w_cell.iter().map(|&x| x as f32).collect(), "m/s".into()),
        );
        extra_fields.insert(
            "pressure".into(),
            (self.eval.p_cell.iter().map(|&x| x as f32).collect(), "Pa".into()),
        );
        extra_fields.insert(
            "temperature".into(),
            (self.eval.t_cell.iter().map(|&x| x as f32).collect(), "K".into()),
        );
        VolumeField3D {
            nx: prob.nx,
            ny: prob.ny,
            nz: prob.nz,
            origin: [(0.5 * dx) as f32, (0.5 * dy) as f32, (0.5 * dz) as f32],
            spacing: [dx as f32, dy as f32, dz as f32],
            density: fluid_f32,
            extra_fields,
        }
    }
}

struct MacLayout3D {
    nx: usize,
    ny: usize,
    nz: usize,
    nu: usize,
    nv: usize,
    nw_z: usize,
    n_vel: usize,
    nc: usize,
    nw: usize,
}

impl MacLayout3D {
    fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let nu = (nx + 1) * ny * nz;
        let nv = nx * (ny + 1) * nz;
        let nw_z = nx * ny * (nz + 1);
        let n_vel = nu + nv + nw_z;
        let nc = nx * ny * nz;
        Self { nx, ny, nz, nu, nv, nw_z, n_vel, nc, nw: n_vel + nc }
    }

    #[inline]
    fn dims(&self) -> [usize; 3] {
        [self.nx, self.ny, self.nz]
    }

    #[inline]
    fn uid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    fn vid(&self, i: usize, j: usize, k: usize) -> usize {
        self.nu + (i * (self.ny + 1) + j) * self.nz + k
    }

    #[inline]
    fn wid(&self, i: usize, j: usize, k: usize) -> usize {
        self.nu + self.nv + (i * self.ny + j) * (self.nz + 1) + k
    }

    #[inline]
    fn pid(&self, i: usize, j: usize, k: usize) -> usize {
        self.n_vel + (i * self.ny + j) * self.nz + k
    }

    #[inline]
    fn cid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    #[inline]
    fn vel_idx(&self, axis: usize, p: [usize; 3]) -> usize {
        match axis {
            0 => self.uid(p[0], p[1], p[2]),
            1 => self.vid(p[0], p[1], p[2]),
            _ => self.wid(p[0], p[1], p[2]),
        }
    }

    #[inline]
    fn perp_axes(axis: usize) -> [usize; 2] {
        match axis {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        }
    }

    #[inline]
    fn vel_offset(&self, axis: usize) -> usize {
        match axis {
            0 => 0,
            1 => self.nu,
            _ => self.nu + self.nv,
        }
    }
}

#[inline]
fn bc_tangential_vel_3d(bc: FlowBoundaryBc, bc_axis: usize, vel_axis: usize) -> f64 {
    match bc {
        FlowBoundaryBc::Inlet { u_t, .. } => {
            if (bc_axis == 0 && vel_axis == 1) || (bc_axis != 0 && vel_axis == 0) {
                u_t
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn eval_alpha_and_faces_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    rho_bar: &[f64],
) -> (Vec<f64>, Vec<f64>, [Vec<f64>; 3]) {
    let law = MaterialLaw::DarcyBrinkman {
        alpha_min: prob.alpha_min,
        alpha_max: prob.alpha_max,
        q: prob.q_brinkman,
    };
    let (alpha_c, dalpha_c) = law.eval_slice(rho_bar);
    let dims = lay.dims();
    let mut a_faces = [
        vec![0.0; lay.nu],
        vec![0.0; lay.nv],
        vec![0.0; lay.nw_z],
    ];
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        for ia in 0..=na {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p0 = [0usize; 3];
                    p0[perp[0]] = i1;
                    p0[perp[1]] = i2;
                    let val = if ia == 0 {
                        p0[axis] = 0;
                        alpha_c[lay.cid(p0[0], p0[1], p0[2])]
                    } else if ia == na {
                        p0[axis] = na - 1;
                        alpha_c[lay.cid(p0[0], p0[1], p0[2])]
                    } else {
                        let mut p1 = p0;
                        p0[axis] = ia - 1;
                        p1[axis] = ia;
                        0.5 * (alpha_c[lay.cid(p0[0], p0[1], p0[2])]
                            + alpha_c[lay.cid(p1[0], p1[1], p1[2])])
                    };
                    let mut pf = p0;
                    pf[axis] = ia;
                    let local = lay.vel_idx(axis, pf) - lay.vel_offset(axis);
                    a_faces[axis][local] = val;
                }
            }
        }
    }
    (alpha_c, dalpha_c, a_faces)
}

#[allow(clippy::too_many_arguments)]
fn eval_flow_residual_and_jac_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    w: &[f64],
    a_faces: &[Vec<f64>; 3],
    conv_scale: f64,
    need_jac: bool,
) -> (Vec<f64>, Vec<Triplet<usize, usize, f64>>, bool) {
    let dims = lay.dims();
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let inv_h = [1.0 / h[0], 1.0 / h[1], 1.0 / h[2]];
    let inv_h2 = [inv_h[0] * inv_h[0], inv_h[1] * inv_h[1], inv_h[2] * inv_h[2]];
    let mu = prob.mu_pa_s;
    let rho_f = if prob.include_convection {
        prob.rho_fluid_kg_m3 * conv_scale
    } else {
        0.0
    };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let use_quad_wall = prob.solver_opts.use_quadratic_wall;
    let sb = mu * (inv_h2[0] + inv_h2[1] + inv_h2[2])
        + prob.alpha_min
        + inv_h[0].max(inv_h[1]).max(inv_h[2]);
    let pin_pressure = !prob.has_outlet();

    let mut res = vec![0.0; lay.nw];
    let mut trips = if need_jac {
        Vec::with_capacity(lay.nw * 11)
    } else {
        Vec::new()
    };

    #[inline]
    fn pj(need: bool, trips: &mut Vec<Triplet<usize, usize, f64>>, r: usize, c: usize, v: f64) {
        if need {
            trips.push(Triplet::new(r, c, v));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn add_tang_wall_diff(
        res: &mut [f64],
        trips: &mut Vec<Triplet<usize, usize, f64>>,
        need: bool,
        mu: f64,
        use_quad_wall: bool,
        bc_a: FlowBoundaryBc,
        bc_b: FlowBoundaryBc,
        bc_axis: usize,
        vel_axis: usize,
        u0: f64,
        u1: f64,
        idx0: usize,
        idx1: usize,
        h_step: f64,
        n_cells_orth: usize,
    ) {
        let c = 0.5 * mu / (h_step * h_step);
        for bc in [bc_a, bc_b] {
            match bc {
                FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                    let uw = bc_tangential_vel_3d(bc, bc_axis, vel_axis);
                    if use_quad_wall && n_cells_orth >= 2 {
                        res[idx0] += c * (3.0 * u0 - (1.0 / 3.0) * u1 - (8.0 / 3.0) * uw);
                        pj(need, trips, idx0, idx0, 3.0 * c);
                        pj(need, trips, idx0, idx1, -(1.0 / 3.0) * c);
                    } else {
                        res[idx0] += c * 2.0 * (u0 - uw);
                        pj(need, trips, idx0, idx0, 2.0 * c);
                    }
                }
                FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
            }
        }
    }

    // 1. Axis-parameterized 3D momentum equations (u, v, w)
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        let off = lay.vel_offset(axis);

        for ia in 0..=na {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p = [0usize; 3];
                    p[axis] = ia;
                    p[perp[0]] = i1;
                    p[perp[1]] = i2;
                    let row = lay.vel_idx(axis, p);
                    let u_c = w[row];
                    let af = a_faces[axis][row - off];

                    let is_min_bnd = ia == 0;
                    let is_max_bnd = ia == na;
                    if is_min_bnd || is_max_bnd {
                        let bc = prob.bc_at(axis, is_max_bnd, i1, i2);
                        match bc {
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                                res[row] = sb * u_c;
                                pj(need_jac, &mut trips, row, row, sb);
                            }
                            FlowBoundaryBc::Inlet { u_n, .. } => {
                                let u_target = if is_min_bnd { u_n } else { -u_n };
                                res[row] = sb * (u_c - u_target);
                                pj(need_jac, &mut trips, row, row, sb);
                            }
                            FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                                let ci = if is_min_bnd { 0 } else { na - 1 };
                                let mut p_cell_pos = p;
                                p_cell_pos[axis] = ci;
                                let p_idx = lay.pid(p_cell_pos[0], p_cell_pos[1], p_cell_pos[2]);
                                let p_cell = w[p_idx];

                                let mut p_nbr = p;
                                p_nbr[axis] = if is_min_bnd { 1 } else { na - 1 };
                                let u_nbr_idx = lay.vel_idx(axis, p_nbr);
                                let u_nbr = w[u_nbr_idx];

                                if is_max_bnd {
                                    res[row] += (p_out_pa - p_cell) / (0.5 * h[axis]);
                                    pj(need_jac, &mut trips, row, p_idx, -1.0 / (0.5 * h[axis]));
                                } else {
                                    res[row] += (p_cell - p_out_pa) / (0.5 * h[axis]);
                                    pj(need_jac, &mut trips, row, p_idx, 1.0 / (0.5 * h[axis]));
                                }
                                let cn = mu / (0.5 * h[axis] * h[axis]);
                                res[row] += cn * (u_c - u_nbr) + af * u_c;
                                pj(need_jac, &mut trips, row, row, cn + af);
                                pj(need_jac, &mut trips, row, u_nbr_idx, -cn);

                                for &dt in &perp {
                                    let ct = mu * inv_h2[dt];
                                    let it = p[dt];
                                    let nt = dims[dt];
                                    if it < nt - 1 {
                                        let mut p_hi = p;
                                        p_hi[dt] += 1;
                                        let idx_hi = lay.vel_idx(axis, p_hi);
                                        res[row] += ct * (u_c - w[idx_hi]);
                                        pj(need_jac, &mut trips, row, row, ct);
                                        pj(need_jac, &mut trips, row, idx_hi, -ct);
                                    } else {
                                        let bc_t = prob.bc_at_cell(dt, true, p_cell_pos);
                                        let idx_lo = if nt >= 2 {
                                            let mut p_lo = p;
                                            p_lo[dt] -= 1;
                                            lay.vel_idx(axis, p_lo)
                                        } else {
                                            row
                                        };
                                        add_tang_wall_diff(
                                            &mut res,
                                            &mut trips,
                                            need_jac,
                                            mu,
                                            use_quad_wall && nt >= 2,
                                            bc_t,
                                            bc_t,
                                            dt,
                                            axis,
                                            u_c,
                                            w[idx_lo],
                                            row,
                                            idx_lo,
                                            h[dt],
                                            nt,
                                        );
                                    }
                                    if it > 0 {
                                        let mut p_lo = p;
                                        p_lo[dt] -= 1;
                                        let idx_lo = lay.vel_idx(axis, p_lo);
                                        res[row] += ct * (u_c - w[idx_lo]);
                                        pj(need_jac, &mut trips, row, row, ct);
                                        pj(need_jac, &mut trips, row, idx_lo, -ct);
                                    } else {
                                        let bc_t = prob.bc_at_cell(dt, false, p_cell_pos);
                                        let idx_hi = if nt >= 2 {
                                            let mut p_hi = p;
                                            p_hi[dt] += 1;
                                            lay.vel_idx(axis, p_hi)
                                        } else {
                                            row
                                        };
                                        add_tang_wall_diff(
                                            &mut res,
                                            &mut trips,
                                            need_jac,
                                            mu,
                                            use_quad_wall && nt >= 2,
                                            bc_t,
                                            bc_t,
                                            dt,
                                            axis,
                                            u_c,
                                            w[idx_hi],
                                            row,
                                            idx_hi,
                                            h[dt],
                                            nt,
                                        );
                                    }
                                }

                                if rho_f > 0.0 {
                                    let u_mid = 0.5 * (u_nbr + u_c);
                                    let (s_m, ds_m) = smooth_abs_and_deriv(u_mid, eps_u);
                                    let up_m = 0.5 * (u_mid + s_m);
                                    let um_m = 0.5 * (u_mid - s_m);
                                    let dup_m = 0.5 * (1.0 + ds_m);
                                    let dum_m = 0.5 * (1.0 - ds_m);
                                    let ih = 1.0 / (0.5 * h[axis]);
                                    if is_max_bnd {
                                        let fm = rho_f * (up_m * u_nbr + um_m * u_c);
                                        let dfm_dnbr = rho_f * (up_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                        let dfm_dc = rho_f * (um_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                        let (ueff, dueff) = ddn_outlet_vel_and_deriv(u_c, 1.0, eps_u);
                                        let fout = rho_f * ueff * u_c;
                                        let dfout_dc = rho_f * (dueff * u_c + ueff);
                                        res[row] += ih * (fout - fm);
                                        pj(need_jac, &mut trips, row, row, ih * (dfout_dc - dfm_dc));
                                        pj(need_jac, &mut trips, row, u_nbr_idx, -ih * dfm_dnbr);
                                    } else {
                                        let fm = rho_f * (up_m * u_c + um_m * u_nbr);
                                        let dfm_dc = rho_f * (up_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                        let dfm_dnbr = rho_f * (um_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                        let (ueff, dueff) = ddn_outlet_vel_and_deriv(u_c, -1.0, eps_u);
                                        let fout = rho_f * ueff * u_c;
                                        let dfout_dc = rho_f * (dueff * u_c + ueff);
                                        res[row] += ih * (fm - fout);
                                        pj(need_jac, &mut trips, row, row, ih * (dfm_dc - dfout_dc));
                                        pj(need_jac, &mut trips, row, u_nbr_idx, ih * dfm_dnbr);
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Interior normal face: 1 <= ia < na
                    let cell_hi = p;
                    let mut cell_lo = p;
                    cell_lo[axis] = ia - 1;
                    let p_hi_idx = lay.pid(cell_hi[0], cell_hi[1], cell_hi[2]);
                    let p_lo_idx = lay.pid(cell_lo[0], cell_lo[1], cell_lo[2]);
                    res[row] += (w[p_hi_idx] - w[p_lo_idx]) * inv_h[axis] + af * u_c;
                    pj(need_jac, &mut trips, row, p_hi_idx, inv_h[axis]);
                    pj(need_jac, &mut trips, row, p_lo_idx, -inv_h[axis]);
                    pj(need_jac, &mut trips, row, row, af);

                    let mut p_fwd = p;
                    p_fwd[axis] += 1;
                    let mut p_bwd = p;
                    p_bwd[axis] -= 1;
                    let idx_fwd = lay.vel_idx(axis, p_fwd);
                    let idx_bwd = lay.vel_idx(axis, p_bwd);
                    let cn = mu * inv_h2[axis];
                    res[row] += cn * (2.0 * u_c - w[idx_fwd] - w[idx_bwd]);
                    pj(need_jac, &mut trips, row, row, 2.0 * cn);
                    pj(need_jac, &mut trips, row, idx_fwd, -cn);
                    pj(need_jac, &mut trips, row, idx_bwd, -cn);

                    for &dt in &perp {
                        let ct = mu * inv_h2[dt];
                        let it = p[dt];
                        let nt = dims[dt];
                        if it < nt - 1 {
                            let mut p_hi = p;
                            p_hi[dt] += 1;
                            let idx_hi = lay.vel_idx(axis, p_hi);
                            res[row] += ct * (u_c - w[idx_hi]);
                            pj(need_jac, &mut trips, row, row, ct);
                            pj(need_jac, &mut trips, row, idx_hi, -ct);
                        } else {
                            let b0 = prob.bc_at_cell(dt, true, cell_lo);
                            let b1 = prob.bc_at_cell(dt, true, cell_hi);
                            let idx_lo = if nt >= 2 {
                                let mut p_lo = p;
                                p_lo[dt] -= 1;
                                lay.vel_idx(axis, p_lo)
                            } else {
                                row
                            };
                            add_tang_wall_diff(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall && nt >= 2,
                                b0,
                                b1,
                                dt,
                                axis,
                                u_c,
                                w[idx_lo],
                                row,
                                idx_lo,
                                h[dt],
                                nt,
                            );
                        }
                        if it > 0 {
                            let mut p_lo = p;
                            p_lo[dt] -= 1;
                            let idx_lo = lay.vel_idx(axis, p_lo);
                            res[row] += ct * (u_c - w[idx_lo]);
                            pj(need_jac, &mut trips, row, row, ct);
                            pj(need_jac, &mut trips, row, idx_lo, -ct);
                        } else {
                            let b0 = prob.bc_at_cell(dt, false, cell_lo);
                            let b1 = prob.bc_at_cell(dt, false, cell_hi);
                            let idx_hi = if nt >= 2 {
                                let mut p_hi = p;
                                p_hi[dt] += 1;
                                lay.vel_idx(axis, p_hi)
                            } else {
                                row
                            };
                            add_tang_wall_diff(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall && nt >= 2,
                                b0,
                                b1,
                                dt,
                                axis,
                                u_c,
                                w[idx_hi],
                                row,
                                idx_hi,
                                h[dt],
                                nt,
                            );
                        }
                    }

                    if rho_f > 0.0 {
                        let u_f = w[idx_fwd];
                        let u_b = w[idx_bwd];
                        let uf_mid = 0.5 * (u_c + u_f);
                        let (sf, dsf) = smooth_abs_and_deriv(uf_mid, eps_u);
                        let uf_p = 0.5 * (uf_mid + sf);
                        let uf_m = 0.5 * (uf_mid - sf);
                        let duf_p = 0.5 * (1.0 + dsf);
                        let duf_m = 0.5 * (1.0 - dsf);
                        let ff = rho_f * (uf_p * u_c + uf_m * u_f);
                        let dff_dc = rho_f * (uf_p + 0.5 * (duf_p * u_c + duf_m * u_f));
                        let dff_df = rho_f * (uf_m + 0.5 * (duf_p * u_c + duf_m * u_f));

                        let ub_mid = 0.5 * (u_b + u_c);
                        let (sbv, dsb) = smooth_abs_and_deriv(ub_mid, eps_u);
                        let ub_p = 0.5 * (ub_mid + sbv);
                        let ub_m = 0.5 * (ub_mid - sbv);
                        let dub_p = 0.5 * (1.0 + dsb);
                        let dub_m = 0.5 * (1.0 - dsb);
                        let fb = rho_f * (ub_p * u_b + ub_m * u_c);
                        let dfb_db = rho_f * (ub_p + 0.5 * (dub_p * u_b + dub_m * u_c));
                        let dfb_dc = rho_f * (ub_m + 0.5 * (dub_p * u_b + dub_m * u_c));

                        res[row] += (ff - fb) * inv_h[axis];
                        pj(need_jac, &mut trips, row, row, (dff_dc - dfb_dc) * inv_h[axis]);
                        pj(need_jac, &mut trips, row, idx_fwd, dff_df * inv_h[axis]);
                        pj(need_jac, &mut trips, row, idx_bwd, -dfb_db * inv_h[axis]);

                        for &dt in &perp {
                            let it = p[dt];
                            let nt = dims[dt];

                            // +dt side face at it + 1
                            let mut vl_p = cell_lo;
                            vl_p[dt] = it + 1;
                            let mut vr_p = cell_hi;
                            vr_p[dt] = it + 1;
                            let vl_p_idx = lay.vel_idx(dt, vl_p);
                            let vr_p_idx = lay.vel_idx(dt, vr_p);
                            let v_hi = 0.5 * (w[vl_p_idx] + w[vr_p_idx]);
                            let (svh, dsvh) = smooth_abs_and_deriv(v_hi, eps_u);
                            let vhp = 0.5 * (v_hi + svh);
                            let vhm = 0.5 * (v_hi - svh);
                            let dvhp = 0.5 * (1.0 + dsvh);
                            let dvhm = 0.5 * (1.0 - dsvh);
                            if it < nt - 1 {
                                let mut p_hi = p;
                                p_hi[dt] += 1;
                                let idx_hi = lay.vel_idx(axis, p_hi);
                                let u_hi = w[idx_hi];
                                let fh = rho_f * (vhp * u_c + vhm * u_hi);
                                let dfh_dv = rho_f * (dvhp * u_c + dvhm * u_hi);
                                res[row] += fh * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, rho_f * vhp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, idx_hi, rho_f * vhm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                            } else {
                                let b0 = prob.bc_at_cell(dt, true, cell_lo);
                                let b1 = prob.bc_at_cell(dt, true, cell_hi);
                                let u_bnd = 0.5
                                    * (bc_tangential_vel_3d(b0, dt, axis)
                                        + bc_tangential_vel_3d(b1, dt, axis));
                                let fh = rho_f * (vhp * u_c + vhm * u_bnd);
                                let dfh_dv = rho_f * (dvhp * u_c + dvhm * u_bnd);
                                res[row] += fh * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, rho_f * vhp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_p_idx, 0.5 * dfh_dv * inv_h[dt]);
                            }

                            // -dt side face at it
                            let vl_m = cell_lo;
                            let vr_m = cell_hi;
                            let vl_m_idx = lay.vel_idx(dt, vl_m);
                            let vr_m_idx = lay.vel_idx(dt, vr_m);
                            let v_lo = 0.5 * (w[vl_m_idx] + w[vr_m_idx]);
                            let (svl, dsvl) = smooth_abs_and_deriv(v_lo, eps_u);
                            let vlp = 0.5 * (v_lo + svl);
                            let vlm = 0.5 * (v_lo - svl);
                            let dvlp = 0.5 * (1.0 + dsvl);
                            let dvlm = 0.5 * (1.0 - dsvl);
                            if it > 0 {
                                let mut p_lo = p;
                                p_lo[dt] -= 1;
                                let idx_lo = lay.vel_idx(axis, p_lo);
                                let u_lo = w[idx_lo];
                                let fl = rho_f * (vlp * u_lo + vlm * u_c);
                                let dfl_dv = rho_f * (dvlp * u_lo + dvlm * u_c);
                                res[row] -= fl * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, -rho_f * vlm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, idx_lo, -rho_f * vlp * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                            } else {
                                let b0 = prob.bc_at_cell(dt, false, cell_lo);
                                let b1 = prob.bc_at_cell(dt, false, cell_hi);
                                let u_bnd = 0.5
                                    * (bc_tangential_vel_3d(b0, dt, axis)
                                        + bc_tangential_vel_3d(b1, dt, axis));
                                let fl = rho_f * (vlp * u_bnd + vlm * u_c);
                                let dfl_dv = rho_f * (dvlp * u_bnd + dvlm * u_c);
                                res[row] -= fl * inv_h[dt];
                                pj(need_jac, &mut trips, row, row, -rho_f * vlm * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vl_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                                pj(need_jac, &mut trips, row, vr_m_idx, -0.5 * dfl_dv * inv_h[dt]);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Cell-centered continuity: -div(u) = 0
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let row = lay.pid(i, j, k);
                if pin_pressure && i == 0 && j == 0 && k == 0 {
                    res[row] = w[row];
                    pj(need_jac, &mut trips, row, row, 1.0);
                    continue;
                }
                let u_e = lay.uid(i + 1, j, k);
                let u_w = lay.uid(i, j, k);
                let v_n = lay.vid(i, j + 1, k);
                let v_s = lay.vid(i, j, k);
                let w_t = lay.wid(i, j, k + 1);
                let w_b = lay.wid(i, j, k);
                res[row] = -(w[u_e] - w[u_w]) * inv_h[0]
                    - (w[v_n] - w[v_s]) * inv_h[1]
                    - (w[w_t] - w[w_b]) * inv_h[2];
                pj(need_jac, &mut trips, row, u_e, -inv_h[0]);
                pj(need_jac, &mut trips, row, u_w, inv_h[0]);
                pj(need_jac, &mut trips, row, v_n, -inv_h[1]);
                pj(need_jac, &mut trips, row, v_s, inv_h[1]);
                pj(need_jac, &mut trips, row, w_t, -inv_h[2]);
                pj(need_jac, &mut trips, row, w_b, inv_h[2]);
            }
        }
    }

    (res, trips, pin_pressure)
}

enum SchurPrecond3D {
    Amg(Amg<f64>),
    Jacobi(Jacobi<f64>),
}

impl Preconditioner<f64> for SchurPrecond3D {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Amg(a) => a.apply(r, z),
            Self::Jacobi(j) => j.apply(r, z),
        }
    }
}

/// Matrix-splitting Block-SIMPLE right/left preconditioner for `[F, Bt; B, C]`.
struct SimplePrecond3D {
    nv: usize,
    ilu_f: Ilu<f64>,
    b: CsrMatrix<f64>,
    bt: CsrMatrix<f64>,
    d_inv: Vec<f64>,
    s_csr: CsrMatrix<f64>,
    s_pre: SchurPrecond3D,
    s_cg_opts: SolverOptions,
}

impl SimplePrecond3D {
    fn build_pair(
        nv: usize,
        nc: usize,
        trips: &[Triplet<usize, usize, f64>],
        build_transpose: bool,
    ) -> Result<(Self, Option<Self>), String> {
        let mut f_trips = Vec::with_capacity(trips.len());
        let mut bt_trips = Vec::with_capacity(nv * 2);
        let mut b_trips = Vec::with_capacity(nv * 2);
        let mut diag_f = vec![0.0; nv];
        let mut diag_c = vec![0.0; nc];

        for t in trips {
            if t.row < nv && t.col < nv {
                f_trips.push((t.row, t.col, t.val));
                if t.row == t.col {
                    diag_f[t.row] += t.val;
                }
            } else if t.row < nv && t.col >= nv {
                bt_trips.push((t.row, t.col - nv, t.val));
            } else if t.row >= nv && t.col < nv {
                b_trips.push((t.row - nv, t.col, t.val));
            } else if t.row == t.col {
                diag_c[t.row - nv] += t.val;
            }
        }

        let d_inv: Vec<f64> = diag_f
            .iter()
            .map(|&d| if d.abs() > 1e-30 { 1.0 / d } else { 1.0 })
            .collect();

        let f_csr = CsrMatrix::from_triplets(nv, nv, &f_trips)?;
        let bt_csr = CsrMatrix::from_triplets(nv, nc, &bt_trips)?;
        let b_csr = CsrMatrix::from_triplets(nc, nv, &b_trips)?;

        // Exact SPD Schur approximation S = +B * diag(D_F^{-1}) * Bt + diag_c
        let mut s_trips = Vec::with_capacity(nc * 7);
        for i in 0..nc {
            if diag_c[i] != 0.0 {
                s_trips.push((i, i, diag_c[i]));
                continue;
            }
            let (b_cols, b_vals) = b_csr.row(i);
            for (&k, &bv) in b_cols.iter().zip(b_vals) {
                let s_vk = bv * d_inv[k];
                let (bt_cols, bt_vals) = bt_csr.row(k);
                for (&j, &btv) in bt_cols.iter().zip(bt_vals) {
                    if diag_c[j] == 0.0 {
                        s_trips.push((i, j, s_vk * btv));
                    }
                }
            }
        }
        let s_csr = CsrMatrix::from_triplets(nc, nc, &s_trips)?;
        let s_pre = match Amg::new(&s_csr, &AmgOptions::default()) {
            Ok(amg) => SchurPrecond3D::Amg(amg),
            Err(_) => SchurPrecond3D::Jacobi(Jacobi::new(&s_csr)?),
        };
        let s_cg_opts = SolverOptions {
            rtol: 1e-8,
            atol: 1e-15,
            max_iter: 400,
            restart: 40,
            history: false,
        };
        let ilu_f = Ilu::new(&f_csr, 0)?;

        let adj_pre = if build_transpose {
            let ft_csr = f_csr.transpose();
            let ilu_ft = Ilu::new(&ft_csr, 0)?;
            let b_for_t = bt_csr.transpose();
            let bt_for_t = b_csr.transpose();
            let s_t_pre = match Amg::new(&s_csr, &AmgOptions::default()) {
                Ok(amg) => SchurPrecond3D::Amg(amg),
                Err(_) => SchurPrecond3D::Jacobi(Jacobi::new(&s_csr)?),
            };
            Some(Self {
                nv,
                ilu_f: ilu_ft,
                b: b_for_t,
                bt: bt_for_t,
                d_inv: d_inv.clone(),
                s_csr: s_csr.clone(),
                s_pre: s_t_pre,
                s_cg_opts: s_cg_opts.clone(),
            })
        } else {
            None
        };

        let fwd_pre = Self {
            nv,
            ilu_f,
            b: b_csr,
            bt: bt_csr,
            d_inv,
            s_csr,
            s_pre,
            s_cg_opts,
        };
        Ok((fwd_pre, adj_pre))
    }
}

impl Preconditioner<f64> for SimplePrecond3D {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        let nv = self.nv;
        let nc = z.len() - nv;
        let (r_v, r_p) = r.split_at(nv);
        let (z_v, z_p) = z.split_at_mut(nv);

        let mut du_star = vec![0.0; nv];
        self.ilu_f.apply(r_v, &mut du_star);

        let mut b_du = vec![0.0; nc];
        self.b.spmv(&du_star, &mut b_du);
        let r_s: Vec<f64> = r_p.iter().zip(&b_du).map(|(&rp, &bd)| rp - bd).collect();
        let rs_norm = l2_norm(&r_s);
        z_p.fill(0.0);
        if rs_norm > 0.0 {
            let _ = cg(&self.s_csr, &r_s, z_p, &self.s_pre, &self.s_cg_opts);
        }

        let mut bt_dp = vec![0.0; nv];
        self.bt.spmv(z_p, &mut bt_dp);
        for i in 0..nv {
            z_v[i] = du_star[i] - self.d_inv[i] * bt_dp[i];
        }
    }

    fn name(&self) -> String {
        "SIMPLE(ILU0+AMG-Schur)".into()
    }
}

enum FlowLinFactored3D {
    SparseLu(Lu<usize, f64>),
    GmresSimple {
        j_csr: CsrMatrix<f64>,
        jt_csr: Option<CsrMatrix<f64>>,
        pre_fwd: SimplePrecond3D,
        pre_adj: Option<SimplePrecond3D>,
    },
}

impl FlowLinFactored3D {
    fn backend_label(&self) -> &'static str {
        match self {
            Self::SparseLu(_) => "faer_lu",
            Self::GmresSimple { .. } => "gmres+simple",
        }
    }

    fn solve_fwd(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        match self {
            Self::SparseLu(lu) => lu_solve_col(lu, rhs, false, LU_ERR_MSG),
            Self::GmresSimple { j_csr, pre_fwd, .. } => {
                let mut x = vec![0.0; rhs.len()];
                if l2_norm(rhs) == 0.0 {
                    return Ok(x);
                }
                let opts = SolverOptions {
                    rtol: 1e-10,
                    atol: 1e-15,
                    max_iter: 1200,
                    restart: 60,
                    history: false,
                };
                let stats = gmres(j_csr, rhs, &mut x, pre_fwd, &opts);
                if (!stats.converged && stats.relative_residual > 1e-4)
                    || x.iter().any(|v| !v.is_finite())
                {
                    return Err(format!(
                        "3D Block-SIMPLE GMRES failed (rel_res={:.3e})",
                        stats.relative_residual
                    ));
                }
                Ok(x)
            }
        }
    }

    fn solve_adj_multi(&self, rhs_list: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        if rhs_list.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::SparseLu(lu) => lu_solve_multi_cols(lu, rhs_list, true, LU_ERR_MSG),
            Self::GmresSimple { jt_csr, pre_adj, .. } => {
                let jt = jt_csr
                    .as_ref()
                    .ok_or("adjoint CSR missing in GmresSimple solver")?;
                let pre = pre_adj
                    .as_ref()
                    .ok_or("adjoint SIMPLE preconditioner missing")?;
                let opts = SolverOptions {
                    rtol: 1e-10,
                    atol: 1e-15,
                    max_iter: 1200,
                    restart: 60,
                    history: false,
                };
                let mut out = Vec::with_capacity(rhs_list.len());
                for (k, &rhs) in rhs_list.iter().enumerate() {
                    let mut x = vec![0.0; rhs.len()];
                    if l2_norm(rhs) > 0.0 {
                        let stats = gmres(jt, rhs, &mut x, pre, &opts);
                        if (!stats.converged && stats.relative_residual > 1e-4)
                            || x.iter().any(|v| !v.is_finite())
                        {
                            return Err(format!(
                                "3D Block-SIMPLE adjoint GMRES[{k}] failed (rel_res={:.3e})",
                                stats.relative_residual
                            ));
                        }
                    }
                    out.push(x);
                }
                Ok(out)
            }
        }
    }
}

fn factor_flow_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    trips: &[Triplet<usize, usize, f64>],
    is_ns: bool,
    need_adj: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FlowLinFactored3D, String> {
    let use_gmres = match prob.solver_backend {
        FluidChtSolverBackend3D::SparseLu => false,
        FluidChtSolverBackend3D::GmresSimple => true,
        FluidChtSolverBackend3D::Auto => lay.nw > 20_000,
    };
    if !use_gmres {
        let sym_slot = if is_ns {
            &mut cache.sym_ns
        } else {
            &mut cache.sym_stokes
        };
        let lu = sym_slot.factor_triplets(lay.nw, 0, trips)?;
        return Ok(FlowLinFactored3D::SparseLu(lu));
    }

    let u_trips: Vec<(usize, usize, f64)> = trips.iter().map(|t| (t.row, t.col, t.val)).collect();
    let j_csr = CsrMatrix::from_triplets(lay.nw, lay.nw, &u_trips)?;
    let jt_csr = if need_adj { Some(j_csr.transpose()) } else { None };
    let (pre_fwd, pre_adj) = SimplePrecond3D::build_pair(lay.n_vel, lay.nc, trips, need_adj)?;
    Ok(FlowLinFactored3D::GmresSimple { j_csr, jt_csr, pre_fwd, pre_adj })
}

fn run_newton_3d_at(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    a_faces: &[Vec<f64>; 3],
    conv_scale: f64,
    w_init: Vec<f64>,
    keep_final_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<(Vec<f64>, Option<FlowLinFactored3D>, usize, f64), String> {
    let mut w = w_init;
    let is_ns = prob.include_convection && conv_scale > 0.0 && prob.rho_fluid_kg_m3 != 0.0;
    let (res0, trips0, _) = eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, true);
    let fac0 = factor_flow_3d(prob, lay, &trips0, is_ns, keep_final_fac && !is_ns, cache)?;

    let dw0 = fac0.solve_fwd(&res0)?;
    let mut w_step0 = w.clone();
    for (wi, &di) in w_step0.iter_mut().zip(&dw0) {
        *wi -= di;
    }
    if !is_ns {
        let (res_lin, _, _) =
            eval_flow_residual_and_jac_3d(prob, lay, &w_step0, a_faces, conv_scale, false);
        let r_norm = l2_norm(&res_lin);
        return Ok((w_step0, keep_final_fac.then_some(fac0), 1, r_norm));
    }

    let (res_after0, _, _) =
        eval_flow_residual_and_jac_3d(prob, lay, &w_step0, a_faces, conv_scale, false);
    let n_res0 = l2_norm(&res0);
    let n_after0 = l2_norm(&res_after0);
    if !w.iter().any(|&v| v != 0.0) || n_after0 < n_res0 {
        w = w_step0;
    }

    let r0_ref = l2_norm(&res0).max(n_after0).max(1e-30);
    let mut iters = 1usize;
    let mut res_norm;

    for _ in 0..prob.solver_opts.newton_max_iter {
        let (res, trips, _) = eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, true);
        res_norm = l2_norm(&res);
        if res_norm <= prob.solver_opts.newton_tol * r0_ref || res_norm <= 1e-13 {
            let fac_opt = if keep_final_fac {
                Some(factor_flow_3d(prob, lay, &trips, true, true, cache)?)
            } else {
                None
            };
            return Ok((w, fac_opt, iters, res_norm));
        }
        let fac = factor_flow_3d(prob, lay, &trips, true, false, cache)?;
        let dw = fac.solve_fwd(&res)?;
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut w_best = w.clone();
        let mut best_norm = res_norm;
        for _ in 0..6 {
            let w_cand: Vec<f64> = w.iter().zip(&dw).map(|(&wi, &di)| wi - step * di).collect();
            let (rc, _, _) =
                eval_flow_residual_and_jac_3d(prob, lay, &w_cand, a_faces, conv_scale, false);
            let nc_norm = l2_norm(&rc);
            if nc_norm < res_norm {
                w = w_cand;
                accepted = true;
                break;
            }
            if nc_norm < best_norm {
                best_norm = nc_norm;
                w_best = w_cand;
            }
            step *= 0.5;
        }
        if !accepted {
            if best_norm < res_norm * 1.05 {
                w = w_best;
            } else {
                break;
            }
        }
        iters += 1;
    }

    let (res_f, trips_f, _) =
        eval_flow_residual_and_jac_3d(prob, lay, &w, a_faces, conv_scale, keep_final_fac);
    res_norm = l2_norm(&res_f);
    let fac_opt = if keep_final_fac {
        Some(factor_flow_3d(prob, lay, &trips_f, true, true, cache)?)
    } else {
        None
    };
    Ok((w, fac_opt, iters, res_norm))
}

fn solve_primal_flow_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    a_faces: &[Vec<f64>; 3],
    keep_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<(Vec<f64>, Option<FlowLinFactored3D>, usize, f64), String> {
    let stokes_guess = |cache: &mut FluidChtSolverCache3D| -> Result<(Vec<f64>, usize), String> {
        let (ws, _, it, _) =
            run_newton_3d_at(prob, lay, a_faces, 0.0, vec![0.0; lay.nw], false, cache)?;
        Ok((ws, it))
    };

    if !prob.include_convection || prob.rho_fluid_kg_m3 == 0.0 {
        let (w, fac_opt, it, rn) =
            run_newton_3d_at(prob, lay, a_faces, 0.0, vec![0.0; lay.nw], keep_fac, cache)?;
        cache.warm_w = Some(w.clone());
        return Ok((w, fac_opt, it, rn));
    }

    let w_init = if let Some(ref w0) = cache.warm_w
        && w0.len() == lay.nw
    {
        w0.clone()
    } else {
        stokes_guess(cache)?.0
    };
    let (w, fac_opt, mut total_iters, rn) =
        run_newton_3d_at(prob, lay, a_faces, 1.0, w_init, keep_fac, cache)?;
    let res_scale = prob.mu_pa_s * prob.u_scale_ref() * lay.n_vel as f64;
    if rn <= 1e-8 * res_scale.max(1.0) {
        cache.warm_w = Some(w.clone());
        return Ok((w, fac_opt, total_iters, rn));
    }

    let (w_stokes, it_s) = stokes_guess(cache)?;
    total_iters += it_s;
    let (w_quarter, _, it_q, _) =
        run_newton_3d_at(prob, lay, a_faces, 0.25, w_stokes, false, cache)?;
    total_iters += it_q;
    let (w_fin, fac_fin, it_f, rn_f) =
        run_newton_3d_at(prob, lay, a_faces, 1.0, w_quarter, keep_fac, cache)?;
    total_iters += it_f;
    cache.warm_w = Some(w_fin.clone());
    Ok((w_fin, fac_fin, total_iters, rn_f))
}

fn is_problem_isothermal_3d(prob: &FluidChtProblem3D) -> bool {
    let t_ref = prob.t_inlet_ref_k;
    let zero_q = prob.q_solid_w_m3.iter().all(|&q| q == 0.0)
        && prob.q_fluid_w_m3.iter().all(|&q| q == 0.0);
    if !zero_q {
        return false;
    }
    let check_tbc = |tbc: &ThermalBoundaryBc| match *tbc {
        ThermalBoundaryBc::Adiabatic => true,
        ThermalBoundaryBc::FixedTemp { temp_k } => (temp_k - t_ref).abs() <= 1e-14,
        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => q_in_w_m2 == 0.0,
        ThermalBoundaryBc::Robin { t_amb_k, .. } => (t_amb_k - t_ref).abs() <= 1e-14,
    };
    prob.west_tbc.iter().all(check_tbc)
        && prob.east_tbc.iter().all(check_tbc)
        && prob.south_tbc.iter().all(check_tbc)
        && prob.north_tbc.iter().all(check_tbc)
        && prob.bottom_tbc.iter().all(check_tbc)
        && prob.top_tbc.iter().all(check_tbc)
}

enum EnergyLinFactored3D {
    SparseLu(Lu<usize, f64>),
    Iter {
        kt_csr: CsrMatrix<f64>,
        kt_t_csr: CsrMatrix<f64>,
        ilu_fwd: Ilu<f64>,
        ilu_adj: Ilu<f64>,
    },
}

impl EnergyLinFactored3D {
    fn solve_fwd(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        match self {
            Self::SparseLu(lu) => lu_solve_col(lu, rhs, false, LU_ERR_MSG),
            Self::Iter { kt_csr, ilu_fwd, .. } => {
                let mut x = vec![0.0; rhs.len()];
                if l2_norm(rhs) == 0.0 {
                    return Ok(x);
                }
                let opts = SolverOptions {
                    rtol: 1e-11,
                    atol: 1e-15,
                    max_iter: 1000,
                    restart: 50,
                    history: false,
                };
                let st = bicgstab(kt_csr, rhs, &mut x, ilu_fwd, &opts);
                if st.converged || (st.relative_residual <= 1e-6 && x.iter().all(|v| v.is_finite())) {
                    return Ok(x);
                }
                let mut xg = vec![0.0; rhs.len()];
                let sg = gmres(kt_csr, rhs, &mut xg, ilu_fwd, &opts);
                if (!sg.converged && sg.relative_residual > 1e-5) || xg.iter().any(|v| !v.is_finite()) {
                    return Err(format!("3D energy iterative solve failed (rel_res={:.3e})", sg.relative_residual));
                }
                Ok(xg)
            }
        }
    }

    fn solve_adj_multi(&self, rhs_list: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        if rhs_list.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::SparseLu(lu) => lu_solve_multi_cols(lu, rhs_list, true, LU_ERR_MSG),
            Self::Iter { kt_t_csr, ilu_adj, .. } => {
                let opts = SolverOptions {
                    rtol: 1e-11,
                    atol: 1e-15,
                    max_iter: 1000,
                    restart: 50,
                    history: false,
                };
                let mut out = Vec::with_capacity(rhs_list.len());
                for &rhs in rhs_list {
                    let mut x = vec![0.0; rhs.len()];
                    if l2_norm(rhs) > 0.0 {
                        let st = bicgstab(kt_t_csr, rhs, &mut x, ilu_adj, &opts);
                        if !st.converged && st.relative_residual > 1e-6 {
                            let mut xg = vec![0.0; rhs.len()];
                            let sg = gmres(kt_t_csr, rhs, &mut xg, ilu_adj, &opts);
                            if (!sg.converged && sg.relative_residual > 1e-5)
                                || xg.iter().any(|v| !v.is_finite())
                            {
                                return Err(format!(
                                    "3D energy adjoint failed (rel_res={:.3e})",
                                    sg.relative_residual
                                ));
                            }
                            x = xg;
                        }
                    }
                    out.push(x);
                }
                Ok(out)
            }
        }
    }
}

struct EnergyAssembly3D {
    t_cell: Vec<f64>,
    theta_t: Vec<f64>,
    k_cell: Vec<f64>,
    dk_cell: Vec<f64>,
    fac_kt: Option<EnergyLinFactored3D>,
    energy_imbalance_rel: f64,
}

fn solve_primal_energy_3d(
    prob: &FluidChtProblem3D,
    lay: &MacLayout3D,
    w: &[f64],
    rho_bar: &[f64],
    keep_fac: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<EnergyAssembly3D, String> {
    let dims = lay.dims();
    let nc = lay.nc;
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
    let vcell = h[0] * h[1] * h[2];
    let rho_cp = prob.rho_fluid_kg_m3 * prob.cp_fluid_j_kgk;
    let t_ref = prob.t_inlet_ref_k;
    let eps_f = prob.solver_opts.smooth_upwind_eps * rho_cp.max(1.0) * prob.u_scale_ref() * area[0].max(area[1]).max(area[2]);

    let mut k_cell = Vec::with_capacity(nc);
    let mut dk_cell = Vec::with_capacity(nc);
    for &rb in rho_bar {
        let (kc, dkc) = prob.k_law.eval(rb, prob.k_fluid_w_mk, prob.k_solid_w_mk);
        k_cell.push(kc.max(1e-15));
        dk_cell.push(dkc);
    }

    let mut trips = Vec::with_capacity(nc * 7);
    let mut rhs = vec![0.0; nc];

    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_bar[c];
        rhs[c] += qv * vcell;
    }

    // Internal faces along each axis (harmonic conduction + smoothed upwind advection)
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for ia in 1..dims[axis] {
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut p_lo = [0usize; 3];
                    p_lo[axis] = ia - 1;
                    p_lo[perp[0]] = i1;
                    p_lo[perp[1]] = i2;
                    let mut p_hi = p_lo;
                    p_hi[axis] = ia;
                    let c_lo = lay.cid(p_lo[0], p_lo[1], p_lo[2]);
                    let c_hi = lay.cid(p_hi[0], p_hi[1], p_hi[2]);
                    let k_harm = 2.0 * k_cell[c_lo] * k_cell[c_hi] / (k_cell[c_lo] + k_cell[c_hi]);
                    let g_cond = k_harm * area[axis] / h[axis];
                    let u_f = w[lay.vel_idx(axis, p_hi)];
                    let f_adv = rho_cp * area[axis] * u_f;
                    let (sf, _) = smooth_abs_and_deriv(f_adv, eps_f);
                    let f_p = 0.5 * (f_adv + sf);
                    let f_m = 0.5 * (f_adv - sf);

                    trips.push(Triplet::new(c_lo, c_lo, g_cond + f_p));
                    trips.push(Triplet::new(c_lo, c_hi, -g_cond + f_m));
                    trips.push(Triplet::new(c_hi, c_lo, -g_cond - f_p));
                    trips.push(Triplet::new(c_hi, c_hi, g_cond - f_m));
                }
            }
        }
    }

    // Boundary faces on all 6 sides using shifted temperature theta = T - t_ref
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let sign_out = if is_max { 1.0 } else { -1.0 };
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c_coord = if is_max { dims[axis] - 1 } else { 0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let mut pc = pf;
                    pc[axis] = c_coord;
                    let c = lay.cid(pc[0], pc[1], pc[2]);
                    let fbc = prob.bc_at(axis, is_max, i1, i2);
                    let tbc = prob.tbc_at(axis, is_max, i1, i2);
                    let u_f = w[lay.vel_idx(axis, pf)];
                    let f_out = sign_out * rho_cp * area[axis] * u_f;

                    match tbc {
                        ThermalBoundaryBc::FixedTemp { temp_k } => {
                            let dtheta = temp_k - t_ref;
                            let g_cond = k_cell[c] * area[axis] / (0.5 * h[axis]);
                            if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                let fm = 0.5 * (f_out - sf);
                                trips.push(Triplet::new(c, c, g_cond + fp));
                                rhs[c] += (g_cond - fm) * dtheta;
                            } else {
                                trips.push(Triplet::new(c, c, g_cond));
                                rhs[c] += g_cond * dtheta;
                            }
                        }
                        ThermalBoundaryBc::Adiabatic => {
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                trips.push(Triplet::new(c, c, fp));
                            }
                        }
                        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                            rhs[c] += q_in_w_m2 * area[axis];
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                trips.push(Triplet::new(c, c, fp));
                            }
                        }
                        ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                            let r_half = 0.5 * h[axis] / k_cell[c];
                            let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                            let g_rob = u_eff * area[axis];
                            trips.push(Triplet::new(c, c, g_rob));
                            rhs[c] += g_rob * (t_amb_k - t_ref);
                        }
                    }
                }
            }
        }
    }

    let use_iter = match prob.solver_backend {
        FluidChtSolverBackend3D::SparseLu => false,
        FluidChtSolverBackend3D::GmresSimple => true,
        FluidChtSolverBackend3D::Auto => lay.nw > 20_000,
    };
    let fac_kt = if !use_iter {
        let lu = cache.sym_temp.factor_triplets(nc, 0, &trips)?;
        EnergyLinFactored3D::SparseLu(lu)
    } else {
        let u_trips: Vec<(usize, usize, f64)> = trips.iter().map(|t| (t.row, t.col, t.val)).collect();
        let kt_csr = CsrMatrix::from_triplets(nc, nc, &u_trips)?;
        let ilu_fwd = Ilu::new(&kt_csr, 0)?;
        let (kt_t_csr, ilu_adj) = if keep_fac {
            let kt_t = kt_csr.transpose();
            let ilu_a = Ilu::new(&kt_t, 0)?;
            (kt_t, ilu_a)
        } else {
            (kt_csr.clone(), Ilu::new(&kt_csr, 0)?)
        };
        EnergyLinFactored3D::Iter { kt_csr, kt_t_csr, ilu_fwd, ilu_adj }
    };

    let theta_t = fac_kt.solve_fwd(&rhs)?;
    let t_cell: Vec<f64> = theta_t.iter().map(|&th| t_ref + th).collect();

    // Global first-law energy balance check
    let mut q_in_total = 0.0_f64;
    let mut q_abs_scale = 0.0_f64;
    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_bar[c];
        let q_vol = qv * vcell;
        q_in_total += q_vol;
        q_abs_scale += q_vol.abs();
    }
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let sign_out = if is_max { 1.0 } else { -1.0 };
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c_coord = if is_max { dims[axis] - 1 } else { 0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let mut pc = pf;
                    pc[axis] = c_coord;
                    let c = lay.cid(pc[0], pc[1], pc[2]);
                    let fbc = prob.bc_at(axis, is_max, i1, i2);
                    let tbc = prob.tbc_at(axis, is_max, i1, i2);
                    let u_f = w[lay.vel_idx(axis, pf)];
                    let f_out = sign_out * rho_cp * area[axis] * u_f;
                    let flux = match tbc {
                        ThermalBoundaryBc::FixedTemp { temp_k } => {
                            let dtheta = temp_k - t_ref;
                            let g_cond = k_cell[c] * area[axis] / (0.5 * h[axis]);
                            let mut fl = g_cond * (dtheta - theta_t[c]);
                            if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                let fp = 0.5 * (f_out + sf);
                                let fm = 0.5 * (f_out - sf);
                                fl += -fp * theta_t[c] - fm * dtheta;
                            }
                            fl
                        }
                        ThermalBoundaryBc::Adiabatic => {
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                -0.5 * (f_out + sf) * theta_t[c]
                            } else {
                                0.0
                            }
                        }
                        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                            let mut fl = q_in_w_m2 * area[axis];
                            if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                let (sf, _) = smooth_abs_and_deriv(f_out, eps_f);
                                fl -= 0.5 * (f_out + sf) * theta_t[c];
                            }
                            fl
                        }
                        ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                            let r_half = 0.5 * h[axis] / k_cell[c];
                            let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                            u_eff * area[axis] * ((t_amb_k - t_ref) - theta_t[c])
                        }
                    };
                    q_in_total += flux;
                    q_abs_scale += flux.abs();
                }
            }
        }
    }
    let energy_imbalance_rel = q_in_total.abs() / q_abs_scale.max(1e-30);

    Ok(EnergyAssembly3D {
        t_cell,
        theta_t,
        k_cell,
        dk_cell,
        fac_kt: keep_fac.then_some(fac_kt),
        energy_imbalance_rel,
    })
}

/// Evaluates 3D MAC Darcy–Brinkman flow and conjugate heat transfer at physical fluid density
/// `rho_phys` (`1` = fluid, `0` = solid), optionally computing exact coupled discrete adjoints.
pub fn eval_fluid_cht_3d(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    need_grads: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    let mode = if need_grads {
        EvalGradMode::ObjectiveOnly
    } else {
        EvalGradMode::None
    };
    eval_fluid_cht_3d_inner(prob, rho_phys, mode, cache)
}

/// Evaluates all individual 3D sensitivities (`Phi`, `dP`, `T_mean`, `T_KS`, `C_T`, `J_unif`)
/// in a single primal + factorized solve.
pub fn eval_fluid_cht_all_sensitivities_3d(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    eval_fluid_cht_3d_inner(prob, rho_phys, EvalGradMode::AllSensitivities, cache)
}

fn eval_fluid_cht_3d_inner(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    mode: EvalGradMode,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    prob.validate()?;
    let nc = prob.n_cells();
    if rho_phys.len() != nc {
        return Err(format!("rho_phys len {} != n_cells {nc}", rho_phys.len()));
    }

    let lay = MacLayout3D::new(prob.nx, prob.ny, prob.nz);
    let dims = lay.dims();
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let inv_h = [1.0 / h[0], 1.0 / h[1], 1.0 / h[2]];
    let area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
    let vcell = h[0] * h[1] * h[2];
    let need_grads = mode != EvalGradMode::None;
    let need_energy = matches!(mode, EvalGradMode::AllSensitivities | EvalGradMode::DpAndTks)
        || objective_depends_on_temp(prob.objective)
        || !is_problem_isothermal_3d(prob);

    let (_alpha_c, dalpha_c, a_faces) = eval_alpha_and_faces_3d(prob, &lay, rho_phys);
    let (w, fac_flow_opt, newton_iters, flow_residual_norm) =
        solve_primal_flow_3d(prob, &lay, &a_faces, need_grads, cache)?;
    let solver_backend_used = fac_flow_opt
        .as_ref()
        .map(|f| f.backend_label().to_string())
        .unwrap_or_else(|| "lu/gmres".into());

    let energy = if need_energy {
        solve_primal_energy_3d(prob, &lay, &w, rho_phys, need_grads, cache)?
    } else {
        EnergyAssembly3D {
            t_cell: vec![prob.t_inlet_ref_k; nc],
            theta_t: vec![0.0; nc],
            k_cell: vec![prob.k_solid_w_mk; nc],
            dk_cell: vec![0.0; nc],
            fac_kt: None,
            energy_imbalance_rel: 0.0,
        }
    };

    // Interpolate cell-centered velocities
    let mut u_cell = vec![0.0; nc];
    let mut v_cell = vec![0.0; nc];
    let mut w_cell = vec![0.0; nc];
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let c = lay.cid(i, j, k);
                u_cell[c] = 0.5 * (w[lay.uid(i, j, k)] + w[lay.uid(i + 1, j, k)]);
                v_cell[c] = 0.5 * (w[lay.vid(i, j, k)] + w[lay.vid(i, j + 1, k)]);
                w_cell[c] = 0.5 * (w[lay.wid(i, j, k)] + w[lay.wid(i, j, k + 1)]);
            }
        }
    }

    // ---- Objective 1: 3D Viscous + Darcy-Brinkman Power Dissipation Phi [W] ----
    let mut phi_brink = 0.0;
    let mut dphi_dw = vec![0.0; lay.nw];
    let mut dphi_drho_direct = vec![0.0; nc];
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        let off = lay.vel_offset(axis);
        for ia in 0..=na {
            let v_ctrl = if ia == 0 || ia == na { 0.5 * vcell } else { vcell };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = ia;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let idx = lay.vel_idx(axis, pf);
                    let vel = w[idx];
                    let af = a_faces[axis][idx - off];
                    phi_brink += af * v_ctrl * vel * vel;
                    dphi_dw[idx] += 2.0 * af * v_ctrl * vel;
                    let u2v = vel * vel * v_ctrl;
                    if ia == 0 {
                        let mut pc = pf;
                        pc[axis] = 0;
                        let c = lay.cid(pc[0], pc[1], pc[2]);
                        dphi_drho_direct[c] += dalpha_c[c] * u2v;
                    } else if ia == na {
                        let mut pc = pf;
                        pc[axis] = na - 1;
                        let c = lay.cid(pc[0], pc[1], pc[2]);
                        dphi_drho_direct[c] += dalpha_c[c] * u2v;
                    } else {
                        let mut pc0 = pf;
                        pc0[axis] = ia - 1;
                        let mut pc1 = pf;
                        pc1[axis] = ia;
                        let c0 = lay.cid(pc0[0], pc0[1], pc0[2]);
                        let c1 = lay.cid(pc1[0], pc1[1], pc1[2]);
                        dphi_drho_direct[c0] += 0.5 * dalpha_c[c0] * u2v;
                        dphi_drho_direct[c1] += 0.5 * dalpha_c[c1] * u2v;
                    }
                }
            }
        }
    }

    let mut phi_visc = 0.0;
    let mu = prob.mu_pa_s;
    let use_quad = prob.solver_opts.use_quadratic_wall;
    // Normal strain-rate terms
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let pairs = [
                    (lay.uid(i + 1, j, k), lay.uid(i, j, k), inv_h[0]),
                    (lay.vid(i, j + 1, k), lay.vid(i, j, k), inv_h[1]),
                    (lay.wid(i, j, k + 1), lay.wid(i, j, k), inv_h[2]),
                ];
                for &(hi_idx, lo_idx, ih) in &pairs {
                    let g = (w[hi_idx] - w[lo_idx]) * ih;
                    phi_visc += 2.0 * mu * vcell * g * g;
                    let dg = 4.0 * mu * vcell * g * ih;
                    dphi_dw[hi_idx] += dg;
                    dphi_dw[lo_idx] -= dg;
                }
            }
        }
    }
    // Edge-centered shear strain-rate pairs (a, b) = (0,1), (0,2), (1,2)
    let mut shear_terms: Vec<(usize, f64)> = Vec::with_capacity(6);
    for (ax_a, ax_b) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let ax_c = 3 - ax_a - ax_b;
        let na = dims[ax_a];
        let nb = dims[ax_b];
        let nc_ax = dims[ax_c];
        for ia in 0..=na {
            let wa = if ia == 0 || ia == na { 0.5 } else { 1.0 };
            for ib in 0..=nb {
                let wb = if ib == 0 || ib == nb { 0.5 } else { 1.0 };
                let vol_e = wa * wb * vcell;
                for ic in 0..nc_ax {
                    shear_terms.clear();
                    let mut const_g = 0.0;
                    let mut pos = [0usize; 3];
                    pos[ax_a] = ia;
                    pos[ax_b] = ib;
                    pos[ax_c] = ic;

                    // Derivative d(vel_a)/d(x_b) + d(vel_b)/d(x_a)
                    for &(vel_ax, deriv_ax, i_v, i_d, n_v, n_d) in &[
                        (ax_a, ax_b, ia, ib, na, nb),
                        (ax_b, ax_a, ib, ia, nb, na),
                    ] {
                        if i_d > 0 && i_d < n_d {
                            let p_hi = pos;
                            let mut p_lo = pos;
                            p_lo[deriv_ax] = i_d - 1;
                            shear_terms.push((lay.vel_idx(vel_ax, p_hi), inv_h[deriv_ax]));
                            shear_terms.push((lay.vel_idx(vel_ax, p_lo), -inv_h[deriv_ax]));
                        } else {
                            let is_max = i_d == n_d;
                            let sign = if is_max { -1.0 } else { 1.0 };
                            let v_base = if is_max { n_d - 1 } else { 0 };
                            let v_nbr = if is_max { n_d.saturating_sub(2) } else { 1 };
                            let (c_lo, c_hi, count) = if i_v == 0 {
                                (0usize, 0usize, 1usize)
                            } else if i_v == n_v {
                                (n_v - 1, n_v - 1, 1usize)
                            } else {
                                (i_v - 1, i_v, 2usize)
                            };
                            let frac = 1.0 / count as f64;
                            for slot in 0..count {
                                let cv = if slot == 0 { c_lo } else { c_hi };
                                let mut pc = [0usize; 3];
                                pc[vel_ax] = cv;
                                pc[deriv_ax] = if is_max { n_d - 1 } else { 0 };
                                pc[ax_c] = ic;
                                let bc = prob.bc_at_cell(deriv_ax, is_max, pc);
                                match bc {
                                    FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                        let uw = bc_tangential_vel_3d(bc, deriv_ax, vel_ax);
                                        let mut p0 = pos;
                                        p0[deriv_ax] = v_base;
                                        if use_quad && n_d >= 2 {
                                            let mut p1 = pos;
                                            p1[deriv_ax] = v_nbr;
                                            shear_terms.push((lay.vel_idx(vel_ax, p0), sign * frac * 3.0 * inv_h[deriv_ax]));
                                            shear_terms.push((lay.vel_idx(vel_ax, p1), -sign * frac * (1.0 / 3.0) * inv_h[deriv_ax]));
                                            const_g += -sign * frac * (8.0 / 3.0) * uw * inv_h[deriv_ax];
                                        } else {
                                            shear_terms.push((lay.vel_idx(vel_ax, p0), sign * frac * 2.0 * inv_h[deriv_ax]));
                                            const_g += -sign * frac * 2.0 * uw * inv_h[deriv_ax];
                                        }
                                    }
                                    FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                                }
                            }
                        }
                    }

                    let mut gval = const_g;
                    for &(idx, c) in &shear_terms {
                        gval += c * w[idx];
                    }
                    phi_visc += mu * vol_e * gval * gval;
                    let dg = 2.0 * mu * vol_e * gval;
                    for &(idx, c) in &shear_terms {
                        dphi_dw[idx] += dg * c;
                    }
                }
            }
        }
    }
    let power_dissipation_w = phi_brink + phi_visc;

    // ---- Objective 2: Flux-Weighted Pressure Drop \Delta P [Pa] + Mass Flows ----
    let mut ddp_dw = vec![0.0; lay.nw];
    let mut in_entries: Vec<(usize, Option<usize>, f64)> = Vec::new();
    let mut in_weight_sum = 0.0_f64;
    let mut mass_in_m3_s = 0.0_f64;
    let mut out_p_num = 0.0_f64;
    let mut out_a_den = 0.0_f64;
    let mut mass_out_m3_s = 0.0_f64;
    let mut outlet_flows_m3_s: BTreeMap<usize, f64> = BTreeMap::new();
    let mut outlet_dw_map: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c0 = if is_max { dims[axis] - 1 } else { 0 };
            let c1 = if dims[axis] >= 2 {
                Some(if is_max { dims[axis] - 2 } else { 1 })
            } else {
                None
            };
            let sgn_in = if is_max { -1.0 } else { 1.0 };
            let sgn_out = if is_max { 1.0 } else { -1.0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let f_idx = lay.vel_idx(axis, pf);
                    let mut p0_pos = pf;
                    p0_pos[axis] = c0;
                    let p0_idx = lay.pid(p0_pos[0], p0_pos[1], p0_pos[2]);
                    let p1_opt = c1.map(|cc| {
                        let mut p1_pos = pf;
                        p1_pos[axis] = cc;
                        lay.pid(p1_pos[0], p1_pos[1], p1_pos[2])
                    });
                    match prob.bc_at(axis, is_max, i1, i2) {
                        FlowBoundaryBc::Inlet { u_n, .. } => {
                            let qf = u_n.abs() * area[axis];
                            mass_in_m3_s += sgn_in * w[f_idx] * area[axis];
                            in_entries.push((p0_idx, p1_opt, qf));
                            in_weight_sum += qf;
                        }
                        FlowBoundaryBc::Outlet { p_out_pa, group } => {
                            let qf = sgn_out * w[f_idx] * area[axis];
                            mass_out_m3_s += qf;
                            out_p_num += p_out_pa * area[axis];
                            out_a_den += area[axis];
                            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
                            outlet_dw_map
                                .entry(group)
                                .or_default()
                                .push((f_idx, sgn_out * area[axis]));
                        }
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }
        }
    }
    let mut p_in = 0.0;
    if in_weight_sum > 0.0 {
        for &(p0, p1_opt, qf) in &in_entries {
            let wt = qf / in_weight_sum;
            if let Some(p1) = p1_opt {
                p_in += wt * (1.5 * w[p0] - 0.5 * w[p1]);
                ddp_dw[p0] += 1.5 * wt;
                ddp_dw[p1] -= 0.5 * wt;
            } else {
                p_in += wt * w[p0];
                ddp_dw[p0] += wt;
            }
        }
    }
    let p_out = if out_a_den > 0.0 { out_p_num / out_a_den } else { 0.0 };
    let pressure_drop_pa = p_in - p_out;
    let mass_imbalance_rel =
        (mass_in_m3_s - mass_out_m3_s).abs() / mass_in_m3_s.abs().max(mass_out_m3_s.abs()).max(1e-30);

    // ---- Objectives 3..5: Mean T, KS Peak T, Thermal Compliance ----
    let heated_indices: Vec<usize> = {
        let mut hv: Vec<usize> = prob
            .heated_mask
            .iter()
            .enumerate()
            .filter_map(|(c, &f)| f.then_some(c))
            .collect();
        if hv.is_empty() {
            hv = (0..nc).collect();
        }
        hv
    };
    let inv_nh = 1.0 / heated_indices.len() as f64;
    let mut sum_t = 0.0;
    let mut max_heated_temp_k = f64::NEG_INFINITY;
    let mut dtmean_dt = vec![0.0; nc];
    for &c in &heated_indices {
        let tc = energy.t_cell[c];
        sum_t += tc;
        max_heated_temp_k = max_heated_temp_k.max(tc);
        dtmean_dt[c] = inv_nh;
    }
    let mean_heated_temp_k = sum_t * inv_nh;

    let ks_rho = prob.solver_opts.ks_rho.max(1e-6);
    let t_scale = prob.solver_opts.ks_t_scale_k.abs().max(1e-6);
    let m_hat = max_heated_temp_k / t_scale;
    let mut dtks_dt = vec![0.0; nc];
    let mut s_exp = 0.0;
    for &c in &heated_indices {
        let e = (ks_rho * (energy.t_cell[c] / t_scale - m_hat)).exp();
        dtks_dt[c] = e;
        s_exp += e;
    }
    let ks_peak_temp_k = t_scale * (m_hat + s_exp.ln() / ks_rho);
    if s_exp > 0.0 {
        for &c in &heated_indices {
            dtks_dt[c] /= s_exp;
        }
    }

    let mut thermal_compliance_wk = 0.0;
    let mut dcomp_dt = vec![0.0; nc];
    let mut dcomp_drho_direct = vec![0.0; nc];
    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_phys[c];
        let qc = qv * vcell;
        thermal_compliance_wk += qc * energy.theta_t[c];
        dcomp_dt[c] = qc;
        dcomp_drho_direct[c] = (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * vcell * energy.theta_t[c];
    }

    let mut outlet_uniformity = 0.0;
    let mut dunif_dw = vec![0.0; lay.nw];
    for &(grp, q_tgt) in &prob.outlet_targets_m3_s {
        let q_act = outlet_flows_m3_s.get(&grp).copied().unwrap_or(0.0);
        let diff = q_act - q_tgt;
        outlet_uniformity += diff * diff;
        if let Some(entries) = outlet_dw_map.get(&grp) {
            for &(idx, coeff) in entries {
                dunif_dw[idx] += 2.0 * diff * coeff;
            }
        }
    }

    let objective_value = match prob.objective {
        FluidChtObjective::PowerDissipation => power_dissipation_w,
        FluidChtObjective::PressureDrop => pressure_drop_pa,
        FluidChtObjective::MeanHeatedTemp => mean_heated_temp_k,
        FluidChtObjective::KsPeakTemp => ks_peak_temp_k,
        FluidChtObjective::ThermalCompliance => thermal_compliance_wk,
        FluidChtObjective::OutletUniformity => outlet_uniformity,
        FluidChtObjective::WeightedPareto {
            w_dp,
            w_tks,
            dp_ref_pa,
            dt_ref_k,
            t_ref_k,
            w_phi,
            phi_ref_w,
            w_unif,
            unif_ref,
        } => {
            w_dp * (pressure_drop_pa / dp_ref_pa.max(1e-18))
                + w_tks * ((ks_peak_temp_k - t_ref_k) / dt_ref_k.max(1e-18))
                + w_phi * (power_dissipation_w / phi_ref_w.max(1e-18))
                + w_unif * (outlet_uniformity / unif_ref.max(1e-30))
        }
    };

    let mut d_phi_drho = Vec::new();
    let mut d_dp_drho = Vec::new();
    let mut d_tmean_drho = Vec::new();
    let mut d_tks_drho = Vec::new();
    let mut d_thermal_compliance_drho = Vec::new();
    let mut d_unif_drho = Vec::new();
    let mut d_objective_drho = Vec::new();

    if need_grads {
        let fac_flow = fac_flow_opt
            .as_ref()
            .ok_or("missing flow factorization for 3D adjoint")?;
        let rho_cp = prob.rho_fluid_kg_m3 * prob.cp_fluid_j_kgk;
        let eps_f = prob.solver_opts.smooth_upwind_eps * rho_cp.max(1.0) * prob.u_scale_ref() * area[0].max(area[1]).max(area[2]);

        let finalize_flow_adj = |lam_w: &[f64], direct_rho: &[f64]| -> Vec<f64> {
            let mut g = direct_rho.to_vec();
            for axis in 0..3 {
                let perp = MacLayout3D::perp_axes(axis);
                let na = dims[axis];
                for ia in 0..=na {
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut pf = [0usize; 3];
                            pf[axis] = ia;
                            pf[perp[0]] = i1;
                            pf[perp[1]] = i2;
                            if (ia == 0 || ia == na)
                                && !matches!(prob.bc_at(axis, ia == na, i1, i2), FlowBoundaryBc::Outlet { .. })
                            {
                                continue;
                            }
                            let idx = lay.vel_idx(axis, pf);
                            let contrib = -lam_w[idx] * w[idx];
                            if ia == 0 {
                                let mut pc = pf;
                                pc[axis] = 0;
                                let c = lay.cid(pc[0], pc[1], pc[2]);
                                g[c] += dalpha_c[c] * contrib;
                            } else if ia == na {
                                let mut pc = pf;
                                pc[axis] = na - 1;
                                let c = lay.cid(pc[0], pc[1], pc[2]);
                                g[c] += dalpha_c[c] * contrib;
                            } else {
                                let mut pc0 = pf;
                                pc0[axis] = ia - 1;
                                let mut pc1 = pf;
                                pc1[axis] = ia;
                                let c0 = lay.cid(pc0[0], pc0[1], pc0[2]);
                                let c1 = lay.cid(pc1[0], pc1[1], pc1[2]);
                                g[c0] += 0.5 * dalpha_c[c0] * contrib;
                                g[c1] += 0.5 * dalpha_c[c1] * contrib;
                            }
                        }
                    }
                }
            }
            g
        };

        let compute_temp_coupling = |lam_t: &[f64], direct_rho: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut dj_dw = vec![0.0; lay.nw];
            let mut dj_drho = direct_rho.to_vec();
            let t_ref = prob.t_inlet_ref_k;

            for c in 0..nc {
                dj_drho[c] += lam_t[c] * (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * vcell;
            }
            for axis in 0..3 {
                let perp = MacLayout3D::perp_axes(axis);
                for ia in 1..dims[axis] {
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut p_lo = [0usize; 3];
                            p_lo[axis] = ia - 1;
                            p_lo[perp[0]] = i1;
                            p_lo[perp[1]] = i2;
                            let mut p_hi = p_lo;
                            p_hi[axis] = ia;
                            let c_lo = lay.cid(p_lo[0], p_lo[1], p_lo[2]);
                            let c_hi = lay.cid(p_hi[0], p_hi[1], p_hi[2]);
                            let ks = energy.k_cell[c_lo] + energy.k_cell[c_hi];
                            let dkh_lo = 2.0 * energy.k_cell[c_hi] * energy.k_cell[c_hi] / (ks * ks);
                            let dkh_hi = 2.0 * energy.k_cell[c_lo] * energy.k_cell[c_lo] / (ks * ks);
                            let c_geom = -area[axis] / h[axis]
                                * (lam_t[c_lo] - lam_t[c_hi])
                                * (energy.theta_t[c_lo] - energy.theta_t[c_hi]);
                            dj_drho[c_lo] += c_geom * dkh_lo * energy.dk_cell[c_lo];
                            dj_drho[c_hi] += c_geom * dkh_hi * energy.dk_cell[c_hi];

                            let u_idx = lay.vel_idx(axis, p_hi);
                            let f_adv = rho_cp * area[axis] * w[u_idx];
                            let (_, dsf) = smooth_abs_and_deriv(f_adv, eps_f);
                            let dfp_df = 0.5 * (1.0 + dsf);
                            let dfm_df = 0.5 * (1.0 - dsf);
                            let df_du = rho_cp * area[axis];
                            let d_rt_lo_du =
                                df_du * (dfp_df * energy.theta_t[c_lo] + dfm_df * energy.theta_t[c_hi]);
                            dj_dw[u_idx] += -lam_t[c_lo] * d_rt_lo_du + lam_t[c_hi] * d_rt_lo_du;
                        }
                    }
                }

                for is_max in [false, true] {
                    let sign_out = if is_max { 1.0 } else { -1.0 };
                    let f_coord = if is_max { dims[axis] } else { 0 };
                    let c_coord = if is_max { dims[axis] - 1 } else { 0 };
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut pf = [0usize; 3];
                            pf[axis] = f_coord;
                            pf[perp[0]] = i1;
                            pf[perp[1]] = i2;
                            let mut pc = pf;
                            pc[axis] = c_coord;
                            let c = lay.cid(pc[0], pc[1], pc[2]);
                            let fbc = prob.bc_at(axis, is_max, i1, i2);
                            let tbc = prob.tbc_at(axis, is_max, i1, i2);
                            let u_idx = lay.vel_idx(axis, pf);
                            let f_out = sign_out * rho_cp * area[axis] * w[u_idx];
                            let df_du = sign_out * rho_cp * area[axis];
                            match tbc {
                                ThermalBoundaryBc::FixedTemp { temp_k } => {
                                    let dtheta = temp_k - t_ref;
                                    dj_drho[c] += -lam_t[c]
                                        * (energy.dk_cell[c] * area[axis] / (0.5 * h[axis]))
                                        * (energy.theta_t[c] - dtheta);
                                    if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                        let (_, dsf) = smooth_abs_and_deriv(f_out, eps_f);
                                        let dfp = 0.5 * (1.0 + dsf);
                                        let dfm = 0.5 * (1.0 - dsf);
                                        dj_dw[u_idx] += -lam_t[c]
                                            * df_du
                                            * (dfp * energy.theta_t[c] + dfm * dtheta);
                                    }
                                }
                                ThermalBoundaryBc::Adiabatic | ThermalBoundaryBc::HeatFlux { .. } => {
                                    if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                        let (_, dsf) = smooth_abs_and_deriv(f_out, eps_f);
                                        let dfp = 0.5 * (1.0 + dsf);
                                        dj_dw[u_idx] += -lam_t[c] * df_du * dfp * energy.theta_t[c];
                                    }
                                }
                                ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                                    let r_half = 0.5 * h[axis] / energy.k_cell[c];
                                    let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                                    let dueff_dk =
                                        0.5 * h[axis] * (u_eff / energy.k_cell[c]).powi(2);
                                    dj_drho[c] += -lam_t[c]
                                        * (dueff_dk * energy.dk_cell[c] * area[axis])
                                        * (energy.theta_t[c] - (t_amb_k - t_ref));
                                }
                            }
                        }
                    }
                }
            }
            (dj_dw, dj_drho)
        };

        match mode {
            EvalGradMode::None => {}
            EvalGradMode::ObjectiveOnly => {
                match prob.objective {
                    FluidChtObjective::PowerDissipation => {
                        let lam_w = fac_flow.solve_adj_multi(&[&dphi_dw])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &dphi_drho_direct);
                    }
                    FluidChtObjective::PressureDrop => {
                        let lam_w = fac_flow.solve_adj_multi(&[&ddp_dw])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &vec![0.0; nc]);
                    }
                    FluidChtObjective::OutletUniformity => {
                        let lam_w = fac_flow.solve_adj_multi(&[&dunif_dw])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &vec![0.0; nc]);
                    }
                    FluidChtObjective::MeanHeatedTemp => {
                        let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dtmean_dt])?.remove(0);
                        let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &vec![0.0; nc]);
                        let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                    }
                    FluidChtObjective::KsPeakTemp => {
                        let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dtks_dt])?.remove(0);
                        let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &vec![0.0; nc]);
                        let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                    }
                    FluidChtObjective::ThermalCompliance => {
                        let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dcomp_dt])?.remove(0);
                        let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &dcomp_drho_direct);
                        let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                    }
                    FluidChtObjective::WeightedPareto {
                        w_dp,
                        w_tks,
                        dp_ref_pa,
                        dt_ref_k,
                        w_phi,
                        phi_ref_w,
                        w_unif,
                        unif_ref,
                        ..
                    } => {
                        let a_dp = w_dp / dp_ref_pa.max(1e-18);
                        let a_t = w_tks / dt_ref_k.max(1e-18);
                        let a_p = w_phi / phi_ref_w.max(1e-18);
                        let a_u = w_unif / unif_ref.max(1e-30);
                        let mut tot_dw: Vec<f64> = (0..lay.nw)
                            .map(|k| a_dp * ddp_dw[k] + a_p * dphi_dw[k] + a_u * dunif_dw[k])
                            .collect();
                        let mut tot_dr: Vec<f64> = dphi_drho_direct.iter().map(|&v| a_p * v).collect();
                        if a_t != 0.0 {
                            let rhs_t: Vec<f64> = dtks_dt.iter().map(|&v| a_t * v).collect();
                            let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&rhs_t])?.remove(0);
                            let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &tot_dr);
                            for (dst, &src) in tot_dw.iter_mut().zip(&dw_t) {
                                *dst += src;
                            }
                            tot_dr = dr_t;
                        }
                        let lam_w = fac_flow.solve_adj_multi(&[&tot_dw])?.remove(0);
                        d_objective_drho = finalize_flow_adj(&lam_w, &tot_dr);
                    }
                }
            }
            EvalGradMode::DpAndTks | EvalGradMode::AllSensitivities => {
                let t_rhses: Vec<&[f64]> = if mode == EvalGradMode::DpAndTks {
                    vec![&dtks_dt]
                } else {
                    vec![&dtmean_dt, &dtks_dt, &dcomp_dt]
                };
                let lam_t_cols = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&t_rhses)?;
                if mode == EvalGradMode::DpAndTks {
                    let (dw_tks, dr_tks) = compute_temp_coupling(&lam_t_cols[0], &vec![0.0; nc]);
                    let lam_w = fac_flow.solve_adj_multi(&[&ddp_dw, &dw_tks])?;
                    d_dp_drho = finalize_flow_adj(&lam_w[0], &vec![0.0; nc]);
                    d_tks_drho = finalize_flow_adj(&lam_w[1], &dr_tks);
                } else {
                    let zeros = vec![0.0; nc];
                    let (dw_tm, dr_tm) = compute_temp_coupling(&lam_t_cols[0], &zeros);
                    let (dw_tk, dr_tk) = compute_temp_coupling(&lam_t_cols[1], &zeros);
                    let (dw_tc, dr_tc) = compute_temp_coupling(&lam_t_cols[2], &dcomp_drho_direct);
                    let lam_w = fac_flow.solve_adj_multi(&[
                        &dphi_dw,
                        &ddp_dw,
                        &dw_tm,
                        &dw_tk,
                        &dw_tc,
                        &dunif_dw,
                    ])?;
                    d_phi_drho = finalize_flow_adj(&lam_w[0], &dphi_drho_direct);
                    d_dp_drho = finalize_flow_adj(&lam_w[1], &zeros);
                    d_tmean_drho = finalize_flow_adj(&lam_w[2], &dr_tm);
                    d_tks_drho = finalize_flow_adj(&lam_w[3], &dr_tk);
                    d_thermal_compliance_drho = finalize_flow_adj(&lam_w[4], &dr_tc);
                    d_unif_drho = finalize_flow_adj(&lam_w[5], &zeros);
                    d_objective_drho = match prob.objective {
                        FluidChtObjective::PowerDissipation => d_phi_drho.clone(),
                        FluidChtObjective::PressureDrop => d_dp_drho.clone(),
                        FluidChtObjective::MeanHeatedTemp => d_tmean_drho.clone(),
                        FluidChtObjective::KsPeakTemp => d_tks_drho.clone(),
                        FluidChtObjective::ThermalCompliance => d_thermal_compliance_drho.clone(),
                        FluidChtObjective::OutletUniformity => d_unif_drho.clone(),
                        FluidChtObjective::WeightedPareto {
                            w_dp,
                            w_tks,
                            dp_ref_pa,
                            dt_ref_k,
                            w_phi,
                            phi_ref_w,
                            w_unif,
                            unif_ref,
                            ..
                        } => {
                            let a_dp = w_dp / dp_ref_pa.max(1e-18);
                            let a_t = w_tks / dt_ref_k.max(1e-18);
                            let a_p = w_phi / phi_ref_w.max(1e-18);
                            let a_u = w_unif / unif_ref.max(1e-30);
                            (0..nc)
                                .map(|c| {
                                    a_dp * d_dp_drho[c]
                                        + a_t * d_tks_drho[c]
                                        + a_p * d_phi_drho[c]
                                        + a_u * d_unif_drho[c]
                                })
                                .collect()
                        }
                    };
                }
            }
        }
    }

    Ok(FluidChtEval3D {
        u_faces: w[0..lay.nu].to_vec(),
        v_faces: w[lay.nu..lay.nu + lay.nv].to_vec(),
        w_faces: w[lay.nu + lay.nv..lay.n_vel].to_vec(),
        u_cell,
        v_cell,
        w_cell,
        p_cell: w[lay.n_vel..lay.nw].to_vec(),
        t_cell: energy.t_cell,
        power_dissipation_w,
        pressure_drop_pa,
        mean_heated_temp_k,
        ks_peak_temp_k,
        max_heated_temp_k,
        thermal_compliance_wk,
        outlet_flows_m3_s,
        outlet_uniformity,
        mass_in_m3_s,
        mass_out_m3_s,
        mass_imbalance_rel,
        energy_imbalance_rel: energy.energy_imbalance_rel,
        objective_value,
        newton_iters,
        flow_residual_norm,
        solver_backend_used,
        d_phi_drho,
        d_dp_drho,
        d_tmean_drho,
        d_tks_drho,
        d_thermal_compliance_drho,
        d_unif_drho,
        d_objective_drho,
    })
}

fn build_filter_3d(prob: &FluidChtProblem3D, r_min: f64) -> Result<DensityFilter, String> {
    let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
    if r_min <= dx.min(dy).min(dz) {
        return Ok(DensityFilter::Identity { n_elems: prob.n_cells() });
    }
    match prob.filter_kind {
        FluidChtFilter3D::Cone => {
            let nc = prob.n_cells();
            let v = dx * dy * dz;
            let mut cents = Vec::with_capacity(nc);
            for i in 0..prob.nx {
                for j in 0..prob.ny {
                    for k in 0..prob.nz {
                        cents.push(prob.cell_center(i, j, k));
                    }
                }
            }
            Ok(DensityFilter::Cone(ConeFilter::new(&cents, &vec![v; nc], r_min)?))
        }
        FluidChtFilter3D::Helmholtz => {
            let (nx, ny, nz) = (prob.nx, prob.ny, prob.nz);
            let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
            for i in 0..=nx {
                for j in 0..=ny {
                    for k in 0..=nz {
                        nodes.push([i as f64 * dx, j as f64 * dy, k as f64 * dz]);
                    }
                }
            }
            let nid = |i: usize, j: usize, k: usize| ((i * (ny + 1) + j) * (nz + 1) + k) as u32;
            let mut elems = Vec::with_capacity(prob.n_cells());
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        elems.push(vec![
                            nid(i, j, k),
                            nid(i + 1, j, k),
                            nid(i + 1, j + 1, k),
                            nid(i, j + 1, k),
                            nid(i, j, k + 1),
                            nid(i + 1, j, k + 1),
                            nid(i + 1, j + 1, k + 1),
                            nid(i, j + 1, k + 1),
                        ]);
                    }
                }
            }
            let mesh = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
            Ok(DensityFilter::Helmholtz(UnstructuredHelmholtzFilter::new(&mesh, r_min)?))
        }
    }
}

fn project_fluid_density_3d(
    filter: &DensityFilter,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_vec: &[f64],
    beta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let x_tilde = filter.forward(x_vec);
    let mut rho_bar = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta)
            .map(|hp| hp.forward(&x_tilde))
            .unwrap_or_else(|_| x_tilde.clone())
    } else {
        x_tilde.clone()
    };
    for (c, fd) in fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            rho_bar[c] = val.clamp(0.0, 1.0);
        }
    }
    (x_tilde, rho_bar)
}

fn pullback_fluid_grad_3d(
    filter: &DensityFilter,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_tilde: &[f64],
    grad_rho_bar: &[f64],
    beta: f64,
) -> Vec<f64> {
    let mut g_masked = grad_rho_bar.to_vec();
    for (c, fd) in fixed_density.iter().enumerate() {
        if fd.is_some() {
            g_masked[c] = 0.0;
        }
    }
    let g_tilde = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta)
            .map(|hp| hp.backward(x_tilde, &g_masked))
            .unwrap_or(g_masked)
    } else {
        g_masked
    };
    filter.backward(&g_tilde)
}

/// Runs Mode C continuum MMA/GCMMA topology optimization on a 3D [`FluidChtProblem3D`] with
/// 3D Cone or Helmholtz PDE density filtering, smoothed Heaviside continuation, and `q_brinkman`
/// continuation.
pub fn solve_fluid_cht_topopt_3d(prob: &FluidChtProblem3D) -> Result<FluidChtResult3D, String> {
    prob.validate()?;
    let mut work_prob = prob.clone();
    let nc = work_prob.n_cells();
    for (c, &ps) in work_prob.passive_solid.iter().enumerate() {
        if ps && work_prob.fixed_density[c].is_none() {
            work_prob.fixed_density[c] = Some(0.0);
        }
    }

    let r_min = work_prob
        .topopt_cfg
        .filter_radius_m
        .unwrap_or(1.5 * work_prob.dx().max(work_prob.dy()).max(work_prob.dz()));
    let filter = build_filter_3d(&work_prob, r_min)?;

    let design_idx = work_prob.design_indices();
    let n_des = design_idx.len() as f64;
    let mut x_min = vec![0.0_f64; nc];
    let mut x_max = vec![1.0_f64; nc];
    let mut x = vec![work_prob.vol_frac_max; nc];
    for (c, fd) in work_prob.fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            let v = val.clamp(0.0, 1.0);
            x_min[c] = v;
            x_max[c] = v;
            x[c] = v;
        }
    }

    let has_vmin = work_prob.vol_frac_min.is_some();
    let m_con = if has_vmin { 2 } else { 1 };
    let mut mma_cfg = MmaConfig::with_bounds(x_min, x_max, m_con)?;
    mma_cfg.move_limit = work_prob.topopt_cfg.mma_move_limit.clamp(0.01, 1.0);
    mma_cfg.conservative = work_prob.topopt_cfg.use_gcmma;
    mma_cfg.max_inner_iter = work_prob.topopt_cfg.gcmma_max_inner.max(1);
    let mut mma = MmaSolver::new(mma_cfg)?;

    let q_schedule = expand_q_brinkman_stages(&work_prob.topopt_cfg.q_brinkman_stages);
    if let Some(&q0) = q_schedule.get(&0)
        && q0 > 0.0
    {
        work_prob.q_brinkman = q0;
    }

    let mut cache = FluidChtSolverCache3D::default();
    let init_eval = eval_fluid_cht_3d(&work_prob, &x, false, &mut cache)?;
    if let FluidChtObjective::WeightedPareto {
        ref mut dp_ref_pa,
        ref mut dt_ref_k,
        t_ref_k,
        ref mut phi_ref_w,
        ref mut unif_ref,
        ..
    } = work_prob.objective
    {
        if *dp_ref_pa <= 0.0 {
            *dp_ref_pa = init_eval.pressure_drop_pa.abs().max(1e-6);
        }
        if *dt_ref_k <= 0.0 {
            *dt_ref_k = (init_eval.ks_peak_temp_k - t_ref_k).abs().max(1e-3);
        }
        if *phi_ref_w <= 0.0 {
            *phi_ref_w = init_eval.power_dissipation_w.abs().max(1e-9);
        }
        if *unif_ref <= 0.0 {
            *unif_ref = init_eval.outlet_uniformity.abs().max(1e-18);
        }
    }
    let obj_scale = if matches!(work_prob.objective, FluidChtObjective::WeightedPareto { .. }) {
        1.0
    } else {
        init_eval.objective_value.abs().max(1e-9)
    };

    let mut objective_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut vol_frac_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut raw_morphs: Vec<(usize, f64, Vec<f64>)> = Vec::with_capacity(work_prob.topopt_cfg.max_iter + 1);
    let mut converged = false;
    let mut active_beta = 0.0_f64;

    for it in 0..work_prob.topopt_cfg.max_iter {
        let mut reset_needed = false;
        if let Some(&q_val) = q_schedule.get(&it)
            && q_val > 0.0
            && (work_prob.q_brinkman - q_val).abs() > 1e-14
        {
            let ratio = (work_prob.q_brinkman / q_val.max(1e-12)).max(q_val / work_prob.q_brinkman.max(1e-12));
            work_prob.q_brinkman = q_val;
            if ratio >= 2.2 {
                reset_needed = true;
            }
        }
        let target_beta = if !work_prob.topopt_cfg.use_heaviside
            || it < work_prob.topopt_cfg.beta_schedule.start_iter
        {
            0.0
        } else {
            work_prob.topopt_cfg.beta_schedule.beta_at(it)
        };
        if (target_beta - active_beta).abs() > 1e-12 {
            if it > 0 && active_beta > 0.0 && target_beta / active_beta >= 2.2 {
                reset_needed = true;
            }
            active_beta = target_beta;
        }
        if reset_needed {
            mma.reset_asymptotes();
        }

        let (x_tilde, rho_bar) = project_fluid_density_3d(
            &filter,
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x,
            active_beta,
        );
        let ev = eval_fluid_cht_3d(&work_prob, &rho_bar, true, &mut cache)?;

        let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
        objective_history.push(ev.objective_value);
        vol_frac_history.push(vf);
        raw_morphs.push((it, ev.objective_value, rho_bar.clone()));

        let f0 = ev.objective_value / obj_scale;
        let df0_raw: Vec<f64> = ev.d_objective_drho.iter().map(|&g| g / obj_scale).collect();
        let df0 = pullback_fluid_grad_3d(
            &filter,
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &df0_raw,
            active_beta,
        );
        let mut dvf_drho = vec![0.0; nc];
        for &c in &design_idx {
            dvf_drho[c] = 1.0 / n_des;
        }
        let dvf_dx = pullback_fluid_grad_3d(
            &filter,
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &dvf_drho,
            active_beta,
        );

        let mut g_vals = vec![vf - work_prob.vol_frac_max];
        let mut dg_vecs = vec![dvf_dx.clone()];
        if let Some(vmin) = work_prob.vol_frac_min {
            g_vals.push(vmin - vf);
            dg_vecs.push(dvf_dx.iter().map(|&d| -d).collect());
        }

        let x_new = if work_prob.topopt_cfg.use_gcmma {
            mma.step_gcmma(&x, f0, &df0, &g_vals, &dg_vecs, |xc| {
                let (_, rb) = project_fluid_density_3d(
                    &filter,
                    &work_prob.topopt_cfg,
                    &work_prob.fixed_density,
                    xc,
                    active_beta,
                );
                let ev_try = eval_fluid_cht_3d(&work_prob, &rb, false, &mut cache)?;
                let vf_try: f64 = design_idx.iter().map(|&c| rb[c]).sum::<f64>() / n_des;
                let mut gt = vec![vf_try - work_prob.vol_frac_max];
                if let Some(vmin) = work_prob.vol_frac_min {
                    gt.push(vmin - vf_try);
                }
                Ok((ev_try.objective_value / obj_scale, gt))
            })?
        } else {
            mma.step(&x, f0, &df0, &g_vals, &dg_vecs)?
        };

        let max_dx = x_new.iter().zip(&x).map(|(&a, &b)| (a - b).abs()).fold(0.0_f64, f64::max);
        x = x_new;

        let vf_ok = vf <= work_prob.vol_frac_max + 2e-3
            && work_prob.vol_frac_min.is_none_or(|vmin| vf >= vmin - 2e-3);
        let at_final_beta = !work_prob.topopt_cfg.use_heaviside
            || active_beta + 1e-6 >= work_prob.topopt_cfg.beta_schedule.beta_max;
        let at_final_q = q_schedule.keys().next_back().is_none_or(|&last_q_it| it >= last_q_it);
        if it >= 8 && max_dx < work_prob.topopt_cfg.tol_change && vf_ok && at_final_beta && at_final_q {
            converged = true;
            break;
        }
    }

    let (_, rho_phys) = project_fluid_density_3d(
        &filter,
        &work_prob.topopt_cfg,
        &work_prob.fixed_density,
        &x,
        active_beta,
    );
    let eval = eval_fluid_cht_3d(&work_prob, &rho_phys, true, &mut cache)?;
    let final_vol_frac: f64 = design_idx.iter().map(|&c| rho_phys[c]).sum::<f64>() / n_des;
    let total_iters = objective_history.len();
    raw_morphs.push((total_iters, eval.objective_value, rho_phys.clone()));

    let morph_snapshots = if raw_morphs.len() <= 10 {
        raw_morphs
    } else {
        let mut thin = Vec::with_capacity(10);
        let last = raw_morphs.len() - 1;
        for m in 0..10 {
            let idx = (m * last) / 9;
            thin.push(raw_morphs[idx].clone());
        }
        thin
    };

    Ok(FluidChtResult3D {
        rho_design: x,
        rho_phys,
        eval,
        objective_history,
        vol_frac_history,
        final_vol_frac,
        iterations: total_iters,
        converged,
        morph_snapshots,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stokes_poiseuille_analytical_and_mass_conservation() {
        let l = 2.0;
        let h = 0.5;
        let mu = 0.02;
        let u_mean = 0.1;
        let u_max = 1.5 * u_mean;
        let dp_exact = 12.0 * mu * u_mean * l / (h * h);
        let phi_exact = dp_exact * (u_mean * h);

        let mut prev_phi_err = f64::INFINITY;
        for &(nx, ny) in &[(16usize, 8usize), (32usize, 16usize)] {
            let mut prob = FluidChtProblem::new(nx, ny, l, h);
            prob.depth_m = 1.0;
            prob.rho_fluid_kg_m3 = 1000.0;
            prob.include_convection = true;
            prob.mu_pa_s = mu;
            prob.alpha_min = 0.0;
            for j in 0..ny {
                let yc = (j as f64 + 0.5) / ny as f64;
                prob.west_bc[j] = FlowBoundaryBc::Inlet {
                    u_n: 4.0 * u_max * yc * (1.0 - yc),
                    u_t: 0.0,
                };
                prob.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
            }
            let rho = vec![1.0; prob.n_cells()];
            let mut cache = FluidChtSolverCache::default();
            let ev = eval_fluid_cht(&prob, &rho, false, &mut cache).unwrap();

            let dp_rel = (ev.pressure_drop_pa - dp_exact).abs() / dp_exact;
            let phi_rel = (ev.power_dissipation_w - phi_exact).abs() / phi_exact;
            assert!(
                dp_rel < 1e-9,
                "Poiseuille pressure drop mismatch on {nx}x{ny}: got {}, expected {} (rel={dp_rel:.3e})",
                ev.pressure_drop_pa,
                dp_exact
            );
            assert!(
                ev.mass_imbalance_rel < 1e-12,
                "Mass imbalance too large: {:.3e}",
                ev.mass_imbalance_rel
            );
            assert!(phi_rel < 0.06, "Phi error too high on {nx}x{ny}: {phi_rel:.3e}");
            if prev_phi_err.is_finite() {
                assert!(
                    phi_rel < 0.30 * prev_phi_err,
                    "Expected ~4x O(h^2) convergence in dissipation: {prev_phi_err:.3e} -> {phi_rel:.3e}"
                );
            }
            prev_phi_err = phi_rel;
        }
    }

    #[test]
    fn coupled_discrete_adjoint_re_gt_zero_and_cht_vs_centered_fd() {
        let nx = 10;
        let ny = 8;
        let mut prob = FluidChtProblem::new(nx, ny, 0.10, 0.08);
        prob.depth_m = 0.005;
        prob.rho_fluid_kg_m3 = 1000.0;
        prob.mu_pa_s = 1e-3;
        prob.cp_j_kgk = 4180.0;
        prob.include_convection = true;
        prob.t_inlet_ref_k = 300.0;
        prob.alpha_min = 1e-2;
        prob.alpha_max = 1e4;
        prob.q_brinkman = 0.1;
        prob.k_solid_w_mk = 160.0;
        prob.k_fluid_w_mk = 0.6;
        prob.k_law = ThermalConductivityLaw::SimpFluid { p: 2.0 };
        prob.solver_opts.ks_rho = 15.0;
        prob.solver_opts.ks_t_scale_k = 10.0;

        for j in 2..6 {
            let s = (j - 2) as f64 + 0.5;
            let s_norm = s / 4.0;
            prob.west_bc[j] = FlowBoundaryBc::Inlet {
                u_n: 0.015 * 4.0 * s_norm * (1.0 - s_norm),
                u_t: 0.0,
            };
            prob.west_tbc[j] = ThermalBoundaryBc::FixedTemp { temp_k: 300.0 };
        }
        for j in 0..ny {
            if j < 3 {
                prob.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 0.0,
                    group: 0,
                };
            } else if j >= 5 {
                prob.east_bc[j] = FlowBoundaryBc::Outlet {
                    p_out_pa: 2.0,
                    group: 1,
                };
            }
        }
        for i in 0..nx {
            prob.north_tbc[i] = ThermalBoundaryBc::Robin {
                h_w_m2k: 50.0,
                t_amb_k: 295.0,
            };
            if (3..=5).contains(&i) {
                prob.south_tbc[i] = ThermalBoundaryBc::HeatFlux { q_in_w_m2: 5000.0 };
            }
        }
        prob.outlet_targets_m3_s = vec![(0, 2.0e-7), (1, 3.0e-7)];
        prob.heated_mask.fill(false);
        for i in 2..8 {
            for j in 2..6 {
                let c = prob.cell_idx(i, j);
                prob.q_base_w_m2[c] = 20_000.0;
                prob.q_solid_w_m3[c] = 1.0e6;
                prob.q_fluid_w_m3[c] = 1.0e5;
                prob.heated_mask[c] = true;
            }
        }

        let mut seed = 42u64;
        let rho: Vec<f64> = (0..prob.n_cells())
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
                0.15 + 0.70 * u
            })
            .collect();

        let mut cache = FluidChtSolverCache::default();
        let base = eval_fluid_cht_all_sensitivities(&prob, &rho, &mut cache).unwrap();
        assert!(
            base.flow_residual_norm < 1e-10,
            "flow residual={:.3e}",
            base.flow_residual_norm
        );
        assert!(base.mass_imbalance_rel < 1e-12, "mass imbalance={:.3e}", base.mass_imbalance_rel);
        assert!(
            base.energy_imbalance_rel < 1e-12,
            "energy imbalance={:.3e}",
            base.energy_imbalance_rel
        );

        let h = 1e-5;
        let probes = [0usize, 5, 13, 24, 33, 45, 52, 67, 75, 79];
        let mut max_err = [0.0_f64; 6];
        for &c in &probes {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[c] += h;
            rm[c] -= h;
            let ep = eval_fluid_cht(&prob, &rp, false, &mut cache).unwrap();
            let em = eval_fluid_cht(&prob, &rm, false, &mut cache).unwrap();

            let pairs = [
                (ep.power_dissipation_w, em.power_dissipation_w, base.d_phi_drho[c]),
                (ep.pressure_drop_pa, em.pressure_drop_pa, base.d_dp_drho[c]),
                (ep.ks_peak_temp_k, em.ks_peak_temp_k, base.d_tks_drho[c]),
                (ep.mean_heated_temp_k, em.mean_heated_temp_k, base.d_tmean_drho[c]),
                (
                    ep.thermal_compliance_wk,
                    em.thermal_compliance_wk,
                    base.d_thermal_compliance_drho[c],
                ),
                (ep.outlet_uniformity, em.outlet_uniformity, base.d_unif_drho[c]),
            ];
            for (k, &(vp, vm, adj)) in pairs.iter().enumerate() {
                let fd = (vp - vm) / (2.0 * h);
                let rel = (fd - adj).abs() / fd.abs().max(adj.abs()).max(1e-12);
                max_err[k] = max_err[k].max(rel);
            }
        }
        let labels = ["Phi", "dP", "T_KS", "T_mean", "C_T", "J_unif"];
        for (k, &err) in max_err.iter().enumerate() {
            assert!(
                err < 1e-6,
                "Coupled adjoint FD check failed for {}: rel err = {err:.3e}",
                labels[k]
            );
        }
    }

    #[test]
    fn pipe_bend_and_diffuser_topopt_convergence() {
        let mut pipe = FluidChtProblem::pipe_bend_2d(16, 16, 0.28);
        pipe.topopt_cfg.max_iter = 40;
        pipe.topopt_cfg.q_brinkman_stages = vec![(0, 0.01), (20, 0.1)];
        let res_pipe = solve_fluid_cht_topopt(&pipe).unwrap();

        let mut pipe_qfin = pipe.clone();
        pipe_qfin.q_brinkman = 0.1;
        let mut cache = FluidChtSolverCache::default();
        let unif_pipe =
            eval_fluid_cht(&pipe_qfin, &vec![0.28; pipe.n_cells()], false, &mut cache).unwrap();

        assert!(
            res_pipe.final_vol_frac <= pipe.vol_frac_max + 1e-3,
            "pipe volume fraction violated: {}",
            res_pipe.final_vol_frac
        );
        assert!(
            res_pipe.eval.power_dissipation_w < 0.25 * unif_pipe.power_dissipation_w,
            "pipe bend dissipation did not drop enough: opt={} vs unif@q=0.1={}",
            res_pipe.eval.power_dissipation_w,
            unif_pipe.power_dissipation_w
        );
        assert!(res_pipe.eval.mass_imbalance_rel < 1e-12);

        let mut diff = FluidChtProblem::diffuser_2d(16, 16, 0.50);
        diff.topopt_cfg.max_iter = 35;
        diff.topopt_cfg.q_brinkman_stages = vec![(0, 0.01), (18, 0.1)];
        let res_diff = solve_fluid_cht_topopt(&diff).unwrap();
        let mut diff_qfin = diff.clone();
        diff_qfin.q_brinkman = 0.1;
        let unif_diff =
            eval_fluid_cht(&diff_qfin, &vec![0.50; diff.n_cells()], false, &mut cache).unwrap();
        assert!(res_diff.final_vol_frac <= diff.vol_frac_max + 1e-3);
        assert!(
            res_diff.eval.power_dissipation_w < 0.50 * unif_diff.power_dissipation_w,
            "diffuser dissipation did not drop enough: opt={} vs unif={}",
            res_diff.eval.power_dissipation_w,
            unif_diff.power_dissipation_w
        );
    }

    #[test]
    fn cold_plate_cht_topopt_reduces_dp_and_tks() {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(16, 10, 0.45);
        prob.topopt_cfg.max_iter = 35;
        prob.topopt_cfg.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: 4.0,
            factor: 2.0,
            step_iters: 15,
            start_iter: 10,
        };
        prob.topopt_cfg.q_brinkman_stages = vec![(0, 0.02), (18, 0.1)];
        let res = solve_fluid_cht_topopt(&prob).unwrap();

        let obj_start = res.objective_history[0];
        let obj_end = res.eval.objective_value;
        assert!(res.final_vol_frac <= prob.vol_frac_max + 1e-3);
        assert!(
            obj_end < 0.85 * obj_start,
            "cold plate Pareto objective did not improve enough: {obj_start} -> {obj_end}"
        );
        assert!(res.eval.mass_imbalance_rel < 1e-12);
        assert!(res.eval.energy_imbalance_rel < 1e-12);
    }

    #[test]
    fn cold_plate_cht_short_run_re20_reduces_smoothly() {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(20, 12, 0.45);
        prob.include_convection = true;
        let mu = (prob.rho_fluid_kg_m3 * 0.02 * 0.024 / 20.0).clamp(1e-5, 1.0);
        let scale = (mu / prob.mu_pa_s).clamp(0.05, 50.0);
        prob.mu_pa_s = mu;
        prob.alpha_max = (prob.alpha_max * scale).clamp(1e4, 1e8);
        prob.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.5,
            w_tks: 0.5,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: prob.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        prob.topopt_cfg = FluidChtTopOptConfig {
            max_iter: 25,
            use_heaviside: true,
            beta_schedule: BetaSchedule {
                beta_init: 1.0,
                beta_max: 8.0,
                factor: 2.0,
                step_iters: 8,
                start_iter: 8,
            },
            q_brinkman_stages: vec![(0, 0.01), (12, 0.1)],
            ..FluidChtTopOptConfig::default()
        };
        let res = solve_fluid_cht_topopt(&prob).unwrap();
        let obj_start = res.objective_history[0];
        let obj_end = res.eval.objective_value;
        assert!(res.final_vol_frac <= prob.vol_frac_max + 1e-3);
        assert!(
            obj_end <= 0.70 * obj_start,
            "cold plate 25-iter Re=20 Pareto objective did not reduce >=30%: {obj_start} -> {obj_end}"
        );
        assert!(res.eval.mass_imbalance_rel < 1e-12);
        assert!(res.eval.energy_imbalance_rel < 1e-12);
    }

    #[test]
    fn implicit_channel_cht_physics_topopt_trait_and_grads() {
        let cancel = AtomicBool::new(false);

        // Mode A: Dual-branch capsule manifold
        let phys_a = ImplicitChannelChtPhysics::cold_plate_capsules(14, 10, 0.50, 1).unwrap();
        let theta_a = phys_a.baseline().unwrap();
        let mut state_a: Box<dyn Any + Send> = Box::new(());
        let s0 = phys_a.eval_stage(0, &theta_a, true, &mut state_a, &cancel).unwrap();
        assert!(s0.is_feasible(), "baseline Mode A should pass Stage 0: {:?}", s0.constraints);
        let s1 = phys_a.eval_stage(1, &theta_a, true, &mut state_a, &cancel).unwrap();
        assert!(s1.snapshot.is_some());
        let g_dp = s1.objective_grads.get("pressure_drop_pa").unwrap();
        let g_tk = s1.objective_grads.get("peak_temp_k").unwrap();

        let h = 1e-6;
        for k in 0..theta_a.len() {
            let mut tp = theta_a.clone();
            let mut tm = theta_a.clone();
            tp[k] += h;
            tm[k] -= h;
            let mut sp_box: Box<dyn Any + Send> = Box::new(());
            let mut sm_box: Box<dyn Any + Send> = Box::new(());
            let ep = phys_a.eval_stage(1, &tp, false, &mut sp_box, &cancel).unwrap();
            let em = phys_a.eval_stage(1, &tm, false, &mut sm_box, &cancel).unwrap();
            let fd_dp = (ep.objectives["pressure_drop_pa"] - em.objectives["pressure_drop_pa"]) / (2.0 * h);
            let fd_tk = (ep.objectives["peak_temp_k"] - em.objectives["peak_temp_k"]) / (2.0 * h);
            let rel_dp = (fd_dp - g_dp[k]).abs() / fd_dp.abs().max(g_dp[k].abs()).max(1e-12);
            let rel_tk = (fd_tk - g_tk[k]).abs() / fd_tk.abs().max(g_tk[k].abs()).max(1e-12);
            assert!(rel_dp < 1e-5, "Mode A theta[{k}] dP FD mismatch: {rel_dp:.3e}");
            assert!(rel_tk < 1e-5, "Mode A theta[{k}] T_KS FD mismatch: {rel_tk:.3e}");
        }

        // Mode B: B-spline level-set channel
        let phys_b = ImplicitChannelChtPhysics::cold_plate_bspline(12, 8, 0.55, 4, 4).unwrap();
        let theta_b = phys_b.baseline().unwrap();
        let mut state_b: Box<dyn Any + Send> = Box::new(());
        let b0 = phys_b.eval_stage(0, &theta_b, true, &mut state_b, &cancel).unwrap();
        assert!(b0.is_feasible(), "baseline Mode B should pass Stage 0: {:?}", b0.constraints);
        let b1 = phys_b.eval_stage(1, &theta_b, true, &mut state_b, &cancel).unwrap();
        let gb_dp = b1.objective_grads.get("pressure_drop_pa").unwrap();
        let gb_tk = b1.objective_grads.get("peak_temp_k").unwrap();
        for k in [5usize, 6usize, 9usize, 10usize] {
            let mut tp = theta_b.clone();
            let mut tm = theta_b.clone();
            tp[k] += h;
            tm[k] -= h;
            let mut sp_box: Box<dyn Any + Send> = Box::new(());
            let mut sm_box: Box<dyn Any + Send> = Box::new(());
            let ep = phys_b.eval_stage(1, &tp, false, &mut sp_box, &cancel).unwrap();
            let em = phys_b.eval_stage(1, &tm, false, &mut sm_box, &cancel).unwrap();
            let fd_dp = (ep.objectives["pressure_drop_pa"] - em.objectives["pressure_drop_pa"]) / (2.0 * h);
            let fd_tk = (ep.objectives["peak_temp_k"] - em.objectives["peak_temp_k"]) / (2.0 * h);
            let rel_dp = (fd_dp - gb_dp[k]).abs() / fd_dp.abs().max(gb_dp[k].abs()).max(1e-12);
            let rel_tk = (fd_tk - gb_tk[k]).abs() / fd_tk.abs().max(gb_tk[k].abs()).max(1e-12);
            assert!(rel_dp < 1e-5, "Mode B theta[{k}] dP FD mismatch: {rel_dp:.3e}");
            assert!(rel_tk < 1e-5, "Mode B theta[{k}] T_KS FD mismatch: {rel_tk:.3e}");
        }
    }

    #[test]
    fn tiny_velocity_low_delta_t_isothermal_and_pareto_adjoint_accuracy() {
        // 1. Tiny velocity: ensure Newton residual scaling does not stop at zero initial guess.
        let mut p_tiny = FluidChtProblem::new(8, 6, 0.08, 0.06);
        p_tiny.include_convection = true;
        p_tiny.alpha_min = 0.0;
        let u_max = 1.0e-13_f64;
        for j in 0..p_tiny.ny {
            let s = (j as f64 + 0.5) / p_tiny.ny as f64;
            p_tiny.west_bc[j] = FlowBoundaryBc::Inlet {
                u_n: 4.0 * u_max * s * (1.0 - s),
                u_t: 0.0,
            };
            p_tiny.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
        }
        let mut cache = FluidChtSolverCache::default();
        let ev_tiny = eval_fluid_cht(&p_tiny, &vec![1.0; p_tiny.n_cells()], true, &mut cache).unwrap();
        let dp_exact = 8.0 * p_tiny.mu_pa_s * u_max * p_tiny.lx_m / (p_tiny.ly_m * p_tiny.ly_m);
        let dp_rel = (ev_tiny.pressure_drop_pa - dp_exact).abs() / dp_exact;
        assert!(dp_rel < 0.05, "tiny-velocity Poiseuille dP={:.3e} vs exact={:.3e}", ev_tiny.pressure_drop_pa, dp_exact);
        assert!(ev_tiny.t_cell.iter().all(|&t| t == p_tiny.t_inlet_ref_k));
        assert_eq!(ev_tiny.energy_imbalance_rel, 0.0);

        // 2. Low-Delta-T coupled CHT + combined WeightedPareto adjoint vs centered FD.
        let mut p_low = FluidChtProblem::cold_plate_cht_2d(8, 6, 0.50);
        for q in &mut p_low.q_base_w_m2 {
            *q *= 1.0e-3; // Delta T ~ 1e-3 K at T_ref = 300 K (O(rho cp T_shift) >> dT)
        }
        p_low.objective = FluidChtObjective::WeightedPareto {
            w_dp: 0.4,
            w_tks: 0.5,
            dp_ref_pa: 1.0,
            dt_ref_k: 1.0e-3,
            t_ref_k: p_low.t_inlet_ref_k,
            w_phi: 0.1,
            phi_ref_w: 1.0e-6,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
        let mut rho = vec![0.45; p_low.n_cells()];
        rho[10] = 0.65;
        rho[21] = 0.30;
        cache.clear();
        let base = eval_fluid_cht(&p_low, &rho, true, &mut cache).unwrap();
        let h = 1.0e-4_f64;
        for &c in &[9usize, 15, 22, 31] {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[c] += h;
            rm[c] -= h;
            let ep = eval_fluid_cht(&p_low, &rp, false, &mut cache).unwrap();
            let em = eval_fluid_cht(&p_low, &rm, false, &mut cache).unwrap();
            let fd = (ep.objective_value - em.objective_value) / (2.0 * h);
            let adj = base.d_objective_drho[c];
            let rel = (fd - adj).abs() / fd.abs().max(adj.abs()).max(1e-15);
            assert!(rel < 1e-5, "low-dT WeightedPareto cell {c}: adj={adj:.6e}, fd={fd:.6e}, rel={rel:.2e}");
        }
    }

    #[test]
    fn stokes_3d_duct_poiseuille_and_gmres_simple_vs_lu() {
        let (nx, ny, nz) = (6usize, 6usize, 6usize);
        let (lx, ly, lz) = (1.2, 0.4, 0.4);
        let mu = 0.05;
        let u_mean = 0.1;
        // Exact Fourier series hydraulic conductance for square duct a x b
        let (a, b) = (ly, lz);
        let mut s_sum = 0.0;
        for k in 0..12 {
            let n = (2 * k + 1) as f64;
            s_sum += (0.5 * n * PI * a / b).tanh() / n.powi(5);
        }
        let q_exact = u_mean * a * b;
        let dp_exact = (12.0 * mu * lx * q_exact)
            / (a * b.powi(3) * (1.0 - (192.0 * b / (PI.powi(5) * a)) * s_sum));

        let mut p_lu = FluidChtProblem3D::new(nx, ny, nz, lx, ly, lz);
        p_lu.include_convection = false;
        p_lu.rho_fluid_kg_m3 = 0.0;
        p_lu.mu_pa_s = mu;
        p_lu.alpha_min = 0.0;
        p_lu.solver_backend = FluidChtSolverBackend3D::SparseLu;
        for j in 0..ny {
            let sy = (j as f64 + 0.5) / ny as f64;
            for k in 0..nz {
                let sz = (k as f64 + 0.5) / nz as f64;
                p_lu.west_bc[j * nz + k] = FlowBoundaryBc::Inlet {
                    u_n: (9.0 / 4.0) * u_mean * 4.0 * sy * (1.0 - sy) * 4.0 * sz * (1.0 - sz),
                    u_t: 0.0,
                };
                p_lu.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
            }
        }
        let mut p_gmres = p_lu.clone();
        p_gmres.solver_backend = FluidChtSolverBackend3D::GmresSimple;

        let rho_ones = vec![1.0; p_lu.n_cells()];
        let mut c_lu = FluidChtSolverCache3D::default();
        let mut c_gm = FluidChtSolverCache3D::default();
        let ev_lu = eval_fluid_cht_3d(&p_lu, &rho_ones, true, &mut c_lu).unwrap();
        let ev_gm = eval_fluid_cht_3d(&p_gmres, &rho_ones, true, &mut c_gm).unwrap();

        assert!(ev_lu.mass_imbalance_rel < 1e-12);
        assert!(ev_gm.mass_imbalance_rel < 1e-8);
        assert!((ev_lu.pressure_drop_pa - dp_exact).abs() / dp_exact < 0.08);
        assert!((ev_lu.pressure_drop_pa - ev_gm.pressure_drop_pa).abs() / ev_lu.pressure_drop_pa < 1e-7);
        assert!(
            (ev_lu.power_dissipation_w - ev_gm.power_dissipation_w).abs()
                / ev_lu.power_dissipation_w
                < 1e-7
        );
        for (a, b) in ev_lu.d_objective_drho.iter().zip(&ev_gm.d_objective_drho) {
            assert!((a - b).abs() / b.abs().max(1e-12) < 1e-6);
        }
    }

    #[test]
    fn cht_3d_flow_thermal_coupled_adjoint_vs_centered_fd() {
        let mut prob = FluidChtProblem3D::cold_plate_cht_3d(5, 4, 4, 0.50);
        prob.outlet_targets_m3_s = vec![(0, 1e-5)];
        // Add second outlet branch on North side to exercise multi-outlet uniformity adjoint
        for k in 0..prob.nz {
            prob.north_bc[3 * prob.nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 1 };
        }
        prob.outlet_targets_m3_s.push((1, 5e-6));
        prob.top_tbc = vec![
            ThermalBoundaryBc::Robin { h_w_m2k: 150.0, t_amb_k: 298.0 };
            prob.nx * prob.ny
        ];

        let nc = prob.n_cells();
        let rho: Vec<f64> = (0..nc).map(|c| 0.25 + 0.65 * ((c * 13 % 19) as f64 / 18.0)).collect();
        let mut cache = FluidChtSolverCache3D::default();
        let base = eval_fluid_cht_all_sensitivities_3d(&prob, &rho, &mut cache).unwrap();
        assert!(base.mass_imbalance_rel < 1e-10);
        assert!(base.energy_imbalance_rel < 1e-10);

        let h = 1.0e-5;
        for c in [prob.cell_idx(1, 1, 1), prob.cell_idx(2, 2, 0), prob.cell_idx(3, 2, 2)] {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[c] += h;
            rm[c] -= h;
            let ep = eval_fluid_cht_3d(&prob, &rp, false, &mut cache).unwrap();
            let em = eval_fluid_cht_3d(&prob, &rm, false, &mut cache).unwrap();
            for (name, adj, vp, vm) in [
                ("phi", base.d_phi_drho[c], ep.power_dissipation_w, em.power_dissipation_w),
                ("dp", base.d_dp_drho[c], ep.pressure_drop_pa, em.pressure_drop_pa),
                ("tmean", base.d_tmean_drho[c], ep.mean_heated_temp_k, em.mean_heated_temp_k),
                ("tks", base.d_tks_drho[c], ep.ks_peak_temp_k, em.ks_peak_temp_k),
                (
                    "tc",
                    base.d_thermal_compliance_drho[c],
                    ep.thermal_compliance_wk,
                    em.thermal_compliance_wk,
                ),
                ("unif", base.d_unif_drho[c], ep.outlet_uniformity, em.outlet_uniformity),
            ] {
                let fd = (vp - vm) / (2.0 * h);
                let rel = (adj - fd).abs() / fd.abs().max(adj.abs()).max(1e-12);
                assert!(rel < 2e-4, "3D {name} FD mismatch at cell {c}: adj={adj:.6e}, fd={fd:.6e}, rel={rel:.2e}");
            }
        }

        // Verify GmresSimple coupled adjoint agrees with SparseLu
        let mut p_gm = prob.clone();
        p_gm.solver_backend = FluidChtSolverBackend3D::GmresSimple;
        let mut c_gm = FluidChtSolverCache3D::default();
        let gres = eval_fluid_cht_all_sensitivities_3d(&p_gm, &rho, &mut c_gm).unwrap();
        for (a, b) in base.d_tks_drho.iter().zip(&gres.d_tks_drho) {
            assert!((a - b).abs() / b.abs().max(1e-10) < 1e-4);
        }
    }

    #[test]
    fn topopt_3d_pipe_bend_and_cold_plate_helmholtz() {
        let mut p_bend = FluidChtProblem3D::pipe_bend_3d(6, 6, 4, 0.35);
        p_bend.topopt_cfg.max_iter = 14;
        p_bend.filter_kind = FluidChtFilter3D::Cone;
        let res_bend = solve_fluid_cht_topopt_3d(&p_bend).unwrap();
        assert!(res_bend.eval.power_dissipation_w < res_bend.objective_history[0]);
        assert!(res_bend.final_vol_frac <= p_bend.vol_frac_max + 0.02);
        assert!(res_bend.eval.mass_imbalance_rel < 1e-10);

        let mut p_cp = FluidChtProblem3D::cold_plate_cht_3d(6, 5, 4, 0.45);
        p_cp.topopt_cfg.max_iter = 12;
        p_cp.topopt_cfg.use_heaviside = false;
        p_cp.filter_kind = FluidChtFilter3D::Helmholtz;
        let res_cp = solve_fluid_cht_topopt_3d(&p_cp).unwrap();
        assert!(res_cp.eval.energy_imbalance_rel < 1e-9);
        assert!(res_cp.final_vol_frac <= p_cp.vol_frac_max + 0.02);

        let vf = res_cp.to_volume_fields(&p_cp);
        assert_eq!(vf.density.len(), p_cp.n_cells());
        assert!(vf.extra_fields.contains_key("temperature"));
        assert!(vf.extra_fields.contains_key("velocity_mag"));
        assert!(matches!(res_cp.to_density_implicit_3d(&p_cp, 0.5), Implicit3D::DensityGrid3D { .. }));
    }
}
