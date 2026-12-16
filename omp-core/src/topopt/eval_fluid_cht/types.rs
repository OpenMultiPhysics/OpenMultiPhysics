//! Boundary conditions, interpolation laws, problem specs, results, and 2D MAC layout helpers.

use std::collections::BTreeMap;
use std::fmt;

use crate::topopt::driver::LuCache;
use crate::topopt::mma::{BetaSchedule, MaterialLaw};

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
            ThermalConductivityLaw::SimpFluid { p } => MaterialLaw::Simp { e0: k_fluid, e_min: k_solid, p }.eval(r),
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
            ThermalConductivityLaw::RampFluid { q } => MaterialLaw::Ramp { e0: k_fluid, e_min: k_solid, q }.eval(r),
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
            beta_schedule: BetaSchedule { beta_init: 1.0, beta_max: 8.0, factor: 2.0, step_iters: 15, start_iter: 10 },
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
    pub(super) sym_stokes: LuCache<f64>,
    pub(super) sym_ns: LuCache<f64>,
    pub(super) sym_temp: LuCache<f64>,
    pub(super) warm_w: Option<Vec<f64>>,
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
                p.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 4.0 * s * (1.0 - s), u_t: 0.0 };
            }
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= 0.7 && xc <= 0.9 {
                p.south_bc[i] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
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
            p.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 4.0 * yc * (1.0 - yc), u_t: 0.0 };
            if yc >= 1.0 / 3.0 && yc <= 2.0 / 3.0 {
                p.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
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
                p.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 0.02 * 4.0 * s * (1.0 - s), u_t: 0.0 };
                p.west_tbc[j] = ThermalBoundaryBc::FixedTemp { temp_k: p.t_inlet_ref_k };
                p.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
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
            beta_schedule: BetaSchedule { beta_init: 1.0, beta_max: 4.0, factor: 2.0, step_iters: 12, start_iter: 10 },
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
                p.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 0.025 * 4.0 * s * (1.0 - s), u_t: 0.0 };
                p.west_tbc[j] = ThermalBoundaryBc::FixedTemp { temp_k: p.t_inlet_ref_k };
                p.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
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
        let bolt_centers = [[0.012, 0.012], [0.128, 0.012], [0.012, 0.068], [0.128, 0.068]];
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
            beta_schedule: BetaSchedule { beta_init: 1.0, beta_max: 16.0, factor: 2.0, step_iters: 9, start_iter: 8 },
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
            return Err(format!("MAC grid requires nx >= 2 and ny >= 2, got ({}, {})", self.nx, self.ny));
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
            return Err(format!("passive_solid length {} must be 0 or nc = {nc}", self.passive_solid.len()));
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

    pub(super) fn has_outlet(&self) -> bool {
        self.west_bc
            .iter()
            .chain(&self.east_bc)
            .chain(&self.south_bc)
            .chain(&self.north_bc)
            .any(|bc| matches!(bc, FlowBoundaryBc::Outlet { .. }))
    }

    pub(super) fn u_scale_ref(&self) -> f64 {
        let mut m = 0.0_f64;
        for bc in self.west_bc.iter().chain(&self.east_bc).chain(&self.south_bc).chain(&self.north_bc) {
            if let FlowBoundaryBc::Inlet { u_n, u_t } = bc {
                m = m.max(u_n.abs()).max(u_t.abs());
            }
        }
        m.max(1e-6)
    }

    pub(super) fn design_indices(&self) -> Vec<usize> {
        let mut idx = Vec::new();
        for (c, fd) in self.fixed_density.iter().enumerate() {
            let is_passive_solid = self.passive_solid.get(c).copied().unwrap_or(false);
            if fd.is_none() && !is_passive_solid {
                idx.push(c);
            }
        }
        if idx.is_empty() { (0..self.n_cells()).collect() } else { idx }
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

pub(super) struct MacLayout {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nu: usize,
    pub(super) nv: usize,
    pub(super) nc: usize,
    pub(super) nw: usize,
}

impl MacLayout {
    pub(super) fn new(nx: usize, ny: usize) -> Self {
        let nu = (nx + 1) * ny;
        let nv = nx * (ny + 1);
        let nc = nx * ny;
        Self { nx, ny, nu, nv, nc, nw: nu + nv + nc }
    }

    #[inline]
    pub(super) fn cid(&self, i: usize, j: usize) -> usize {
        i * self.ny + j
    }

    #[inline]
    pub(super) fn uid(&self, i: usize, j: usize) -> usize {
        i * self.ny + j
    }

    #[inline]
    pub(super) fn vid(&self, i: usize, j: usize) -> usize {
        self.nu + i * (self.ny + 1) + j
    }

    #[inline]
    pub(super) fn pid(&self, i: usize, j: usize) -> usize {
        self.nu + self.nv + i * self.ny + j
    }
}

#[inline]
pub(super) fn smooth_abs_and_deriv(x: f64, eps: f64) -> (f64, f64) {
    if eps <= 0.0 {
        if x >= 0.0 { (x, 1.0) } else { (-x, -1.0) }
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
pub(super) fn ddn_outlet_vel_and_deriv(vel: f64, sign_out: f64, eps: f64) -> (f64, f64) {
    let (s, ds) = smooth_abs_and_deriv(sign_out * vel, eps);
    (0.75 * vel + 0.25 * sign_out * s, 0.75 + 0.25 * ds)
}

#[inline]
pub(super) fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

pub(super) const LU_ERR_MSG: &str = "non-finite solution from sparse LU solve";

pub(super) fn eval_alpha_and_faces(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    rho_bar: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let law = MaterialLaw::DarcyBrinkman { alpha_min: prob.alpha_min, alpha_max: prob.alpha_max, q: prob.q_brinkman };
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
