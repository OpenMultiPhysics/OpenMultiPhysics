//! Incompressible Navier–Stokes on collocated unstructured meshes: steady SIMPLE / SIMPLEC and
//! transient PISO (PIMPLE with outer iterations) with Rhie–Chow momentum interpolation, laminar or
//! k-ω SST turbulence, and a passive or Boussinesq-coupled energy equation.
//!
//! Equations (constant density ρ, kinematic pressure p̂ = p/ρ, ν = μ/ρ):
//!
//! ```text
//!   ∇·u = 0
//!   ∂u/∂t + ∇·(u u) = −∇p̂ + ∇·[(ν + ν_t)(∇u + ∇uᵀ)] + f − β (T − T_ref) g
//!   ∂T/∂t + ∇·(u T) = ∇·[(ν/Pr + ν_t/Pr_t) ∇T] + S/(ρ c_p)
//! ```
//!
//! S [W/m³] is an optional volumetric heat source ([`HeatSource`]), e.g. the radiative source
//! −∇·q_r of the coupled discrete-ordinates solver ([`Radiation`]).
//!
//! Pressure–velocity coupling in the "H/A" form (Jasak 1996, §3.8; Ferziger & Perić 2002, §7.5):
//! with the momentum matrix a_P u_P + Σ a_N u_N = b − ∇p̂ V,
//! H = b − Σ a_N u_N, rA = V/a_P and HbyA = H/a_P, the face flux
//! F_f = (HbyA)_f · S_f − (rA)_f [ (p̂_N − p̂_P)|E|/|d| + (∇p̂)_f · T_f ]
//! is the Rhie & Chow (1983, AIAA J. 21(11)) interpolation: the compact pressure difference
//! replaces the interpolated cell gradient and removes the pressure checkerboard. Continuity
//! Σ_f F_f = 0 gives the pressure equation ∇·(rA ∇p̂) = ∇·(HbyA); the fluxes it returns conserve
//! mass in every cell to the tolerance of the pressure solve.
//!
//! * SIMPLE (Patankar & Spalding 1972): momentum under-relaxation α_u, pressure relaxation α_p.
//! * SIMPLEC (Van Doormaal & Raithby 1984, Numer. Heat Transfer 7): rA → rAt = V/(a_P − Σ|a_N|),
//!   HbyA += (rAt − rA)∇p̂; no pressure relaxation needed.
//! * PISO (Issa 1986, J. Comput. Phys. 62): momentum predictor and `n_corr` pressure correctors
//!   per time step, with the time-step correction of Choi (1999, Numer. Heat Transfer B 36) that makes the Rhie–Chow flux
//!   independent of the time step.

use rayon::prelude::*;

use super::direct::{AmgCg, DirectLu};
use super::linalg::{LduMatrix, LinearSolver, PBiCgStab, Pcg, SolveStats, SolverControl, residual_parts};
use super::mesh::{Mesh, V3, add, dot, norm, scale, sub};
use super::ops::{self, Bc, ConvScheme, GradScheme, TimeScheme, Transport};
use super::radiation_do::{DoResult, DoSolver, Quadrature, RadBc, Spectral};
use super::sst;
use super::turb::{self, Hybrid, Transition, TurbOptions, TurbScratch};

/// Minimum cell/face count to parallelize cell/face update loops in `solver.rs`.
const PAR_CELL_MIN: usize = 32768;

/// Maximum 2D cell count for auto-selecting sparse direct Cholesky/LU (`DirectLu`) over `AmgCg`.
pub(crate) const AUTO_DIRECT_MAX_CELLS_2D: usize = 15_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turbulence {
    Laminar,
    /// Menter k-ω SST (2003)
    KOmegaSst,
    /// generalised k-ω (GEKO) with the coefficients of [`Settings::turb`]
    Geko,
    /// SSG/LRR-ω Reynolds-stress model
    ReynoldsStress,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallTreatment {
    /// y⁺-insensitive: blended ω and log-law wall viscosity above y⁺_lam
    Automatic,
    /// resolved viscous sublayer (y⁺ ≲ 1): k = 0 and ω = 6ν/(β₁y²) at the wall, no wall function
    LowRe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Simple,
    Simplec,
}

/// Thermal condition of a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Thermal {
    /// fixed wall temperature [K]
    Temperature(f64),
    /// heat flux into the fluid [W/m²]
    HeatFlux(f64),
    Adiabatic,
}

/// Boundary condition of one patch.
#[derive(Clone, Debug)]
pub enum PatchBc {
    /// velocity inlet: velocity of every face of the patch [m/s], k [m²/s²], ω [1/s], temperature [K]
    Inlet { u: Vec<V3>, k: f64, omega: f64, t: f64 },
    /// static pressure outlet [Pa]; zero normal gradient of the other fields
    Outlet { p: f64 },
    /// no-slip wall moving tangentially with velocity `u` [m/s]
    Wall { u: V3, thermal: Thermal },
    /// symmetry plane (slip wall): zero normal velocity, zero normal gradients
    Symmetry,
}

/// Boussinesq buoyancy: f = −β (T − T_ref) g.
#[derive(Clone, Copy, Debug)]
pub struct Boussinesq {
    /// thermal expansion coefficient [1/K]
    pub beta: f64,
    /// reference temperature [K]
    pub t_ref: f64,
    /// gravity [m/s²]
    pub g: V3,
}

/// Settings for passive scalar transport `∂φ/∂t + ∇·(u φ) = ∇·((D + ν_t / Sc_t) ∇φ) + S` with
/// `φ = inlet_value` on `Inlet` patches and zero normal gradient on `Wall`/`Outlet`/`Symmetry`.
/// Setting `source = 1.0` and `inlet_value = 0.0` yields the local mean age of fluid (`τ_out = V/Q`).
#[derive(Clone, Copy, Debug)]
pub struct PassiveScalarSettings {
    /// Molecular diffusivity `D` [m²/s].
    pub diffusivity: f64,
    /// Turbulent Schmidt number `Sc_t` [-].
    pub sc_t: f64,
    /// Uniform volumetric source `S` [unit/s].
    pub source: f64,
    /// Dirichlet value imposed on velocity-inlet patches [unit].
    pub inlet_value: f64,
}

impl Default for PassiveScalarSettings {
    fn default() -> Self {
        Self { diffusivity: 2.0e-5, sc_t: 0.7, source: 1.0, inlet_value: 0.0 }
    }
}

/// Volumetric heat source of the energy equation per cell, linearised about the current temperature
/// T*: S(T) ≈ s + dsdt (T − T*). Negative `dsdt` is treated implicitly (Patankar 1980, §4.2-8), positive
/// values explicitly.
#[derive(Clone, Debug, Default)]
pub struct HeatSource {
    /// source at the current temperature [W/m³]
    pub s: Vec<f64>,
    /// ∂S/∂T [W/(m³·K)]
    pub dsdt: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Settings {
    /// density [kg/m³]
    pub rho: f64,
    /// dynamic viscosity [Pa·s]
    pub mu: f64,
    /// specific heat [J/(kg·K)]
    pub cp: f64,
    /// thermal conductivity [W/(m·K)]
    pub conductivity: f64,
    pub turbulence: Turbulence,
    /// GEKO coefficients, transition and hybrid RANS–LES options
    pub turb: TurbOptions,
    pub wall: WallTreatment,
    pub algorithm: Algorithm,
    pub scheme: ConvScheme,
    pub turb_scheme: ConvScheme,
    /// gradient scheme of all fields except the pressure-gradient force
    pub grad: GradScheme,
    /// gradient scheme of the pressure-gradient force in the momentum predictor and corrector
    /// (LeastSquares: accurate on skewed/triangular meshes; Gauss: conservative sum over cells)
    pub grad_p: GradScheme,
    pub alpha_u: f64,
    pub alpha_p: f64,
    pub alpha_turb: f64,
    pub alpha_t: f64,
    /// extra non-orthogonal pressure correctors
    pub n_nonorth: usize,
    /// minimum PISO pressure correctors per time step
    pub n_corr: usize,
    /// maximum PISO pressure correctors per time step
    pub max_corr: usize,
    /// PISO stops correcting when the relative mass imbalance of the predicted fluxes is below this
    pub corr_tol: f64,
    /// PIMPLE outer iterations per time step
    pub n_outer: usize,
    pub time_scheme: TimeScheme,
    /// body force per unit mass [m/s²] (e.g. the driving pressure gradient −(dp/dx)/ρ of a periodic channel)
    pub body_force: V3,
    pub energy: bool,
    /// turbulent Prandtl number
    pub prt: f64,
    pub boussinesq: Option<Boussinesq>,
    /// volumetric heat source of the energy equation (set by [`Radiation`] when radiation is coupled)
    pub heat_source: Option<HeatSource>,
    /// continuity volume dilatation ∇·u = ṁ(1/ρ_v − 1/ρ_l) [1/s] per cell (two-way cavitation)
    pub continuity_dil: Option<Vec<f64>>,
    /// optional passive scalar transport (e.g. local mean age of fluid with `source = 1`, `inlet_value = 0`)
    pub passive_scalar: Option<PassiveScalarSettings>,
    pub u_ctrl: SolverControl,
    pub p_ctrl: SolverControl,
    pub s_ctrl: SolverControl,
    /// pressure solve of the final steady iteration (closes the mass balance of every cell)
    pub p_final_ctrl: SolverControl,
    /// pressure solve of the final PISO corrector per transient step (for iterative solvers; `DirectLu` solves to ~1e-15)
    pub p_transient_final_ctrl: SolverControl,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            rho: 1.0,
            mu: 1e-3,
            cp: 1000.0,
            conductivity: 1e-3 * 1000.0 / 0.71,
            turbulence: Turbulence::Laminar,
            turb: TurbOptions::default(),
            wall: WallTreatment::Automatic,
            algorithm: Algorithm::Simplec,
            scheme: ConvScheme::LinearUpwind,
            turb_scheme: ConvScheme::Upwind,
            grad: GradScheme::LeastSquares,
            grad_p: GradScheme::Gauss,
            alpha_u: 0.7,
            alpha_p: 0.3,
            alpha_turb: 0.7,
            alpha_t: 0.9,
            n_nonorth: 0,
            n_corr: 2,
            max_corr: 20,
            corr_tol: 1e-6,
            n_outer: 1,
            time_scheme: TimeScheme::Euler,
            body_force: [0.0; 3],
            energy: false,
            prt: 0.85,
            boussinesq: None,
            heat_source: None,
            continuity_dil: None,
            passive_scalar: None,
            u_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.1, max_iter: 200 },
            p_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.02, max_iter: 1000 },
            s_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.1, max_iter: 200 },
            p_final_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 5000 },
            p_transient_final_ctrl: SolverControl { tol: 1e-8, rel_tol: 0.0, max_iter: 2000 },
        }
    }
}

impl Settings {
    pub fn nu(&self) -> f64 {
        self.mu / self.rho
    }
    /// Prandtl number μ c_p / k
    pub fn pr(&self) -> f64 {
        self.mu * self.cp / self.conductivity
    }
    pub fn turbulent(&self) -> bool {
        self.turbulence != Turbulence::Laminar
    }
}

/// Initial state.
#[derive(Clone, Copy, Debug)]
pub struct Init {
    pub u: V3,
    /// [Pa]
    pub p: f64,
    pub k: f64,
    pub omega: f64,
    pub t: f64,
}

/// Normalised initial residuals of the last iteration / time step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Residuals {
    pub u: f64,
    pub p: f64,
    pub k: f64,
    pub omega: f64,
    pub t: f64,
    /// normalised residual of the passive scalar equation (0 when disabled)
    pub scalar: f64,
    /// Σ|Σ_f F_f| / Σ|F| over the cells after the pressure correction
    pub continuity: f64,
}

impl Residuals {
    /// largest residual (NaN if any residual is not finite)
    pub fn max(&self) -> f64 {
        let v = [self.u, self.p, self.k, self.omega, self.t, self.scalar];
        if v.iter().any(|x| !x.is_finite()) {
            return f64::NAN;
        }
        v.iter().copied().fold(0.0, f64::max)
    }
}

/// Field values.
#[derive(Clone, Debug)]
pub struct Fields {
    /// velocity components [m/s]
    pub u: [Vec<f64>; 3],
    /// kinematic pressure p/ρ [m²/s²]
    pub p: Vec<f64>,
    /// volume flux through every face [m³/s], out of the owner
    pub phi: Vec<f64>,
    /// turbulent kinetic energy [m²/s²]
    pub k: Vec<f64>,
    /// specific dissipation rate [1/s]
    pub omega: Vec<f64>,
    /// eddy viscosity [m²/s]
    pub nut: Vec<f64>,
    /// temperature [K]
    pub t: Vec<f64>,
    /// wall-function eddy viscosity per boundary face [m²/s]
    pub nut_wall: Vec<f64>,
    /// intermittency γ of the transition model [-] (1: fully turbulent)
    pub gamma: Vec<f64>,
    /// Reynolds stresses u_i'u_j' of the Reynolds-stress model [m²/s²], components xx, yy, zz, xy, xz, yz
    pub r: [Vec<f64>; 6],
    /// DDES shielding function f_s [-] (1: RANS, 0: LES)
    pub fs: Vec<f64>,
    /// passive scalar field φ (e.g. local mean age of fluid [s])
    pub scalar: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(super) struct Levels {
    pub(super) u: [Vec<f64>; 3],
    pub(super) phi: Vec<f64>,
    pub(super) k: Vec<f64>,
    pub(super) omega: Vec<f64>,
    pub(super) t: Vec<f64>,
    /// empty unless the passive scalar equation is active
    pub(super) scalar: Vec<f64>,
    /// empty unless the transition model is active
    pub(super) gamma: Vec<f64>,
    /// empty unless the Reynolds-stress model is active
    pub(super) r: [Vec<f64>; 6],
}

impl Levels {
    fn empty() -> Self {
        Self {
            u: [Vec::new(), Vec::new(), Vec::new()],
            phi: Vec::new(),
            k: Vec::new(),
            omega: Vec::new(),
            t: Vec::new(),
            scalar: Vec::new(),
            gamma: Vec::new(),
            r: Default::default(),
        }
    }

    fn copy_from(&mut self, f: &Fields, keep_scalar: bool, keep_gamma: bool, keep_r: bool) {
        #[inline]
        fn copy_vec(dst: &mut Vec<f64>, src: &[f64]) {
            dst.resize(src.len(), 0.0);
            dst.copy_from_slice(src);
        }
        for c in 0..3 {
            copy_vec(&mut self.u[c], &f.u[c]);
        }
        copy_vec(&mut self.phi, &f.phi);
        copy_vec(&mut self.k, &f.k);
        copy_vec(&mut self.omega, &f.omega);
        copy_vec(&mut self.t, &f.t);
        if keep_scalar {
            copy_vec(&mut self.scalar, &f.scalar);
        } else {
            self.scalar.clear();
        }
        if keep_gamma {
            copy_vec(&mut self.gamma, &f.gamma);
        } else {
            self.gamma.clear();
        }
        if keep_r {
            for m in 0..6 {
                copy_vec(&mut self.r[m], &f.r[m]);
            }
        } else {
            for m in 0..6 {
                self.r[m].clear();
            }
        }
    }
}

pub(super) struct Aux {
    /// wall distance of every cell [m]
    pub(super) y: Vec<f64>,
    /// unit wall-normal direction ∇y/|∇y| of every cell (zero without walls)
    pub(super) wall_n: Vec<V3>,
    /// largest cell extent and the cell size V^(1/3) (2D: √A) of every cell [m]
    pub(super) delta_max: Vec<f64>,
    pub(super) delta_vol: Vec<f64>,
    /// patch of every boundary face
    pub(super) face_patch: Vec<usize>,
    /// whether a boundary face lies on a symmetry plane
    pub(super) sym_face: Vec<bool>,
    /// cell → its wall boundary faces
    pub(super) wall_faces_of: Vec<Vec<usize>>,
    /// CSR incident-face adjacency per cell: `(face_idx << 1) | is_neighbour`, for O(deg(p)) local gradients
    pub(super) cell_face_ptr: Vec<usize>,
    pub(super) cell_face_enc: Vec<u32>,
    pub(super) has_outlet: bool,
    pub(super) ubc: [Vec<Bc>; 3],
    pub(super) pbc: Vec<Bc>,
    pub(super) kbc: Vec<Bc>,
    pub(super) wbc: Vec<Bc>,
    pub(super) tbc: Vec<Bc>,
    pub(super) gbc: Vec<Bc>,
    pub(super) rbc: [Vec<Bc>; 6],
    pub(super) sbc: Vec<Bc>,
}

/// Emissivity given to walls whose energy condition is adiabatic or a heat flux: such a wall is
/// radiatively adiabatic (re-radiating, zero net radiative flux), which for gray radiation is the
/// diffuse reflector ε → 0 (Modest 2013, §6.4), whatever its emissivity.
const REFLECTING_EMISSIVITY: f64 = 1e-9;

/// Discrete-ordinates radiation coupled to the energy equation: every `interval` steady iterations
/// (or time steps) the radiative transfer equation is solved for the current temperature and its
/// source −∇·q_r, linearised with ∂S/∂T at fixed incident radiation, becomes
/// [`Settings::heat_source`]. Radiative boundary conditions follow the flow boundary conditions:
/// fixed-temperature walls are diffuse gray at that temperature with their emissivity; adiabatic and
/// heat-flux walls are re-radiating (zero net radiative flux, so the prescribed energy condition stays
/// the total wall heat flux); inlets are openings to black surroundings at the inlet temperature,
/// outlets at the area-mean outlet temperature; symmetry planes reflect specularly. The cell
/// temperature must be absolute [K].
pub struct Radiation {
    pub solver: DoSolver,
    /// emissivity per patch, used on fixed-temperature walls, in (0, 1]
    pub emissivity: Vec<f64>,
    /// radiation solve every `interval` steady iterations or time steps (≥ 1)
    pub interval: usize,
    /// result of the last radiation solve
    pub last: Option<DoResult>,
    /// error of the last radiation solve (the energy residual is then NaN)
    pub error: Option<String>,
    calls: usize,
}

impl Radiation {
    pub fn new(solver: DoSolver, emissivity: Vec<f64>, interval: usize) -> Self {
        Radiation { solver, emissivity, interval: interval.max(1), last: None, error: None, calls: 0 }
    }
}

/// Radiative boundary condition of every patch for the flow boundary conditions `bc` and the cell
/// temperatures `t` (rules in [`Radiation`]).
fn rad_bcs(mesh: &Mesh, bc: &[PatchBc], t: &[f64], emissivity: &[f64]) -> Vec<RadBc> {
    // area-mean temperature of the owner cells of a patch (zero-gradient boundary value)
    let mean_t = |pi: usize| -> f64 {
        let (mut st, mut sa) = (0.0, 0.0);
        for fi in mesh.patches[pi].faces() {
            st += t[mesh.owner[fi]] * mesh.mag_sf[fi];
            sa += mesh.mag_sf[fi];
        }
        if sa > 0.0 { (st / sa).max(0.0) } else { 0.0 }
    };
    bc.iter()
        .enumerate()
        .map(|(pi, b)| match b {
            PatchBc::Wall { thermal: Thermal::Temperature(tw), .. } => {
                let eps: f64 = emissivity.get(pi).copied().unwrap_or(1.0);
                RadBc::Wall { t: tw.max(0.0), emissivity: eps.clamp(REFLECTING_EMISSIVITY, 1.0) }
            }
            PatchBc::Wall { .. } => RadBc::Wall { t: mean_t(pi), emissivity: REFLECTING_EMISSIVITY },
            PatchBc::Inlet { t: ti, .. } => RadBc::Open { t: ti.max(0.0) },
            PatchBc::Outlet { .. } => RadBc::Open { t: mean_t(pi) },
            PatchBc::Symmetry => RadBc::Symmetry,
        })
        .collect()
}

/// Reusable scratch buffers for the pressure correction step.
struct PressureScratch {
    a_p: LduMatrix,
    ref_diag: f64,
    rhs_p: Vec<f64>,
    rau: Vec<f64>,
    ra: Vec<f64>,
    hbya: [Vec<f64>; 3],
    tmp: Vec<f64>,
    ra_f: Vec<f64>,
    choi_corr: Vec<f64>,
    phi_h: Vec<f64>,
    nonorth: Vec<f64>,
    p_prev: Vec<f64>,
    div: Vec<f64>,
}

/// Reusable matrix and RHS scratch buffers retained across SIMPLE / PISO / PIMPLE outer iterations.
struct SolverScratch {
    a_mom: LduMatrix,
    b_mom: Vec<Vec<f64>>,
    rhs_tmp: Vec<f64>,
    gamma: Vec<f64>,
    a_s: LduMatrix,
    b_s: Vec<Vec<f64>>,
    p: PressureScratch,
    turb: TurbScratch,
}

impl SolverScratch {
    fn new(nc: usize, ni: usize, n_faces: usize, dim: usize) -> Self {
        Self {
            a_mom: LduMatrix::zeros(nc, ni),
            b_mom: vec![vec![0.0; nc]; dim],
            rhs_tmp: vec![0.0; nc],
            gamma: vec![0.0; n_faces],
            a_s: LduMatrix::zeros(nc, ni),
            b_s: vec![vec![0.0; nc]],
            p: PressureScratch {
                a_p: LduMatrix::zeros(nc, ni),
                ref_diag: 0.0,
                rhs_p: vec![0.0; nc],
                rau: vec![0.0; nc],
                ra: vec![0.0; nc],
                hbya: [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]],
                tmp: vec![0.0; nc],
                ra_f: vec![0.0; n_faces],
                choi_corr: vec![0.0; ni],
                phi_h: vec![0.0; n_faces],
                nonorth: vec![0.0; n_faces],
                p_prev: vec![0.0; nc],
                div: vec![0.0; nc],
            },
            turb: TurbScratch::default(),
        }
    }
}

/// The flow solver: mesh, settings, boundary conditions and fields.
pub struct FlowSolver {
    pub mesh: Mesh,
    pub set: Settings,
    pub bc: Vec<PatchBc>,
    pub f: Fields,
    aux: Aux,
    old: Option<Levels>,
    old2: Option<Levels>,
    pub time: f64,
    pub iter: usize,
    pub last: Residuals,
    /// linear solver of the pressure equation (swap point: direct LU or AMG)
    pub p_solver: Box<dyn LinearSolver>,
    /// linear solver of the transport equations
    pub a_solver: Box<dyn LinearSolver>,
    /// linear solver iterations of the last pressure solve
    pub last_p_stats: SolveStats,
    /// discrete-ordinates radiation coupled to the energy equation (None: no radiation)
    pub radiation: Option<Radiation>,
    /// two-way homogeneous mixture cavitation model and reference absolute pressure [Pa]
    pub cavitation: Option<(super::cavitation::MixtureCavitation, f64)>,
    /// cached two-way cavitation mixture properties (empty unless `cav.two_way == true`)
    cav_state: CavState,
    scratch: SolverScratch,
}

/// Cached per-cell and per-face mixture properties for two-way coupled cavitation.
#[derive(Default)]
struct CavState {
    active: bool,
    barotropic: bool,
    /// dimensionless mixture density ratio `ρ_m / ρ_l` per cell
    rho_r: Vec<f64>,
    /// mixture dynamic viscosity `μ_m` [Pa·s] per cell
    mu_m: Vec<f64>,
    /// upwind face mass-ratio flux `(ρ_m / ρ_l)_f · φ_f` [m³/s]
    phi_r: Vec<f64>,
    /// linearized cavitation compressibility `−ρ_l ∂S_m/∂p ≥ 0` [1/m] (scales `f.p = p / ρ_l`)
    cp_hat: Vec<f64>,
    /// explicit dilatation source `S_m` [1/s] matching `cp_hat`
    s0: Vec<f64>,
}

fn is_wall(bc: &PatchBc) -> bool {
    matches!(bc, PatchBc::Wall { .. })
}

impl FlowSolver {
    pub fn new(mesh: Mesh, set: Settings, bc: Vec<PatchBc>, init: Init) -> Result<Self, String> {
        if bc.len() != mesh.patches.len() {
            return Err(format!("{} boundary conditions for {} patches", bc.len(), mesh.patches.len()));
        }
        for (pi, (p, b)) in mesh.patches.iter().zip(&bc).enumerate() {
            if let PatchBc::Inlet { u, .. } = b
                && u.len() != p.size
            {
                return Err(format!("inlet patch {pi} '{}': {} velocities for {} faces", p.name, u.len(), p.size));
            }
        }
        if set.rho <= 0.0 || set.mu <= 0.0 {
            return Err("density and viscosity must be positive".into());
        }
        let nc = mesh.n_cells();
        let nb = mesh.n_boundary();
        let ni = mesh.n_internal;
        let mut face_patch = vec![0usize; nb];
        for (pi, p) in mesh.patches.iter().enumerate() {
            for f in p.faces() {
                face_patch[f - ni] = pi;
            }
        }
        let walls: Vec<usize> = bc.iter().enumerate().filter(|(_, b)| is_wall(b)).map(|(i, _)| i).collect();
        let y = if set.turbulent() { mesh.wall_distance(&walls) } else { vec![f64::INFINITY; nc] };
        let wall_n = wall_normals(&mesh, &bc, &face_patch, &y);
        let (delta_max, delta_vol) = turb::cell_deltas(&mesh);
        let sym_face: Vec<bool> = face_patch.iter().map(|&p| matches!(bc[p], PatchBc::Symmetry)).collect();
        let mut wall_faces_of = vec![Vec::new(); nc];
        for i in 0..nb {
            if is_wall(&bc[face_patch[i]]) {
                wall_faces_of[mesh.owner[ni + i]].push(ni + i);
            }
        }
        let nf = mesh.n_faces();
        let mut deg = vec![0usize; nc];
        for fi in 0..nf {
            deg[mesh.owner[fi]] += 1;
            if fi < ni {
                deg[mesh.neighbour[fi]] += 1;
            }
        }
        let mut cell_face_ptr = vec![0usize; nc + 1];
        for c in 0..nc {
            cell_face_ptr[c + 1] = cell_face_ptr[c] + deg[c];
        }
        let mut cell_face_enc = vec![0u32; cell_face_ptr[nc]];
        let mut cur = cell_face_ptr[..nc].to_vec();
        for fi in 0..nf {
            let p = mesh.owner[fi];
            let pos = cur[p];
            cur[p] = pos + 1;
            cell_face_enc[pos] = (fi as u32) << 1;
            if fi < ni {
                let n = mesh.neighbour[fi];
                let pos_n = cur[n];
                cur[n] = pos_n + 1;
                cell_face_enc[pos_n] = ((fi as u32) << 1) | 1;
            }
        }
        let has_outlet = bc.iter().any(|b| matches!(b, PatchBc::Outlet { .. }));
        let f = Fields {
            u: [vec![init.u[0]; nc], vec![init.u[1]; nc], vec![if mesh.dim == 3 { init.u[2] } else { 0.0 }; nc]],
            p: vec![init.p / set.rho; nc],
            phi: vec![0.0; mesh.n_faces()],
            k: vec![init.k.max(1e-14); nc],
            omega: vec![init.omega.max(1e-10); nc],
            nut: vec![if set.turbulent() { init.k.max(0.0) / init.omega.max(1e-10) } else { 0.0 }; nc],
            t: vec![init.t; nc],
            nut_wall: vec![0.0; nb],
            gamma: vec![1.0; nc],
            r: [0, 1, 2, 3, 4, 5].map(|n| vec![if n < 3 { 2.0 / 3.0 * init.k.max(1e-14) } else { 0.0 }; nc]),
            fs: vec![1.0; nc],
            scalar: vec![set.passive_scalar.map_or(0.0, |ps| ps.inlet_value); nc],
        };
        let aux = Aux {
            y,
            wall_n,
            delta_max,
            delta_vol,
            face_patch,
            sym_face,
            wall_faces_of,
            cell_face_ptr,
            cell_face_enc,
            has_outlet,
            ubc: [vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb]],
            pbc: vec![Bc::Gradient(0.0); nb],
            kbc: vec![Bc::Gradient(0.0); nb],
            wbc: vec![Bc::Gradient(0.0); nb],
            tbc: vec![Bc::Gradient(0.0); nb],
            gbc: vec![Bc::Gradient(0.0); nb],
            rbc: [0, 1, 2, 3, 4, 5].map(|_| vec![Bc::Gradient(0.0); nb]),
            sbc: vec![Bc::Gradient(0.0); nb],
        };
        let scratch = SolverScratch::new(nc, ni, mesh.n_faces(), mesh.dim);
        let p_solver: Box<dyn LinearSolver> = if mesh.dim == 2 {
            if nc <= AUTO_DIRECT_MAX_CELLS_2D { Box::new(DirectLu) } else { Box::new(AmgCg::default()) }
        } else {
            Box::new(Pcg)
        };
        let mut s = FlowSolver {
            mesh,
            set,
            bc,
            f,
            aux,
            old: None,
            old2: None,
            time: 0.0,
            iter: 0,
            last: Residuals::default(),
            p_solver,
            a_solver: Box::new(PBiCgStab),
            last_p_stats: SolveStats::default(),
            radiation: None,
            cavitation: None,
            cav_state: CavState::default(),
            scratch,
        };
        // initial fluxes: interpolated initial velocity, boundary fluxes from the BCs
        update_bcs(&s.mesh, &s.set, &s.bc, &s.f, &mut s.aux);
        let mesh = &s.mesh;
        for fi in 0..mesh.n_faces() {
            let p = mesh.owner[fi];
            let uf = if fi < ni {
                let n = mesh.neighbour[fi];
                let w = mesh.weight[fi];
                [0, 1, 2].map(|c| w * s.f.u[c][p] + (1.0 - w) * s.f.u[c][n])
            } else {
                let i = fi - ni;
                [0, 1, 2].map(|c| s.aux.ubc[c][i].value(s.f.u[c][p], 0.0))
            };
            s.f.phi[fi] = dot(uf, mesh.sf[fi]);
        }
        set_boundary_fluxes(&s.mesh, &s.bc, &s.aux, &mut s.f.phi);
        Ok(s)
    }

    /// Wall distance of every cell [m] (∞ without walls or in laminar flow).
    pub fn wall_distance(&self) -> &[f64] {
        &self.aux.y
    }

    /// One SIMPLE / SIMPLEC iteration of the steady equations; `final_pass` solves the pressure
    /// equation to `p_final_ctrl`.
    pub fn steady_iteration(&mut self, final_pass: bool) -> Residuals {
        let run_cav = self.cavitation.as_ref().is_some_and(|(cav, _)| !(cav.two_way && self.iter == 0));
        if run_cav {
            // Defer first cavitation update when two-way coupled so pure-liquid pressure establishes first.
            let max_phi = self.f.phi.iter().fold(0.0f64, |a, &v| a.max(v.abs())).max(1e-12);
            let min_v = self.mesh.cell_volume.iter().fold(f64::INFINITY, |a, &v| a.min(v)).max(1e-12);
            self.update_cavitation((min_v / max_phi).clamp(1e-5, 0.05));
        }
        let FlowSolver { mesh, set, bc, f, aux, p_solver, a_solver, cav_state, scratch, .. } = &mut *self;
        let mut res = Residuals::default();
        update_bcs(mesh, set, bc, f, aux);
        let gu = velocity_gradients(mesh, set, f, aux);
        if set.turbulent() {
            wall_functions(mesh, set, bc, f, aux);
        }
        momentum_system(mesh, set, f, aux, &gu, None, cav_state, scratch);
        {
            let fields: Vec<&[f64]> = (0..mesh.dim).map(|c| f.u[c].as_slice()).collect();
            ops::relax(mesh, set.alpha_u, &fields, &mut scratch.a_mom, &mut scratch.b_mom);
        }
        // Pressure-driven domains (no velocity inlet, distinct prescribed pressures) can start
        // far below the Bernoulli speed sqrt(2 Δp / ρ). Floor the implicit momentum diagonal with
        // a pseudo-inertia term proportional to u_bernoulli so early linear steps stay bounded
        // without changing the steady-state fixed point.
        let has_inlet = bc.iter().any(|b| matches!(b, PatchBc::Inlet { .. }));
        if !has_inlet {
            let (mut p_min, mut p_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for b in bc.iter() {
                if let PatchBc::Outlet { p } = b {
                    p_min = p_min.min(*p);
                    p_max = p_max.max(*p);
                }
            }
            if p_max > p_min {
                let u_bern = (2.0 * (p_max - p_min) / set.rho).sqrt();
                let nc = mesh.n_cells();
                for i in 0..nc {
                    let rr = if cav_state.active && cav_state.rho_r.len() == nc { cav_state.rho_r[i] } else { 1.0 };
                    let a_char = mesh.cell_volume[i] / aux.delta_max[i].max(1e-12);
                    let d_floor = 0.25 * rr * u_bern * a_char / set.alpha_u;
                    let d0 = scratch.a_mom.diag[i];
                    if d_floor > d0 {
                        let dd = d_floor - d0;
                        scratch.a_mom.diag[i] = d_floor;
                        for c in 0..mesh.dim {
                            scratch.b_mom[c][i] += dd * f.u[c][i];
                        }
                    }
                }
            }
        }
        res.u = momentum_predictor(
            mesh,
            set,
            f,
            aux,
            &scratch.a_mom,
            &scratch.b_mom,
            &mut scratch.rhs_tmp,
            a_solver.as_mut(),
        );
        let simplec = set.algorithm == Algorithm::Simplec;
        let alpha_p = if cav_state.active {
            if simplec { 0.5 } else { set.alpha_p.min(0.5) }
        } else if simplec {
            1.0
        } else {
            set.alpha_p
        };
        let ctrl = if final_pass { set.p_final_ctrl } else { set.p_ctrl };
        prepare_pressure_matrix(mesh, aux, &scratch.a_mom, cav_state, &mut scratch.p, simplec, None);
        let (pr, cont, st) = pressure_correction(
            mesh,
            set,
            bc,
            f,
            aux,
            &scratch.a_mom,
            &scratch.b_mom,
            cav_state,
            &mut scratch.p,
            false,
            simplec,
            alpha_p,
            &ctrl,
            p_solver.as_mut(),
        );
        res.p = pr;
        res.continuity = cont;
        self.last_p_stats = st;
        let rad_ok = self.update_radiation();
        let FlowSolver { mesh, set, bc, f, aux, a_solver, scratch, .. } = &mut *self;
        update_bcs(mesh, set, bc, f, aux);
        if set.turbulent() {
            let gu = velocity_gradients(mesh, set, f, aux);
            let (rk, rw) = solve_turbulence(mesh, set, bc, f, aux, &gu, None, a_solver.as_mut(), scratch);
            res.k = rk;
            res.omega = rw;
        }
        if set.energy {
            res.t = if rad_ok { solve_energy(mesh, set, f, aux, None, a_solver.as_mut(), scratch) } else { f64::NAN };
        }
        if set.passive_scalar.is_some() {
            res.scalar = solve_passive_scalar(mesh, set, f, aux, None, a_solver.as_mut(), scratch);
        }
        self.iter += 1;
        self.last = res;
        res
    }

    /// Iterates the steady equations until every normalised residual is below `tol` or `max_iter`
    /// iterations; then one final iteration closes the mass balance of every cell. `cb(iter, res)`
    /// returns false to stop. Returns (iterations, converged).
    pub fn solve_steady(
        &mut self,
        max_iter: usize,
        tol: f64,
        cb: &mut dyn FnMut(usize, &Residuals) -> bool,
    ) -> (usize, bool) {
        let mut conv = false;
        let mut it = 0;
        while it < max_iter {
            let r = self.steady_iteration(false);
            it += 1;
            if !cb(it, &r) {
                break;
            }
            if !r.max().is_finite() {
                break;
            }
            if it > 5 && r.max() < tol {
                conv = true;
                break;
            }
        }
        if self.last.max().is_finite() {
            let r = self.steady_iteration(true);
            cb(it + 1, &r);
        }
        (it, conv)
    }

    /// Iterates the energy equation alone (with the coupled radiation, if any) on the current, frozen
    /// velocity and eddy-viscosity fields until its normalised residual is below `tol`: conduction and
    /// radiation problems without flow, or the temperature of a converged flow. Returns (iterations,
    /// converged); the residual is in `last.t` (NaN if the radiation solve failed).
    pub fn solve_energy_steady(&mut self, max_iter: usize, tol: f64) -> (usize, bool) {
        if !self.set.energy {
            return (0, false);
        }
        let mut it = 0;
        while it < max_iter {
            let rad_ok = self.update_radiation();
            let FlowSolver { mesh, set, bc, f, aux, a_solver, scratch, .. } = &mut *self;
            update_bcs(mesh, set, bc, f, aux);
            let r = if rad_ok { solve_energy(mesh, set, f, aux, None, a_solver.as_mut(), scratch) } else { f64::NAN };
            it += 1;
            self.last.t = r;
            if !r.is_finite() {
                return (it, false);
            }
            if it > 2 && r < tol {
                return (it, true);
            }
        }
        (it, false)
    }

    /// Iterates the passive scalar equation alone on the current, frozen velocity and eddy-viscosity
    /// fields until its normalised residual is below `tol`. Returns `(iterations, converged)`; the
    /// final residual is stored in `last.scalar`.
    pub fn solve_passive_scalar_steady(&mut self, max_iter: usize, tol: f64) -> (usize, bool) {
        if self.set.passive_scalar.is_none() {
            return (0, false);
        }
        let mut it = 0;
        while it < max_iter {
            let FlowSolver { mesh, set, bc, f, aux, a_solver, scratch, .. } = &mut *self;
            update_bcs(mesh, set, bc, f, aux);
            let r = solve_passive_scalar(mesh, set, f, aux, None, a_solver.as_mut(), scratch);
            it += 1;
            self.last.scalar = r;
            if !r.is_finite() {
                return (it, false);
            }
            if it > 2 && r < tol {
                return (it, true);
            }
        }
        (it, false)
    }

    /// Flux-weighted (bulk) mean passive scalar value at patch `patch`.
    pub fn scalar_outlet_mean(&self, patch: usize) -> f64 {
        let bv = self.boundary_values(14);
        let ni = self.mesh.n_internal;
        let (mut s, mut q) = (0.0, 0.0);
        for f in self.mesh.patches[patch].faces() {
            s += bv[f - ni] * self.f.phi[f];
            q += self.f.phi[f];
        }
        s / if q.abs() > 1e-300 { q } else { 1e-300 }
    }

    /// Volume-weighted mean passive scalar value over the domain.
    pub fn scalar_volume_mean(&self) -> f64 {
        let (mut s, mut vtot) = (0.0, 0.0);
        for c in 0..self.mesh.n_cells() {
            let v = self.mesh.cell_volume[c];
            s += self.f.scalar[c] * v;
            vtot += v;
        }
        s / vtot.max(1e-300)
    }

    /// Solves the coupled radiation for the current temperature when it is due (every `interval`
    /// calls) and sets the energy source. False if the radiation solve failed.
    fn update_radiation(&mut self) -> bool {
        if !self.set.energy {
            return true;
        }
        let Some(rad) = self.radiation.as_mut() else { return true };
        let due = rad.last.is_none() || rad.calls.is_multiple_of(rad.interval.max(1));
        rad.calls += 1;
        if !due {
            return true;
        }
        rad.solver.bc = rad_bcs(&self.mesh, &self.bc, &self.f.t, &rad.emissivity);
        let (mesh, t) = (&self.mesh, &self.f.t);
        match rad.solver.solve(mesh, t) {
            Ok(r) => {
                self.set.heat_source = Some(HeatSource { s: r.source.clone(), dsdt: r.source_dt.clone() });
                rad.last = Some(r);
                rad.error = None;
                true
            }
            Err(e) => {
                rad.error = Some(e);
                false
            }
        }
    }

    /// Couples discrete-ordinates radiation to the energy equation (see [`Radiation`]): `emissivity`
    /// per patch (used on fixed-temperature walls), a radiation solve every `interval` steady
    /// iterations or time steps.
    pub fn enable_radiation(
        &mut self,
        quadrature: Quadrature,
        spectral: Spectral,
        sigma_s: f64,
        emissivity: Vec<f64>,
        interval: usize,
    ) -> Result<(), String> {
        if emissivity.len() != self.mesh.patches.len() {
            return Err(format!(
                "radiation: {} emissivities for {} patches",
                emissivity.len(),
                self.mesh.patches.len()
            ));
        }
        if emissivity.iter().any(|e| !(*e > 0.0 && *e <= 1.0)) {
            return Err("radiation: wall emissivity must be in (0, 1]".into());
        }
        let bcs = rad_bcs(&self.mesh, &self.bc, &self.f.t, &emissivity);
        let solver = DoSolver::new(&self.mesh, quadrature, spectral, sigma_s, bcs)?;
        self.radiation = Some(Radiation::new(solver, emissivity, interval));
        self.set.heat_source = None;
        Ok(())
    }

    /// Net radiative heat flux from the wall into the domain on boundary face `f` [W/m²] (emitted and
    /// reflected minus incident; 0 without radiation).
    pub fn wall_radiative_flux(&self, f: usize) -> f64 {
        let i = f - self.mesh.n_internal;
        self.radiation.as_ref().and_then(|r| r.last.as_ref()).and_then(|r| r.wall_flux.get(i)).map_or(0.0, |q| -q)
    }

    /// Incident radiation G per cell [W/m²] of the last radiation solve.
    pub fn incident_radiation(&self) -> Option<&[f64]> {
        self.radiation.as_ref().and_then(|r| r.last.as_ref()).map(|r| r.g.as_slice())
    }

    /// Attaches cavitation mixture transport with reference absolute pressure `p_ref` [Pa].
    /// When `cav.two_way` is `false` (default of [`MixtureCavitation::new`]), only continuity
    /// dilatation `∇·u = ṁ(1/ρ_v − 1/ρ_l)` feeds back; when `true`, mixture density `ρ_m`, mixture
    /// viscosity `μ_m`, and optional linearized cavitation compressibility are also coupled.
    pub fn enable_cavitation(&mut self, cav: super::cavitation::MixtureCavitation, p_ref: f64) {
        self.cav_state = if cav.two_way {
            let nc = self.mesh.n_cells();
            let nf = self.mesh.n_faces();
            let rho_r: Vec<f64> = cav.mixture_density().into_iter().map(|r| r / self.set.rho).collect();
            let mu_m = cav.mixture_viscosity(self.set.mu);
            CavState {
                active: true,
                barotropic: cav.barotropic,
                rho_r,
                mu_m,
                phi_r: vec![0.0; nf],
                cp_hat: vec![0.0; nc],
                s0: vec![0.0; nc],
            }
        } else {
            CavState::default()
        };
        self.cavitation = Some((cav, p_ref));
    }

    /// Attaches cavitation from [`super::cavitation::CavitationSettings`]. When `set.two_way` is
    /// `false`, leaves cavitation detached on the solver (one-way post-processing mode).
    pub fn enable_cavitation_two_way(&mut self, set: &super::cavitation::CavitationSettings) -> Result<(), String> {
        if !set.two_way {
            self.cavitation = None;
            self.cav_state = CavState::default();
            return Ok(());
        }
        let cav = super::cavitation::MixtureCavitation::from_settings(&self.mesh, set, 0.0)?;
        self.enable_cavitation(cav, set.p_ref);
        Ok(())
    }

    /// Advances the coupled cavitation vapour fraction over `dt` [s] and populates `set.continuity_dil`
    /// and (when `two_way` is enabled) mixture density/viscosity and linearized compressibility.
    fn update_cavitation(&mut self, dt: f64) {
        let Some((mut cav, p_ref)) = self.cavitation.take() else {
            self.cav_state.active = false;
            return;
        };
        if self.f.p.iter().any(|v| !v.is_finite()) || self.f.phi.iter().any(|v| !v.is_finite()) {
            self.cavitation = Some((cav, p_ref));
            return;
        }
        let ni = self.mesh.n_internal;
        let nb = self.mesh.n_boundary();
        let p_abs: Vec<f64> = self.f.p.iter().map(|v| v * self.set.rho + p_ref).collect();
        let bc: Vec<Bc> = (0..nb)
            .map(|i| if self.f.phi[ni + i] < 0.0 { Bc::Value(0.0) } else { Bc::Gradient(0.0) })
            .collect();
        if cav.step(&self.mesh, &self.f.phi, &p_abs, &bc, dt.max(1e-12)).is_ok() {
            if cav.two_way {
                let (s0, neg_dsdp) = if cav.barotropic {
                    cav.continuity_source_linearized(&p_abs)
                } else {
                    (cav.continuity_source(&p_abs), vec![0.0; self.mesh.n_cells()])
                };
                self.cav_state.active = true;
                self.cav_state.barotropic = cav.barotropic;
                self.cav_state.rho_r = cav.mixture_density().into_iter().map(|r| r / self.set.rho).collect();
                self.cav_state.mu_m = cav.mixture_viscosity(self.set.mu);
                self.cav_state.phi_r.resize(self.mesh.n_faces(), 0.0);
                self.cav_state.cp_hat = neg_dsdp.into_iter().map(|c| c * self.set.rho).collect();
                self.cav_state.s0 = s0.clone();
                self.set.continuity_dil = Some(s0);
            } else {
                self.cav_state.active = false;
                self.set.continuity_dil = Some(cav.continuity_source(&p_abs));
            }
        } else {
            self.set.continuity_dil = None;
            if cav.two_way {
                self.cav_state.cp_hat.fill(0.0);
                self.cav_state.s0.fill(0.0);
            }
        }
        self.cavitation = Some((cav, p_ref));
    }

    /// One time step `dt` [s] with PISO (PIMPLE when `n_outer` > 1).
    pub fn step(&mut self, dt: f64) -> Residuals {
        let rad_ok = self.update_radiation();
        self.update_cavitation(dt);
        let set = &self.set;
        let keep_scalar = set.passive_scalar.is_some();
        let keep_gamma =
            set.turbulent() && set.turbulence != Turbulence::ReynoldsStress && set.turb.transition == Transition::Gamma;
        let keep_r = set.turbulence == Turbulence::ReynoldsStress;
        // Ring-swap `old2` buffers to avoid per-step Vec allocations after step 2.
        let mut lv = self.old2.take().unwrap_or_else(Levels::empty);
        lv.copy_from(&self.f, keep_scalar, keep_gamma, keep_r);
        self.old2 = self.old.take();
        self.old = Some(lv);
        self.time += dt;
        let n_outer = self.set.n_outer.max(1);
        let mut res = Residuals::default();
        let mut pst = SolveStats::default();
        for outer in 0..n_outer {
            let last_outer = outer + 1 == n_outer;
            let FlowSolver { mesh, set, bc, f, aux, p_solver, a_solver, old, old2, cav_state, scratch, .. } = &mut *self;
            let ddt = Some(Ddt { dt, scheme: set.time_scheme, old: old.as_ref().unwrap(), old2: old2.as_ref() });
            update_bcs(mesh, set, bc, f, aux);
            let gu = velocity_gradients(mesh, set, f, aux);
            if set.turbulent() {
                wall_functions(mesh, set, bc, f, aux);
            }
            momentum_system(mesh, set, f, aux, &gu, ddt.as_ref(), cav_state, scratch);
            if !last_outer {
                let fields: Vec<&[f64]> = (0..mesh.dim).map(|c| f.u[c].as_slice()).collect();
                ops::relax(mesh, set.alpha_u, &fields, &mut scratch.a_mom, &mut scratch.b_mom);
            }
            let ru = momentum_predictor(
                mesh,
                set,
                f,
                aux,
                &scratch.a_mom,
                &scratch.b_mom,
                &mut scratch.rhs_tmp,
                a_solver.as_mut(),
            );
            if outer == 0 {
                res.u = ru;
            }
            // PISO correctors: at least n_corr, more (up to max_corr) until the mass imbalance of the
            // predicted fluxes is below corr_tol; large diffusion numbers ν Δt / h² need them.
            // rA, rA_f, the pressure Laplacian `a_p`, and Choi's time-step flux correction are
            // invariant across all PISO correctors and non-orthogonal loops within an outer iteration.
            prepare_pressure_matrix(mesh, aux, &scratch.a_mom, cav_state, &mut scratch.p, false, ddt.as_ref());
            let n_min = set.n_corr.max(1);
            let n_max = set.max_corr.max(n_min);
            for corr in 0..n_max {
                let ctrl = if last_outer && corr + 1 >= n_min { set.p_transient_final_ctrl } else { set.p_ctrl };
                let (pr, cont, st) = pressure_correction(
                    mesh,
                    set,
                    bc,
                    f,
                    aux,
                    &scratch.a_mom,
                    &scratch.b_mom,
                    cav_state,
                    &mut scratch.p,
                    true,
                    false,
                    1.0,
                    &ctrl,
                    p_solver.as_mut(),
                );
                if outer == 0 && corr == 0 {
                    res.p = pr;
                }
                res.continuity = cont;
                pst = st;
                if corr + 1 >= n_min && (pr < set.corr_tol || !pr.is_finite()) {
                    break;
                }
            }
            let FlowSolver { mesh, set, bc, f, aux, a_solver, old, old2, scratch, .. } = &mut *self;
            let ddt = Some(Ddt { dt, scheme: set.time_scheme, old: old.as_ref().unwrap(), old2: old2.as_ref() });
            update_bcs(mesh, set, bc, f, aux);
            if set.turbulent() {
                let gu = velocity_gradients(mesh, set, f, aux);
                let (rk, rw) = solve_turbulence(mesh, set, bc, f, aux, &gu, ddt.as_ref(), a_solver.as_mut(), scratch);
                if outer == 0 {
                    res.k = rk;
                    res.omega = rw;
                }
            }
            if set.energy {
                let rt = solve_energy(mesh, set, f, aux, ddt.as_ref(), a_solver.as_mut(), scratch);
                if outer == 0 {
                    res.t = rt;
                }
            }
            if set.passive_scalar.is_some() {
                let rs = solve_passive_scalar(mesh, set, f, aux, ddt.as_ref(), a_solver.as_mut(), scratch);
                if outer == 0 {
                    res.scalar = rs;
                }
            }
        }
        if !rad_ok && self.set.energy {
            res.t = f64::NAN;
        }
        self.last_p_stats = pst;
        self.iter += 1;
        self.last = res;
        res
    }

    // ---------------------------------------------------------------- post-processing

    /// Pressure field [Pa].
    pub fn pressure(&self) -> Vec<f64> {
        self.f.p.iter().map(|v| v * self.set.rho).collect()
    }

    fn field(&self, which: usize) -> (&[f64], &[Bc]) {
        match which {
            0..=2 => (&self.f.u[which], &self.aux.ubc[which]),
            3 => (&self.f.p, &self.aux.pbc),
            4 => (&self.f.k, &self.aux.kbc),
            5 => (&self.f.omega, &self.aux.wbc),
            7 => (&self.f.gamma, &self.aux.gbc),
            8..=13 => (&self.f.r[which - 8], &self.aux.rbc[which - 8]),
            14 => (&self.f.scalar, &self.aux.sbc),
            _ => (&self.f.t, &self.aux.tbc),
        }
    }

    /// DDES shielding function of every cell (1: RANS, 0: LES; 1 everywhere in RANS runs).
    pub fn shielding(&self) -> &[f64] {
        &self.f.fs
    }

    /// Boundary face values of a field: 0 velocity x, 1 y, 2 z, 3 kinematic pressure p/ρ, 4 k, 5 ω, 6 T,
    /// 7 intermittency γ, 8–13 Reynolds stresses xx, yy, zz, xy, xz, yz, 14 passive scalar φ.
    pub fn boundary_values(&self, which: usize) -> Vec<f64> {
        let (phi, bc) = self.field(which);
        ops::grad_and_bvals(&self.mesh, phi, bc, self.set.grad).0
    }

    /// Cell gradients of a field (`which` as in [`Self::boundary_values`]).
    pub fn gradient(&self, which: usize) -> Vec<V3> {
        let (phi, bc) = self.field(which);
        ops::grad_and_bvals(&self.mesh, phi, bc, self.set.grad).1
    }

    /// Boundary faces with fixed values of a field (see [`Self::boundary_values`]).
    pub fn boundary_fixed(&self, which: usize) -> Vec<bool> {
        self.field(which).1.iter().map(|b| b.is_fixed()).collect()
    }

    /// Values of a cell field at points `xs` from the nearest cell and its gradient (second-order
    /// reconstruction; `which` as in [`Self::boundary_values`], pressure returned in Pa).
    pub fn sample_many(&self, which: usize, xs: &[V3]) -> Vec<f64> {
        let (phi, bc) = self.field(which);
        let g = ops::grad_and_bvals(&self.mesh, phi, bc, self.set.grad).1;
        let sc = if which == 3 { self.set.rho } else { 1.0 };
        xs.iter()
            .map(|&x| {
                let c = self.mesh.nearest_cell(x);
                sc * (phi[c] + dot(g[c], sub(x, self.mesh.cell_center[c])))
            })
            .collect()
    }

    /// Value of a cell field at point `x` (see [`Self::sample_many`]).
    pub fn sample(&self, which: usize, x: V3) -> f64 {
        self.sample_many(which, &[x])[0]
    }

    /// Volume flow out of a patch [m³/s] (negative: inflow); per metre depth in 2D.
    pub fn patch_flow(&self, patch: usize) -> f64 {
        self.mesh.patches[patch].faces().map(|f| self.f.phi[f]).sum()
    }

    /// Area-weighted mean static pressure on a patch [Pa].
    pub fn patch_mean_pressure(&self, patch: usize) -> f64 {
        let bv = self.boundary_values(3);
        let ni = self.mesh.n_internal;
        let (mut s, mut a) = (0.0, 0.0);
        for f in self.mesh.patches[patch].faces() {
            s += bv[f - ni] * self.mesh.mag_sf[f];
            a += self.mesh.mag_sf[f];
        }
        self.set.rho * s / a.max(1e-300)
    }

    /// Area-weighted mean total pressure `p + 0.5 * rho * |u|^2` on a patch [Pa].
    pub fn patch_mean_total_pressure(&self, patch: usize) -> f64 {
        let bp = self.boundary_values(3);
        let bux = self.boundary_values(0);
        let buy = self.boundary_values(1);
        let buz = self.boundary_values(2);
        let ni = self.mesh.n_internal;
        let (mut s, mut a) = (0.0, 0.0);
        for f in self.mesh.patches[patch].faces() {
            let i = f - ni;
            let u2 = bux[i] * bux[i] + buy[i] * buy[i] + buz[i] * buz[i];
            let p_tot = self.set.rho * (bp[i] + 0.5 * u2);
            s += p_tot * self.mesh.mag_sf[f];
            a += self.mesh.mag_sf[f];
        }
        s / a.max(1e-300)
    }

    /// Flux-weighted (bulk) mean temperature through a patch [K].
    pub fn patch_bulk_temperature(&self, patch: usize) -> f64 {
        let bv = self.boundary_values(6);
        let ni = self.mesh.n_internal;
        let (mut s, mut q) = (0.0, 0.0);
        for f in self.mesh.patches[patch].faces() {
            s += bv[f - ni] * self.f.phi[f];
            q += self.f.phi[f];
        }
        s / if q.abs() > 1e-300 { q } else { 1e-300 }
    }

    /// Wall shear stress on boundary face `f` [Pa]: force per area the fluid exerts on the wall.
    ///
    /// Consistent with the over-relaxed boundary diffusion flux of [`ops::add_transport`]:
    /// `τ_w = ρ (ν + ν_t,w) P_t((u_P − u_w)/d_n − ((∇u)_P · T_f)/|S_f|)`, where
    /// `T_f = S_f − (|S_f|/d_n) d` is the purely tangential non-orthogonal vector and `P_t`
    /// projects onto the wall tangent plane.
    pub fn wall_shear(&self, f: usize) -> V3 {
        let ni = self.mesh.n_internal;
        let i = f - ni;
        let p = self.mesh.owner[f];
        let nu = self.set.nu() + self.f.nut_wall[i];
        let n = self.mesh.normal(f);
        let uw = [0, 1, 2].map(|c| self.aux.ubc[c][i].value(self.f.u[c][p], 0.0));
        let du = sub([self.f.u[0][p], self.f.u[1][p], self.f.u[2][p]], uw);
        let dn = self.mesh.wall_normal_distance(f);
        let tv = self.mesh.tvec[f];
        let mut grad_n = scale(du, 1.0 / dn);
        if dot(tv, tv) > 0.0 {
            let area = self.mesh.mag_sf[f].max(1e-300);
            let mut gu_tv = [0.0; 3];
            for c in 0..self.mesh.dim {
                let uc = &self.f.u[c];
                let mut g = [0.0; 3];
                for pos in self.aux.cell_face_ptr[p]..self.aux.cell_face_ptr[p + 1] {
                    let enc = self.aux.cell_face_enc[pos];
                    let fi = (enc >> 1) as usize;
                    let is_nei = (enc & 1) != 0;
                    if fi < ni {
                        let dphi = uc[self.mesh.neighbour[fi]] - uc[self.mesh.owner[fi]];
                        let coeff = if is_nei { self.mesh.lsq_nei[fi] } else { self.mesh.lsq_own[fi] };
                        g = add(g, scale(coeff, dphi));
                    } else {
                        let bv = self.aux.ubc[c][fi - ni].value(uc[p], self.mesh.wall_normal_distance(fi));
                        g = add(g, scale(self.mesh.lsq_own[fi], bv - uc[p]));
                    }
                }
                if self.mesh.dim == 2 {
                    g[2] = 0.0;
                }
                gu_tv[c] = dot(g, tv) / area;
            }
            grad_n = sub(grad_n, gu_tv);
        }
        let grad_t = sub(grad_n, scale(n, dot(grad_n, n)));
        scale(grad_t, self.set.rho * nu)
    }

    /// Heat flux from the wall into the fluid on boundary face `f` [W/m²].
    pub fn wall_heat_flux(&self, f: usize) -> f64 {
        let ni = self.mesh.n_internal;
        let i = f - ni;
        let p = self.mesh.owner[f];
        let gam = if self.aux.wall_faces_of[p].contains(&f) {
            wall_thermal_diff(&self.mesh, &self.set, &self.f, f)
        } else {
            self.set.nu() / self.set.pr() + self.f.nut_wall[i] / self.set.prt
        };
        let rc = self.set.rho * self.set.cp;
        match self.aux.tbc[i] {
            Bc::Value(tw) => rc * gam * self.mesh.dcoef[f] * (tw - self.f.t[p]) / self.mesh.mag_sf[f],
            Bc::Gradient(g) => rc * gam * g,
        }
    }

    /// Dimensionless wall distance of the owner cell of wall face `f` (from the friction velocity).
    pub fn y_plus(&self, f: usize) -> f64 {
        let tau = norm(self.wall_shear(f)) / self.set.rho;
        tau.sqrt() * self.mesh.wall_normal_distance(f) / self.set.nu()
    }

    /// Net volume flux imbalance out of every cell minus cavitation dilatation source [m³/s].
    pub fn cell_continuity(&self) -> Vec<f64> {
        let m = &self.mesh;
        let mut d = vec![0.0; m.n_cells()];
        for f in 0..m.n_faces() {
            d[m.owner[f]] += self.f.phi[f];
            if f < m.n_internal {
                d[m.neighbour[f]] -= self.f.phi[f];
            }
        }
        if let Some(dil) = self.set.continuity_dil.as_deref() {
            for c in 0..d.len().min(dil.len()) {
                d[c] -= dil[c] * m.cell_volume[c];
            }
        }
        d
    }

    /// Largest cell mass imbalance relative to the cell throughput: max |Σ F| / (½ Σ |F|).
    pub fn max_mass_imbalance(&self) -> f64 {
        let m = &self.mesh;
        let mut thr = vec![0.0; m.n_cells()];
        for f in 0..m.n_faces() {
            thr[m.owner[f]] += 0.5 * self.f.phi[f].abs();
            if f < m.n_internal {
                thr[m.neighbour[f]] += 0.5 * self.f.phi[f].abs();
            }
        }
        let tmax = thr.iter().copied().fold(0.0, f64::max).max(1e-300);
        self.cell_continuity().iter().zip(&thr).map(|(d, t)| d.abs() / t.max(1e-12 * tmax)).fold(0.0, f64::max)
    }

    /// Speed |u| per cell [m/s].
    pub fn speed(&self) -> Vec<f64> {
        (0..self.mesh.n_cells()).map(|i| norm([self.f.u[0][i], self.f.u[1][i], self.f.u[2][i]])).collect()
    }

    /// Out-of-plane 2D vorticity `ω_z = ∂u_y/∂x − ∂u_x/∂y` per cell [1/s].
    pub fn vorticity_z(&self) -> Vec<f64> {
        let gu = self.gradient(0);
        let gv = self.gradient(1);
        (0..self.mesh.n_cells()).map(|i| gv[i][0] - gu[i][1]).collect()
    }

    /// Local fluid density `ρ` per cell [kg/m³].
    ///
    /// Returns the mixture density `ρ_m = (1 − α_v) ρ_l + α_v ρ_v` when two-way cavitation is
    /// active, the Boussinesq density `ρ_0 (1 − β (T − T_ref))` (floored at `0.1 ρ_0`) when thermal
    /// buoyancy is enabled, and constant `ρ_0` otherwise.
    pub fn cell_density(&self) -> Vec<f64> {
        let nc = self.mesh.n_cells();
        if self.cav_state.active
            && let Some((ref cav, _)) = self.cavitation
        {
            cav.mixture_density()
        } else if self.set.energy
            && let Some(bq) = self.set.boussinesq
        {
            (0..nc)
                .map(|i| self.set.rho * (1.0 - bq.beta * (self.f.t[i] - bq.t_ref)).max(0.1))
                .collect()
        } else {
            vec![self.set.rho; nc]
        }
    }

    /// Diagnostic local Mach number `Ma = |u| / c` per cell [-].
    ///
    /// Uses ideal-gas speed of sound `c = sqrt(γ R T)` (`γ = 1.4`, `R = 287.058 J/(kg·K)`,
    /// `T = T_cell` when energy is enabled or `293.15 K` otherwise) for gas-like densities
    /// (`ρ ≤ 100 kg/m³`), and liquid acoustic speed `c = sqrt(K / ρ)` (`K = 2.15 GPa`) for
    /// liquid-like densities (`ρ > 100 kg/m³`).
    pub fn cell_mach(&self) -> Vec<f64> {
        let nc = self.mesh.n_cells();
        let rho = self.cell_density();
        let is_liquid = self.set.rho > 100.0;
        const GAMMA_R_AIR: f64 = 1.4 * 287.058;
        const BULK_MOD_LIQ: f64 = 2.15e9;
        (0..nc)
            .map(|i| {
                let speed = norm([self.f.u[0][i], self.f.u[1][i], self.f.u[2][i]]);
                let c = if is_liquid {
                    (BULK_MOD_LIQ / rho[i].max(1e-9)).sqrt()
                } else {
                    let temp = if self.set.energy && self.f.t[i] > 1.0 { self.f.t[i] } else { 293.15 };
                    (GAMMA_R_AIR * temp).sqrt()
                };
                speed / c.max(1e-9)
            })
            .collect()
    }

    /// Cell-centred dimensionless wall distance `y⁺ = y_wall u_τ / ν` [-] on wall-adjacent cells
    /// (zero on interior cells not touching any patch in `wall_patches`).
    pub fn cell_y_plus(&self, wall_patches: &[usize]) -> Vec<f64> {
        let mut yp = vec![0.0; self.mesh.n_cells()];
        for &w in wall_patches {
            for f in self.mesh.patches[w].faces() {
                let p = self.mesh.owner[f];
                let v = self.y_plus(f);
                if v > yp[p] {
                    yp[p] = v;
                }
            }
        }
        yp
    }

    /// Summary `(y⁺ min, area-weighted y⁺ mean, y⁺ max)` [-] across all faces of `wall_patches`.
    /// Returns `(0.0, 0.0, 0.0)` when `wall_patches` has no faces.
    pub fn wall_y_plus_stats(&self, wall_patches: &[usize]) -> (f64, f64, f64) {
        let mut y_min = f64::INFINITY;
        let mut y_max = 0.0_f64;
        let mut num = 0.0_f64;
        let mut area = 0.0_f64;
        for &w in wall_patches {
            for f in self.mesh.patches[w].faces() {
                let v = self.y_plus(f);
                if v.is_finite() {
                    let a = self.mesh.mag_sf[f];
                    y_min = y_min.min(v);
                    y_max = y_max.max(v);
                    num += v * a;
                    area += a;
                }
            }
        }
        if area > 0.0 {
            (y_min, num / area, y_max)
        } else {
            (0.0, 0.0, 0.0)
        }
    }
}

// ------------------------------------------------------------------------------------------------
// building blocks
// ------------------------------------------------------------------------------------------------

pub(super) struct Ddt<'a> {
    pub(super) dt: f64,
    pub(super) scheme: TimeScheme,
    pub(super) old: &'a Levels,
    pub(super) old2: Option<&'a Levels>,
}

/// Unit wall-normal direction ∇y/|∇y| of every cell from the wall distance y (zero without walls).
fn wall_normals(mesh: &Mesh, bc: &[PatchBc], face_patch: &[usize], y: &[f64]) -> Vec<V3> {
    let nc = mesh.n_cells();
    if y.iter().any(|v| !v.is_finite()) {
        return vec![[0.0; 3]; nc];
    }
    let ni = mesh.n_internal;
    let bv: Vec<f64> =
        (0..mesh.n_boundary()).map(|i| if is_wall(&bc[face_patch[i]]) { 0.0 } else { y[mesh.owner[ni + i]] }).collect();
    ops::gradient(mesh, y, &bv, GradScheme::LeastSquares)
        .into_iter()
        .map(|g| {
            let m = norm(g);
            if m > 1e-300 { scale(g, 1.0 / m) } else { [0.0; 3] }
        })
        .collect()
}

/// Effective thermal diffusivity on a wall boundary face [m²/s]: Kader (1981) universal all-y⁺
/// profile for `WallTreatment::Automatic` turbulence, exact laminar `ν / Pr` for `LowRe` / laminar.
#[inline]
fn wall_thermal_diff(mesh: &Mesh, set: &Settings, f: &Fields, fi: usize) -> f64 {
    let nu = set.nu();
    let pr = set.pr();
    if set.turbulent() && set.wall == WallTreatment::Automatic {
        let p = mesh.owner[fi];
        let y = mesh.wall_normal_distance(fi);
        let yp = sst::cmu25() * f.k[p].max(0.0).sqrt() * y / nu;
        sst::wall_alpha_eff(yp, nu, pr)
    } else {
        nu / pr + f.nut_wall[fi - mesh.n_internal] / set.prt
    }
}

/// Outward normal gradient `∂p̂/∂n = f_net · n` [m/s²] consistent with body force and Boussinesq
/// buoyancy in the momentum equation (matching `Bc::Gradient`: `p̂_b = p̂_P + g d_n`).
#[inline]
fn p_wall_grad(set: &Settings, f: &Fields, p: usize, n: V3) -> f64 {
    let f_net = if set.energy
        && let Some(bq) = set.boussinesq
    {
        let fb = -bq.beta * (f.t[p] - bq.t_ref);
        [0, 1, 2].map(|c| set.body_force[c] + fb * bq.g[c])
    } else {
        set.body_force
    };
    dot(f_net, n)
}

fn update_bcs(mesh: &Mesh, set: &Settings, bc: &[PatchBc], f: &Fields, aux: &mut Aux) {
    let ni = mesh.n_internal;
    // Lowest prescribed outlet kinematic pressure; bounds dynamic-head subtraction on pressure-driven
    // inflow so a transient flux overshoot cannot invert the driving pressure gradient.
    let p_outlet_floor = bc
        .iter()
        .filter_map(|b| match b {
            PatchBc::Outlet { p } => Some(*p / set.rho),
            _ => None,
        })
        .fold(f64::INFINITY, f64::min);
    // symmetry planes on skewed boundary cells: the velocity is first extrapolated tangentially to the
    // face (u_P + ∇u_P · r_t), then its normal component removed (gradient of the previous iterate)
    let gsym: Option<Vec<Vec<V3>>> = (mesh.skewed_boundary && bc.iter().any(|b| matches!(b, PatchBc::Symmetry)))
        .then(|| (0..mesh.dim).map(|c| ops::grad_and_bvals(mesh, &f.u[c], &aux.ubc[c], set.grad).1).collect());
    for (pi, patch) in mesh.patches.iter().enumerate() {
        for fi in patch.faces() {
            let i = fi - ni;
            let p = mesh.owner[fi];
            match &bc[pi] {
                PatchBc::Inlet { u, k, omega, t } => {
                    let j = fi - patch.start;
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Value(u[j][c]);
                    }
                    aux.pbc[i] = Bc::Gradient(p_wall_grad(set, f, p, mesh.normal(fi)));
                    aux.kbc[i] = Bc::Value(*k);
                    aux.wbc[i] = Bc::Value(*omega);
                    aux.tbc[i] = Bc::Value(*t);
                    aux.gbc[i] = Bc::Value(1.0);
                    for n in 0..6 {
                        aux.rbc[n][i] = Bc::Value(if n < 3 { 2.0 / 3.0 * *k } else { 0.0 });
                    }
                    aux.sbc[i] = Bc::Value(set.passive_scalar.map_or(0.0, |ps| ps.inlet_value));
                }
                PatchBc::Outlet { p: pv } => {
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Gradient(0.0);
                    }
                    // On pressure-driven inflow (phi < 0), apply an under-relaxed totalPressure BC
                    // p_b = p_0 / rho - 0.5 * u_n^2 bounded below by p_outlet_floor so transient flux
                    // overshoots cannot trigger period-2 reversal oscillations. Standard outflow
                    // (phi >= 0) keeps exact static pressure pv / rho.
                    let p_static = pv / set.rho;
                    aux.pbc[i] = if f.phi[fi] < 0.0 && mesh.mag_sf[fi] > 0.0 {
                        let u_in = -f.phi[fi] / mesh.mag_sf[fi];
                        let p_dyn = (0.5 * u_in * u_in).min((p_static - p_outlet_floor).max(0.0));
                        let tgt = p_static - p_dyn;
                        match aux.pbc[i] {
                            Bc::Value(prev) => Bc::Value(prev + 0.3 * (tgt - prev)),
                            Bc::Gradient(_) => Bc::Value(p_static),
                        }
                    } else {
                        Bc::Value(p_static)
                    };
                    aux.kbc[i] = Bc::Gradient(0.0);
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.tbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
                    for n in 0..6 {
                        aux.rbc[n][i] = Bc::Gradient(0.0);
                    }
                    aux.sbc[i] = Bc::Gradient(0.0);
                }
                PatchBc::Wall { u, thermal } => {
                    // Only the tangential part of the wall velocity is imposed: a wall passes no fluid, so the
                    // component along the face normal (end faces of a moving plate) would be a mass source.
                    let n = mesh.normal(fi);
                    let un = dot(*u, n);
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Value(u[c] - un * n[c]);
                    }
                    aux.pbc[i] = Bc::Gradient(p_wall_grad(set, f, p, mesh.normal(fi)));
                    aux.kbc[i] = if set.wall == WallTreatment::LowRe { Bc::Value(0.0) } else { Bc::Gradient(0.0) };
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
                    for n in 0..6 {
                        aux.rbc[n][i] =
                            if set.wall == WallTreatment::LowRe { Bc::Value(0.0) } else { Bc::Gradient(0.0) };
                    }
                    aux.sbc[i] = Bc::Gradient(0.0);
                    aux.tbc[i] = match thermal {
                        Thermal::Temperature(tw) => Bc::Value(*tw),
                        Thermal::HeatFlux(q) => {
                            let gam = wall_thermal_diff(mesh, set, f, fi);
                            Bc::Gradient(q / (set.rho * set.cp * gam))
                        }
                        Thermal::Adiabatic => Bc::Gradient(0.0),
                    };
                }
                PatchBc::Symmetry => {
                    let n = mesh.normal(fi);
                    let mut up = [f.u[0][p], f.u[1][p], f.u[2][p]];
                    if let Some(g) = &gsym {
                        let r = mesh.r_own[fi];
                        let rt = sub(r, scale(n, dot(r, n)));
                        for c in 0..mesh.dim {
                            up[c] += dot(g[c][p], rt);
                        }
                    }
                    let ub = sub(up, scale(n, dot(up, n)));
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Value(ub[c]);
                    }
                    aux.pbc[i] = Bc::Gradient(p_wall_grad(set, f, p, n));
                    aux.kbc[i] = Bc::Gradient(0.0);
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.tbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
                    aux.sbc[i] = Bc::Gradient(0.0);
                    // shear stresses with one index normal to an axis-aligned symmetry plane vanish
                    let ax = [n[0].abs() > 0.99, n[1].abs() > 0.99, n[2].abs() > 0.99];
                    for (m, &(a, b)) in turb::RIJ.iter().enumerate() {
                        aux.rbc[m][i] = if a != b && (ax[a] || ax[b]) { Bc::Value(0.0) } else { Bc::Gradient(0.0) };
                    }
                }
            }
        }
    }
}

/// Fixed boundary fluxes (inlet, wall, symmetry); outlet fluxes come from the pressure equation.
fn set_boundary_fluxes(mesh: &Mesh, bc: &[PatchBc], aux: &Aux, phi: &mut [f64]) {
    let ni = mesh.n_internal;
    for (pi, patch) in mesh.patches.iter().enumerate() {
        match &bc[pi] {
            PatchBc::Outlet { .. } => {}
            PatchBc::Symmetry => {
                for fi in patch.faces() {
                    phi[fi] = 0.0;
                }
            }
            _ => {
                for fi in patch.faces() {
                    let i = fi - ni;
                    let ub = [0, 1, 2].map(|c| if let Bc::Value(v) = aux.ubc[c][i] { v } else { 0.0 });
                    phi[fi] = dot(ub, mesh.sf[fi]);
                }
            }
        }
    }
}

fn velocity_gradients(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux) -> [Vec<V3>; 3] {
    let g = |c: usize| {
        if c < mesh.dim {
            ops::grad_and_bvals(mesh, &f.u[c], &aux.ubc[c], set.grad).1
        } else {
            vec![[0.0; 3]; mesh.n_cells()]
        }
    };
    [g(0), g(1), g(2)]
}

/// Effective momentum diffusivity ν + ν_t on every face [m²/s] into a reusable buffer.
fn momentum_gamma_into(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux, g: &mut [f64]) {
    let nu = set.nu();
    let ni = mesh.n_internal;
    if set.turbulent() {
        if ni >= PAR_CELL_MIN {
            let chunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
            g[..ni].par_chunks_mut(chunk).enumerate().for_each(|(ci, gc)| {
                let base = ci * chunk;
                for (k, gv) in gc.iter_mut().enumerate() {
                    let fi = base + k;
                    let w = mesh.weight[fi];
                    *gv = nu + w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]];
                }
            });
        } else {
            for fi in 0..ni {
                let w = mesh.weight[fi];
                g[fi] = nu + w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]];
            }
        }
        for i in 0..mesh.n_boundary() {
            let fi = ni + i;
            g[fi] = if aux.wall_faces_of[mesh.owner[fi]].contains(&fi) {
                nu + f.nut_wall[i]
            } else {
                nu + f.nut[mesh.owner[fi]]
            };
        }
    } else {
        g.fill(nu);
    }
}

fn momentum_system(
    mesh: &Mesh,
    set: &Settings,
    f: &Fields,
    aux: &Aux,
    gu: &[Vec<V3>; 3],
    ddt: Option<&Ddt>,
    cav: &mut CavState,
    scratch: &mut SolverScratch,
) {
    let dim = mesh.dim;
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let two_way_cav = cav.active && cav.rho_r.len() == nc && cav.mu_m.len() == nc;
    if two_way_cav {
        // Harmonic face viscosity μ_f / ρ_l (+ eddy viscosity if turbulent) and upwind mass-ratio flux.
        let inv_rho_l = 1.0 / set.rho;
        for fi in 0..ni {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            let mu_f = 1.0 / (w / cav.mu_m[p].max(1e-30) + (1.0 - w) / cav.mu_m[n].max(1e-30));
            let rho_r_f = w * cav.rho_r[p] + (1.0 - w) * cav.rho_r[n];
            let nut_f = if set.turbulent() { w * f.nut[p] + (1.0 - w) * f.nut[n] } else { 0.0 };
            // Favre-averaged turbulent viscosity μ_t / ρ_l = (ρ_m / ρ_l) ν_t prevents excessive
            // eddy viscosity inside low-density vapour cavities.
            scratch.gamma[fi] = mu_f * inv_rho_l + rho_r_f * nut_f;
            let rr = if f.phi[fi] >= 0.0 { cav.rho_r[p] } else { cav.rho_r[n] };
            cav.phi_r[fi] = rr * f.phi[fi];
        }
        for i in 0..mesh.n_boundary() {
            let fi = ni + i;
            let p = mesh.owner[fi];
            let nut_b = if set.turbulent() {
                if aux.wall_faces_of[p].contains(&fi) { f.nut_wall[i] } else { f.nut[p] }
            } else {
                0.0
            };
            scratch.gamma[fi] = cav.mu_m[p] * inv_rho_l + cav.rho_r[p] * nut_b;
            let rr = if f.phi[fi] < 0.0 { 1.0 } else { cav.rho_r[p] };
            cav.phi_r[fi] = rr * f.phi[fi];
        }
    } else {
        momentum_gamma_into(mesh, set, f, aux, &mut scratch.gamma);
    }
    scratch.a_mom.clear();
    for bc in &mut scratch.b_mom {
        bc.fill(0.0);
    }
    let a = &mut scratch.a_mom;
    let b = &mut scratch.b_mom;
    let gamma = &scratch.gamma;
    {
        let fields: Vec<&[f64]> = (0..dim).map(|c| f.u[c].as_slice()).collect();
        let grads: Vec<&[V3]> = (0..dim).map(|c| gu[c].as_slice()).collect();
        let bcs: Vec<&[Bc]> = (0..dim).map(|c| aux.ubc[c].as_slice()).collect();
        let flux_ref = if two_way_cav { cav.phi_r.as_slice() } else { f.phi.as_slice() };
        let t = Transport {
            flux: Some(flux_ref),
            gamma: Some(gamma),
            scheme: set.scheme,
            bounded: ddt.is_none() || two_way_cav,
            nonorth: true,
        };
        ops::assemble_transport(mesh, &t, &fields, &grads, &bcs, a, b);
        if let Some(d) = ddt {
            if two_way_cav {
                // Non-conservative density-scaled time derivative ρ_r (∂u/∂t).
                let inv_dt = 1.0 / d.dt;
                for i in 0..nc {
                    let c_dt = cav.rho_r[i] * mesh.cell_volume[i] * inv_dt;
                    a.diag[i] += c_dt;
                    for c in 0..dim {
                        b[c][i] += c_dt * d.old.u[c][i];
                    }
                }
            } else {
                let old: Vec<&[f64]> = (0..dim).map(|c| d.old.u[c].as_slice()).collect();
                let o2: Option<Vec<&[f64]>> = d.old2.map(|o| (0..dim).map(|c| o.u[c].as_slice()).collect());
                ops::add_ddt(mesh, d.dt, d.scheme, &old, o2.as_deref(), a, b);
            }
        }
    }
    // body force and buoyancy
    let bq = if set.energy { set.boussinesq } else { None };
    let has_bf = set.body_force[0] != 0.0 || set.body_force[1] != 0.0 || set.body_force[2] != 0.0 || bq.is_some();
    if has_bf {
        if nc >= PAR_CELL_MIN {
            let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
            for c in 0..dim {
                let bf_c = set.body_force[c];
                b[c].par_chunks_mut(chunk).enumerate().for_each(|(ci, bc)| {
                    let base = ci * chunk;
                    for (k, bi) in bc.iter_mut().enumerate() {
                        let i = base + k;
                        let v = mesh.cell_volume[i];
                        *bi += bf_c * v;
                        if let Some(bq) = bq {
                            let fb = -bq.beta * (f.t[i] - bq.t_ref);
                            *bi += fb * bq.g[c] * v;
                        }
                    }
                });
            }
        } else {
            for i in 0..nc {
                let v = mesh.cell_volume[i];
                for c in 0..dim {
                    b[c][i] += set.body_force[c] * v;
                }
                if let Some(bq) = bq {
                    let fb = -bq.beta * (f.t[i] - bq.t_ref);
                    for c in 0..dim {
                        b[c][i] += fb * bq.g[c] * v;
                    }
                }
            }
        }
    }
    // explicit part ∇·(ν_eff (∇u)ᵀ) of the stress for a variable eddy or mixture viscosity
    if set.turbulent() || two_way_cav {
        for fi in 0..mesh.n_faces() {
            let p = mesh.owner[fi];
            let s = mesh.sf[fi];
            let gf: [V3; 3] = if fi < ni {
                let n = mesh.neighbour[fi];
                let w = mesh.weight[fi];
                [0, 1, 2].map(|j| add(scale(gu[j][p], w), scale(gu[j][n], 1.0 - w)))
            } else {
                [gu[0][p], gu[1][p], gu[2][p]]
            };
            for c in 0..dim {
                // ((∇u)ᵀ · S)_c = Σ_j ∂u_j/∂x_c S_j
                let q = gamma[fi] * (gf[0][c] * s[0] + gf[1][c] * s[1] + gf[2][c] * s[2]);
                b[c][p] += q;
                if fi < ni {
                    b[c][mesh.neighbour[fi]] -= q;
                }
            }
        }
    }
    // Reynolds-stress model: −∇·R replaces the eddy-viscosity stress (kept implicitly for stability)
    if set.turbulence == Turbulence::ReynoldsStress {
        turb::rsm_momentum(mesh, f, aux, &aux.sym_face, gu, b);
    }
    // GEKO corner secondary flow (QCR2000, Spalart 2000): explicit ∇·τ^NL stress divergence
    if set.turbulence == Turbulence::Geko && set.turb.geko.c_corner > 0.0 {
        turb::geko_qcr_momentum(mesh, f, aux, &aux.sym_face, gu, set.turb.geko.c_corner, b);
    }
}

/// Dispatches to the turbulence model: the baseline SST keeps its own solver (unchanged results), the
/// other models and the SST options (transition, DDES shielding) go to [`turb`].
fn solve_turbulence(
    mesh: &Mesh,
    set: &Settings,
    bc: &[PatchBc],
    f: &mut Fields,
    aux: &Aux,
    gu: &[Vec<V3>; 3],
    ddt: Option<&Ddt>,
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) -> (f64, f64) {
    let bq = if set.energy { set.boussinesq } else { None };
    match set.turbulence {
        Turbulence::Laminar => (0.0, 0.0),
        Turbulence::KOmegaSst
            if set.turb.transition == Transition::None && (set.turb.hybrid == Hybrid::Rans || ddt.is_none()) =>
        {
            solve_sst(mesh, set, bc, f, aux, gu, ddt, solver, scratch)
        }
        Turbulence::ReynoldsStress => {
            if let Some(bq) = bq {
                let k_old = f.k.clone();
                let w_old = f.omega.clone();
                let nut_old = f.nut.clone();
                let r_old = f.r.clone();
                let res = turb::solve_rsm(
                    mesh,
                    set,
                    f,
                    aux,
                    gu,
                    ddt,
                    solver,
                    &mut scratch.a_s,
                    &mut scratch.b_s,
                    &mut scratch.gamma,
                    &mut scratch.turb,
                );
                apply_buoyancy_defect_rsm(
                    mesh,
                    set,
                    bq,
                    f,
                    aux,
                    gu,
                    ddt,
                    &k_old,
                    &w_old,
                    &nut_old,
                    &r_old,
                    solver,
                    scratch,
                );
                res
            } else {
                turb::solve_rsm(
                    mesh,
                    set,
                    f,
                    aux,
                    gu,
                    ddt,
                    solver,
                    &mut scratch.a_s,
                    &mut scratch.b_s,
                    &mut scratch.gamma,
                    &mut scratch.turb,
                )
            }
        }
        _ => {
            if let Some(bq) = bq {
                let k_old = f.k.clone();
                let w_old = f.omega.clone();
                let nut_old = f.nut.clone();
                let res = turb::solve_two_eq(
                    mesh,
                    set,
                    f,
                    aux,
                    gu,
                    ddt,
                    solver,
                    &mut scratch.a_s,
                    &mut scratch.b_s,
                    &mut scratch.gamma,
                    &mut scratch.turb,
                );
                apply_buoyancy_defect_two_eq(
                    mesh,
                    set,
                    bq,
                    f,
                    aux,
                    gu,
                    ddt,
                    &k_old,
                    &w_old,
                    &nut_old,
                    solver,
                    scratch,
                );
                res
            } else {
                turb::solve_two_eq(
                    mesh,
                    set,
                    f,
                    aux,
                    gu,
                    ddt,
                    solver,
                    &mut scratch.a_s,
                    &mut scratch.b_s,
                    &mut scratch.gamma,
                    &mut scratch.turb,
                )
            }
        }
    }
}

fn momentum_predictor(
    mesh: &Mesh,
    set: &Settings,
    f: &mut Fields,
    aux: &Aux,
    a: &LduMatrix,
    b: &[Vec<f64>],
    rhs: &mut [f64],
    solver: &mut dyn LinearSolver,
) -> f64 {
    let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p);
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let l = &mesh.owner[..ni];
    let u = &mesh.neighbour[..];
    let (mut num, mut den) = (0.0, 1e-300);
    for c in 0..mesh.dim {
        if nc >= PAR_CELL_MIN {
            let bc = &b[c];
            let vol = &mesh.cell_volume;
            let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
            rhs.par_chunks_mut(chunk).enumerate().for_each(|(ci, rc)| {
                let base = ci * chunk;
                for (k, r) in rc.iter_mut().enumerate() {
                    let i = base + k;
                    *r = bc[i] - gp[i][c] * vol[i];
                }
            });
        } else {
            for i in 0..nc {
                rhs[i] = b[c][i] - gp[i][c] * mesh.cell_volume[i];
            }
        }
        let (r, n) = residual_parts(a, l, u, rhs, &f.u[c]);
        num += r;
        den += n;
        solver.solve(a, l, u, rhs, &mut f.u[c], &set.u_ctrl);
    }
    num / den
}

/// Precomputes the momentum-matrix-dependent quantities that are invariant across all PISO
/// correctors and non-orthogonal pressure loops within one outer iteration: `rau`, `ra`, `ra_f`,
/// the pressure Laplacian `a_p` (with reference-cell pinning when closed), and Choi's (1999)
/// transient flux correction.
fn prepare_pressure_matrix(
    mesh: &Mesh,
    aux: &Aux,
    a: &LduMatrix,
    cav: &CavState,
    ps: &mut PressureScratch,
    simplec: bool,
    ddt: Option<&Ddt>,
) {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nb = mesh.n_boundary();
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);

    if nc >= PAR_CELL_MIN {
        let vol = &mesh.cell_volume;
        let diag = &a.diag;
        ps.rau.par_chunks_mut(chunk).enumerate().for_each(|(ci, rc)| {
            let base = ci * chunk;
            for (k, v) in rc.iter_mut().enumerate() {
                let i = base + k;
                *v = vol[i] / diag[i];
            }
        });
    } else {
        for i in 0..nc {
            ps.rau[i] = mesh.cell_volume[i] / a.diag[i];
        }
    }
    ps.ra.copy_from_slice(&ps.rau);
    if simplec {
        let offs = a.offdiag_sum(l, uaddr);
        if nc >= PAR_CELL_MIN {
            let vol = &mesh.cell_volume;
            let diag = &a.diag;
            ps.ra.par_chunks_mut(chunk).enumerate().for_each(|(ci, rc)| {
                let base = ci * chunk;
                for (k, v) in rc.iter_mut().enumerate() {
                    let i = base + k;
                    let den = diag[i] + offs[i];
                    if den > 0.05 * diag[i] {
                        *v = vol[i] / den;
                    }
                }
            });
        } else {
            for i in 0..nc {
                let den = a.diag[i] + offs[i];
                if den > 0.05 * a.diag[i] {
                    ps.ra[i] = mesh.cell_volume[i] / den;
                }
            }
        }
    }
    // face reciprocal coefficients
    let fchunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
    if ni >= PAR_CELL_MIN {
        let ra = &ps.ra;
        ps.ra_f[..ni].par_chunks_mut(fchunk).enumerate().for_each(|(ci, rc)| {
            let base = ci * fchunk;
            for (k, rv) in rc.iter_mut().enumerate() {
                let fi = base + k;
                let w = mesh.weight[fi];
                *rv = w * ra[mesh.owner[fi]] + (1.0 - w) * ra[mesh.neighbour[fi]];
            }
        });
    } else {
        for fi in 0..ni {
            let w = mesh.weight[fi];
            ps.ra_f[fi] = w * ps.ra[mesh.owner[fi]] + (1.0 - w) * ps.ra[mesh.neighbour[fi]];
        }
    }
    for i in 0..nb {
        ps.ra_f[ni + i] = ps.ra[mesh.owner[ni + i]];
    }
    if let Some(d) = ddt {
        // time-step correction of Choi (1999): (rA)_f /Δt · (F^old − u^old_f · S)
        let corr = |lv: &Levels, fi: usize| {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            let uf = [0, 1, 2].map(|c| w * lv.u[c][p] + (1.0 - w) * lv.u[c][n]);
            lv.phi[fi] - dot(uf, mesh.sf[fi])
        };
        let inv_dt = 1.0 / d.dt;
        for fi in 0..ni {
            let c = match (d.scheme, d.old2) {
                (TimeScheme::Bdf2, Some(o2)) => 2.0 * corr(d.old, fi) - 0.5 * corr(o2, fi),
                _ => corr(d.old, fi),
            };
            ps.choi_corr[fi] = ps.ra_f[fi] * inv_dt * c;
        }
    }
    // Pressure Laplacian matrix (invariant across PISO correctors and non-orthogonal loops).
    ps.a_p.clear();
    for fi in 0..ni {
        let p = mesh.owner[fi];
        let n = mesh.neighbour[fi];
        let g = ps.ra_f[fi] * mesh.dcoef[fi];
        ps.a_p.diag[p] += g;
        ps.a_p.diag[n] += g;
        ps.a_p.upper[fi] -= g;
        ps.a_p.lower[fi] -= g;
    }
    for i in 0..nb {
        let fi = ni + i;
        let p = mesh.owner[fi];
        if let Bc::Value(_) = aux.pbc[i] {
            ps.a_p.diag[p] += ps.ra_f[fi] * mesh.dcoef[fi];
        }
    }
    if cav.active && cav.barotropic && cav.cp_hat.len() == nc {
        for c in 0..nc {
            ps.a_p.diag[c] += cav.cp_hat[c] * mesh.cell_volume[c];
        }
    }
    ps.ref_diag = if !aux.has_outlet {
        let d = ps.a_p.diag[0];
        ps.a_p.diag[0] += d;
        d
    } else {
        0.0
    };
}

/// Pressure correction: returns (initial pressure residual, continuity error, stats of the last solve).
/// Expects [`prepare_pressure_matrix`] to have populated `ps.rau`, `ps.ra`, `ps.ra_f`, `ps.a_p`,
/// `ps.ref_diag`, and (when `has_ddt`) `ps.choi_corr`.
fn pressure_correction(
    mesh: &Mesh,
    set: &Settings,
    bc: &[PatchBc],
    f: &mut Fields,
    aux: &Aux,
    a: &LduMatrix,
    b: &[Vec<f64>],
    cav: &CavState,
    ps: &mut PressureScratch,
    has_ddt: bool,
    simplec: bool,
    alpha_p: f64,
    ctrl: &SolverControl,
    solver: &mut dyn LinearSolver,
) -> (f64, f64, SolveStats) {
    let dim = mesh.dim;
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nb = mesh.n_boundary();
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);

    let gp0 = if simplec { Some(ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p).1) } else { None };
    // HbyA
    for c in 0..3 {
        if c >= dim {
            ps.hbya[c].fill(0.0);
        }
    }
    for c in 0..dim {
        a.offdiag_mul(l, uaddr, &f.u[c], &mut ps.tmp);
        if nc >= PAR_CELL_MIN {
            let bc = &b[c];
            let tmp = &ps.tmp;
            let diag = &a.diag;
            let ra = &ps.ra;
            let rau = &ps.rau;
            let gp0_ref = gp0.as_deref();
            ps.hbya[c].par_chunks_mut(chunk).enumerate().for_each(|(ci, hc)| {
                let base = ci * chunk;
                for (k, h) in hc.iter_mut().enumerate() {
                    let i = base + k;
                    let mut val = (bc[i] - tmp[i]) / diag[i];
                    if let Some(gp0) = gp0_ref {
                        val += (ra[i] - rau[i]) * gp0[i][c];
                    }
                    *h = val;
                }
            });
        } else if let Some(gp0) = gp0.as_deref() {
            for i in 0..nc {
                ps.hbya[c][i] = (b[c][i] - ps.tmp[i]) / a.diag[i] + (ps.ra[i] - ps.rau[i]) * gp0[i][c];
            }
        } else {
            for i in 0..nc {
                ps.hbya[c][i] = (b[c][i] - ps.tmp[i]) / a.diag[i];
            }
        }
    }
    let fchunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
    // phiHbyA (skewness-corrected interpolation of HbyA on skewed meshes)
    // HbyA takes the velocity values on fixed-velocity patches so that the boundary flux is the prescribed one (Jasak 1996)
    let hgrad: Vec<Vec<V3>> = if mesh.skewed {
        (0..dim).map(|c| ops::grad_and_bvals(mesh, &ps.hbya[c], &aux.ubc[c], set.grad).1).collect()
    } else {
        Vec::new()
    };
    if ni >= PAR_CELL_MIN {
        let hbya = &ps.hbya;
        ps.phi_h[..ni].par_chunks_mut(fchunk).enumerate().for_each(|(ci, pc)| {
            let base = ci * fchunk;
            for (k, ph) in pc.iter_mut().enumerate() {
                let fi = base + k;
                let p = mesh.owner[fi];
                let n = mesh.neighbour[fi];
                let w = mesh.weight[fi];
                let mut hf = [0, 1, 2].map(|c| w * hbya[c][p] + (1.0 - w) * hbya[c][n]);
                if mesh.skewed {
                    for c in 0..dim {
                        hf[c] += dot(add(scale(hgrad[c][p], w), scale(hgrad[c][n], 1.0 - w)), mesh.skew[fi]);
                    }
                }
                *ph = dot(hf, mesh.sf[fi]);
            }
        });
    } else {
        for fi in 0..ni {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            let mut hf = [0, 1, 2].map(|c| w * ps.hbya[c][p] + (1.0 - w) * ps.hbya[c][n]);
            if mesh.skewed {
                for c in 0..dim {
                    hf[c] += dot(add(scale(hgrad[c][p], w), scale(hgrad[c][n], 1.0 - w)), mesh.skew[fi]);
                }
            }
            ps.phi_h[fi] = dot(hf, mesh.sf[fi]);
        }
    }
    if has_ddt {
        for fi in 0..ni {
            ps.phi_h[fi] += ps.choi_corr[fi];
        }
    }
    set_boundary_fluxes(mesh, bc, aux, &mut ps.phi_h);
    for (pi, patch) in mesh.patches.iter().enumerate() {
        if let PatchBc::Outlet { .. } = bc[pi] {
            for fi in patch.faces() {
                let p = mesh.owner[fi];
                ps.phi_h[fi] = dot([ps.hbya[0][p], ps.hbya[1][p], ps.hbya[2][p]], mesh.sf[fi]);
            }
        }
    }
    // pressure equation with non-orthogonal correctors
    ps.p_prev.copy_from_slice(&f.p);
    let mut first_res = 0.0;
    let mut stats = SolveStats::default();
    let n_loops = if set.n_nonorth == 0 && mesh.skewed { 2 } else { set.n_nonorth + 1 };
    let ref_diag = ps.ref_diag;
    for lp in 0..n_loops {
        let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad);
        ps.rhs_p.fill(0.0);
        ps.nonorth.fill(0.0);
        for fi in 0..ni {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            let gf = add(scale(gp[p], w), scale(gp[n], 1.0 - w));
            let q = ps.ra_f[fi] * dot(gf, mesh.tvec[fi]);
            ps.nonorth[fi] = q;
            ps.rhs_p[p] += q - ps.phi_h[fi];
            ps.rhs_p[n] += -q + ps.phi_h[fi];
        }
        for i in 0..nb {
            let fi = ni + i;
            let p = mesh.owner[fi];
            ps.rhs_p[p] -= ps.phi_h[fi];
            if let Bc::Value(pb) = aux.pbc[i] {
                let g = ps.ra_f[fi] * mesh.dcoef[fi];
                let q = ps.ra_f[fi] * dot(gp[p], mesh.tvec[fi]);
                ps.nonorth[fi] = q;
                ps.rhs_p[p] += g * pb + q;
            }
        }
        if let Some(dil) = set.continuity_dil.as_deref() {
            for c in 0..nc.min(dil.len()) {
                ps.rhs_p[c] += dil[c] * mesh.cell_volume[c];
            }
        }
        if cav.active && cav.barotropic && cav.cp_hat.len() == nc {
            for c in 0..nc {
                ps.rhs_p[c] += cav.cp_hat[c] * ps.p_prev[c] * mesh.cell_volume[c];
            }
        }
        if !aux.has_outlet {
            // reference pressure in cell 0 (p̂ = initial value there)
            ps.rhs_p[0] += ref_diag * ps.p_prev[0];
        }
        if lp == 0 {
            // continuity residual: mass imbalance of the predicted fluxes over the total flux
            let (r, _) = residual_parts(&ps.a_p, l, uaddr, &ps.rhs_p, &f.p);
            let tot: f64 = ps.phi_h.iter().map(|v| v.abs()).sum::<f64>() + 1e-300;
            first_res = r / tot;
        }
        let st = solver.solve(&ps.a_p, l, uaddr, &ps.rhs_p, &mut f.p, ctrl);
        stats = st;
        if lp + 1 == n_loops {
            // conservative fluxes from the same discrete operator
            if ni >= PAR_CELL_MIN {
                let phi_h = &ps.phi_h;
                let ra_f = &ps.ra_f;
                let nonorth = &ps.nonorth;
                let pf = &f.p;
                f.phi[..ni].par_chunks_mut(fchunk).enumerate().for_each(|(ci, phic)| {
                    let base = ci * fchunk;
                    for (k, out) in phic.iter_mut().enumerate() {
                        let fi = base + k;
                        let p = mesh.owner[fi];
                        let n = mesh.neighbour[fi];
                        *out = phi_h[fi] - (ra_f[fi] * mesh.dcoef[fi] * (pf[n] - pf[p]) + nonorth[fi]);
                    }
                });
            } else {
                for fi in 0..ni {
                    let p = mesh.owner[fi];
                    let n = mesh.neighbour[fi];
                    f.phi[fi] = ps.phi_h[fi] - (ps.ra_f[fi] * mesh.dcoef[fi] * (f.p[n] - f.p[p]) + ps.nonorth[fi]);
                }
            }
            for i in 0..nb {
                let fi = ni + i;
                let p = mesh.owner[fi];
                f.phi[fi] = match aux.pbc[i] {
                    Bc::Value(pb) => ps.phi_h[fi] - (ps.ra_f[fi] * mesh.dcoef[fi] * (pb - f.p[p]) + ps.nonorth[fi]),
                    Bc::Gradient(_) => ps.phi_h[fi],
                };
            }
        }
    }
    // continuity error
    ps.div.fill(0.0);
    let mut thr = 0.0;
    for fi in 0..mesh.n_faces() {
        ps.div[mesh.owner[fi]] += f.phi[fi];
        if fi < ni {
            ps.div[mesh.neighbour[fi]] -= f.phi[fi];
        }
        thr += f.phi[fi].abs();
    }
    if let Some(dil) = set.continuity_dil.as_deref() {
        for c in 0..nc.min(dil.len()) {
            ps.div[c] -= dil[c] * mesh.cell_volume[c];
        }
    }
    let cont = ps.div.iter().map(|d| d.abs()).sum::<f64>() / thr.max(1e-300);
    // Explicit pressure relaxation and momentum corrector.
    // Standard SIMPLE/OpenFOAM ordering relaxes p before grad(p) so high-Re non-orthogonal grids
    // do not overshoot velocity; two-way pressure-driven cavitation keeps unrelaxed p_new in the
    // corrector (consistent with unrelaxed Dirichlet boundary pressures) and relaxes p afterward.
    let relax_p = |f: &mut Fields, ps: &PressureScratch| {
        if alpha_p < 1.0 {
            if nc >= PAR_CELL_MIN {
                let p_prev = &ps.p_prev;
                f.p.par_chunks_mut(chunk).enumerate().for_each(|(ci, pc)| {
                    let base = ci * chunk;
                    for (k, pv) in pc.iter_mut().enumerate() {
                        let i = base + k;
                        *pv = p_prev[i] + alpha_p * (*pv - p_prev[i]);
                    }
                });
            } else {
                for i in 0..nc {
                    f.p[i] = ps.p_prev[i] + alpha_p * (f.p[i] - ps.p_prev[i]);
                }
            }
        }
    };
    if !cav.active {
        relax_p(f, ps);
    }
    let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p);
    if nc >= PAR_CELL_MIN {
        let ra = &ps.ra;
        let hbya = &ps.hbya;
        for c in 0..dim {
            f.u[c].par_chunks_mut(chunk).enumerate().for_each(|(ci, uc)| {
                let base = ci * chunk;
                for (k, uv) in uc.iter_mut().enumerate() {
                    let i = base + k;
                    *uv = hbya[c][i] - ra[i] * gp[i][c];
                }
            });
        }
    } else {
        for c in 0..dim {
            for i in 0..nc {
                f.u[c][i] = ps.hbya[c][i] - ps.ra[i] * gp[i][c];
            }
        }
    }
    if cav.active {
        relax_p(f, ps);
    }
    (first_res, cont, stats)
}

/// Wall functions: eddy viscosity of the wall faces (automatic treatment above y⁺_lam).
fn wall_functions(mesh: &Mesh, set: &Settings, bc: &[PatchBc], f: &mut Fields, aux: &Aux) {
    let ni = mesh.n_internal;
    let nu = set.nu();
    let c25 = sst::cmu25();
    for i in 0..mesh.n_boundary() {
        let fi = ni + i;
        f.nut_wall[i] = 0.0;
        if !is_wall(&bc[aux.face_patch[i]]) || set.wall == WallTreatment::LowRe {
            continue;
        }
        let p = mesh.owner[fi];
        let y = mesh.wall_normal_distance(fi);
        let yp = c25 * f.k[p].max(0.0).sqrt() * y / nu;
        f.nut_wall[i] = sst::wall_nut(yp, nu);
    }
}

/// k-ω SST: solves ω then k, updates ν_t. Returns the initial residuals (k, ω).
fn solve_sst(
    mesh: &Mesh,
    set: &Settings,
    bc: &[PatchBc],
    f: &mut Fields,
    aux: &Aux,
    gu: &[Vec<V3>; 3],
    ddt: Option<&Ddt>,
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) -> (f64, f64) {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    // strain rate S² = 2 S_ij S_ij
    let s2: Vec<f64> = (0..nc)
        .map(|i| {
            let mut s = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    let sij = 0.5 * (gu[a][i][b] + gu[b][i][a]);
                    s += sij * sij;
                }
            }
            2.0 * s
        })
        .collect();
    let (_, gk) = ops::grad_and_bvals(mesh, &f.k, &aux.kbc, set.grad);
    let (_, gw) = ops::grad_and_bvals(mesh, &f.omega, &aux.wbc, set.grad);
    let bq = if set.energy { set.boussinesq } else { None };
    let gt = bq.map(|_| ops::grad_and_bvals(mesh, &f.t, &aux.tbc, set.grad).1);
    let mut f1 = vec![0.0; nc];
    let mut cd = vec![0.0; nc];
    for i in 0..nc {
        cd[i] = 2.0 * sst::ALPHA_W2 * dot(gk[i], gw[i]) / f.omega[i].max(1e-300);
        let (a, _) = sst::f1_f2(f.k[i], f.omega[i], aux.y[i], nu, cd[i]);
        f1[i] = a;
    }
    // production G = ν_t S² with the wall-function value in log-layer wall cells
    let mut g: Vec<f64> = (0..nc).map(|i| f.nut[i] * s2[i]).collect();
    let mut w_fix: Vec<Option<f64>> = vec![None; nc];
    let c25 = sst::cmu25();
    for c in 0..nc {
        let wf = &aux.wall_faces_of[c];
        if wf.is_empty() {
            continue;
        }
        let (mut wsum, mut gsum, mut phisum) = (0.0, 0.0, 0.0);
        for &fi in wf {
            let i = fi - ni;
            let y = mesh.wall_normal_distance(fi);
            let kk = f.k[c].max(0.0);
            let w_vis = 6.0 * nu / (sst::BETA1 * y * y);
            let w_log = kk.sqrt() / (c25 * sst::KAPPA * y);
            let w = match set.wall {
                WallTreatment::LowRe => w_vis,
                WallTreatment::Automatic => (w_vis * w_vis + w_log * w_log).sqrt(),
            };
            wsum += w;
            let yp = c25 * kk.sqrt() * y / nu;
            if set.wall == WallTreatment::Automatic {
                // log-law production τ_w/ρ · u*/(κ y), weighted in smoothly above the sublayer
                let phi = sst::log_weight(yp);
                let n = mesh.normal(fi);
                let uw = [0, 1, 2].map(|k| aux.ubc[k][i].value(f.u[k][c], 0.0));
                let du = sub([f.u[0][c], f.u[1][c], f.u[2][c]], uw);
                let dut = norm(sub(du, scale(n, dot(du, n))));
                gsum += phi * (nu + f.nut_wall[i]) * dut / y * c25 * kk.sqrt() / (sst::KAPPA * y);
                phisum += phi;
            }
        }
        let nw = wf.len() as f64;
        w_fix[c] = Some(wsum / nw);
        if phisum > 0.0 {
            g[c] = (1.0 - phisum / nw) * g[c] + gsum / nw;
        }
    }
    let _ = bc;
    let steady = ddt.is_none();
    // ---- ω equation
    let gam = &mut scratch.gamma;
    let sig_face = |sig: &dyn Fn(usize) -> f64, gam: &mut [f64]| {
        for fi in 0..ni {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            gam[fi] = nu + w * sig(p) * f.nut[p] + (1.0 - w) * sig(n) * f.nut[n];
        }
        for i in 0..mesh.n_boundary() {
            let p = mesh.owner[ni + i];
            gam[ni + i] = nu + sig(p) * f.nut[p];
        }
    };
    sig_face(&|c: usize| sst::blend(f1[c], sst::ALPHA_W1, sst::ALPHA_W2), gam);
    let a = &mut scratch.a_s;
    let b = &mut scratch.b_s;
    a.clear();
    b[0].fill(0.0);
    {
        let t =
            Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &t, &[&f.omega], &[&gw], &[&aux.wbc], a, b);
        if let Some(d) = ddt {
            let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.omega.as_slice()]);
            ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.omega], o2.as_deref(), a, b);
        }
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        let w = f.omega[i].max(1e-300);
        let (_, f2) = sst::f1_f2(f.k[i], w, aux.y[i], nu, cd[i]);
        let gamma = sst::blend(f1[i], sst::GAMMA1, sst::GAMMA2);
        let beta = sst::blend(f1[i], sst::BETA1, sst::BETA2);
        let gbynu =
            s2[i].min((sst::C1 / sst::A1) * sst::BETA_STAR * w * (sst::A1 * w).max(sst::B1 * f2 * s2[i].sqrt()));
        b[0][i] += gamma * gbynu * v;
        a.diag[i] += beta * w * v;
        // cross diffusion (1 − F1) CD_kω: explicit when positive, implicit sink when negative
        let cdt = (1.0 - f1[i]) * cd[i];
        if cdt >= 0.0 {
            b[0][i] += cdt * v;
        } else {
            a.diag[i] += -cdt / w * v;
        }
        // SGDH turbulent buoyancy production G_{b,ω} = ((γ + 1) C_3ε − 1) (ω / k) G_b (Henkes et al. 1991)
        if let (Some(bq), Some(gt)) = (bq, gt.as_deref()) {
            let gb = sst::buoyancy_gb(bq.beta, f.nut[i], set.prt, bq.g, gt[i]);
            let lim = sst::C1 * sst::BETA_STAR * f.k[i].max(0.0) * w;
            let gb_lim = gb.clamp(-lim, lim);
            let u_i = [f.u[0][i], f.u[1][i], f.u[2][i]];
            let c3 = sst::buoyancy_c3(u_i, bq.g, gb_lim);
            let gbw = sst::buoyancy_omega_source(gamma, f.k[i], w, gb_lim, c3);
            if gbw >= 0.0 {
                b[0][i] += gbw * v;
            } else {
                a.diag[i] += (-gbw / w) * v;
            }
        }
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[&f.omega], a, b);
    }
    ops::fix_cells(mesh, &w_fix, a, &mut b[0]);
    let (rn, rd) = residual_parts(a, l, uaddr, &b[0], &f.omega);
    solver.solve(a, l, uaddr, &b[0], &mut f.omega, &set.s_ctrl);
    let res_w = rn / rd;
    for v in f.omega.iter_mut() {
        if !(v.is_finite()) || *v < 1e-10 {
            *v = 1e-10;
        }
    }
    // ---- k equation
    sig_face(&|c: usize| sst::blend(f1[c], sst::ALPHA_K1, sst::ALPHA_K2), gam);
    a.clear();
    b[0].fill(0.0);
    {
        let t =
            Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &t, &[&f.k], &[&gk], &[&aux.kbc], a, b);
        if let Some(d) = ddt {
            let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.k.as_slice()]);
            ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.k], o2.as_deref(), a, b);
        }
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        let kk = f.k[i].max(0.0);
        let lim = sst::C1 * sst::BETA_STAR * kk * f.omega[i];
        let mut pk = g[i];
        if let (Some(bq), Some(gt)) = (bq, gt.as_deref()) {
            let gb = sst::buoyancy_gb(bq.beta, f.nut[i], set.prt, bq.g, gt[i]);
            if gb >= 0.0 {
                pk += gb;
            } else {
                a.diag[i] += (-gb / kk.max(1e-14)) * v;
            }
        }
        b[0][i] += pk.min(lim) * v;
        a.diag[i] += sst::BETA_STAR * f.omega[i] * v;
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[&f.k], a, b);
    }
    let (rn, rd) = residual_parts(a, l, uaddr, &b[0], &f.k);
    solver.solve(a, l, uaddr, &b[0], &mut f.k, &set.s_ctrl);
    let res_k = rn / rd;
    for v in f.k.iter_mut() {
        if !(v.is_finite()) || *v < 1e-14 {
            *v = 1e-14;
        }
    }
    // ---- eddy viscosity with the updated k, ω
    for i in 0..nc {
        let bk = &f.k;
        let cdi = cd[i];
        let (_, f2) = sst::f1_f2(bk[i], f.omega[i], aux.y[i], nu, cdi);
        f.nut[i] = sst::nut(f.k[i], f.omega[i], f2, s2[i].sqrt());
    }
    (res_k, res_w)
}

/// Energy equation (temperature). Returns the initial residual.
fn solve_energy(
    mesh: &Mesh,
    set: &Settings,
    f: &mut Fields,
    aux: &Aux,
    ddt: Option<&Ddt>,
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) -> f64 {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let a_mol = nu / set.pr();
    let turb = set.turbulent();
    let gam = &mut scratch.gamma;
    if turb {
        for fi in 0..ni {
            let w = mesh.weight[fi];
            gam[fi] = a_mol + (w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]]) / set.prt;
        }
        for i in 0..mesh.n_boundary() {
            let fi = ni + i;
            let p = mesh.owner[fi];
            gam[fi] = if aux.wall_faces_of[p].contains(&fi) {
                wall_thermal_diff(mesh, set, f, fi)
            } else {
                a_mol + f.nut[p] / set.prt
            };
        }
    } else {
        gam.fill(a_mol);
    }
    let (_, gt) = ops::grad_and_bvals(mesh, &f.t, &aux.tbc, set.grad);
    let a = &mut scratch.a_s;
    let b = &mut scratch.b_s;
    a.clear();
    b[0].fill(0.0);
    let t =
        Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.scheme, bounded: ddt.is_none(), nonorth: true };
    ops::assemble_transport(mesh, &t, &[&f.t], &[&gt], &[&aux.tbc], a, b);
    // volumetric heat source S/(ρ c_p): S = s + dsdt (T − T*), implicit part sp = min(dsdt, 0)
    if let Some(hs) = &set.heat_source
        && hs.s.len() == nc
        && hs.dsdt.len() == nc
    {
        let rc = set.rho * set.cp;
        for c in 0..nc {
            let v = mesh.cell_volume[c];
            let sp = hs.dsdt[c].min(0.0);
            a.diag[c] -= sp * v / rc;
            b[0][c] += (hs.s[c] - sp * f.t[c]) * v / rc;
        }
    }
    if let Some(d) = ddt {
        let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.t.as_slice()]);
        ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.t], o2.as_deref(), a, b);
    } else {
        ops::relax(mesh, set.alpha_t, &[&f.t], a, b);
    }
    let (rn, rd) = residual_parts(a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &f.t);
    solver.solve(a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &mut f.t, &set.s_ctrl);
    rn / rd
}

/// Residual-consistent SGDH buoyancy defect correction for `GEKO` and `SST` with transition/DDES
/// options after `turb::solve_two_eq` returns. Reuses the exact `k` matrix in `scratch.a_s` and
/// reconstructs the `ω` matrix using the public `turb` closure helpers.
#[allow(clippy::too_many_arguments)]
fn apply_buoyancy_defect_two_eq(
    mesh: &Mesh,
    set: &Settings,
    bq: Boussinesq,
    f: &mut Fields,
    aux: &Aux,
    gu: &[Vec<V3>; 3],
    ddt: Option<&Ddt>,
    k_old: &[f64],
    w_old: &[f64],
    nut_old: &[f64],
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    let (_, gt) = ops::grad_and_bvals(mesh, &f.t, &aux.tbc, set.grad);
    let mut rhs = vec![0.0; nc];
    // 1. k defect equation using scratch.a_s left by turb::solve_two_eq.
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        let gb = sst::buoyancy_gb(bq.beta, nut_old[i], set.prt, bq.g, gt[i]);
        let lim = sst::C1 * sst::BETA_STAR * k_old[i].max(0.0) * w_old[i].max(1e-10);
        let (su_b, sp_b) = if gb >= 0.0 { (gb.min(lim), 0.0) } else { (0.0, -gb / f.k[i].max(1e-14)) };
        scratch.a_s.diag[i] += sp_b * v;
        rhs[i] = (su_b - sp_b * f.k[i]) * v;
    }
    let mut dk = vec![0.0; nc];
    solver.solve(&scratch.a_s, l, uaddr, &rhs, &mut dk, &set.s_ctrl);
    for i in 0..nc {
        if dk[i].is_finite() {
            f.k[i] = (f.k[i] + dk[i]).max(1e-14);
        }
    }
    // 2. ω defect equation reconstructing the exact operator of turb::solve_two_eq.
    let is_geko = set.turbulence == Turbulence::Geko;
    let gc = set.turb.geko;
    let trans = set.turb.transition == Transition::Gamma;
    let (_, gk) = ops::grad_and_bvals(mesh, k_old, &aux.kbc, set.grad);
    let (_, gw) = ops::grad_and_bvals(mesh, w_old, &aux.wbc, set.grad);
    let mut s_mag = vec![0.0; nc];
    let mut o_mag = vec![0.0; nc];
    for c in 0..nc {
        let (mut ss, mut oo) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                let sij = 0.5 * (gu[a][c][b] + gu[b][c][a]);
                let wij = 0.5 * (gu[a][c][b] - gu[b][c][a]);
                ss += sij * sij;
                oo += wij * wij;
            }
        }
        s_mag[c] = (2.0 * ss).sqrt();
        o_mag[c] = (2.0 * oo).sqrt();
    }
    let mut sig_w = vec![0.0; nc];
    let mut nut_r = vec![0.0; nc];
    let mut gam_w = vec![0.0; nc];
    let mut sp_w = vec![0.0; nc];
    for i in 0..nc {
        let kdw = dot(gk[i], gw[i]);
        let w = w_old[i].max(1e-300);
        if is_geko {
            let g = turb::geko_cell(&gc, k_old[i], w, aux.y[i], nu, s_mag[i], o_mag[i], kdw);
            sig_w[i] = g.inv_sig_w;
            nut_r[i] = g.nut;
            gam_w[i] = g.c_w1;
            let nw = g.f_nw * g.cd;
            sp_w[i] = g.beta * w + if nw < 0.0 { -nw / w } else { 0.0 };
        } else {
            let cd = 2.0 * sst::ALPHA_W2 * kdw / w;
            let (mut f1, f2) = sst::f1_f2(k_old[i], w, aux.y[i], nu, cd);
            if trans {
                let ry = aux.y[i] * k_old[i].max(0.0).sqrt() / nu;
                if ry.is_finite() {
                    f1 = f1.max((-(ry / 120.0).powi(8)).exp());
                }
            }
            sig_w[i] = sst::blend(f1, sst::ALPHA_W1, sst::ALPHA_W2);
            nut_r[i] = sst::nut(k_old[i], w, f2, s_mag[i]);
            gam_w[i] = sst::blend(f1, sst::GAMMA1, sst::GAMMA2);
            let beta = sst::blend(f1, sst::BETA1, sst::BETA2);
            let cdt = (1.0 - f1) * cd;
            sp_w[i] = beta * w + if cdt < 0.0 { -cdt / w } else { 0.0 };
        }
    }
    let gam = &mut scratch.gamma;
    for fi in 0..ni {
        let (p, n, w) = (mesh.owner[fi], mesh.neighbour[fi], mesh.weight[fi]);
        gam[fi] = nu + w * sig_w[p] * nut_r[p] + (1.0 - w) * sig_w[n] * nut_r[n];
    }
    for i in 0..mesh.n_boundary() {
        let p = mesh.owner[ni + i];
        gam[ni + i] = nu + sig_w[p] * nut_r[p];
    }
    let c25 = sst::cmu25();
    let beta_w_geko = turb::geko_beta_wall(&gc);
    let mut w_fix = vec![None; nc];
    for c in 0..nc {
        let wf = &aux.wall_faces_of[c];
        if wf.is_empty() {
            continue;
        }
        let mut wsum = 0.0;
        let bw = if is_geko { beta_w_geko } else { sst::BETA1 };
        for &fi in wf {
            let y = mesh.wall_normal_distance(fi);
            let kk = k_old[c].max(0.0);
            let w_vis = 6.0 * nu / (bw * y * y);
            let w_log = kk.sqrt() / (c25 * sst::KAPPA * y);
            wsum += match set.wall {
                WallTreatment::LowRe => w_vis,
                WallTreatment::Automatic => (w_vis * w_vis + w_log * w_log).sqrt(),
            };
        }
        w_fix[c] = Some(wsum / wf.len() as f64);
    }
    let a = &mut scratch.a_s;
    let b = &mut scratch.b_s;
    a.clear();
    b[0].fill(0.0);
    let steady = ddt.is_none();
    let t = Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
    ops::assemble_transport(mesh, &t, &[w_old], &[&gw], &[&aux.wbc], a, b);
    if let Some(d) = ddt {
        let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.omega.as_slice()]);
        ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.omega], o2.as_deref(), a, b);
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        a.diag[i] += sp_w[i] * v;
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[w_old], a, b);
    }
    rhs.fill(0.0);
    for i in 0..nc {
        if w_fix[i].is_some() {
            continue;
        }
        let v = mesh.cell_volume[i];
        let gb = sst::buoyancy_gb(bq.beta, nut_old[i], set.prt, bq.g, gt[i]);
        let lim = sst::C1 * sst::BETA_STAR * k_old[i].max(0.0) * w_old[i].max(1e-10);
        let gb_lim = gb.clamp(-lim, lim);
        let c3 = sst::buoyancy_c3([f.u[0][i], f.u[1][i], f.u[2][i]], bq.g, gb_lim);
        let gbw = sst::buoyancy_omega_source(gam_w[i], k_old[i], w_old[i], gb_lim, c3);
        let (su_b, sp_b) = if gbw >= 0.0 { (gbw, 0.0) } else { (0.0, -gbw / f.omega[i].max(1e-10)) };
        a.diag[i] += sp_b * v;
        rhs[i] = (su_b - sp_b * f.omega[i]) * v;
    }
    let dw_fix: Vec<Option<f64>> = w_fix.iter().map(|v| v.map(|_| 0.0)).collect();
    ops::fix_cells(mesh, &dw_fix, a, &mut rhs);
    let mut dw = vec![0.0; nc];
    solver.solve(a, l, uaddr, &rhs, &mut dw, &set.s_ctrl);
    for i in 0..nc {
        if dw[i].is_finite() && w_fix[i].is_none() {
            f.omega[i] = (f.omega[i] + dw[i]).max(1e-10);
        }
    }
    // 3. Refresh eddy viscosity using updated k and ω (preserving DDES shielding if active).
    let hybrid = set.turb.hybrid == Hybrid::Ddes && ddt.is_some();
    for i in 0..nc {
        let nr = if is_geko {
            f.k[i] / f.omega[i].max(s_mag[i] / turb::geko::C_REALIZE)
        } else {
            let kdw = dot(gk[i], gw[i]);
            let cdi = 2.0 * sst::ALPHA_W2 * kdw / f.omega[i].max(1e-300);
            let (_, f2n) = sst::f1_f2(f.k[i], f.omega[i], aux.y[i], nu, cdi);
            sst::nut(f.k[i], f.omega[i], f2n, s_mag[i])
        };
        if hybrid {
            let g = [gu[0][i], gu[1][i], gu[2][i]];
            let nut_les = match set.turb.sgs {
                turb::Sgs::Wale => turb::wale_nut(&g, aux.delta_vol[i], set.turb.c_wale),
                turb::Sgs::Smagorinsky => turb::smagorinsky_nut(s_mag[i] * s_mag[i], aux.delta_vol[i], set.turb.c_smag),
            };
            f.nut[i] = f.fs[i] * nr + (1.0 - f.fs[i]) * nut_les;
        } else {
            f.nut[i] = nr;
        }
    }
}

/// Residual-consistent SGDH buoyancy defect correction for SSG/LRR-ω Reynolds stresses and ω
/// after `turb::solve_rsm` returns, using `G_{b,ij} = β (ν_t/Pr_t) (g_i ∂T/∂x_j + g_j ∂T/∂x_i)`.
#[allow(clippy::too_many_arguments)]
fn apply_buoyancy_defect_rsm(
    mesh: &Mesh,
    set: &Settings,
    bq: Boussinesq,
    f: &mut Fields,
    aux: &Aux,
    gu: &[Vec<V3>; 3],
    ddt: Option<&Ddt>,
    k_old: &[f64],
    w_old: &[f64],
    nut_old: &[f64],
    r_old: &[Vec<f64>; 6],
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let ncomp = if mesh.dim == 2 { 4 } else { 6 };
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    let steady = ddt.is_none();
    let (_, gt) = ops::grad_and_bvals(mesh, &f.t, &aux.tbc, set.grad);
    let (_, gk) = ops::grad_and_bvals(mesh, k_old, &aux.kbc, set.grad);
    let (_, gw) = ops::grad_and_bvals(mesh, w_old, &aux.wbc, set.grad);
    let beta_inner = turb::rsm_coeffs(1.0).beta_w;
    let mut coef = Vec::with_capacity(nc);
    let mut half_pkk = vec![0.0; nc];
    for i in 0..nc {
        let c = turb::rsm_coeffs(turb::rsm_f1(k_old[i], w_old[i], aux.y[i], nu, dot(gk[i], gw[i])));
        let r = [0, 1, 2, 3, 4, 5].map(|n| r_old[n][i]);
        let g = [gu[0][i], gu[1][i], gu[2][i]];
        let (p, _) = turb::rsm_sources(&r, &g, k_old[i], turb::RSM_CMU * k_old[i] * w_old[i], &c);
        half_pkk[i] = 0.5 * (p[0] + p[1] + p[2]);
        coef.push(c);
    }
    let c25 = sst::cmu25();
    let mut w_fix = vec![None; nc];
    for c in 0..nc {
        let wf = &aux.wall_faces_of[c];
        if wf.is_empty() {
            continue;
        }
        let mut wsum = 0.0;
        for &fi in wf {
            let y = mesh.wall_normal_distance(fi);
            let w_vis = 6.0 * nu / (beta_inner * y * y);
            let w_log = k_old[c].max(0.0).sqrt() / (c25 * sst::KAPPA * y);
            wsum += match set.wall {
                WallTreatment::LowRe => w_vis,
                WallTreatment::Automatic => (w_vis * w_vis + w_log * w_log).sqrt(),
            };
        }
        w_fix[c] = Some(wsum / wf.len() as f64);
    }
    // 1. ω defect equation.
    let gam = &mut scratch.gamma;
    for fi in 0..ni {
        let (p, n, w) = (mesh.owner[fi], mesh.neighbour[fi], mesh.weight[fi]);
        gam[fi] = nu + w * coef[p].sigma_w * nut_old[p] + (1.0 - w) * coef[n].sigma_w * nut_old[n];
    }
    for i in 0..mesh.n_boundary() {
        let p = mesh.owner[ni + i];
        gam[ni + i] = nu + coef[p].sigma_w * nut_old[p];
    }
    let a = &mut scratch.a_s;
    let b = &mut scratch.b_s;
    a.clear();
    b[0].fill(0.0);
    let tw = Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
    ops::assemble_transport(mesh, &tw, &[w_old], &[&gw], &[&aux.wbc], a, b);
    if let Some(d) = ddt {
        let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.omega.as_slice()]);
        ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.omega], o2.as_deref(), a, b);
    }
    for i in 0..nc {
        let w = w_old[i].max(1e-300);
        let pw = coef[i].alpha_w * w / k_old[i].max(1e-300) * half_pkk[i];
        a.diag[i] += (coef[i].beta_w * w + (-pw).max(0.0) / w) * mesh.cell_volume[i];
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[w_old], a, b);
    }
    let mut rhs = vec![0.0; nc];
    for i in 0..nc {
        if w_fix[i].is_some() {
            continue;
        }
        let v = mesh.cell_volume[i];
        let gb = sst::buoyancy_gb(bq.beta, nut_old[i], set.prt, bq.g, gt[i]);
        let lim = sst::C1 * sst::BETA_STAR * k_old[i].max(0.0) * w_old[i].max(1e-10);
        let gb_lim = gb.clamp(-lim, lim);
        let c3 = sst::buoyancy_c3([f.u[0][i], f.u[1][i], f.u[2][i]], bq.g, gb_lim);
        let gbw = sst::buoyancy_omega_source(coef[i].alpha_w, k_old[i], w_old[i], gb_lim, c3);
        let (su_b, sp_b) = if gbw >= 0.0 { (gbw, 0.0) } else { (0.0, -gbw / f.omega[i].max(1e-10)) };
        a.diag[i] += sp_b * v;
        rhs[i] = (su_b - sp_b * f.omega[i]) * v;
    }
    let dw_fix: Vec<Option<f64>> = w_fix.iter().map(|v| v.map(|_| 0.0)).collect();
    ops::fix_cells(mesh, &dw_fix, a, &mut rhs);
    let mut dw = vec![0.0; nc];
    solver.solve(a, l, uaddr, &rhs, &mut dw, &set.s_ctrl);
    for i in 0..nc {
        if dw[i].is_finite() && w_fix[i].is_none() {
            f.omega[i] = (f.omega[i] + dw[i]).max(1e-10);
        }
    }
    // 2. Reynolds-stress defect equations.
    for fi in 0..ni {
        let (p, n, w) = (mesh.owner[fi], mesh.neighbour[fi], mesh.weight[fi]);
        let sp = coef[p].d / turb::RSM_CMU;
        let sn = coef[n].d / turb::RSM_CMU;
        gam[fi] = nu + w * sp * nut_old[p] + (1.0 - w) * sn * nut_old[n];
    }
    for i in 0..mesh.n_boundary() {
        let p = mesh.owner[ni + i];
        gam[ni + i] = nu + (coef[p].d / turb::RSM_CMU) * nut_old[p];
    }
    let mut dr = vec![0.0; nc];
    for n in 0..ncomp {
        let (ia, ib) = turb::RIJ[n];
        let (_, gr) = ops::grad_and_bvals(mesh, &r_old[n], &aux.rbc[n], set.grad);
        a.clear();
        b[0].fill(0.0);
        let tr = Transport { flux: Some(&f.phi), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &tr, &[&r_old[n]], &[&gr], &[&aux.rbc[n]], a, b);
        if let Some(d) = ddt
            && d.old.r[n].len() == nc
        {
            let o2: Option<Vec<&[f64]>> = d.old2.and_then(|o| (o.r[n].len() == nc).then(|| vec![o.r[n].as_slice()]));
            ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.r[n]], o2.as_deref(), a, b);
        }
        for i in 0..nc {
            let k = k_old[i].max(1e-300);
            let eps = turb::RSM_CMU * k * w_old[i];
            let mut imp = 0.0;
            let slow = coef[i].c1 * eps + coef[i].c1s * half_pkk[i];
            if slow > 0.0 {
                imp += slow / k;
            }
            if ia == ib {
                imp += 2.0 / 3.0 * eps / r_old[n][i].max(1e-3 * k);
            }
            a.diag[i] += imp * mesh.cell_volume[i];
        }
        if steady {
            ops::relax(mesh, set.alpha_turb, &[&r_old[n]], a, b);
        }
        for i in 0..nc {
            let v = mesh.cell_volume[i];
            let gb_ij = sst::buoyancy_rsm_tensor(bq.beta, nut_old[i], set.prt, bq.g, gt[i])[n];
            let (su_b, sp_b) = if ia == ib && gb_ij < 0.0 {
                (0.0, -gb_ij / f.r[n][i].max(1e-14))
            } else {
                (gb_ij, 0.0)
            };
            a.diag[i] += sp_b * v;
            rhs[i] = (su_b - sp_b * f.r[n][i]) * v;
        }
        dr.fill(0.0);
        solver.solve(a, l, uaddr, &rhs, &mut dr, &set.s_ctrl);
        for i in 0..nc {
            if dr[i].is_finite() {
                f.r[n][i] += dr[i];
            }
        }
    }
    for i in 0..nc {
        let mut r = [0, 1, 2, 3, 4, 5].map(|n| f.r[n][i]);
        if mesh.dim == 2 {
            r[4] = 0.0;
            r[5] = 0.0;
        }
        turb::realize(&mut r, 1e-14);
        for n in 0..6 {
            f.r[n][i] = r[n];
        }
        f.k[i] = (0.5 * (r[0] + r[1] + r[2])).max(1e-14);
        f.nut[i] = (f.k[i] / f.omega[i].max(1e-300)).min(1e6 * nu);
    }
}

/// Passive scalar transport equation `∂φ/∂t + ∇·(u φ) = ∇·((D + ν_t/Sc_t) ∇φ) + S`.
/// Returns the normalised initial residual.
fn solve_passive_scalar(
    mesh: &Mesh,
    set: &Settings,
    f: &mut Fields,
    aux: &Aux,
    ddt: Option<&Ddt>,
    solver: &mut dyn LinearSolver,
    scratch: &mut SolverScratch,
) -> f64 {
    let Some(ps) = set.passive_scalar else {
        return 0.0;
    };
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let d_mol = ps.diffusivity.max(0.0);
    let sc_t = ps.sc_t.max(1e-12);
    let gam = &mut scratch.gamma;
    if set.turbulent() {
        for fi in 0..ni {
            let w = mesh.weight[fi];
            gam[fi] = d_mol + (w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]]) / sc_t;
        }
        for i in 0..mesh.n_boundary() {
            let p = mesh.owner[ni + i];
            gam[ni + i] = d_mol + f.nut[p] / sc_t;
        }
    } else {
        gam.fill(d_mol);
    }
    let (_, gs) = ops::grad_and_bvals(mesh, &f.scalar, &aux.sbc, set.grad);
    let a = &mut scratch.a_s;
    let b = &mut scratch.b_s;
    a.clear();
    b[0].fill(0.0);
    let t = Transport {
        flux: Some(&f.phi),
        gamma: Some(gam),
        scheme: set.scheme,
        bounded: ddt.is_none(),
        nonorth: true,
    };
    ops::assemble_transport(mesh, &t, &[&f.scalar], &[&gs], &[&aux.sbc], a, b);
    for c in 0..nc {
        b[0][c] += ps.source * mesh.cell_volume[c];
    }
    if let Some(d) = ddt
        && d.old.scalar.len() == nc
    {
        let o2: Option<Vec<&[f64]>> = d.old2.and_then(|o| (o.scalar.len() == nc).then(|| vec![o.scalar.as_slice()]));
        ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.scalar], o2.as_deref(), a, b);
    } else if ddt.is_none() {
        ops::relax(mesh, set.alpha_t, &[&f.scalar], a, b);
    }
    let (rn, rd) = residual_parts(a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &f.scalar);
    solver.solve(a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &mut f.scalar, &set.s_ctrl);
    rn / rd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_vorticity_yplus_density_and_mach() {
        // Uniform 2D periodic channel of height H = 0.1 m with linear shear u_x(y) = S * y (S = 20 1/s)
        let h = 0.1;
        let shear = 20.0;
        let mesh = super::super::cases::channel(0.2, h, 4, 10, 1.0, true, false, 1.0).expect("channel mesh");
        let walls: Vec<usize> = mesh.patches.iter().enumerate().filter(|(_, p)| p.name == "wall").map(|(i, _)| i).collect();
        let bc: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|_| PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic })
            .collect();
        let mut set = Settings::default();
        set.rho = 1.2;
        set.mu = 1.8e-5;
        let init = Init { u: [0.0; 3], p: 0.0, k: 1e-6, omega: 1.0, t: 300.0 };
        let mut sv = FlowSolver::new(mesh, set, bc, init).expect("solver init");

        // Impose linear velocity u_x = S * y, u_y = 0
        for c in 0..sv.mesh.n_cells() {
            let y = sv.mesh.cell_center[c][1];
            sv.f.u[0][c] = shear * y;
            sv.f.u[1][c] = 0.0;
        }

        // Vorticity omega_z = du_y/dx - du_x/dy = -S = -20 1/s in interior cells
        let vort = sv.vorticity_z();
        let mut checked_interior = 0usize;
        for c in 0..sv.mesh.n_cells() {
            let y = sv.mesh.cell_center[c][1];
            if y > 0.25 * h && y < 0.75 * h {
                assert!((vort[c] - (-shear)).abs() < 1e-9, "interior vorticity {} vs {}", vort[c], -shear);
                checked_interior += 1;
            }
        }
        assert!(checked_interior > 0);

        // Density equals rho_0 when Boussinesq is off
        let rho = sv.cell_density();
        assert!(rho.iter().all(|&r| (r - 1.2).abs() < 1e-12));

        // Mach matches |u| / sqrt(1.4 * 287.058 * 293.15)
        let c_ref = (1.4 * 287.058 * 293.15_f64).sqrt();
        let mach = sv.cell_mach();
        let max_mach = mach.iter().copied().fold(0.0_f64, f64::max);
        let max_u = sv.speed().iter().copied().fold(0.0_f64, f64::max);
        assert!((max_mach - max_u / c_ref).abs() < 1e-12, "Mach {max_mach} vs {}", max_u / c_ref);

        // Positive y+ on walls in shear flow
        let (yp_min, yp_mean, yp_max) = sv.wall_y_plus_stats(&walls);
        assert!(yp_min > 0.0 && yp_mean >= yp_min && yp_max >= yp_mean, "y+ ({yp_min}, {yp_mean}, {yp_max})");
        let yp_cells = sv.cell_y_plus(&walls);
        assert!(yp_cells.iter().copied().fold(0.0_f64, f64::max) > 0.0);
    }
}
