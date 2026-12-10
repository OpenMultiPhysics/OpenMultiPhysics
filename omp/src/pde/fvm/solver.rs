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

use super::linalg::{residual_parts, LduMatrix, LinearSolver, PBiCgStab, Pcg, SolveStats, SolverControl};
use super::mesh::{add, dot, norm, scale, sub, Mesh, V3};
use super::ops::{self, Bc, ConvScheme, GradScheme, TimeScheme, Transport};
use super::sst;
use super::radiation_do::{DoResult, DoSolver, Quadrature, RadBc, Spectral};
use super::turb::{self, Hybrid, Transition, TurbOptions};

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
    /// (Gauss: conservative, Σ ∇p V equals the boundary pressure force on any mesh)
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
    pub u_ctrl: SolverControl,
    pub p_ctrl: SolverControl,
    pub s_ctrl: SolverControl,
    /// pressure solve of the final steady iteration (closes the mass balance of every cell)
    pub p_final_ctrl: SolverControl,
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
            u_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.1, max_iter: 200 },
            p_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.02, max_iter: 1000 },
            s_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.1, max_iter: 200 },
            p_final_ctrl: SolverControl { tol: 1e-13, rel_tol: 0.0, max_iter: 5000 },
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
    /// Σ|Σ_f F_f| / Σ|F| over the cells after the pressure correction
    pub continuity: f64,
}

impl Residuals {
    /// largest residual (NaN if any residual is not finite)
    pub fn max(&self) -> f64 {
        let v = [self.u, self.p, self.k, self.omega, self.t];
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
}

#[derive(Clone, Debug)]
pub(super) struct Levels {
    pub(super) u: [Vec<f64>; 3],
    pub(super) phi: Vec<f64>,
    pub(super) k: Vec<f64>,
    pub(super) omega: Vec<f64>,
    pub(super) t: Vec<f64>,
    /// empty unless the transition model is active
    pub(super) gamma: Vec<f64>,
    /// empty unless the Reynolds-stress model is active
    pub(super) r: [Vec<f64>; 6],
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
    pub(super) has_outlet: bool,
    pub(super) ubc: [Vec<Bc>; 3],
    pub(super) pbc: Vec<Bc>,
    pub(super) kbc: Vec<Bc>,
    pub(super) wbc: Vec<Bc>,
    pub(super) tbc: Vec<Bc>,
    pub(super) gbc: Vec<Bc>,
    pub(super) rbc: [Vec<Bc>; 6],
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
        };
        let aux = Aux {
            y,
            wall_n,
            delta_max,
            delta_vol,
            face_patch,
            sym_face,
            wall_faces_of,
            has_outlet,
            ubc: [vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb]],
            pbc: vec![Bc::Gradient(0.0); nb],
            kbc: vec![Bc::Gradient(0.0); nb],
            wbc: vec![Bc::Gradient(0.0); nb],
            tbc: vec![Bc::Gradient(0.0); nb],
            gbc: vec![Bc::Gradient(0.0); nb],
            rbc: [0, 1, 2, 3, 4, 5].map(|_| vec![Bc::Gradient(0.0); nb]),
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
            p_solver: Box::new(Pcg),
            a_solver: Box::new(PBiCgStab),
            last_p_stats: SolveStats::default(),
            radiation: None,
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
        let FlowSolver { mesh, set, bc, f, aux, p_solver, a_solver, .. } = &mut *self;
        let mut res = Residuals::default();
        update_bcs(mesh, set, bc, f, aux);
        let gu = velocity_gradients(mesh, set, f, aux);
        if set.turbulent() {
            wall_functions(mesh, set, bc, f, aux);
        }
        let (mut a, mut b) = momentum_system(mesh, set, f, aux, &gu, None);
        {
            let fields: Vec<&[f64]> = (0..mesh.dim).map(|c| f.u[c].as_slice()).collect();
            ops::relax(mesh, set.alpha_u, &fields, &mut a, &mut b);
        }
        res.u = momentum_predictor(mesh, set, f, aux, &a, &b, a_solver.as_mut());
        let simplec = set.algorithm == Algorithm::Simplec;
        let alpha_p = if simplec { 1.0 } else { set.alpha_p };
        let ctrl = if final_pass { set.p_final_ctrl } else { set.p_ctrl };
        let (pr, cont, st) = pressure_correction(mesh, set, bc, f, aux, &a, &b, None, simplec, alpha_p, &ctrl, p_solver.as_mut());
        res.p = pr;
        res.continuity = cont;
        self.last_p_stats = st;
        let rad_ok = self.update_radiation();
        let FlowSolver { mesh, set, bc, f, aux, a_solver, .. } = &mut *self;
        update_bcs(mesh, set, bc, f, aux);
        if set.turbulent() {
            let gu = velocity_gradients(mesh, set, f, aux);
            let (rk, rw) = solve_turbulence(mesh, set, bc, f, aux, &gu, None, a_solver.as_mut());
            res.k = rk;
            res.omega = rw;
        }
        if set.energy {
            res.t = if rad_ok { solve_energy(mesh, set, f, aux, None, a_solver.as_mut()) } else { f64::NAN };
        }
        self.iter += 1;
        self.last = res;
        res
    }

    /// Iterates the steady equations until every normalised residual is below `tol` or `max_iter`
    /// iterations; then one final iteration closes the mass balance of every cell. `cb(iter, res)`
    /// returns false to stop. Returns (iterations, converged).
    pub fn solve_steady(&mut self, max_iter: usize, tol: f64, cb: &mut dyn FnMut(usize, &Residuals) -> bool) -> (usize, bool) {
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
            let FlowSolver { mesh, set, bc, f, aux, a_solver, .. } = &mut *self;
            update_bcs(mesh, set, bc, f, aux);
            let r = if rad_ok { solve_energy(mesh, set, f, aux, None, a_solver.as_mut()) } else { f64::NAN };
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
    pub fn enable_radiation(&mut self, quadrature: Quadrature, spectral: Spectral, sigma_s: f64, emissivity: Vec<f64>, interval: usize) -> Result<(), String> {
        if emissivity.len() != self.mesh.patches.len() {
            return Err(format!("radiation: {} emissivities for {} patches", emissivity.len(), self.mesh.patches.len()));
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

    /// One time step `dt` [s] with PISO (PIMPLE when `n_outer` > 1).
    pub fn step(&mut self, dt: f64) -> Residuals {
        let rad_ok = self.update_radiation();
        let set = &self.set;
        let keep_gamma = set.turbulent() && set.turbulence != Turbulence::ReynoldsStress && set.turb.transition == Transition::Gamma;
        let keep_r = set.turbulence == Turbulence::ReynoldsStress;
        let lv = Levels {
            u: self.f.u.clone(),
            phi: self.f.phi.clone(),
            k: self.f.k.clone(),
            omega: self.f.omega.clone(),
            t: self.f.t.clone(),
            gamma: if keep_gamma { self.f.gamma.clone() } else { Vec::new() },
            r: if keep_r { self.f.r.clone() } else { Default::default() },
        };
        self.old2 = self.old.take();
        self.old = Some(lv);
        self.time += dt;
        let n_outer = self.set.n_outer.max(1);
        let mut res = Residuals::default();
        let mut pst = SolveStats::default();
        for outer in 0..n_outer {
            let last_outer = outer + 1 == n_outer;
            let FlowSolver { mesh, set, bc, f, aux, p_solver, a_solver, old, old2, .. } = &mut *self;
            let ddt = Some(Ddt { dt, scheme: set.time_scheme, old: old.as_ref().unwrap(), old2: old2.as_ref() });
            update_bcs(mesh, set, bc, f, aux);
            let gu = velocity_gradients(mesh, set, f, aux);
            if set.turbulent() {
                wall_functions(mesh, set, bc, f, aux);
            }
            let (mut a, mut b) = momentum_system(mesh, set, f, aux, &gu, ddt.as_ref());
            if !last_outer {
                let fields: Vec<&[f64]> = (0..mesh.dim).map(|c| f.u[c].as_slice()).collect();
                ops::relax(mesh, set.alpha_u, &fields, &mut a, &mut b);
            }
            let ru = momentum_predictor(mesh, set, f, aux, &a, &b, a_solver.as_mut());
            if outer == 0 {
                res.u = ru;
            }
            // PISO correctors: at least n_corr, more (up to max_corr) until the mass imbalance of the
            // predicted fluxes is below corr_tol; large diffusion numbers ν Δt / h² need them
            let n_min = set.n_corr.max(1);
            let n_max = set.max_corr.max(n_min);
            for corr in 0..n_max {
                let ctrl = if last_outer && corr + 1 >= n_min { set.p_final_ctrl } else { set.p_ctrl };
                let (pr, cont, st) = pressure_correction(mesh, set, bc, f, aux, &a, &b, ddt.as_ref(), false, 1.0, &ctrl, p_solver.as_mut());
                if outer == 0 && corr == 0 {
                    res.p = pr;
                }
                res.continuity = cont;
                pst = st;
                if corr + 1 >= n_min && (pr < set.corr_tol || !pr.is_finite()) {
                    break;
                }
            }
            let FlowSolver { mesh, set, bc, f, aux, a_solver, old, old2, .. } = &mut *self;
            let ddt = Some(Ddt { dt, scheme: set.time_scheme, old: old.as_ref().unwrap(), old2: old2.as_ref() });
            update_bcs(mesh, set, bc, f, aux);
            if set.turbulent() {
                let gu = velocity_gradients(mesh, set, f, aux);
                let (rk, rw) = solve_turbulence(mesh, set, bc, f, aux, &gu, ddt.as_ref(), a_solver.as_mut());
                if outer == 0 {
                    res.k = rk;
                    res.omega = rw;
                }
            }
            if set.energy {
                let rt = solve_energy(mesh, set, f, aux, ddt.as_ref(), a_solver.as_mut());
                if outer == 0 {
                    res.t = rt;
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
            _ => (&self.f.t, &self.aux.tbc),
        }
    }

    /// DDES shielding function of every cell (1: RANS, 0: LES; 1 everywhere in RANS runs).
    pub fn shielding(&self) -> &[f64] {
        &self.f.fs
    }

    /// Boundary face values of a field: 0 velocity x, 1 y, 2 z, 3 kinematic pressure p/ρ, 4 k, 5 ω, 6 T,
    /// 7 intermittency γ, 8–13 Reynolds stresses xx, yy, zz, xy, xz, yz.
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
    pub fn wall_shear(&self, f: usize) -> V3 {
        let ni = self.mesh.n_internal;
        let i = f - ni;
        let p = self.mesh.owner[f];
        let nu = self.set.nu() + self.f.nut_wall[i];
        let n = self.mesh.normal(f);
        let uw = [0, 1, 2].map(|c| self.aux.ubc[c][i].value(self.f.u[c][p], 0.0));
        let du = sub([self.f.u[0][p], self.f.u[1][p], self.f.u[2][p]], uw);
        let dut = sub(du, scale(n, dot(du, n)));
        scale(dut, self.set.rho * nu / self.mesh.wall_normal_distance(f))
    }

    /// Heat flux from the wall into the fluid on boundary face `f` [W/m²].
    pub fn wall_heat_flux(&self, f: usize) -> f64 {
        let ni = self.mesh.n_internal;
        let i = f - ni;
        let p = self.mesh.owner[f];
        let gam = self.set.nu() / self.set.pr() + self.f.nut_wall[i] / self.set.prt;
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

    /// Net volume flux out of every cell [m³/s].
    pub fn cell_continuity(&self) -> Vec<f64> {
        let m = &self.mesh;
        let mut d = vec![0.0; m.n_cells()];
        for f in 0..m.n_faces() {
            d[m.owner[f]] += self.f.phi[f];
            if f < m.n_internal {
                d[m.neighbour[f]] -= self.f.phi[f];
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
    let bv: Vec<f64> = (0..mesh.n_boundary()).map(|i| if is_wall(&bc[face_patch[i]]) { 0.0 } else { y[mesh.owner[ni + i]] }).collect();
    ops::gradient(mesh, y, &bv, GradScheme::LeastSquares)
        .into_iter()
        .map(|g| {
            let m = norm(g);
            if m > 1e-300 { scale(g, 1.0 / m) } else { [0.0; 3] }
        })
        .collect()
}

fn update_bcs(mesh: &Mesh, set: &Settings, bc: &[PatchBc], f: &Fields, aux: &mut Aux) {
    let ni = mesh.n_internal;
    // symmetry planes on skewed boundary cells: the velocity is first extrapolated tangentially to the
    // face (u_P + ∇u_P · r_t), then its normal component removed (gradient of the previous iterate)
    let gsym: Option<Vec<Vec<V3>>> = (mesh.skewed_boundary && bc.iter().any(|b| matches!(b, PatchBc::Symmetry)))
        .then(|| (0..mesh.dim).map(|c| ops::grad_and_bvals(mesh, &f.u[c], &aux.ubc[c], set.grad).1).collect());
    let nu = set.nu();
    let pr = set.pr();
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
                    aux.pbc[i] = Bc::Gradient(0.0);
                    aux.kbc[i] = Bc::Value(*k);
                    aux.wbc[i] = Bc::Value(*omega);
                    aux.tbc[i] = Bc::Value(*t);
                    aux.gbc[i] = Bc::Value(1.0);
                    for n in 0..6 {
                        aux.rbc[n][i] = Bc::Value(if n < 3 { 2.0 / 3.0 * *k } else { 0.0 });
                    }
                }
                PatchBc::Outlet { p: pv } => {
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Gradient(0.0);
                    }
                    aux.pbc[i] = Bc::Value(pv / set.rho);
                    aux.kbc[i] = Bc::Gradient(0.0);
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.tbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
                    for n in 0..6 {
                        aux.rbc[n][i] = Bc::Gradient(0.0);
                    }
                }
                PatchBc::Wall { u, thermal } => {
                    for c in 0..3 {
                        aux.ubc[c][i] = Bc::Value(u[c]);
                    }
                    aux.pbc[i] = Bc::Gradient(0.0);
                    aux.kbc[i] = if set.wall == WallTreatment::LowRe { Bc::Value(0.0) } else { Bc::Gradient(0.0) };
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
                    for n in 0..6 {
                        aux.rbc[n][i] = if set.wall == WallTreatment::LowRe { Bc::Value(0.0) } else { Bc::Gradient(0.0) };
                    }
                    aux.tbc[i] = match thermal {
                        Thermal::Temperature(tw) => Bc::Value(*tw),
                        Thermal::HeatFlux(q) => {
                            let gam = nu / pr + f.nut_wall[i] / set.prt;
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
                    aux.pbc[i] = Bc::Gradient(0.0);
                    aux.kbc[i] = Bc::Gradient(0.0);
                    aux.wbc[i] = Bc::Gradient(0.0);
                    aux.tbc[i] = Bc::Gradient(0.0);
                    aux.gbc[i] = Bc::Gradient(0.0);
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

/// Effective momentum diffusivity ν + ν_t on every face [m²/s].
fn momentum_gamma(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux) -> Vec<f64> {
    let nu = set.nu();
    let ni = mesh.n_internal;
    let mut g = vec![nu; mesh.n_faces()];
    if set.turbulent() {
        for fi in 0..ni {
            let w = mesh.weight[fi];
            g[fi] = nu + w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]];
        }
        for i in 0..mesh.n_boundary() {
            let fi = ni + i;
            g[fi] = if aux.wall_faces_of[mesh.owner[fi]].contains(&fi) { nu + f.nut_wall[i] } else { nu + f.nut[mesh.owner[fi]] };
        }
    }
    g
}

fn momentum_system(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux, gu: &[Vec<V3>; 3], ddt: Option<&Ddt>) -> (LduMatrix, Vec<Vec<f64>>) {
    let dim = mesh.dim;
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let gamma = momentum_gamma(mesh, set, f, aux);
    let mut a = LduMatrix::zeros(nc, ni);
    let mut b = vec![vec![0.0; nc]; dim];
    {
        let fields: Vec<&[f64]> = (0..dim).map(|c| f.u[c].as_slice()).collect();
        let grads: Vec<&[V3]> = (0..dim).map(|c| gu[c].as_slice()).collect();
        let bcs: Vec<&[Bc]> = (0..dim).map(|c| aux.ubc[c].as_slice()).collect();
        let t = Transport { flux: Some(&f.phi), gamma: Some(&gamma), scheme: set.scheme, bounded: ddt.is_none(), nonorth: true };
        ops::assemble_transport(mesh, &t, &fields, &grads, &bcs, &mut a, &mut b);
        if let Some(d) = ddt {
            let old: Vec<&[f64]> = (0..dim).map(|c| d.old.u[c].as_slice()).collect();
            let o2: Option<Vec<&[f64]>> = d.old2.map(|o| (0..dim).map(|c| o.u[c].as_slice()).collect());
            ops::add_ddt(mesh, d.dt, d.scheme, &old, o2.as_deref(), &mut a, &mut b);
        }
    }
    // body force and buoyancy
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        for c in 0..dim {
            b[c][i] += set.body_force[c] * v;
        }
        if let (true, Some(bq)) = (set.energy, set.boussinesq) {
            let fb = -bq.beta * (f.t[i] - bq.t_ref);
            for c in 0..dim {
                b[c][i] += fb * bq.g[c] * v;
            }
        }
    }
    // explicit part ∇·(ν_eff (∇u)ᵀ) of the stress for a variable eddy viscosity
    if set.turbulent() {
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
        turb::rsm_momentum(mesh, f, aux, &aux.sym_face, gu, &mut b);
    }
    // GEKO corner secondary flow (QCR2000, Spalart 2000): explicit ∇·τ^NL stress divergence
    if set.turbulence == Turbulence::Geko && set.turb.geko.c_corner > 0.0 {
        turb::geko_qcr_momentum(mesh, f, aux, &aux.sym_face, gu, set.turb.geko.c_corner, &mut b);
    }
    (a, b)
}

/// Dispatches to the turbulence model: the baseline SST keeps its own solver (unchanged results), the
/// other models and the SST options (transition, DDES shielding) go to [`turb`].
#[allow(clippy::too_many_arguments)]
fn solve_turbulence(mesh: &Mesh, set: &Settings, bc: &[PatchBc], f: &mut Fields, aux: &Aux, gu: &[Vec<V3>; 3], ddt: Option<&Ddt>, solver: &mut dyn LinearSolver) -> (f64, f64) {
    match set.turbulence {
        Turbulence::Laminar => (0.0, 0.0),
        Turbulence::KOmegaSst if set.turb.transition == Transition::None && (set.turb.hybrid == Hybrid::Rans || ddt.is_none()) => solve_sst(mesh, set, bc, f, aux, gu, ddt, solver),
        Turbulence::ReynoldsStress => turb::solve_rsm(mesh, set, f, aux, gu, ddt, solver),
        _ => turb::solve_two_eq(mesh, set, f, aux, gu, ddt, solver),
    }
}

fn momentum_predictor(mesh: &Mesh, set: &Settings, f: &mut Fields, aux: &Aux, a: &LduMatrix, b: &[Vec<f64>], solver: &mut dyn LinearSolver) -> f64 {
    let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p);
    let ni = mesh.n_internal;
    let l = &mesh.owner[..ni];
    let u = &mesh.neighbour[..];
    let (mut num, mut den) = (0.0, 1e-300);
    for c in 0..mesh.dim {
        let rhs: Vec<f64> = (0..mesh.n_cells()).map(|i| b[c][i] - gp[i][c] * mesh.cell_volume[i]).collect();
        let (r, n) = residual_parts(a, l, u, &rhs, &f.u[c]);
        num += r;
        den += n;
        solver.solve(a, l, u, &rhs, &mut f.u[c], &set.u_ctrl);
    }
    num / den
}

/// Pressure correction: returns (initial pressure residual, continuity error, stats of the last solve).
#[allow(clippy::too_many_arguments)]
fn pressure_correction(
    mesh: &Mesh,
    set: &Settings,
    bc: &[PatchBc],
    f: &mut Fields,
    aux: &Aux,
    a: &LduMatrix,
    b: &[Vec<f64>],
    ddt: Option<&Ddt>,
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
    let rau: Vec<f64> = (0..nc).map(|i| mesh.cell_volume[i] / a.diag[i]).collect();
    let mut ra = rau.clone();
    let (_, gp0) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p);
    if simplec {
        let offs = a.offdiag_sum(l, uaddr);
        for i in 0..nc {
            let den = a.diag[i] + offs[i];
            if den > 0.05 * a.diag[i] {
                ra[i] = mesh.cell_volume[i] / den;
            }
        }
    }
    // HbyA
    let mut hbya = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
    let mut tmp = vec![0.0; nc];
    for c in 0..dim {
        a.offdiag_mul(l, uaddr, &f.u[c], &mut tmp);
        for i in 0..nc {
            hbya[c][i] = (b[c][i] - tmp[i]) / a.diag[i];
            if simplec {
                hbya[c][i] += (ra[i] - rau[i]) * gp0[i][c];
            }
        }
    }
    // face reciprocal coefficients
    let mut ra_f = vec![0.0; mesh.n_faces()];
    for fi in 0..ni {
        let w = mesh.weight[fi];
        ra_f[fi] = w * ra[mesh.owner[fi]] + (1.0 - w) * ra[mesh.neighbour[fi]];
    }
    for i in 0..nb {
        ra_f[ni + i] = ra[mesh.owner[ni + i]];
    }
    // phiHbyA (skewness-corrected interpolation of HbyA on skewed meshes)
    let mut phi_h = vec![0.0; mesh.n_faces()];
    // HbyA takes the velocity values on fixed-velocity patches so that the boundary flux is the prescribed one (Jasak 1996)
    let hgrad: Vec<Vec<V3>> = if mesh.skewed { (0..dim).map(|c| ops::grad_and_bvals(mesh, &hbya[c], &aux.ubc[c], set.grad).1).collect() } else { Vec::new() };
    for fi in 0..ni {
        let p = mesh.owner[fi];
        let n = mesh.neighbour[fi];
        let w = mesh.weight[fi];
        let mut hf = [0, 1, 2].map(|c| w * hbya[c][p] + (1.0 - w) * hbya[c][n]);
        if mesh.skewed {
            for c in 0..dim {
                hf[c] += dot(add(scale(hgrad[c][p], w), scale(hgrad[c][n], 1.0 - w)), mesh.skew[fi]);
            }
        }
        phi_h[fi] = dot(hf, mesh.sf[fi]);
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
        for fi in 0..ni {
            let c = match (d.scheme, d.old2) {
                (TimeScheme::Bdf2, Some(o2)) => 2.0 * corr(d.old, fi) - 0.5 * corr(o2, fi),
                _ => corr(d.old, fi),
            };
            phi_h[fi] += ra_f[fi] / d.dt * c;
        }
    }
    set_boundary_fluxes(mesh, bc, aux, &mut phi_h);
    for (pi, patch) in mesh.patches.iter().enumerate() {
        if let PatchBc::Outlet { .. } = bc[pi] {
            for fi in patch.faces() {
                let p = mesh.owner[fi];
                phi_h[fi] = dot([hbya[0][p], hbya[1][p], hbya[2][p]], mesh.sf[fi]);
            }
        }
    }
    // pressure equation with non-orthogonal correctors
    let p_prev = f.p.clone();
    let mut first_res = 0.0;
    let mut stats = SolveStats::default();
    let n_loops = set.n_nonorth + 1;
    for lp in 0..n_loops {
        let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad);
        let mut m = LduMatrix::zeros(nc, ni);
        let mut rhs = vec![0.0; nc];
        let mut nonorth = vec![0.0; mesh.n_faces()];
        for fi in 0..ni {
            let p = mesh.owner[fi];
            let n = mesh.neighbour[fi];
            let g = ra_f[fi] * mesh.dcoef[fi];
            m.diag[p] += g;
            m.diag[n] += g;
            m.upper[fi] -= g;
            m.lower[fi] -= g;
            let w = mesh.weight[fi];
            let gf = add(scale(gp[p], w), scale(gp[n], 1.0 - w));
            let q = ra_f[fi] * dot(gf, mesh.tvec[fi]);
            nonorth[fi] = q;
            rhs[p] += q - phi_h[fi];
            rhs[n] += -q + phi_h[fi];
        }
        for i in 0..nb {
            let fi = ni + i;
            let p = mesh.owner[fi];
            rhs[p] -= phi_h[fi];
            if let Bc::Value(pb) = aux.pbc[i] {
                let g = ra_f[fi] * mesh.dcoef[fi];
                m.diag[p] += g;
                let q = ra_f[fi] * dot(gp[p], mesh.tvec[fi]);
                nonorth[fi] = q;
                rhs[p] += g * pb + q;
            }
        }
        if !aux.has_outlet {
            // reference pressure in cell 0 (p̂ = initial value there)
            let d = m.diag[0];
            rhs[0] += d * p_prev[0];
            m.diag[0] += d;
        }
        if lp == 0 {
            // continuity residual: mass imbalance of the predicted fluxes over the total flux
            let (r, _) = residual_parts(&m, l, uaddr, &rhs, &f.p);
            let tot: f64 = phi_h.iter().map(|v| v.abs()).sum::<f64>() + 1e-300;
            first_res = r / tot;
        }
        let st = solver.solve(&m, l, uaddr, &rhs, &mut f.p, ctrl);
        stats = st;
        if lp + 1 == n_loops {
            // conservative fluxes from the same discrete operator
            for fi in 0..ni {
                let p = mesh.owner[fi];
                let n = mesh.neighbour[fi];
                f.phi[fi] = phi_h[fi] - (ra_f[fi] * mesh.dcoef[fi] * (f.p[n] - f.p[p]) + nonorth[fi]);
            }
            for i in 0..nb {
                let fi = ni + i;
                let p = mesh.owner[fi];
                f.phi[fi] = match aux.pbc[i] {
                    Bc::Value(pb) => phi_h[fi] - (ra_f[fi] * mesh.dcoef[fi] * (pb - f.p[p]) + nonorth[fi]),
                    Bc::Gradient(_) => phi_h[fi],
                };
            }
        }
    }
    // continuity error
    let mut div = vec![0.0; nc];
    let mut thr = 0.0;
    for fi in 0..mesh.n_faces() {
        div[mesh.owner[fi]] += f.phi[fi];
        if fi < ni {
            div[mesh.neighbour[fi]] -= f.phi[fi];
        }
        thr += f.phi[fi].abs();
    }
    let cont = div.iter().map(|d| d.abs()).sum::<f64>() / thr.max(1e-300);
    // explicit pressure relaxation and momentum corrector
    if alpha_p < 1.0 {
        for i in 0..nc {
            f.p[i] = p_prev[i] + alpha_p * (f.p[i] - p_prev[i]);
        }
    }
    let (_, gp) = ops::grad_and_bvals(mesh, &f.p, &aux.pbc, set.grad_p);
    for c in 0..dim {
        for i in 0..nc {
            f.u[c][i] = hbya[c][i] - ra[i] * gp[i][c];
        }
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
#[allow(clippy::too_many_arguments)]
fn solve_sst(mesh: &Mesh, set: &Settings, bc: &[PatchBc], f: &mut Fields, aux: &Aux, gu: &[Vec<V3>; 3], ddt: Option<&Ddt>, solver: &mut dyn LinearSolver) -> (f64, f64) {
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
    let mut gam = vec![nu; mesh.n_faces()];
    let sig_face = |sig: &dyn Fn(usize) -> f64, gam: &mut Vec<f64>| {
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
    sig_face(&|c: usize| sst::blend(f1[c], sst::ALPHA_W1, sst::ALPHA_W2), &mut gam);
    let mut a = LduMatrix::zeros(nc, ni);
    let mut b = vec![vec![0.0; nc]];
    {
        let t = Transport { flux: Some(&f.phi), gamma: Some(&gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &t, &[&f.omega], &[&gw], &[&aux.wbc], &mut a, &mut b);
        if let Some(d) = ddt {
            let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.omega.as_slice()]);
            ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.omega], o2.as_deref(), &mut a, &mut b);
        }
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        let w = f.omega[i].max(1e-300);
        let (_, f2) = sst::f1_f2(f.k[i], w, aux.y[i], nu, cd[i]);
        let gamma = sst::blend(f1[i], sst::GAMMA1, sst::GAMMA2);
        let beta = sst::blend(f1[i], sst::BETA1, sst::BETA2);
        let gbynu = s2[i].min((sst::C1 / sst::A1) * sst::BETA_STAR * w * (sst::A1 * w).max(sst::B1 * f2 * s2[i].sqrt()));
        b[0][i] += gamma * gbynu * v;
        a.diag[i] += beta * w * v;
        // cross diffusion (1 − F1) CD_kω: explicit when positive, implicit sink when negative
        let cdt = (1.0 - f1[i]) * cd[i];
        if cdt >= 0.0 {
            b[0][i] += cdt * v;
        } else {
            a.diag[i] += -cdt / w * v;
        }
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[&f.omega], &mut a, &mut b);
    }
    ops::fix_cells(mesh, &w_fix, &mut a, &mut b[0]);
    let (rn, rd) = residual_parts(&a, l, uaddr, &b[0], &f.omega);
    solver.solve(&a, l, uaddr, &b[0], &mut f.omega, &set.s_ctrl);
    let res_w = rn / rd;
    for v in f.omega.iter_mut() {
        if !(v.is_finite()) || *v < 1e-10 {
            *v = 1e-10;
        }
    }
    // ---- k equation
    sig_face(&|c: usize| sst::blend(f1[c], sst::ALPHA_K1, sst::ALPHA_K2), &mut gam);
    let mut a = LduMatrix::zeros(nc, ni);
    let mut b = vec![vec![0.0; nc]];
    {
        let t = Transport { flux: Some(&f.phi), gamma: Some(&gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &t, &[&f.k], &[&gk], &[&aux.kbc], &mut a, &mut b);
        if let Some(d) = ddt {
            let o2: Option<Vec<&[f64]>> = d.old2.map(|o| vec![o.k.as_slice()]);
            ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.k], o2.as_deref(), &mut a, &mut b);
        }
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        let pk = g[i].min(sst::C1 * sst::BETA_STAR * f.k[i].max(0.0) * f.omega[i]);
        b[0][i] += pk * v;
        a.diag[i] += sst::BETA_STAR * f.omega[i] * v;
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[&f.k], &mut a, &mut b);
    }
    let (rn, rd) = residual_parts(&a, l, uaddr, &b[0], &f.k);
    solver.solve(&a, l, uaddr, &b[0], &mut f.k, &set.s_ctrl);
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
fn solve_energy(mesh: &Mesh, set: &Settings, f: &mut Fields, aux: &Aux, ddt: Option<&Ddt>, solver: &mut dyn LinearSolver) -> f64 {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let a_mol = nu / set.pr();
    let turb = set.turbulent();
    let mut gam = vec![a_mol; mesh.n_faces()];
    if turb {
        for fi in 0..ni {
            let w = mesh.weight[fi];
            gam[fi] = a_mol + (w * f.nut[mesh.owner[fi]] + (1.0 - w) * f.nut[mesh.neighbour[fi]]) / set.prt;
        }
        for i in 0..mesh.n_boundary() {
            let fi = ni + i;
            let p = mesh.owner[fi];
            gam[fi] = if aux.wall_faces_of[p].contains(&fi) { a_mol + f.nut_wall[i] / set.prt } else { a_mol + f.nut[p] / set.prt };
        }
    }
    let (_, gt) = ops::grad_and_bvals(mesh, &f.t, &aux.tbc, set.grad);
    let mut a = LduMatrix::zeros(nc, ni);
    let mut b = vec![vec![0.0; nc]];
    let t = Transport { flux: Some(&f.phi), gamma: Some(&gam), scheme: set.scheme, bounded: ddt.is_none(), nonorth: true };
    ops::assemble_transport(mesh, &t, &[&f.t], &[&gt], &[&aux.tbc], &mut a, &mut b);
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
        ops::add_ddt(mesh, d.dt, d.scheme, &[&d.old.t], o2.as_deref(), &mut a, &mut b);
    } else {
        ops::relax(mesh, set.alpha_t, &[&f.t], &mut a, &mut b);
    }
    let (rn, rd) = residual_parts(&a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &f.t);
    solver.solve(&a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &mut f.t, &set.s_ctrl);
    rn / rd
}
