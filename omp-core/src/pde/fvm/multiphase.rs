//! Eulerian–Eulerian two-fluid model of a continuous phase (c, liquid) and a dispersed phase (d,
//! bubbles, drops or particles) on unstructured finite-volume meshes (2D and 3D): volume fractions,
//! one momentum equation per phase coupled by interfacial drag, a shared pressure, and interphase
//! mass transfer (wall boiling, cavitation, condensation).
//!
//! # Equations
//!
//! Incompressible phases k ∈ {c, d}, α_c + α_d = 1 (Ishii & Hibiki 2011, *Thermo-Fluid Dynamics of
//! Two-Phase Flow*, ch. 9):
//!
//! ```text
//!   ∂α_k/∂t + ∇·(α_k u_k) = Γ_k / ρ_k                                  Γ_d = −Γ_c = Γ [kg/(m³·s)]
//!   α_k ρ_k (∂u_k/∂t + u_k·∇u_k) = −α_k ∇p + ∇·(α_k μ_k ∇u_k) + α_k ρ_k g
//!                                   + K (u_j − u_k) + Γ_kj⁺ (u_j − u_k)
//! ```
//!
//! p the shared pressure [Pa], K the drag exchange coefficient [kg/(m³·s)], Γ_kj⁺ ≥ 0 the mass phase
//! k gains from phase j (carrying the momentum of j). The momentum equations are in the
//! non-conservative form (the phase continuity subtracted), which keeps a uniform phase velocity a
//! solution of the discrete equations independently of the discrete continuity residual.
//!
//! Drag of Schiller & Naumann (1935, Z. Ver. Dtsch. Ing. 77:318), with the interfacial area density
//! 6 α_d α_c / d of spherical particles (Ishii & Hibiki 2011, ch. 4):
//!
//! ```text
//!   K = ¾ C_D α_d α_c ρ_c |u_d − u_c| / d,   C_D = 24/Re (1 + 0.15 Re^0.687) (Re ≤ 1000), 0.44 above,
//!   Re = ρ_c |u_d − u_c| d / μ_c
//! ```
//!
//! With this K the slip of a uniform bubbly column at rest is the single-particle terminal
//! velocity, ¾ C_D ρ_c u_r² / d = (ρ_c − ρ_d) g, for every α (the α_c factor cancels the hindrance
//! of the mixture density in the pressure gradient).
//!
//! # Numerics: phase-coupled SIMPLE with partial elimination
//!
//! Per time step (implicit Euler, explicit volume fractions):
//!
//! 1. Face volume fractions α_k,f upwind with respect to the phase fluxes of the last step.
//! 2. Momentum matrices a_k u_k = H_k (upwind / linear-upwind convection of the mass flux
//!    ρ_k α_k,f F_k, diffusion α_k,f μ_k, time term, implicit drag K V and mass-transfer momentum on
//!    the diagonal).
//! 3. Partial elimination of the drag coupling (Spalding 1980, in *Recent Advances in Numerical
//!    Methods in Fluids*, Pineridge; Karema & Lo 1999, Comput. Fluids 28:323): solving the 2 × 2
//!    cell system [[a_c, −KV], [−KV, a_d]] for the two velocities gives
//!    u_k = HbyA_k − rAU_k ∇p + gq_k g with
//!    ```text
//!      det = a_c a_d − (KV)²
//!      HbyA_c = (a_d H_c + KV H_d)/det,   rAU_c = V (a_d α_c + KV α_d)/det,
//!      gq_c = V (a_d α_c ρ_c + KV α_d ρ_d)/det           (and c ↔ d)
//!    ```
//!    so that a large drag (small bubbles, K V ≫ a_k) couples the phases implicitly and the
//!    pressure equation sees the mixture mobility.
//! 4. Rhie–Chow phase fluxes F_k = (HbyA_k)_f·S + (gq_k)_f g·S − (rAU_k)_f [(p_N − p_P)|E|/|d| + (∇p)_f·T]
//!    (gravity at the faces, so hydrostatic equilibrium has no spurious fluxes), and the pressure
//!    equation from the sum of the phase volume balances, Σ_f Σ_k α_k,f F_k = Γ V (1/ρ_d − 1/ρ_c).
//! 5. Explicit update α_k ← α_k − Δt/V Σ_f α_k,f F_k + Δt Γ_k/ρ_k with the same face values as the
//!    pressure equation: each phase volume is conserved exactly, and α_c + α_d stays 1 to the
//!    tolerance of the pressure solve; α_k stays non-negative for Courant numbers
//!    Δt Σ_out F_k / V ≤ 1 ([`TwoFluid::courant`]).
//! 6. Cell velocities from the corrected pressure gradient.
//!
//! A residual phase fraction α_res floors the phase inertia and the drag where a phase is absent
//! (the momentum equation of an absent phase would otherwise be singular).
//!
//! The drag force K(|u_r|) u_r is linearised by one Newton step about the last relative velocity,
//! K u_r ≈ K (1 + s) u_r^{n+1} − K s u_r^n with s = d ln K / d ln |u_r| (0 Stokes, 1 Newton regime,
//! 0.687·0.15 Re^0.687/(1 + 0.15 Re^0.687) Schiller–Naumann). Without it the lagged quadratic drag of
//! the Newton regime (K ∝ |u_r|) maps u_r^{n+1} = B/(c u_r^n), a neutrally stable two-step cycle. The
//! steady state is unchanged.
//!
//! # Liquid energy and phase change (subcooled boiling)
//!
//! With [`TwoFluid::enable_boiling`] the vapour (dispersed phase) is at saturation, h_v = h_l,sat +
//! h_lv, and the liquid temperature T_l obeys (non-conservative form, liquid enthalpy c_p T):
//!
//! ```text
//!   α_l ρ_l c_p (∂T_l/∂t + u_l·∇T_l) = ∇·(α_l k_eff ∇T_l) + q_lw + Γ_w c_p (T_l − T_l*)
//!                                       − Γ_b [h_lv + c_p (T_sat − T_l)]
//! ```
//!
//! * wall: the RPI partition ([`super::wall_boiling`]) of each heated wall area A_w at the cell
//!   temperature T_l* = T_l^n gives the liquid heat q_lw = (q_c + q_q) A_w / V and the evaporation
//!   Γ_w = ṁ'' A_w / V with ṁ'' = q_e / (h_lv + c_p (T_sat − T_l*));
//! * bulk: Ranz–Marshall interfacial heat transfer h_i on the area 6 α_v / d gives
//!   Γ_b = 6 h_i α_v (T_l − T_sat) / (d h_lv) (condensation < 0 in subcooled liquid, evaporation > 0
//!   in superheated liquid), with the subcooling-dependent bubble diameter;
//! * k_eff = k_l + ρ_l c_p ν_t / Pr_t.
//!
//! The source terms are the non-conservative form of the conservative balance in which the vapour
//! leaves (or joins) the liquid with the saturated-vapour enthalpy and the wall supplies q_w A_w, so
//! the mixture energy Σ_k α_k ρ_k h_k is conserved exactly by the discrete equations, at every time
//! step: [`EnergyAudit`] reports the wall heat, the enthalpy outflows of both phases and the change
//! of the stored enthalpy, whose difference is the linear-solver tolerance.
//!
//! Time integration: wall partition, bubble diameter and h_i from the old state; condensation
//! implicit in the vapour fraction, Γ_b = −λ α_v^{n+1} with λ = 6 h_i (T_sat − T_l^n)/(d h_lv) ≥ 0,
//! which is stable for any Δt (the condensation time ρ_v/λ of 10 µm bubbles is ~10⁻⁵ s). The
//! dispersed-phase update α_v^{n+1} = (α_v^n − Δt D_v + Δt Γ_x/ρ_v)/(1 + Δt λ/ρ_v) (D_k the flux
//! divergence, Γ_x the explicit evaporation) and the continuous-phase update with the resulting Γ
//! sum to one when the pressure equation is
//!
//! ```text
//!   Σ_f (α_l,f F_l + β_P α_v,f F_v) = V [(α_l^n + β_P α_v^n − 1)/Δt + Γ_x (β_P/ρ_v − 1/ρ_l)],
//!   β_P = (1 + Δt λ/ρ_l)/(1 + Δt λ/ρ_v)
//! ```
//!
//! (non-symmetric where λ > 0, solved with BiCGStab; β = 1 recovers the plain volume balance, with
//! the drift (α_l^n + α_v^n − 1) removed each step). The energy equation is then solved implicitly
//! with the new fluxes and the realised Γ.

use super::linalg::{LduMatrix, LinearSolver, PBiCgStab, Pcg, SolverControl};
use super::mesh::{Mesh, V3, add, dot, scale, sub};
use super::ops::{self, Bc, ConvScheme, GradScheme, Transport};
use super::wall_boiling::{self, BoilingFluid, Partition, RpiParams};

/// Material of one phase.
#[derive(Clone, Copy, Debug)]
pub struct Phase {
    /// density [kg/m³]
    pub rho: f64,
    /// dynamic viscosity [Pa·s]
    pub mu: f64,
}

/// Drag law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drag {
    /// Schiller & Naumann (1933)
    SchillerNaumann,
    /// Stokes drag, C_D = 24/Re
    Stokes,
    /// constant exchange coefficient K [kg/(m³·s)]
    Constant(f64),
}

/// Schiller–Naumann drag coefficient times the slip speed, C_D |u_r| [m/s] (finite at Re → 0).
#[inline]
pub fn cd_times_slip(ur: f64, rho_c: f64, mu_c: f64, d: f64, drag: Drag) -> f64 {
    let ur = ur.abs();
    let re = rho_c * ur * d / mu_c;
    let stokes = 24.0 * mu_c / (rho_c * d);
    match drag {
        Drag::Stokes => stokes,
        Drag::SchillerNaumann => {
            if re <= 1000.0 {
                stokes * (1.0 + 0.15 * re.powf(0.687))
            } else {
                0.44 * ur
            }
        }
        Drag::Constant(_) => 0.0,
    }
}

/// d ln K / d ln |u_r| of the drag law (Newton linearisation of the drag force).
#[inline]
pub fn drag_slope(ur: f64, rho_c: f64, mu_c: f64, d: f64, drag: Drag) -> f64 {
    match drag {
        Drag::SchillerNaumann => {
            let re = rho_c * ur.abs() * d / mu_c;
            if re > 1000.0 {
                1.0
            } else {
                let x = 0.15 * re.powf(0.687);
                0.687 * x / (1.0 + x)
            }
        }
        Drag::Stokes | Drag::Constant(_) => 0.0,
    }
}

/// Bubble diameter of a boiling flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BubbleSize {
    /// [`TwoFluidSettings::diameter`] everywhere
    Fixed,
    /// from the local subcooling, [`wall_boiling::bubble_diameter_subcooling`] [m, m, K]
    Subcooling { d_min: f64, d_max: f64, dt_max: f64 },
}

impl BubbleSize {
    /// Linear interpolation of Kurul & Podowski (1991): 0.15 mm at 13.5 K subcooling, 1 mm at saturation.
    pub fn subcooling_default() -> Self {
        BubbleSize::Subcooling { d_min: 1.5e-4, d_max: 1.0e-3, dt_max: 13.5 }
    }
}

/// Where a heated wall is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeatedRegion {
    /// wall faces of a patch (multi-dimensional model; the wall cell temperature is the near-wall
    /// liquid temperature of the partition, which is the Egorov & Menter (2004) choice when the cell
    /// centre is near y⁺ ≈ 250)
    Patch(usize),
    /// area-averaged channel (1D model along the axis): every cell has the wall area P/A·V, with the
    /// wetted perimeter over the flow area P/A [1/m] (4/D for a tube); T_l is the bulk temperature,
    /// consistent with a bulk single-phase coefficient such as Dittus–Boelter
    Channel { perimeter_over_area: f64 },
}

/// A heated wall with an imposed heat flux.
#[derive(Clone, Copy, Debug)]
pub struct HeatedWall {
    pub region: HeatedRegion,
    /// wall heat flux into the fluid [W/m²]
    pub q_w: f64,
    /// single-phase liquid heat transfer coefficient of the partition [W/(m²·K)]
    pub h_c: f64,
}

/// Liquid energy equation and phase change of a subcooled boiling two-fluid flow (liquid =
/// continuous phase, vapour = dispersed phase).
#[derive(Clone, Debug)]
pub struct BoilingSettings {
    /// saturation properties; ρ_l and ρ_v must equal the phase densities of [`TwoFluidSettings`]
    pub fluid: BoilingFluid,
    pub rpi: RpiParams,
    pub bubble: BubbleSize,
    /// Ranz–Marshall bulk condensation (and evaporation of superheated liquid)
    pub condensation: bool,
    /// liquid temperature of inlets [K]
    pub t_inlet: f64,
    /// turbulent Prandtl number of the eddy conductivity
    pub pr_t: f64,
    pub walls: Vec<HeatedWall>,
}

/// One heated wall element (a face, or a cell of a channel) and its last partition.
#[derive(Clone, Copy, Debug)]
pub struct WallSite {
    pub cell: usize,
    /// heated area [m²]
    pub area: f64,
    /// index into [`BoilingSettings::walls`]
    pub wall: usize,
    pub part: Partition,
}

/// Mixture energy balance of the last step [W], enthalpies relative to saturated liquid.
#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyAudit {
    /// heat supplied by the walls
    pub wall: f64,
    /// net enthalpy outflow of the liquid (convection and conduction through the boundary)
    pub out_liquid: f64,
    /// net enthalpy outflow of the vapour
    pub out_vapour: f64,
    /// rate of change of the stored enthalpy Σ (α_l ρ_l c_p (T_l − T_sat) + α_v ρ_v h_lv) V
    pub storage: f64,
}

impl EnergyAudit {
    /// wall − outflows − storage [W] (zero up to the solver tolerance)
    pub fn residual(&self) -> f64 {
        self.wall - self.out_liquid - self.out_vapour - self.storage
    }
}

/// Boiling state of a [`TwoFluid`] solver.
#[derive(Clone, Debug)]
pub struct Boiling {
    pub set: BoilingSettings,
    pub sites: Vec<WallSite>,
    pub audit: EnergyAudit,
}

/// Boundary condition of one patch.
#[derive(Clone, Copy, Debug)]
pub enum TfBc {
    /// dispersed volume fraction and the velocities of both phases [m/s]
    Inlet { alpha_d: f64, u_c: V3, u_d: V3 },
    /// static pressure [Pa]; dispersed fraction of any backflow
    Outlet { p: f64, alpha_d_backflow: f64 },
    /// impermeable wall: no slip for the continuous phase, free slip for the dispersed phase if
    /// `slip_dispersed`
    Wall { slip_dispersed: bool },
    /// symmetry plane (free slip for both phases)
    Symmetry,
}

#[derive(Clone, Debug)]
pub struct TwoFluidSettings {
    /// continuous phase
    pub cont: Phase,
    /// dispersed phase
    pub disp: Phase,
    /// bubble / particle diameter [m]
    pub diameter: f64,
    pub drag: Drag,
    /// gravity [m/s²]
    pub gravity: V3,
    pub scheme: ConvScheme,
    /// residual volume fraction of the inertia and drag terms
    pub alpha_residual: f64,
    /// outer (PIMPLE) iterations per time step
    pub n_outer: usize,
    pub p_ctrl: SolverControl,
    pub u_ctrl: SolverControl,
    /// eddy viscosity of the continuous phase per cell [m²/s] (frozen, optional)
    pub nut_c: Option<Vec<f64>>,
}

impl Default for TwoFluidSettings {
    fn default() -> Self {
        TwoFluidSettings {
            cont: Phase { rho: 998.0, mu: 1.0e-3 },
            disp: Phase { rho: 1.2, mu: 1.8e-5 },
            diameter: 2e-3,
            drag: Drag::SchillerNaumann,
            gravity: [0.0, -9.81, 0.0],
            scheme: ConvScheme::Upwind,
            alpha_residual: 1e-6,
            n_outer: 1,
            p_ctrl: SolverControl { tol: 1e-12, rel_tol: 0.0, max_iter: 2000 },
            u_ctrl: SolverControl { tol: 1e-12, rel_tol: 0.0, max_iter: 200 },
            nut_c: None,
        }
    }
}

impl TwoFluidSettings {
    /// Terminal slip speed |u_d − u_c| of a single dispersed particle under gravity [m/s]:
    /// K u_r = α_d α_c (ρ_c − ρ_d) |g| with the drag law, by fixed-point iteration on Re.
    pub fn terminal_slip(&self) -> f64 {
        let g = dot(self.gravity, self.gravity).sqrt();
        let (rc, mc, d) = (self.cont.rho, self.cont.mu, self.diameter);
        let drho = (rc - self.disp.rho).abs();
        if let Drag::Constant(k) = self.drag {
            // K u_r = α_d α_c Δρ g has no α-independent slip; report the dilute limit with K / α_d
            return drho * g / k.max(1e-300);
        }
        // 3/4 ρ_c (C_D u_r) u_r / d = Δρ g: bisection in u_r (monotone)
        let f = |u: f64| 0.75 * rc * cd_times_slip(u, rc, mc, d, self.drag) * u / d - drho * g;
        let (mut lo, mut hi) = (0.0, 1.0);
        while f(hi) < 0.0 && hi < 1e6 {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if f(m) > 0.0 {
                hi = m;
            } else {
                lo = m;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Two-fluid solver state.
pub struct TwoFluid {
    pub mesh: Mesh,
    pub set: TwoFluidSettings,
    pub bc: Vec<TfBc>,
    /// volume fractions [continuous, dispersed]
    pub alpha: [Vec<f64>; 2],
    /// phase velocities [phase][component][cell] [m/s]
    pub u: [[Vec<f64>; 3]; 2],
    /// pressure [Pa]
    pub p: Vec<f64>,
    /// phase volume fluxes u_k·S through every face [m³/s] (out of the owner)
    pub phi: [Vec<f64>; 2],
    /// interphase mass transfer continuous → dispersed per cell [kg/(m³·s)] (evaporation > 0); an
    /// input without boiling, the realised rate of the last step with boiling
    pub mass_transfer: Vec<f64>,
    /// liquid (continuous-phase) temperature [K], used with boiling
    pub t_l: Vec<f64>,
    /// dispersed-phase diameter per cell [m]
    pub d_bubble: Vec<f64>,
    /// liquid energy and phase change (None: isothermal, `mass_transfer` given)
    pub boiling: Option<Boiling>,
    pub time: f64,
    pub p_solver: Box<dyn LinearSolver>,
    pub a_solver: Box<dyn LinearSolver>,
    face_patch: Vec<usize>,
    has_outlet: bool,
}

/// Phase-change terms of one time step (per cell).
struct PhaseChangeTerms {
    /// explicit mass transfer c → d [kg/(m³·s)] (wall evaporation, bulk evaporation, or the input)
    gx: Vec<f64>,
    /// implicit condensation coefficient λ ≥ 0, Γ_b = −λ α_d^{n+1} [kg/(m³·s)]
    lam: Vec<f64>,
    /// wall heat into the liquid [W/m³]
    q_liq: Vec<f64>,
    /// wall evaporation [kg/(m³·s)]
    gw: Vec<f64>,
}

fn phase_props(set: &TwoFluidSettings, k: usize) -> Phase {
    if k == 0 { set.cont } else { set.disp }
}

impl TwoFluid {
    /// Sets up the solver with uniform initial fractions and velocities, hydrostatic pressure is
    /// built up by the first steps.
    pub fn new(
        mesh: Mesh,
        set: TwoFluidSettings,
        bc: Vec<TfBc>,
        alpha_d0: f64,
        u_c0: V3,
        u_d0: V3,
    ) -> Result<Self, String> {
        if bc.len() != mesh.patches.len() {
            return Err(format!("two-fluid: {} boundary conditions for {} patches", bc.len(), mesh.patches.len()));
        }
        if set.cont.rho <= 0.0 || set.disp.rho <= 0.0 || set.cont.mu <= 0.0 || set.disp.mu <= 0.0 || set.diameter <= 0.0
        {
            return Err("two-fluid: densities, viscosities and the diameter must be positive".into());
        }
        if !(0.0..=1.0).contains(&alpha_d0) {
            return Err("two-fluid: initial volume fraction must be in [0, 1]".into());
        }
        let nc = mesh.n_cells();
        let ni = mesh.n_internal;
        let mut face_patch = vec![0usize; mesh.n_boundary()];
        for (pi, p) in mesh.patches.iter().enumerate() {
            for f in p.faces() {
                face_patch[f - ni] = pi;
            }
        }
        if let Some(n) = &set.nut_c
            && n.len() != nc
        {
            return Err("two-fluid: eddy viscosity needs one value per cell".into());
        }
        let has_outlet = bc.iter().any(|b| matches!(b, TfBc::Outlet { .. }));
        let z = if mesh.dim == 3 { 1.0 } else { 0.0 };
        let mut s = TwoFluid {
            alpha: [vec![1.0 - alpha_d0; nc], vec![alpha_d0; nc]],
            u: [
                [vec![u_c0[0]; nc], vec![u_c0[1]; nc], vec![z * u_c0[2]; nc]],
                [vec![u_d0[0]; nc], vec![u_d0[1]; nc], vec![z * u_d0[2]; nc]],
            ],
            p: vec![0.0; nc],
            phi: [vec![0.0; mesh.n_faces()], vec![0.0; mesh.n_faces()]],
            mass_transfer: vec![0.0; nc],
            t_l: vec![0.0; nc],
            d_bubble: vec![set.diameter; nc],
            boiling: None,
            time: 0.0,
            p_solver: Box::new(Pcg),
            a_solver: Box::new(PBiCgStab),
            face_patch,
            has_outlet,
            mesh,
            set,
            bc,
        };
        for k in 0..2 {
            let ubc = s.velocity_bcs(k);
            for f in 0..s.mesh.n_faces() {
                let o = s.mesh.owner[f];
                let uf: V3 = if f < ni {
                    let n = s.mesh.neighbour[f];
                    let w = s.mesh.weight[f];
                    [0, 1, 2].map(|c| w * s.u[k][c][o] + (1.0 - w) * s.u[k][c][n])
                } else {
                    [0, 1, 2].map(|c| ubc[c][f - ni].value(s.u[k][c][o], 0.0))
                };
                s.phi[k][f] = dot(uf, s.mesh.sf[f]);
            }
            s.fix_boundary_fluxes(k, &ubc);
        }
        Ok(s)
    }

    fn velocity_bcs(&self, k: usize) -> [Vec<Bc>; 3] {
        let m = &self.mesh;
        let ni = m.n_internal;
        let nb = m.n_boundary();
        let mut out = [vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb], vec![Bc::Gradient(0.0); nb]];
        for i in 0..nb {
            let f = ni + i;
            let o = m.owner[f];
            let slip = |out: &mut [Vec<Bc>; 3]| {
                let n = m.normal(f);
                let up = [self.u[k][0][o], self.u[k][1][o], self.u[k][2][o]];
                let ut = sub(up, scale(n, dot(up, n)));
                for c in 0..3 {
                    out[c][i] = Bc::Value(ut[c]);
                }
            };
            match self.bc[self.face_patch[i]] {
                TfBc::Inlet { u_c, u_d, .. } => {
                    let u = if k == 0 { u_c } else { u_d };
                    for c in 0..3 {
                        out[c][i] = Bc::Value(u[c]);
                    }
                }
                TfBc::Outlet { .. } => {}
                TfBc::Wall { slip_dispersed } => {
                    if k == 1 && slip_dispersed {
                        slip(&mut out);
                    } else {
                        for c in 0..3 {
                            out[c][i] = Bc::Value(0.0);
                        }
                    }
                }
                TfBc::Symmetry => slip(&mut out),
            }
        }
        out
    }

    /// Fixed fluxes of inlet, wall and symmetry faces.
    fn fix_boundary_fluxes(&mut self, k: usize, ubc: &[Vec<Bc>; 3]) {
        let ni = self.mesh.n_internal;
        for i in 0..self.mesh.n_boundary() {
            let f = ni + i;
            match self.bc[self.face_patch[i]] {
                TfBc::Inlet { .. } => {
                    let ub = [0, 1, 2].map(|c| if let Bc::Value(v) = ubc[c][i] { v } else { 0.0 });
                    self.phi[k][f] = dot(ub, self.mesh.sf[f]);
                }
                TfBc::Outlet { .. } => {}
                _ => self.phi[k][f] = 0.0,
            }
        }
    }

    /// Mixture density α_c ρ_c + α_d ρ_d per cell [kg/m³].
    pub fn mixture_density(&self) -> Vec<f64> {
        (0..self.mesh.n_cells())
            .map(|c| self.alpha[0][c] * self.set.cont.rho + self.alpha[1][c] * self.set.disp.rho)
            .collect()
    }

    fn pressure_bcs(&self) -> Vec<Bc> {
        let m = &self.mesh;
        let ni = m.n_internal;
        let rm = self.mixture_density();
        (0..m.n_boundary())
            .map(|i| match self.bc[self.face_patch[i]] {
                TfBc::Outlet { p, .. } => Bc::Value(p),
                // hydrostatic normal gradient on impermeable / fixed-flux faces
                _ => Bc::Gradient(rm[m.owner[ni + i]] * dot(self.set.gravity, m.normal(ni + i))),
            })
            .collect()
    }

    /// Largest phase Courant number Δt Σ_out F_k / V.
    pub fn courant(&self, dt: f64) -> f64 {
        let m = &self.mesh;
        let mut co = 0.0f64;
        for k in 0..2 {
            let mut out = vec![0.0; m.n_cells()];
            for f in 0..m.n_faces() {
                let fl = self.phi[k][f];
                if fl > 0.0 {
                    out[m.owner[f]] += fl;
                } else if f < m.n_internal {
                    out[m.neighbour[f]] -= fl;
                }
            }
            for c in 0..m.n_cells() {
                co = co.max(dt * out[c] / m.cell_volume[c]);
            }
        }
        co
    }

    /// Drag exchange coefficient K per cell [kg/(m³·s)].
    pub fn drag_coefficient(&self) -> Vec<f64> {
        let s = &self.set;
        let ar = s.alpha_residual;
        (0..self.mesh.n_cells())
            .map(|c| {
                let ur = [0, 1, 2].map(|i| self.u[1][i][c] - self.u[0][i][c]);
                let urm = dot(ur, ur).sqrt();
                let fr = self.alpha[1][c].max(ar) * self.alpha[0][c].max(ar);
                match s.drag {
                    Drag::Constant(k) => k * fr,
                    _ => {
                        let d = self.d_bubble[c];
                        0.75 * s.cont.rho * cd_times_slip(urm, s.cont.rho, s.cont.mu, d, s.drag) / d * fr
                    }
                }
            })
            .collect()
    }

    /// One time step Δt [s]. Returns the largest |α_c + α_d − 1| after the step.
    pub fn step(&mut self, dt: f64) -> Result<f64, String> {
        let nc = self.mesh.n_cells();
        let ni = self.mesh.n_internal;
        let nb = self.mesh.n_boundary();
        let nf = self.mesh.n_faces();
        let dim = self.mesh.dim;
        let ar = self.set.alpha_residual;
        let g = self.set.gravity;
        let alpha_o = self.alpha.clone();
        let u_o = self.u.clone();
        // face volume fractions, upwind with respect to the fluxes of the last step
        let mut af = [vec![0.0; nf], vec![0.0; nf]];
        for k in 0..2 {
            for f in 0..nf {
                let o = self.mesh.owner[f];
                let fl = self.phi[k][f];
                af[k][f] = if f < ni {
                    if fl >= 0.0 { alpha_o[k][o] } else { alpha_o[k][self.mesh.neighbour[f]] }
                } else {
                    match self.bc[self.face_patch[f - ni]] {
                        TfBc::Inlet { alpha_d, .. } => {
                            if k == 1 {
                                alpha_d
                            } else {
                                1.0 - alpha_d
                            }
                        }
                        TfBc::Outlet { alpha_d_backflow, .. } => {
                            if fl >= 0.0 {
                                alpha_o[k][o]
                            } else if k == 1 {
                                alpha_d_backflow
                            } else {
                                1.0 - alpha_d_backflow
                            }
                        }
                        _ => alpha_o[k][o],
                    }
                };
            }
        }
        // momentum exchange of the mass transfer: realised rate of the last step (explicit)
        let gamma_mt = self.mass_transfer.clone();
        // phase change for this step: explicit part Γ_x and implicit condensation coefficient λ
        let t_o = self.t_l.clone();
        let pc = match self.boiling.take() {
            Some(mut b) => {
                let r = self.phase_change_closures(&mut b, dt, &alpha_o, &t_o);
                self.boiling = Some(b);
                r
            }
            None => PhaseChangeTerms {
                gx: self.mass_transfer.clone(),
                lam: vec![0.0; nc],
                q_liq: vec![0.0; nc],
                gw: vec![0.0; nc],
            },
        };
        let e0 = self.stored_enthalpy();
        let mut hbya = [[vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]], [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]]];
        let mut rau = [vec![0.0; nc], vec![0.0; nc]];
        let mut gq = [vec![0.0; nc], vec![0.0; nc]];
        for _outer in 0..self.set.n_outer.max(1) {
            // Newton-linearised drag: implicit K (1 + s), explicit −K s u_r^n
            let kd0 = self.drag_coefficient();
            let mut kd = vec![0.0; nc];
            let mut kx = vec![0.0; nc];
            for c in 0..nc {
                let ur = [0, 1, 2].map(|i| self.u[1][i][c] - self.u[0][i][c]);
                let sl = drag_slope(
                    dot(ur, ur).sqrt(),
                    self.set.cont.rho,
                    self.set.cont.mu,
                    self.d_bubble[c],
                    self.set.drag,
                );
                kd[c] = kd0[c] * (1.0 + sl);
                kx[c] = kd0[c] * sl;
            }
            let mut diag = [vec![0.0; nc], vec![0.0; nc]];
            let mut hk = [[vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]], [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]]];
            for k in 0..2 {
                let ph = phase_props(&self.set, k);
                let ubc = self.velocity_bcs(k);
                let mesh = &self.mesh;
                let mf: Vec<f64> = (0..nf).map(|f| ph.rho * af[k][f] * self.phi[k][f]).collect();
                let mut gam = vec![0.0; nf];
                for f in 0..nf {
                    let o = mesh.owner[f];
                    let (al, nt) = if f < ni {
                        let n = mesh.neighbour[f];
                        let w = mesh.weight[f];
                        let nt = match (&self.set.nut_c, k) {
                            (Some(v), 0) => w * v[o] + (1.0 - w) * v[n],
                            _ => 0.0,
                        };
                        (w * alpha_o[k][o] + (1.0 - w) * alpha_o[k][n], nt)
                    } else {
                        let nt = match (&self.set.nut_c, k) {
                            (Some(v), 0) => v[o],
                            _ => 0.0,
                        };
                        (alpha_o[k][o], nt)
                    };
                    gam[f] = al.max(ar) * (ph.mu + ph.rho * nt);
                }
                let grads: Vec<Vec<V3>> = (0..dim)
                    .map(|c| ops::grad_and_bvals(mesh, &self.u[k][c], &ubc[c], GradScheme::LeastSquares).1)
                    .collect();
                let mut a = LduMatrix::zeros(nc, ni);
                let mut b = vec![vec![0.0; nc]; dim];
                {
                    let fields: Vec<&[f64]> = (0..dim).map(|c| self.u[k][c].as_slice()).collect();
                    let gr: Vec<&[V3]> = (0..dim).map(|c| grads[c].as_slice()).collect();
                    let bcs: Vec<&[Bc]> = (0..dim).map(|c| ubc[c].as_slice()).collect();
                    let t = Transport {
                        flux: Some(&mf),
                        gamma: Some(&gam),
                        scheme: self.set.scheme,
                        bounded: true,
                        nonorth: true,
                    };
                    ops::assemble_transport(mesh, &t, &fields, &gr, &bcs, &mut a, &mut b);
                }
                for c in 0..nc {
                    let v = mesh.cell_volume[c];
                    let r = alpha_o[k][c].max(ar) * ph.rho * v / dt;
                    a.diag[c] += r + kd[c] * v;
                    // mass gained from the other phase carries that phase's velocity
                    let gain = if k == 1 { gamma_mt[c].max(0.0) } else { (-gamma_mt[c]).max(0.0) };
                    a.diag[c] += gain * v;
                    let sgn = if k == 1 { 1.0 } else { -1.0 };
                    for comp in 0..dim {
                        let urc = self.u[1][comp][c] - self.u[0][comp][c];
                        b[comp][c] += r * u_o[k][comp][c] + gain * v * self.u[1 - k][comp][c] + sgn * kx[c] * v * urc;
                    }
                }
                let mut tmp = vec![0.0; nc];
                for comp in 0..dim {
                    a.offdiag_mul(&mesh.owner[..ni], &mesh.neighbour, &self.u[k][comp], &mut tmp);
                    for c in 0..nc {
                        hk[k][comp][c] = b[comp][c] - tmp[c];
                    }
                }
                diag[k] = a.diag.clone();
            }
            // partial elimination of the drag
            let (rc, rd) = (self.set.cont.rho, self.set.disp.rho);
            for c in 0..nc {
                let v = self.mesh.cell_volume[c];
                let kv = kd[c] * v;
                let (a0, a1) = (diag[0][c], diag[1][c]);
                let det = a0 * a1 - kv * kv;
                let (ac, ad) = (alpha_o[0][c], alpha_o[1][c]);
                for comp in 0..3 {
                    hbya[0][comp][c] = (a1 * hk[0][comp][c] + kv * hk[1][comp][c]) / det;
                    hbya[1][comp][c] = (a0 * hk[1][comp][c] + kv * hk[0][comp][c]) / det;
                }
                rau[0][c] = v * (a1 * ac + kv * ad) / det;
                rau[1][c] = v * (a0 * ad + kv * ac) / det;
                gq[0][c] = v * (a1 * ac * rc + kv * ad * rd) / det;
                gq[1][c] = v * (a0 * ad * rd + kv * ac * rc) / det;
            }
            // predicted phase fluxes
            let pbc = self.pressure_bcs();
            let (_, gp) = ops::grad_and_bvals(&self.mesh, &self.p, &pbc, GradScheme::Gauss);
            let mesh = &self.mesh;
            let mut phis = [vec![0.0; nf], vec![0.0; nf]];
            let mut dd = [vec![0.0; nf], vec![0.0; nf]];
            let mut nonorth = [vec![0.0; nf], vec![0.0; nf]];
            for k in 0..2 {
                let ubc = self.velocity_bcs(k);
                for f in 0..nf {
                    let o = mesh.owner[f];
                    let s = mesh.sf[f];
                    if f < ni {
                        let n = mesh.neighbour[f];
                        let w = mesh.weight[f];
                        let hf = [0, 1, 2].map(|c| w * hbya[k][c][o] + (1.0 - w) * hbya[k][c][n]);
                        let gqf = w * gq[k][o] + (1.0 - w) * gq[k][n];
                        let raf = w * rau[k][o] + (1.0 - w) * rau[k][n];
                        let gpf = add(scale(gp[o], w), scale(gp[n], 1.0 - w));
                        phis[k][f] = dot(hf, s) + gqf * dot(g, s);
                        dd[k][f] = raf * mesh.dcoef[f];
                        nonorth[k][f] = raf * dot(gpf, mesh.tvec[f]);
                    } else {
                        let i = f - ni;
                        match self.bc[self.face_patch[i]] {
                            TfBc::Outlet { .. } => {
                                let hp = [hbya[k][0][o], hbya[k][1][o], hbya[k][2][o]];
                                phis[k][f] = dot(hp, s) + gq[k][o] * dot(g, s);
                                dd[k][f] = rau[k][o] * mesh.dcoef[f];
                                nonorth[k][f] = rau[k][o] * dot(gp[o], mesh.tvec[f]);
                            }
                            TfBc::Inlet { .. } => {
                                let ub = [0, 1, 2].map(|c| if let Bc::Value(v) = ubc[c][i] { v } else { 0.0 });
                                phis[k][f] = dot(ub, s);
                            }
                            _ => phis[k][f] = 0.0,
                        }
                    }
                }
            }
            // pressure equation: Σ_f (α_c,f F_c + β_P α_d,f F_d) = V [(α_c^n + β_P α_d^n − 1)/Δt + Γ_x (β_P/ρ_d − 1/ρ_c)]
            let beta: Vec<f64> = (0..nc).map(|c| (1.0 + dt * pc.lam[c] / rc) / (1.0 + dt * pc.lam[c] / rd)).collect();
            let symmetric = pc.lam.iter().all(|&l| l == 0.0);
            let mut m = LduMatrix::zeros(nc, ni);
            let mut rhs = vec![0.0; nc];
            for c in 0..nc {
                let v = mesh.cell_volume[c];
                rhs[c] +=
                    v * ((alpha_o[0][c] + beta[c] * alpha_o[1][c] - 1.0) / dt + pc.gx[c] * (beta[c] / rd - 1.0 / rc));
            }
            for f in 0..nf {
                let o = mesh.owner[f];
                let qk = [0, 1].map(|k| af[k][f] * (phis[k][f] - nonorth[k][f]));
                let ck = [0, 1].map(|k| af[k][f] * dd[k][f]);
                let (q_o, c_o) = (qk[0] + beta[o] * qk[1], ck[0] + beta[o] * ck[1]);
                if f < ni {
                    let n = mesh.neighbour[f];
                    let (q_n, c_n) = (qk[0] + beta[n] * qk[1], ck[0] + beta[n] * ck[1]);
                    m.diag[o] += c_o;
                    m.upper[f] -= c_o;
                    m.diag[n] += c_n;
                    m.lower[f] -= c_n;
                    rhs[o] -= q_o;
                    rhs[n] += q_n;
                } else if let Bc::Value(pb) = pbc[f - ni] {
                    m.diag[o] += c_o;
                    rhs[o] += c_o * pb - q_o;
                } else {
                    rhs[o] -= q_o;
                }
            }
            if !self.has_outlet {
                let d = m.diag[0].abs().max(1e-300);
                rhs[0] += d * self.p[0];
                m.diag[0] += d;
            }
            let st = if symmetric {
                self.p_solver.solve(&m, &mesh.owner[..ni], &mesh.neighbour, &rhs, &mut self.p, &self.set.p_ctrl)
            } else {
                self.a_solver.solve(&m, &mesh.owner[..ni], &mesh.neighbour, &rhs, &mut self.p, &self.set.p_ctrl)
            };
            if !st.final_residual.is_finite() || self.p.iter().any(|v| !v.is_finite()) {
                return Err("two-fluid: pressure solve diverged".into());
            }
            // corrected fluxes
            for k in 0..2 {
                for f in 0..nf {
                    let o = mesh.owner[f];
                    if f < ni {
                        let n = mesh.neighbour[f];
                        self.phi[k][f] = phis[k][f] - dd[k][f] * (self.p[n] - self.p[o]) - nonorth[k][f];
                    } else if let Bc::Value(pb) = pbc[f - ni] {
                        self.phi[k][f] = phis[k][f] - dd[k][f] * (pb - self.p[o]) - nonorth[k][f];
                    } else {
                        self.phi[k][f] = phis[k][f];
                    }
                }
            }
            // cell velocities
            let pbc = self.pressure_bcs();
            let (_, gp) = ops::grad_and_bvals(&self.mesh, &self.p, &pbc, GradScheme::Gauss);
            for k in 0..2 {
                for comp in 0..dim {
                    for c in 0..nc {
                        self.u[k][comp][c] = hbya[k][comp][c] - rau[k][c] * gp[c][comp] + gq[k][c] * g[comp];
                    }
                }
            }
        }
        // explicit volume fractions with the face values of the pressure equation; condensation
        // implicit in the dispersed fraction
        let mesh = &self.mesh;
        let (rc, rd) = (self.set.cont.rho, self.set.disp.rho);
        let mut div = [vec![0.0; nc], vec![0.0; nc]];
        for k in 0..2 {
            for f in 0..nf {
                let q = af[k][f] * self.phi[k][f];
                div[k][mesh.owner[f]] += q;
                if f < ni {
                    div[k][mesh.neighbour[f]] -= q;
                }
            }
        }
        let mut gam = vec![0.0; nc];
        for c in 0..nc {
            let v = mesh.cell_volume[c];
            let num = alpha_o[1][c] - dt * div[1][c] / v + dt * pc.gx[c] / rd;
            let ad = (num / (1.0 + dt * pc.lam[c] / rd)).max(0.0);
            gam[c] = pc.gx[c] - pc.lam[c] * ad;
            self.alpha[1][c] = ad;
            self.alpha[0][c] = (alpha_o[0][c] - dt * div[0][c] / v - dt * gam[c] / rc).max(0.0);
        }
        let _ = nb;
        if self.boiling.is_some() {
            self.mass_transfer = gam.clone();
            self.energy_step(dt, &af, &alpha_o, &t_o, &pc, &gam, e0)?;
        }
        self.time += dt;
        let err = (0..nc).map(|c| (self.alpha[0][c] + self.alpha[1][c] - 1.0).abs()).fold(0.0, f64::max);
        if !err.is_finite() {
            return Err("two-fluid: volume fractions are not finite".into());
        }
        Ok(err)
    }

    /// Switches on the liquid energy equation, RPI wall boiling and bulk condensation, with the
    /// initial liquid temperature `t0` [K] everywhere. The liquid must be the continuous phase and the
    /// vapour the dispersed phase, with the densities of `b.fluid`.
    pub fn enable_boiling(&mut self, b: BoilingSettings, t0: f64) -> Result<(), String> {
        let fl = b.fluid;
        let close = |a: f64, c: f64| (a - c).abs() <= 1e-12 * a.abs().max(c.abs());
        if !close(fl.rho_l, self.set.cont.rho) || !close(fl.rho_v, self.set.disp.rho) {
            return Err("two-fluid boiling: the liquid / vapour densities must equal the continuous / dispersed phase densities".into());
        }
        if !(fl.t_sat > 0.0
            && fl.h_lv > 0.0
            && fl.cp_l > 0.0
            && fl.k_l > 0.0
            && t0 > 0.0
            && b.t_inlet > 0.0
            && b.pr_t > 0.0)
        {
            return Err("two-fluid boiling: temperatures, latent heat, c_p, k_l and Pr_t must be positive".into());
        }
        if let BubbleSize::Subcooling { d_min, d_max, dt_max } = b.bubble
            && !(d_min > 0.0 && d_max >= d_min && dt_max > 0.0)
        {
            return Err("two-fluid boiling: bubble size needs 0 < d_min ≤ d_max and ΔT_max > 0".into());
        }
        let m = &self.mesh;
        let mut sites = Vec::new();
        for (wi, w) in b.walls.iter().enumerate() {
            if !(w.q_w >= 0.0 && w.h_c > 0.0) {
                return Err(format!("two-fluid boiling: wall {wi} needs q_w ≥ 0 and h_c > 0"));
            }
            match w.region {
                HeatedRegion::Patch(pi) => {
                    let Some(p) = m.patches.get(pi) else {
                        return Err(format!(
                            "two-fluid boiling: wall {wi} names patch {pi}, the mesh has {}",
                            m.patches.len()
                        ));
                    };
                    for f in p.faces() {
                        sites.push(WallSite {
                            cell: m.owner[f],
                            area: m.mag_sf[f],
                            wall: wi,
                            part: Partition::default(),
                        });
                    }
                }
                HeatedRegion::Channel { perimeter_over_area } => {
                    if perimeter_over_area <= 0.0 {
                        return Err(format!("two-fluid boiling: wall {wi} needs a positive perimeter / area"));
                    }
                    for c in 0..m.n_cells() {
                        sites.push(WallSite {
                            cell: c,
                            area: m.cell_volume[c] * perimeter_over_area,
                            wall: wi,
                            part: Partition::default(),
                        });
                    }
                }
            }
        }
        let nc = m.n_cells();
        self.t_l = vec![t0; nc];
        self.d_bubble = (0..nc).map(|_| Self::bubble_size(&b, self.set.diameter, t0)).collect();
        self.boiling = Some(Boiling { set: b, sites, audit: EnergyAudit::default() });
        Ok(())
    }

    fn bubble_size(b: &BoilingSettings, d_fixed: f64, t: f64) -> f64 {
        match b.bubble {
            BubbleSize::Fixed => d_fixed,
            BubbleSize::Subcooling { d_min, d_max, dt_max } => {
                wall_boiling::bubble_diameter_subcooling(b.fluid.t_sat - t, d_min, d_max, dt_max)
            }
        }
    }

    /// Mixture energy balance of the last step (None without boiling).
    pub fn energy_audit(&self) -> Option<EnergyAudit> {
        self.boiling.as_ref().map(|b| b.audit)
    }

    /// Stored enthalpy Σ (α_c ρ_c c_p (T_l − T_sat) + α_d ρ_d h_lv) V [J] (0 without boiling).
    fn stored_enthalpy(&self) -> f64 {
        let Some(b) = &self.boiling else {
            return 0.0;
        };
        let fl = b.set.fluid;
        (0..self.mesh.n_cells())
            .map(|c| {
                (self.alpha[0][c] * self.set.cont.rho * fl.cp_l * (self.t_l[c] - fl.t_sat)
                    + self.alpha[1][c] * self.set.disp.rho * fl.h_lv)
                    * self.mesh.cell_volume[c]
            })
            .sum()
    }

    /// Wall partition, bubble diameter and interphase mass transfer from the old state.
    fn phase_change_closures(
        &mut self,
        b: &mut Boiling,
        dt: f64,
        alpha_o: &[Vec<f64>; 2],
        t_o: &[f64],
    ) -> PhaseChangeTerms {
        let m = &self.mesh;
        let nc = m.n_cells();
        let fl = b.set.fluid;
        let (rc, mu_c) = (self.set.cont.rho, self.set.cont.mu);
        let mut gw = vec![0.0; nc];
        let mut q_liq = vec![0.0; nc];
        for s in b.sites.iter_mut() {
            let w = b.set.walls[s.wall];
            let part = wall_boiling::solve_heat_flux(&fl, &b.set.rpi, w.q_w, t_o[s.cell], w.h_c);
            let v = m.cell_volume[s.cell];
            gw[s.cell] += part.mdot * s.area / v;
            q_liq[s.cell] += (part.q_conv + part.q_quench) * s.area / v;
            s.part = part;
        }
        for c in 0..nc {
            self.d_bubble[c] = Self::bubble_size(&b.set, self.set.diameter, t_o[c]);
        }
        let mut lam = vec![0.0; nc];
        let mut gx = gw.clone();
        if b.set.condensation {
            let pr = fl.cp_l * mu_c / fl.k_l;
            for c in 0..nc {
                let d = self.d_bubble[c];
                let ur = [0, 1, 2].map(|i| self.u[1][i][c] - self.u[0][i][c]);
                let re = rc * dot(ur, ur).sqrt() * d / mu_c;
                let h = wall_boiling::ranz_marshall_nusselt(re, pr) * fl.k_l / d;
                // Γ_b = 6 h α_d (T_l − T_sat) / (d h_lv)
                let coef = 6.0 * h / (d * fl.h_lv);
                let dts = t_o[c] - fl.t_sat;
                if dts < 0.0 {
                    lam[c] = -coef * dts;
                } else {
                    // superheated liquid: explicit, at most the available superheat in one step
                    let cap = alpha_o[0][c] * rc * fl.cp_l * dts / (fl.h_lv * dt);
                    gx[c] += (coef * alpha_o[1][c] * dts).min(cap);
                }
            }
        }
        PhaseChangeTerms { gx, lam, q_liq, gw }
    }

    /// Implicit liquid energy equation with the fluxes and the realised mass transfer `gam` of the
    /// step, and the energy audit.
    fn energy_step(
        &mut self,
        dt: f64,
        af: &[Vec<f64>; 2],
        alpha_o: &[Vec<f64>; 2],
        t_o: &[f64],
        pc: &PhaseChangeTerms,
        gam: &[f64],
        e0: f64,
    ) -> Result<(), String> {
        let Some(bo) = self.boiling.as_ref() else {
            return Ok(());
        };
        let (fl, t_in, pr_t) = (bo.set.fluid, bo.set.t_inlet, bo.set.pr_t);
        let wall_heat: f64 = bo.sites.iter().map(|s| s.part.total() * s.area).sum();
        let mesh = &self.mesh;
        let nc = mesh.n_cells();
        let ni = mesh.n_internal;
        let nf = mesh.n_faces();
        let ar = self.set.alpha_residual;
        let (rc, rd, cp) = (self.set.cont.rho, self.set.disp.rho, fl.cp_l);
        let tbc: Vec<Bc> = (0..mesh.n_boundary())
            .map(|i| match self.bc[self.face_patch[i]] {
                TfBc::Inlet { .. } => Bc::Value(t_in),
                _ => Bc::Gradient(0.0),
            })
            .collect();
        let mf: Vec<f64> = (0..nf).map(|f| rc * cp * af[0][f] * self.phi[0][f]).collect();
        let gface: Vec<f64> = (0..nf)
            .map(|f| {
                let o = mesh.owner[f];
                let (al, nt) = if f < ni {
                    let n = mesh.neighbour[f];
                    let w = mesh.weight[f];
                    let nt = self.set.nut_c.as_ref().map_or(0.0, |v| w * v[o] + (1.0 - w) * v[n]);
                    (w * alpha_o[0][o] + (1.0 - w) * alpha_o[0][n], nt)
                } else {
                    (alpha_o[0][o], self.set.nut_c.as_ref().map_or(0.0, |v| v[o]))
                };
                al.max(ar) * (fl.k_l + rc * cp * nt / pr_t)
            })
            .collect();
        let (_, gt) = ops::grad_and_bvals(mesh, t_o, &tbc, GradScheme::LeastSquares);
        let mut a = LduMatrix::zeros(nc, ni);
        let mut b = vec![vec![0.0; nc]];
        {
            let t = Transport {
                flux: Some(&mf),
                gamma: Some(&gface),
                scheme: self.set.scheme,
                bounded: true,
                nonorth: true,
            };
            ops::assemble_transport(mesh, &t, &[t_o], &[gt.as_slice()], &[tbc.as_slice()], &mut a, &mut b);
        }
        for c in 0..nc {
            let v = mesh.cell_volume[c];
            let r = alpha_o[0][c].max(ar) * rc * cp * v / dt;
            // S = q_lw + Γ_w c_p (T − T*) − Γ_b (h_lv + c_p (T_sat − T)) = [q_lw − Γ_w c_p T* − Γ_b (h_lv + c_p T_sat)] + Γ c_p T
            let gb = gam[c] - pc.gw[c];
            a.diag[c] += r - gam[c] * cp * v;
            b[0][c] += r * t_o[c] + (pc.q_liq[c] - pc.gw[c] * cp * t_o[c] - gb * (fl.h_lv + cp * fl.t_sat)) * v;
        }
        let mut t_new = t_o.to_vec();
        let st = self.a_solver.solve(&a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &mut t_new, &self.set.u_ctrl);
        if !st.final_residual.is_finite() || t_new.iter().any(|v| !v.is_finite()) {
            return Err("two-fluid: liquid energy solve diverged".into());
        }
        // boundary enthalpy flows, with the face values of the assembly
        let mut out_l = 0.0;
        let mut out_v = 0.0;
        for i in 0..mesh.n_boundary() {
            let f = ni + i;
            let p = mesh.owner[f];
            let fx = mf[f];
            match tbc[i] {
                Bc::Value(tb) => {
                    out_l += fx * (tb - fl.t_sat);
                    let g = gface[f] * mesh.dcoef[f];
                    out_l -= g * (tb - t_new[p]) + gface[f] * dot(gt[p], mesh.tvec[f]);
                }
                Bc::Gradient(gr) => {
                    if fx != 0.0 {
                        let dn = mesh.wall_normal_distance(f);
                        let r = mesh.r_own[f];
                        let nn = mesh.normal(f);
                        let rt = [r[0] - dn * nn[0], r[1] - dn * nn[1], r[2] - dn * nn[2]];
                        out_l += fx * (t_new[p] + gr * dn + dot(gt[p], rt) - fl.t_sat);
                    }
                    out_l -= gface[f] * gr * mesh.mag_sf[f];
                }
            }
            out_v += rd * af[1][f] * self.phi[1][f] * fl.h_lv;
        }
        self.t_l = t_new;
        let e1 = self.stored_enthalpy();
        if let Some(bo) = self.boiling.as_mut() {
            bo.audit = EnergyAudit { wall: wall_heat, out_liquid: out_l, out_vapour: out_v, storage: (e1 - e0) / dt };
            // Keep d_bubble consistent with the updated liquid temperature at the end of the step.
            for c in 0..nc {
                self.d_bubble[c] = Self::bubble_size(&bo.set, self.set.diameter, self.t_l[c]);
            }
        }
        Ok(())
    }

    /// Volume of the dispersed phase [m³].
    pub fn dispersed_volume(&self) -> f64 {
        (0..self.mesh.n_cells()).map(|c| self.alpha[1][c] * self.mesh.cell_volume[c]).sum()
    }

    /// Volume flow of phase k out of a patch, Σ α_k,f F_k [m³/s] (α at the face: upwind / boundary).
    pub fn patch_phase_flow(&self, patch: usize, k: usize) -> f64 {
        let m = &self.mesh;
        let ni = m.n_internal;
        m.patches[patch]
            .faces()
            .map(|f| {
                let fl = self.phi[k][f];
                let a = match self.bc[self.face_patch[f - ni]] {
                    TfBc::Inlet { alpha_d, .. } => {
                        if k == 1 {
                            alpha_d
                        } else {
                            1.0 - alpha_d
                        }
                    }
                    TfBc::Outlet { alpha_d_backflow, .. } if fl < 0.0 => {
                        if k == 1 {
                            alpha_d_backflow
                        } else {
                            1.0 - alpha_d_backflow
                        }
                    }
                    _ => self.alpha[k][m.owner[f]],
                };
                a * fl
            })
            .sum()
    }
}

/// Steady volume fraction of a uniform co-current bubbly flow with superficial velocities j_c, j_d
/// [m/s] and constant slip u_r = u_d − u_c [m/s] (drift-flux relation without distribution
/// parameter, Zuber & Findlay 1965 with C₀ = 1): j_d/α − j_c/(1 − α) = u_r, by bisection.
pub fn drift_flux_holdup(j_c: f64, j_d: f64, u_r: f64) -> f64 {
    let f = |a: f64| j_d / a - j_c / (1.0 - a) - u_r;
    let (mut lo, mut hi) = (1e-12, 1.0 - 1e-12);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.0 {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}
