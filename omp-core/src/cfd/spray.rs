//! Spray / droplet and particle post-processing on a frozen CFD velocity field: Lagrangian parcels with
//! drag, d²-law evaporation (Spalding mass-transfer number) and wall impact with Finnie / Oka erosion,
//! one-way coupled (the gas does not feel the droplets), with impact and erosion maps.
//!
//! # Governing equations (SI units)
//!
//! **Motion.** A spherical droplet of diameter `d`, density `ρ_l` in gas of density `ρ_g`, viscosity `μ`
//! (relative velocity `w = u − v`, `Re = ρ_g d |w| / μ`):
//! $$\frac{dv}{dt}=\frac{f(Re)}{\tau_p}(u-v)+g\left(1-\frac{\rho_g}{\rho_l}\right),\quad
//!   \tau_p=\frac{\rho_ld^2}{18\mu},\quad f=\frac{C_DRe}{24}=1+0.15Re^{0.687}\ (Re<10^3),\ 0.0183\,Re\ (Re\ge10^3)$$
//! (Schiller–Naumann). The Stokes number `St = τ_p / τ_flow` decides between tracer behaviour (`St → 0`) and
//! ballistic flight (`St → ∞`). Over a step the force is frozen and the velocity and position are advanced
//! exactly: `v_eq = u + g_eff τ_p / f`, `v⁺ = v_eq + (v − v_eq) e^{−f dt/τ_p}`,
//! `Δx = v_eq dt + (v − v_eq)(τ_p/f)(1 − e^{−f dt/τ_p})`, which is unconditionally stable for small
//! droplets; the step is limited by the cell size of the field (CFL) and by the evaporation and heat-up times.
//!
//! **Evaporation (d²-law).** Mass transfer by diffusion with Stefan flow (Spalding):
//! $$\dot m=\mathrm{Sh}\,\pi d\,\rho_gD_v\ln(1+B_M),\qquad B_M=\frac{Y_s-Y_\infty}{1-Y_s},\qquad
//!   \frac{d(d^2)}{dt}=-\frac{4\dot m}{\pi\rho_ld}=-K,\quad K=\frac{4\,\mathrm{Sh}\,\rho_gD_v\ln(1+B_M)}{\rho_l},$$
//! so for `Sh = 2` (quiescent gas) `K = 8ρ_gD_v ln(1+B_M)/ρ_l` and the lifetime is `d0²/K`. The saturation
//! mass fraction at the surface follows from Clausius–Clapeyron with constant latent heat,
//! `p_sat(T) = p_ref exp(−(L_v M_v/R)(1/T − 1/T_b))`, `X_s = p_sat/p`, `Y_s = X_sM_v/(X_sM_v+(1−X_s)M_g)`.
//! `Sh = 2 + 0.6 Re^{1/2}Sc^{1/3}` and `Nu = 2 + 0.6 Re^{1/2}Pr^{1/3}` (Ranz–Marshall). The droplet
//! temperature is either held ([`Evaporation::Isothermal`]) or follows the lumped balance
//! `m c_l dT/dt = Nu π d k_g (T_g − T) − ṁ L_v` ([`Evaporation::Lumped`], implicit in the convective term),
//! which settles at the wet-bulb temperature ([`wet_bulb_temperature`]). The mass that evaporates is
//! accumulated per cell of the field (`SprayResult::vapor_mass`) as a source for a species field.
//!
//! **Erosion.** A parcel hitting a wall at speed `v` and impact angle `α` (between the velocity and the wall
//! plane, `sin α = |v·n|/|v|`) removes the volume
//! * Finnie (1960), ductile metals: with the flow stress `p`, `ψ` (≈ 2) and `K` (≈ 2),
//!   `V = (m v²/(pψK)) [sin2α − (6/K) sin²α]` for `tanα ≤ K/6`, `V = m v² cos²α/(6pψ)` above (continuous at `tanα = K/6`);
//!   its maximum lies at `tan2α = K/3` (16.85° for `K = 2`), it vanishes at 90°.
//! * Oka et al. (2005): `E(α) = g(α) E90` [mm³/kg], `g = (sin α)^{n1}[1 + H_v(1 − sin α)]^{n2}`,
//!   `n1 = s1 H_v^{q1}`, `n2 = s2 H_v^{q2}`, `E90 = K (a H_v)^{k1}(v/v')^{k2}(d/d')^{k3}`, `k2 = k2' H_v^{q3}`,
//!   `v' = 104 m/s`, `d' = 326 µm`, `H_v` the Vickers hardness [GPa] of the wall; `V = E m`.
//!
//! These are solid-particle erosion correlations; for liquid droplets they give the angle dependence and an
//! order of magnitude only and the constants must be calibrated to the wall material (liquid impingement
//! erosion is fatigue driven). The wall can reflect (`e_n`, `e_t`) or capture (deposit) the parcel. Erosion
//! volumes are multiplied by the parcel `weight` (the real droplets a parcel stands for; as a rate for a
//! steady spray: droplets per second, so volumes become m³/s).

use crate::cfd::geom::{V3, add, dot, norm, scale, sub};
use crate::cfd::viz::VolFrame;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Universal gas constant [J/(mol·K)].
const R_GAS: f64 = 8.314_462_618;

// ------------------------------------------------------------------------------------------------
// Frozen velocity field
// ------------------------------------------------------------------------------------------------

/// A velocity field on a uniform Cartesian grid of cell centers (`n` cells in the box `[lo, lo + size]`),
/// interpolated trilinearly (clamped at the borders).
#[derive(Clone, Debug)]
pub struct FrozenField {
    pub lo: V3,
    pub size: V3,
    pub n: [usize; 3],
    /// velocity components [m/s], index `(k·n_y + j)·n_x + i`
    pub u: [Vec<f32>; 3],
}

impl FrozenField {
    /// Samples `f(x)` at the cell centers.
    pub fn from_fn<F: Fn(V3) -> V3>(lo: V3, size: V3, n: [usize; 3], f: F) -> FrozenField {
        let nb = n[0] * n[1] * n[2];
        let mut u = [vec![0.0f32; nb], vec![0.0f32; nb], vec![0.0f32; nb]];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let x = [
                        lo[0] + (i as f64 + 0.5) * size[0] / n[0] as f64,
                        lo[1] + (j as f64 + 0.5) * size[1] / n[1] as f64,
                        lo[2] + (k as f64 + 0.5) * size[2] / n[2] as f64,
                    ];
                    let v = f(x);
                    let id = (k * n[1] + j) * n[0] + i;
                    for c in 0..3 {
                        u[c][id] = v[c] as f32;
                    }
                }
            }
        }
        FrozenField { lo, size, n, u }
    }

    /// Uniform flow.
    pub fn uniform(lo: V3, size: V3, v: V3) -> FrozenField {
        FrozenField::from_fn(lo, size, [2, 2, 2], |_| v)
    }

    /// The volume frame of a CFD domain output (`FieldFrame::vol`) of the box `[lo, lo + size]`.
    pub fn from_vol_frame(vf: &VolFrame, lo: V3, size: V3) -> Result<FrozenField, String> {
        let n = vf.n;
        let nb = n[0] * n[1] * n[2];
        if nb == 0 || vf.ux.len() != nb || vf.uy.len() != nb || vf.uz.len() != nb {
            return Err("the volume frame is empty or inconsistent".into());
        }
        Ok(FrozenField { lo, size, n, u: [vf.ux.decode(), vf.uy.decode(), vf.uz.decode()] })
    }

    /// Cell size [m].
    pub fn cell(&self) -> V3 {
        [self.size[0] / self.n[0] as f64, self.size[1] / self.n[1] as f64, self.size[2] / self.n[2] as f64]
    }

    /// Whether `x` lies in the box.
    pub fn contains(&self, x: V3) -> bool {
        (0..3).all(|k| x[k] >= self.lo[k] && x[k] <= self.lo[k] + self.size[k])
    }

    /// Cell index of `x` (clamped).
    pub fn cell_index(&self, x: V3) -> usize {
        let mut ix = [0usize; 3];
        for k in 0..3 {
            let g = ((x[k] - self.lo[k]) / self.size[k] * self.n[k] as f64).floor();
            ix[k] = if g.is_finite() { (g.max(0.0) as usize).min(self.n[k] - 1) } else { 0 };
        }
        (ix[2] * self.n[1] + ix[1]) * self.n[0] + ix[0]
    }

    /// Trilinear velocity at `x`.
    pub fn velocity(&self, x: V3) -> V3 {
        let n = self.n;
        let mut i0 = [0usize; 3];
        let mut i1 = [0usize; 3];
        let mut f = [0.0f64; 3];
        for k in 0..3 {
            let g = (x[k] - self.lo[k]) / self.size[k] * n[k] as f64 - 0.5;
            let g = if g.is_finite() { g.clamp(0.0, (n[k] - 1) as f64) } else { 0.0 };
            let i = g.floor() as usize;
            i0[k] = i.min(n[k] - 1);
            i1[k] = (i + 1).min(n[k] - 1);
            f[k] = g - i as f64;
        }
        let mut out = [0.0; 3];
        for (c, o) in out.iter_mut().enumerate() {
            let v = &self.u[c];
            let at = |i: usize, j: usize, k: usize| v[(k * n[1] + j) * n[0] + i] as f64;
            let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
            let x00 = lerp(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), f[0]);
            let x10 = lerp(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), f[0]);
            let x01 = lerp(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), f[0]);
            let x11 = lerp(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f[0]);
            *o = lerp(lerp(x00, x10, f[1]), lerp(x01, x11, f[1]), f[2]);
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------
// Properties
// ------------------------------------------------------------------------------------------------

/// Evaporating liquid.
#[derive(Clone, Copy, Debug)]
pub struct Liquid {
    /// density [kg/m³]
    pub rho: f64,
    /// specific heat [J/(kg·K)]
    pub cp: f64,
    /// latent heat of vaporization [J/kg] (constant)
    pub l_v: f64,
    /// molar mass of the vapor [kg/mol]
    pub m_v: f64,
    /// boiling temperature [K] at the reference pressure `p_ref` [Pa]
    pub t_boil: f64,
    pub p_ref: f64,
    /// vapor diffusivity in the gas [m²/s]
    pub d_v: f64,
}

impl Liquid {
    pub fn water() -> Liquid {
        Liquid { rho: 997.0, cp: 4182.0, l_v: 2.26e6, m_v: 0.018015, t_boil: 373.15, p_ref: 101_325.0, d_v: 2.5e-5 }
    }

    /// Saturation pressure [Pa] at `t` (Clausius–Clapeyron, constant latent heat).
    pub fn p_sat(&self, t: f64) -> f64 {
        self.p_ref * (-(self.l_v * self.m_v / R_GAS) * (1.0 / t - 1.0 / self.t_boil)).exp()
    }
}

/// Ambient gas (uniform properties).
#[derive(Clone, Copy, Debug)]
pub struct Gas {
    pub rho: f64,
    /// dynamic viscosity [Pa·s]
    pub mu: f64,
    /// conductivity [W/(m·K)] and specific heat [J/(kg·K)]
    pub k: f64,
    pub cp: f64,
    /// temperature [K], pressure [Pa], molar mass [kg/mol]
    pub t: f64,
    pub p: f64,
    pub m_g: f64,
    /// vapor mass fraction far from the droplet
    pub y_inf: f64,
}

impl Gas {
    /// Dry air at 300 K, 1 atm.
    pub fn air_300k() -> Gas {
        Gas { rho: 1.177, mu: 1.846e-5, k: 0.0263, cp: 1007.0, t: 300.0, p: 101_325.0, m_g: 0.028_96, y_inf: 0.0 }
    }
}

/// Spalding mass-transfer number `B_M = (Y_s − Y_∞)/(1 − Y_s)` at the droplet surface temperature `t_d`.
pub fn spalding_bm(liq: &Liquid, gas: &Gas, t_d: f64) -> f64 {
    let xs = (liq.p_sat(t_d) / gas.p).clamp(0.0, 0.999);
    let ys = xs * liq.m_v / (xs * liq.m_v + (1.0 - xs) * gas.m_g);
    (ys - gas.y_inf) / (1.0 - ys)
}

/// `d²`-law constant `K = 8 ρ_g D_v ln(1 + B_M)/ρ_l` [m²/s] of a droplet at `t_d` in quiescent gas (zero when
/// `B_M ≤ 0`).
pub fn d2_law_constant(liq: &Liquid, gas: &Gas, t_d: f64) -> f64 {
    let b = spalding_bm(liq, gas, t_d);
    if b <= 0.0 { 0.0 } else { 8.0 * gas.rho * liq.d_v * (1.0 + b).ln() / liq.rho }
}

/// Wet-bulb temperature [K] of a droplet in quiescent gas (`Nu = Sh = 2`): the root of
/// `k_g (T_g − T) = ρ_g D_v L_v ln(1 + B_M(T))` by bisection (the gas temperature when nothing evaporates).
pub fn wet_bulb_temperature(liq: &Liquid, gas: &Gas) -> f64 {
    let g = |t: f64| {
        let b = spalding_bm(liq, gas, t);
        gas.k * (gas.t - t) - if b > 0.0 { gas.rho * liq.d_v * liq.l_v * (1.0 + b).ln() } else { 0.0 }
    };
    let (mut lo, mut hi) = (150.0, gas.t);
    // g(gas.t) < 0 whenever the droplet evaporates (no conduction, positive latent term), so the root is bracketed
    // from below; nothing evaporates (B_M <= 0 at the gas temperature): the droplet stays at the gas temperature
    if spalding_bm(liq, gas, gas.t) <= 0.0 {
        return gas.t;
    }
    if g(lo) <= 0.0 {
        return lo;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// `f(Re) = C_D Re / 24` of a sphere (Schiller–Naumann, `C_D = 0.44` above `Re = 1000`).
pub fn drag_factor(re: f64) -> f64 {
    if re < 1000.0 { 1.0 + 0.15 * re.powf(0.687) } else { 0.44 * re / 24.0 }
}

// ------------------------------------------------------------------------------------------------
// Erosion models
// ------------------------------------------------------------------------------------------------

/// Finnie (1960) eroded volume [m³] of one particle of mass `m` [kg] at speed `v` [m/s] and impact angle `alpha`
/// [rad] (between the velocity and the wall): flow stress `p` [Pa], `psi` (contact depth / cutting depth), `k`
/// (vertical / horizontal force ratio).
pub fn finnie_volume(m: f64, v: f64, alpha: f64, p: f64, psi: f64, k: f64) -> f64 {
    let c = m * v * v / (p * psi);
    if alpha.tan() <= k / 6.0 {
        c / k * ((2.0 * alpha).sin() - 6.0 / k * alpha.sin().powi(2))
    } else {
        c * alpha.cos().powi(2) / 6.0
    }
}

/// Impact angle of maximum Finnie erosion [rad]: `tan 2α = K/3`.
pub fn finnie_peak_angle(k: f64) -> f64 {
    0.5 * (k / 3.0).atan()
}

/// Oka et al. (2005) constants for sand-like particles on a metal of Vickers hardness `hv` [GPa].
#[derive(Clone, Copy, Debug)]
pub struct OkaParams {
    pub hv: f64,
    pub k: f64,
    pub a: f64,
    pub k1: f64,
    pub k2_prime: f64,
    pub q3: f64,
    pub k3: f64,
    pub s1: f64,
    pub q1: f64,
    pub s2: f64,
    pub q2: f64,
    /// reference speed [m/s] and diameter [m]
    pub v_ref: f64,
    pub d_ref: f64,
}

impl OkaParams {
    /// Published values for quartz sand on steel (`K = 65`, `k1 = −0.12`, `k2 = 2.3 H_v^0.038`, `k3 = 0.19`,
    /// `n1 = 0.71 H_v^0.14`, `n2 = 2.4 H_v^−0.94`).
    pub fn sand_on_metal(hv: f64) -> OkaParams {
        OkaParams {
            hv,
            k: 65.0,
            a: 1.0,
            k1: -0.12,
            k2_prime: 2.3,
            q3: 0.038,
            k3: 0.19,
            s1: 0.71,
            q1: 0.14,
            s2: 2.4,
            q2: -0.94,
            v_ref: 104.0,
            d_ref: 326.0e-6,
        }
    }

    /// Erosion per unit particle mass at normal impact `E90` [mm³/kg].
    pub fn e90(&self, v: f64, d: f64) -> f64 {
        let k2 = self.k2_prime * self.hv.powf(self.q3);
        self.k * (self.a * self.hv).powf(self.k1) * (v / self.v_ref).powf(k2) * (d / self.d_ref).powf(self.k3)
    }

    /// Angle function `g(α) = (sin α)^{n1}[1 + H_v(1 − sin α)]^{n2}`.
    pub fn g(&self, alpha: f64) -> f64 {
        let n1 = self.s1 * self.hv.powf(self.q1);
        let n2 = self.s2 * self.hv.powf(self.q2);
        let s = alpha.sin();
        s.powf(n1) * (1.0 + self.hv * (1.0 - s)).powf(n2)
    }

    /// Eroded volume [m³] of one particle of mass `m`, diameter `d` at speed `v` and angle `alpha`.
    pub fn volume(&self, m: f64, v: f64, d: f64, alpha: f64) -> f64 {
        self.g(alpha) * self.e90(v, d) * m * 1e-9
    }
}

/// Erosion model of a wall.
#[derive(Clone, Copy, Debug)]
pub enum ErosionModel {
    None,
    Finnie { flow_stress: f64, psi: f64, k: f64 },
    Oka(OkaParams),
}

/// What happens to a parcel at a wall.
#[derive(Clone, Copy, Debug)]
pub enum WallResponse {
    /// rebound with the restitution coefficients of the normal and tangential velocity components
    Reflect { e_n: f64, e_t: f64 },
    /// the parcel is captured (deposited, wall film)
    Stick,
}

/// Impact and erosion map of a wall on a `nu × nv` grid of its rectangle (plane coordinates `u`, `v`).
#[derive(Clone, Debug, Default)]
pub struct ErosionMap {
    pub nu: usize,
    pub nv: usize,
    /// number of impacting droplets (weights summed) per bin
    pub count: Vec<f64>,
    /// impacting mass [kg] per bin
    pub mass: Vec<f64>,
    /// eroded volume [m³] per bin
    pub volume: Vec<f64>,
}

/// A planar wall patch: the plane through `point` with the normal `normal` pointing into the fluid, limited to the
/// rectangle `bounds = [u0, u1, v0, v1]` of its plane coordinates `(u, v) = ((x − point)·e_u, (x − point)·e_v)`.
#[derive(Clone, Debug)]
pub struct Wall {
    pub name: String,
    pub point: V3,
    pub normal: V3,
    pub e_u: V3,
    pub e_v: V3,
    pub bounds: [f64; 4],
    pub response: WallResponse,
    pub erosion: ErosionModel,
    pub map: ErosionMap,
}

impl Wall {
    /// Wall with a map of `nu × nv` bins; the in-plane axes are built from the normal.
    pub fn new(
        name: &str,
        point: V3,
        normal: V3,
        bounds: [f64; 4],
        nu: usize,
        nv: usize,
        response: WallResponse,
        erosion: ErosionModel,
    ) -> Wall {
        let n = crate::cfd::geom::unit(normal);
        let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let e_u = crate::cfd::geom::unit(crate::cfd::geom::cross(n, helper));
        let e_v = crate::cfd::geom::cross(n, e_u);
        let nb = nu.max(1) * nv.max(1);
        Wall {
            name: name.into(),
            point,
            normal: n,
            e_u,
            e_v,
            bounds,
            response,
            erosion,
            map: ErosionMap {
                nu: nu.max(1),
                nv: nv.max(1),
                count: vec![0.0; nb],
                mass: vec![0.0; nb],
                volume: vec![0.0; nb],
            },
        }
    }

    /// Area of the patch [m²].
    pub fn area(&self) -> f64 {
        (self.bounds[1] - self.bounds[0]) * (self.bounds[3] - self.bounds[2])
    }

    fn bin(&self, u: f64, v: f64) -> usize {
        let b = &self.bounds;
        let i =
            (((u - b[0]) / (b[1] - b[0])) * self.map.nu as f64).floor().clamp(0.0, (self.map.nu - 1) as f64) as usize;
        let j =
            (((v - b[2]) / (b[3] - b[2])) * self.map.nv as f64).floor().clamp(0.0, (self.map.nv - 1) as f64) as usize;
        j * self.map.nu + i
    }

    /// Total eroded volume [m³] (or [m³/s] for rate weights).
    pub fn total_volume(&self) -> f64 {
        self.map.volume.iter().sum()
    }

    /// Erosion depth map [m] (volume per bin area).
    pub fn depth_map(&self) -> Vec<f64> {
        let a_bin = self.area() / (self.map.nu * self.map.nv) as f64;
        self.map.volume.iter().map(|v| v / a_bin).collect()
    }
}

// ------------------------------------------------------------------------------------------------
// Droplets and simulation
// ------------------------------------------------------------------------------------------------

/// One parcel.
#[derive(Clone, Debug)]
pub struct Droplet {
    pub x: V3,
    pub v: V3,
    /// diameter [m]
    pub d: f64,
    /// temperature [K]
    pub t: f64,
    /// real droplets represented (or per second for a steady spray)
    pub weight: f64,
    pub alive: bool,
    /// time since injection [s]
    pub age: f64,
    pub fate: Fate,
}

/// How a parcel ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    /// still flying at the end of the run
    Airborne,
    Evaporated,
    /// captured by a wall
    Deposited,
    /// left the box of the field
    Escaped,
}

impl Droplet {
    pub fn new(x: V3, v: V3, d: f64, t: f64, weight: f64) -> Droplet {
        Droplet { x, v, d, t, weight, alive: true, age: 0.0, fate: Fate::Airborne }
    }

    /// Mass of one real droplet [kg].
    pub fn mass(&self, rho_l: f64) -> f64 {
        rho_l * PI * self.d.powi(3) / 6.0
    }
}

/// Droplet temperature model.
#[derive(Clone, Copy, Debug)]
pub enum Evaporation {
    /// no evaporation (solid particles, inert droplets)
    Off,
    /// evaporation at the given constant droplet temperature [K]
    Isothermal(f64),
    /// lumped droplet temperature (starts at `Droplet::t`)
    Lumped,
}

/// Settings of a run.
#[derive(Clone, Copy, Debug)]
pub struct SprayConfig {
    pub liquid: Liquid,
    pub gas: Gas,
    pub evaporation: Evaporation,
    /// drag on (off: ballistic flight under gravity only)
    pub drag: bool,
    pub gravity: V3,
    /// largest time step [s] and the cell-crossing fraction per step
    pub dt_max: f64,
    pub cfl: f64,
    pub t_end: f64,
    /// a droplet smaller than this diameter [m] counts as evaporated
    pub d_min: f64,
}

/// Outcome of a run.
#[derive(Clone, Debug)]
pub struct SprayResult {
    pub droplets: Vec<Droplet>,
    pub walls: Vec<Wall>,
    /// evaporated mass per cell of the field [kg] (weights applied)
    pub vapor_mass: Vec<f64>,
    pub evaporated_mass: f64,
    /// number of wall impacts (weights not applied)
    pub impacts: usize,
}

struct Impact {
    wall: usize,
    u: f64,
    v: f64,
    mass: f64,
    speed: f64,
    alpha: f64,
    d: f64,
    weight: f64,
}

/// Small deterministic generator (SplitMix64) for injections.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` parcels from a point in a cone of half angle `half_angle` [rad] about `dir`, all with speed `speed` and
/// diameter `d`; the weights make the spray carry the liquid mass flow `mass_flow` [kg/s].
pub fn inject_cone(
    rng: &mut Rng,
    n: usize,
    origin: V3,
    dir: V3,
    half_angle: f64,
    speed: f64,
    d: f64,
    t: f64,
    mass_flow: f64,
    rho_l: f64,
) -> Vec<Droplet> {
    let axis = crate::cfd::geom::unit(dir);
    let helper = if axis[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = crate::cfd::geom::unit(crate::cfd::geom::cross(axis, helper));
    let e2 = crate::cfd::geom::cross(axis, e1);
    let m = rho_l * PI * d.powi(3) / 6.0;
    let w = mass_flow / (n.max(1) as f64 * m);
    (0..n)
        .map(|_| {
            let cos_t = 1.0 - rng.next_f64() * (1.0 - half_angle.cos());
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let ph = 2.0 * PI * rng.next_f64();
            let dirv = add(scale(axis, cos_t), add(scale(e1, sin_t * ph.cos()), scale(e2, sin_t * ph.sin())));
            Droplet::new(origin, scale(dirv, speed), d, t, w)
        })
        .collect()
}

fn advance_parcel(
    field: &FrozenField,
    cfg: &SprayConfig,
    walls: &[Wall],
    mut dr: Droplet,
    collect_sources: bool,
) -> (Droplet, Vec<Impact>, Vec<(usize, f64)>, Vec<SprayCellSource>) {
    let liq = &cfg.liquid;
    let gas = &cfg.gas;
    let h_cell = field.cell().iter().cloned().fold(f64::INFINITY, f64::min);
    let mut impacts = vec![];
    let mut vapor: Vec<(usize, f64)> = vec![];
    let mut sources: Vec<SprayCellSource> = vec![];
    let mut t = 0.0;
    let mut steps = 0usize;
    if let Evaporation::Isothermal(td) = cfg.evaporation {
        dr.t = td;
    }
    while dr.alive && t < cfg.t_end - 1e-15 && steps < 20_000_000 {
        steps += 1;
        let u = field.velocity(dr.x);
        let w = sub(u, dr.v);
        let wmag = norm(w);
        let re = gas.rho * dr.d * wmag / gas.mu;
        let tau_p = liq.rho * dr.d * dr.d / (18.0 * gas.mu);
        let f = drag_factor(re);
        // evaporation rate of this step
        let sh = 2.0 + 0.6 * re.sqrt() * (gas.mu / (gas.rho * liq.d_v)).cbrt();
        let nu = 2.0 + 0.6 * re.sqrt() * (gas.mu * gas.cp / gas.k).cbrt();
        let (k_evap, t_d) = match cfg.evaporation {
            Evaporation::Off => (0.0, dr.t),
            Evaporation::Isothermal(td) => (d2_law_constant(liq, gas, td) * sh / 2.0, td),
            Evaporation::Lumped => (d2_law_constant(liq, gas, dr.t) * sh / 2.0, dr.t),
        };
        let mut dt = cfg.dt_max.min(cfg.t_end - t).min(cfg.cfl * h_cell / norm(dr.v).max(wmag).max(1e-9));
        if k_evap > 0.0 {
            dt = dt.min(0.2 * dr.d * dr.d / k_evap).max(1e-15);
        }
        if matches!(cfg.evaporation, Evaporation::Lumped) {
            let tau_t = liq.rho * liq.cp * dr.d * dr.d / (6.0 * nu * gas.k);
            dt = dt.min(0.5 * tau_t).max(1e-15);
        }
        let x_old = dr.x;
        let v_old = dr.v;
        let t_old = dr.t;
        // exact update of velocity and position for the frozen force
        let g_eff = scale(cfg.gravity, 1.0 - gas.rho / liq.rho);
        let (v_new, dx) = if cfg.drag {
            let a = f / tau_p;
            let v_eq = add(u, scale(g_eff, 1.0 / a));
            let e = (-a * dt).exp();
            (add(v_eq, scale(sub(dr.v, v_eq), e)), add(scale(v_eq, dt), scale(sub(dr.v, v_eq), (1.0 - e) / a)))
        } else {
            (add(dr.v, scale(g_eff, dt)), add(scale(dr.v, dt), scale(g_eff, 0.5 * dt * dt)))
        };
        let x_new = add(dr.x, dx);
        // wall crossing: the earliest of all walls
        let mut hit: Option<(usize, f64)> = None;
        for (wi, wl) in walls.iter().enumerate() {
            let s0 = dot(sub(dr.x, wl.point), wl.normal);
            let s1 = dot(sub(x_new, wl.point), wl.normal);
            if s0 > 0.0 && s1 <= 0.0 {
                let fr = s0 / (s0 - s1);
                let xh = add(dr.x, scale(dx, fr));
                let rel = sub(xh, wl.point);
                let (uu, vv) = (dot(rel, wl.e_u), dot(rel, wl.e_v));
                if uu >= wl.bounds[0]
                    && uu <= wl.bounds[1]
                    && vv >= wl.bounds[2]
                    && vv <= wl.bounds[3]
                    && hit.is_none_or(|(_, f0)| fr < f0)
                {
                    hit = Some((wi, fr));
                }
            }
        }
        let (dt_used, x_end, v_end) = match hit {
            Some((_, fr)) => (dt * fr, add(dr.x, scale(dx, fr)), add(dr.v, scale(sub(v_new, dr.v), fr))),
            None => (dt, x_new, v_new),
        };
        let m_before = dr.mass(liq.rho);
        let mut cell_ev_mass = 0.0_f64;
        let mut cell_ev_t = dr.t;
        let mut cell_heat = 0.0_f64;
        let mut dt_active = dt_used;
        let mut x_act = x_end;
        let mut v_act = v_end;
        let mut m_after_phys = m_before;
        let mut burned_out = false;
        // evaporation over the part of the step flown
        if k_evap > 0.0 {
            let d2 = dr.d * dr.d;
            let d2_new = d2 - k_evap * dt_used;
            if d2_new <= cfg.d_min * cfg.d_min {
                let dt_fin = ((d2 - cfg.d_min * cfg.d_min) / k_evap).clamp(0.0, dt_used);
                dt_active = dt_fin;
                if dt_used > 0.0 {
                    let fr_b = dt_active / dt_used;
                    x_act = add(x_old, scale(sub(x_end, x_old), fr_b));
                    v_act = add(v_old, scale(sub(v_end, v_old), fr_b));
                }
                dr.age += dt_fin;
                cell_ev_mass = dr.weight * m_before;
                cell_ev_t = t_old;
                m_after_phys = 0.0;
                cell_heat = -cell_ev_mass * liq.l_v;
                vapor.push((field.cell_index(x_end), cell_ev_mass));
                dr.d = cfg.d_min;
                dr.x = x_end;
                dr.alive = false;
                dr.fate = Fate::Evaporated;
                burned_out = true;
            } else {
                let d_new = d2_new.sqrt();
                let m_after = liq.rho * PI * d_new.powi(3) / 6.0;
                let dm_ev = m_before - m_after;
                cell_ev_mass = dr.weight * dm_ev;
                vapor.push((field.cell_index(x_end), cell_ev_mass));
                if let Evaporation::Lumped = cfg.evaporation {
                    // implicit convection, explicit latent heat (mass-weighted)
                    let m_d = 0.5 * (m_before + m_after);
                    let q_ev = dm_ev / dt_used * liq.l_v;
                    let tau_t = m_d * liq.cp / (nu * PI * dr.d * gas.k);
                    dr.t = (dr.t + dt_used / tau_t * gas.t - dt_used * q_ev / (m_d * liq.cp)) / (1.0 + dt_used / tau_t);
                    let q_conv = m_d * liq.cp * (dt_used / tau_t) * (gas.t - dr.t);
                    cell_ev_t = 0.5 * (t_old + dr.t);
                    cell_heat = -dr.weight * q_conv;
                } else {
                    cell_ev_t = dr.t;
                    cell_heat = -cell_ev_mass * liq.l_v;
                }
                dr.d = d_new;
                m_after_phys = m_after;
            }
        } else if let Evaporation::Lumped = cfg.evaporation {
            let tau_t = dr.mass(liq.rho) * liq.cp / (nu * PI * dr.d * gas.k);
            dr.t = (dr.t + dt_used / tau_t * gas.t) / (1.0 + dt_used / tau_t);
            let q_conv = m_before * liq.cp * (dt_used / tau_t) * (gas.t - dr.t);
            cell_heat = -dr.weight * q_conv;
        }
        let _ = t_d;
        if collect_sources {
            let m_mid = 0.5 * (m_before + m_after_phys);
            let dm_real = m_before - m_after_phys;
            let v_mid = scale(add(v_old, v_act), 0.5);
            let dv_drag = if cfg.drag { sub(sub(v_act, v_old), scale(g_eff, dt_active)) } else { [0.0; 3] };
            let j_to_gas = scale(sub(scale(v_mid, dm_real), scale(dv_drag, m_mid)), dr.weight);
            if cell_ev_mass > 0.0 || cell_heat != 0.0 || j_to_gas != [0.0; 3] {
                sources.push(SprayCellSource {
                    x: scale(add(x_old, x_act), 0.5),
                    evap_mass: cell_ev_mass,
                    evap_t_mass: cell_ev_mass * cell_ev_t,
                    heat_to_gas: cell_heat,
                    impulse_to_gas: j_to_gas,
                });
            }
        }
        if burned_out {
            break;
        }
        t += dt_used;
        dr.age += dt_used;
        dr.x = x_end;
        dr.v = v_end;
        if let Some((wi, _)) = hit {
            let wl = &walls[wi];
            let speed = norm(dr.v);
            let vn = dot(dr.v, wl.normal);
            let alpha = if speed > 0.0 { (-vn / speed).clamp(0.0, 1.0).asin() } else { 0.0 };
            let rel = sub(dr.x, wl.point);
            impacts.push(Impact {
                wall: wi,
                u: dot(rel, wl.e_u),
                v: dot(rel, wl.e_v),
                mass: dr.mass(liq.rho),
                speed,
                alpha,
                d: dr.d,
                weight: dr.weight,
            });
            match wl.response {
                WallResponse::Stick => {
                    dr.alive = false;
                    dr.fate = Fate::Deposited;
                }
                WallResponse::Reflect { e_n, e_t } => {
                    let vt = sub(dr.v, scale(wl.normal, vn));
                    dr.v = add(scale(vt, e_t), scale(wl.normal, -e_n * vn));
                    dr.x = add(dr.x, scale(wl.normal, 1e-9 * h_cell.max(1e-6)));
                }
            }
        } else if !field.contains(dr.x) {
            dr.alive = false;
            dr.fate = Fate::Escaped;
        }
    }
    (dr, impacts, vapor, sources)
}

/// Per-step droplet-to-gas two-way exchange in physical SI units (`kg`, `J`, `N·s`, `K`).
#[derive(Clone, Debug, Default)]
pub struct SprayCellSource {
    /// Physical midpoint coordinate of the exchange event inside the domain.
    pub x: V3,
    /// Evaporated vapor mass transferred to the gas phase `[kg]` (parcel weight applied).
    pub evap_mass: f64,
    /// Mass-weighted vapor temperature `[K·kg]` (`evap_mass * T_vap`).
    pub evap_t_mass: f64,
    /// Thermal energy transferred into the gas phase `[J]` (negative = cooling).
    pub heat_to_gas: f64,
    /// Momentum impulse transferred into the gas phase `[N·s]` (vapor release minus drag).
    pub impulse_to_gas: V3,
}

fn run_one(
    field: &FrozenField,
    cfg: &SprayConfig,
    walls: &[Wall],
    dr: Droplet,
) -> (Droplet, Vec<Impact>, Vec<(usize, f64)>) {
    let (dr_out, impacts, vapor, _) = advance_parcel(field, cfg, walls, dr, false);
    (dr_out, impacts, vapor)
}

/// Adds the impacts of a parcel to the maps of the walls.
fn deposit(walls: &mut [Wall], impacts: Vec<Impact>) {
    for im in impacts {
        let wl = &mut walls[im.wall];
        let bin = wl.bin(im.u, im.v);
        let vol = match wl.erosion {
            ErosionModel::None => 0.0,
            ErosionModel::Finnie { flow_stress, psi, k } => {
                finnie_volume(im.mass, im.speed, im.alpha, flow_stress, psi, k)
            }
            ErosionModel::Oka(o) => o.volume(im.mass, im.speed, im.d, im.alpha),
        };
        wl.map.count[bin] += im.weight;
        wl.map.mass[bin] += im.weight * im.mass;
        wl.map.volume[bin] += im.weight * vol;
    }
}

/// Advances every parcel to `cfg.t_end` (parcels are independent) and accumulates the impact / erosion maps of the
/// walls. Deterministic: the accumulation runs in parcel order.
pub fn simulate(field: &FrozenField, cfg: &SprayConfig, droplets: Vec<Droplet>, mut walls: Vec<Wall>) -> SprayResult {
    let outs: Vec<(Droplet, Vec<Impact>, Vec<(usize, f64)>)> =
        droplets.into_par_iter().map(|d| run_one(field, cfg, &walls, d)).collect();
    let nb = field.n[0] * field.n[1] * field.n[2];
    let mut vapor_mass = vec![0.0; nb];
    let mut evaporated = 0.0;
    let mut n_imp = 0;
    let mut result = vec![];
    for (d, imps, vap) in outs {
        for (cell, m) in vap {
            vapor_mass[cell] += m;
            evaporated += m;
        }
        n_imp += imps.len();
        deposit(&mut walls, imps);
        result.push(d);
    }
    SprayResult { droplets: result, walls, vapor_mass, evaporated_mass: evaporated, impacts: n_imp }
}

/// What a parcel sees during one exchange of a co-simulation: the gas velocity (held over the step) and the
/// state of the gas at its position.
#[derive(Clone, Copy, Debug)]
pub struct LocalGas {
    pub u: V3,
    pub gas: Gas,
}

/// Advances the parcels by `dt` while the gas velocity and state at each parcel (`env[i]`) are held, as a step of a
/// co-simulation with a flow solver that delivers the velocity at the parcels every exchange (one-way coupling).
/// `lo` / `size` is the box the parcels live in (they escape through its faces unless a wall stops them); the
/// walls and their maps carry over from step to step. Returns the evaporated mass [kg] (weights applied) and the
/// number of wall impacts of the step. Dead parcels (`alive == false`) are skipped.
pub fn advance_in_local_flow(
    env: &[LocalGas],
    cfg: &SprayConfig,
    dt: f64,
    lo: V3,
    size: V3,
    droplets: &mut [Droplet],
    walls: &mut [Wall],
) -> (f64, usize) {
    let mut c = *cfg;
    c.t_end = dt;
    c.dt_max = c.dt_max.min(dt);
    let walls_ro: &[Wall] = walls;
    let outs: Vec<(Droplet, Vec<Impact>, Vec<(usize, f64)>)> = droplets
        .par_iter()
        .zip(env.par_iter())
        .map(|(d, e)| {
            if !d.alive {
                return (d.clone(), vec![], vec![]);
            }
            let mut ci = c;
            ci.gas = e.gas;
            let field = FrozenField::uniform(lo, size, e.u);
            run_one(&field, &ci, walls_ro, d.clone())
        })
        .collect();
    let (mut evap, mut n_imp) = (0.0, 0);
    for (i, (d, imps, vap)) in outs.into_iter().enumerate() {
        evap += vap.iter().map(|v| v.1).sum::<f64>();
        n_imp += imps.len();
        deposit(walls, imps);
        droplets[i] = d;
    }
    (evap, n_imp)
}

/// Two-way variant of [`advance_in_local_flow`]: also returns per-parcel evaporated mass, thermal cooling heat,
/// and drag/vapor momentum impulse into the carrier gas over step `dt`.
pub fn advance_in_local_flow_two_way(
    env: &[LocalGas],
    cfg: &SprayConfig,
    dt: f64,
    lo: V3,
    size: V3,
    droplets: &mut [Droplet],
    walls: &mut [Wall],
) -> (f64, usize, Vec<SprayCellSource>) {
    let mut c = *cfg;
    c.t_end = dt;
    c.dt_max = c.dt_max.min(dt);
    let walls_ro: &[Wall] = walls;
    let outs: Vec<(Droplet, Vec<Impact>, Vec<(usize, f64)>, Vec<SprayCellSource>)> = droplets
        .par_iter()
        .zip(env.par_iter())
        .map(|(d, e)| {
            if !d.alive {
                return (d.clone(), vec![], vec![], vec![]);
            }
            let mut ci = c;
            ci.gas = e.gas;
            let field = FrozenField::uniform(lo, size, e.u);
            advance_parcel(&field, &ci, walls_ro, d.clone(), true)
        })
        .collect();
    let (mut evap, mut n_imp) = (0.0, 0);
    let mut all_sources = Vec::new();
    for (i, (d, imps, vap, srcs)) in outs.into_iter().enumerate() {
        evap += vap.iter().map(|v| v.1).sum::<f64>();
        n_imp += imps.len();
        deposit(walls, imps);
        all_sources.extend(srcs);
        droplets[i] = d;
    }
    (evap, n_imp, all_sources)
}
