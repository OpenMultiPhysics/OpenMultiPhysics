//! Compressible pipe flow by the method of characteristics (MOC): water hammer, column separation
//! (discrete vapour cavity model) and frequency-dependent friction.
//!
//! Governing equations (liquid of density ρ, pipe area A, diameter D, wave speed a, piezometric pressure
//! P = p + ρ·g·z, volume flow Q positive along the pipe axis x):
//!
//! ```text
//!   ∂P/∂t + (ρ·a²/A)·∂Q/∂x = 0                       continuity (a² = B_eff/ρ, wall elasticity in a)
//!   ∂Q/∂t + (A/ρ)·∂P/∂x + f·|Q|·Q/(2·D·A) + Δ_u = 0   momentum (steady friction f from Darcy–Weisbach)
//! ```
//!
//! with Z = ρ·a/A [Pa·s/m³] the characteristic impedance. On the grid Δx = a·Δt the characteristics
//! C⁺ (dx/dt = +a) and C⁻ (dx/dt = −a) give for interior node i
//!
//! ```text
//!   C⁺:  P_i = CP − Z·Q_i,   CP = P_{i−1} + Z·Q_{i−1} − R(Q_{i−1}) − U_{i−1}
//!   C⁻:  P_i = CM + Z·Q_i,   CM = P_{i+1} − Z·Q_{i+1} + R(Q_{i+1}) + U_{i+1}
//! ```
//!
//! R(Q) = f(Re)·Δx·ρ/(2·D·A²)·|Q|·Q is the friction pressure drop of one reach (explicit at the upstream point),
//! U the unsteady friction pressure of one reach. At a pipe end only one characteristic arrives, which makes the
//! end a linear relation between the flow and the node pressure that the network solver closes: the flow out of
//! the node into the pipe is (P − C)/Z at the inlet end and (P − C)/Z at the outlet end with the matching
//! constant. The method is first-order accurate in friction and second-order in the waves; the Courant number
//! is exactly one, so a wave travels one reach per step (the wave speed is adjusted slightly to make L/(a·Δt)
//! an integer).
//!
//! Unsteady friction (Zielke 1968, laminar; Vardy & Brown, turbulent): the wall shear gains
//! Δτ = (2·μ/R)·∫ ∂V/∂t(u)·W(t − u) du, i.e. a pressure drop over a reach of
//! Δp_u = 16·μ·Δx/(D²·A)·∫ ∂Q/∂t(u)·W(t − u) du with the dimensionless time τ = ν·t/R². The weighting function W
//! is approximated by a sum of exponentials, W(τ) ≈ Σ m_k·exp(−n_k·τ) (non-negative least squares on a
//! log-spaced grid, see [`fit_exponentials`]), so the convolution reduces to one recursion per term and node,
//! exact for a piecewise constant ∂Q/∂t.
//!
//! Viscoelastic wall (Covas et al. 2004/2005, J. Hydraul. Res. 42(5), 43(1)): Kelvin–Voigt retarded hoop strain
//! ε_r adds 2·ρ·a²·∂ε_r/∂t to the continuity equation; it enters both compatibility equations as −S·Δt with S linear
//! in the new node pressure (see [`Visco`]). Flexible hoses use it with the instantaneous wall compliance from the
//! volumetric expansion of the hose.
//!
//! Bubbly liquid (aeration, gaseous and vaporous cavitation): Rayleigh–Plesset nuclei at the interior nodes with
//! Henry's-law gas release and absorption (see [`Bubbly`], [`GasParams`]).
//!
//! Column separation (DVCM): where the computed pressure falls to the vapour pressure the node is held at it,
//! the flows from both sides are kept apart and their difference fills a vapour cavity,
//! V_c(t+Δt) = V_c(t) + Δt·[ψ·(Q_down − Q_up)ₙₑw + (1 − ψ)·(Q_down − Q_up)ₒₗd]; the cavity collapses when V_c ≤ 0
//! (the Joukowsky pressure peak of the re-joining columns follows).

use super::friction::{self, Corr};
use std::f64::consts::PI;

const G: f64 = 9.80665;

/// Zielke's (1968) weighting function of the laminar unsteady wall shear, τ = ν·t/R².
pub fn zielke_w(tau: f64) -> f64 {
    if tau <= 0.0 {
        return f64::INFINITY;
    }
    if tau <= 0.02 {
        let s = tau.sqrt();
        0.282095 / s - 1.25 + 1.057855 * s + 0.9375 * tau + 0.396696 * tau * s - 0.351563 * tau * tau
    } else {
        const N: [f64; 5] = [26.3744, 70.8493, 135.0198, 218.9216, 322.5544];
        N.iter().map(|n| (-n * tau).exp()).sum()
    }
}

/// Vardy–Brown weighting function of turbulent flow, W = exp(−τ/C*)/(2·√(π·τ)), with the shear decay
/// coefficient C* = 12.86/Re^κ, κ = log₁₀(15.29/Re^0.0567).
pub fn vardy_brown_w(tau: f64, re: f64) -> f64 {
    if tau <= 0.0 {
        return f64::INFINITY;
    }
    let kappa = (15.29 / re.max(2000.0).powf(0.0567)).log10();
    let c_star = 12.86 / re.max(2000.0).powf(kappa);
    (-tau / c_star).exp() / (2.0 * (PI * tau).sqrt())
}

/// Fits W(τ) ≈ Σ m_k·exp(−n_k·τ) on τ ∈ [τ_min/2, 20] with `terms` log-spaced exponents n_k by non-negative
/// least squares on the relative error. Returns (m_k, n_k).
pub fn fit_exponentials(kernel: &dyn Fn(f64) -> f64, tau_min: f64, terms: usize) -> Vec<(f64, f64)> {
    let terms = terms.max(3);
    let t0 = 0.5 * tau_min.max(1e-12);
    // up to where the kernel has decayed by five decades (at most τ = 20)
    let w_ref = kernel(4.0 * t0);
    let mut t1 = 4.0 * t0;
    while t1 < 20.0 && kernel(t1) > 1e-5 * w_ref {
        t1 *= 1.25;
    }
    let (n_lo, n_hi) = ((0.5 / t1).max(1.0), (6.0 / tau_min.max(1e-12)).max(200.0));
    let ratio = (n_hi / n_lo).powf(1.0 / (terms as f64 - 1.0));
    let ns: Vec<f64> = (0..terms).map(|i| n_lo * ratio.powi(i as i32)).collect();
    let ng = 120usize;
    let taus: Vec<f64> = (0..ng).map(|j| t0 * (t1 / t0).powf(j as f64 / (ng as f64 - 1.0))).collect();
    // relative error, with a floor so that the far tail (a few thousandths of the kernel) is not over-weighted
    let floor = 5e-3 * kernel((20.0 * t0).min(0.01).max(t0));
    let k_val: Vec<f64> = taus.iter().map(|t| kernel(*t)).collect();
    let w: Vec<f64> = k_val.iter().map(|&k| k.max(floor).max(1e-30)).collect();
    let b: Vec<Vec<f64>> = (0..ng).map(|j| ns.iter().map(|n| (-n * taus[j]).exp() / w[j]).collect()).collect();
    let mut m = vec![0.0_f64; terms];
    let col2: Vec<f64> = (0..terms).map(|k| b.iter().map(|r| r[k] * r[k]).sum::<f64>().max(1e-300)).collect();
    let mut resid: Vec<f64> = k_val.iter().zip(&w).map(|(&k, &wj)| k / wj).collect();
    for _ in 0..4000 {
        let mut change = 0.0_f64;
        for k in 0..terms {
            let g: f64 = (0..ng).map(|j| b[j][k] * resid[j]).sum();
            let new = (m[k] + g / col2[k]).max(0.0);
            let d = new - m[k];
            if d != 0.0 {
                for j in 0..ng {
                    resid[j] -= b[j][k] * d;
                }
                m[k] = new;
                change = change.max(d.abs() / (new.abs() + 1e-30));
            }
        }
        if change < 1e-10 {
            break;
        }
    }
    m.into_iter().zip(ns).filter(|(m, _)| *m > 0.0).collect()
}

/// Trikha's (1975) three-term approximation of Zielke's weighting function, W(τ) ≈ Σ m_k·exp(−n_k·τ): (m_k, n_k).
/// Cheap but coarse at short dimensionless times: against the exact laminar solution the decay rate of the
/// fundamental of a water-hammer oscillation is off by +26 % at ω·R²/ν ≈ 235 and by −4 % at ω·R²/ν ≈ 50 (design
/// prototype), where the 20-term fit of [`fit_exponentials`] stays within 1–3 %.
pub const TRIKHA: [(f64, f64); 3] = [(40.0, 8000.0), (8.1, 200.0), (1.0, 26.4)];

/// Which unsteady friction model a pipe uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsteady {
    /// quasi-steady friction only
    Off,
    /// Zielke laminar weighting function (20-term exponential fit)
    Zielke,
    /// Zielke laminar weighting function with Trikha's three exponential terms
    Trikha,
    /// Vardy–Brown turbulent weighting function (shear decay coefficient from `re_ref`)
    VardyBrown,
}

/// Recursion state of the unsteady friction.
#[derive(Clone, Debug)]
struct UnsteadyState {
    /// (m_k, a_k = n_k·ν/R² [1/s])
    terms: Vec<(f64, f64)>,
    /// [node][term]
    y: Vec<Vec<f64>>,
    /// pressure per unit of the convolution, 16·μ·Δx/(D²·A) [Pa·s/m³]
    c_u: f64,
}

/// Viscoelastic (Kelvin–Voigt) retarded strain of the pipe or hose wall (Covas et al. 2004, 2005).
///
/// The creep compliance of the wall is J(t) = J₀ + Σ J_k·(1 − e^(−t/τ_k)); J₀ sets the (instantaneous) wave speed
/// a, the retarded hoop strain ε_r = Σ ε_k follows τ_k·dε_k/dt + ε_k = c_k·(P − P₀) with c_k = J_k·α·D/(2·e) for a
/// thin wall (α the support factor), or c_k = r_k·χ_w/2 with the relative wall compliance χ_w = (1/A)·dA/dp and the
/// creep fraction r_k = J_k/J₀ (any wall, hoses from their volumetric expansion). The continuity equation gains
/// the source 2·ρ·a²·∂ε_r/∂t.
#[derive(Clone, Debug)]
struct Visco {
    /// (c_k [1/Pa], τ_k [s])
    elems: Vec<(f64, f64)>,
    /// [node][element] retarded strain
    eps: Vec<Vec<f64>>,
    /// piezometric pressure of the unstrained (initial) state per node [Pa]
    p_ref: Vec<f64>,
}

/// Gas content and nuclei of a bubbly liquid (aeration and gaseous / vaporous cavitation in wave pipes).
#[derive(Clone, Copy, Debug)]
pub struct GasParams {
    /// bubbles per m³ of liquid [1/m³]
    pub n_nuc: f64,
    /// radius of a nucleus that has lost its free gas (stabilized nucleus) [m]
    pub r_min: f64,
    /// surface tension [N/m]
    pub sigma: f64,
    /// polytropic exponent of the bubble gas (1 isothermal)
    pub kappa: f64,
    /// free gas at the start, normal volume per liquid volume (at `p_ref`) [-]
    pub theta0: f64,
    /// total gas (free + dissolved), normal volume per liquid volume [-]
    pub theta_tot: f64,
    /// Bunsen coefficient: dissolved normal gas volume per liquid volume at `p_ref` (Henry's law) [-]
    pub bunsen: f64,
    /// release (supersaturated) and absorption (undersaturated) time constants [s]
    pub tau_rel: f64,
    pub tau_abs: f64,
    /// reference (normal) pressure [Pa]
    pub p_ref: f64,
}

impl GasParams {
    /// Free gas a node keeps when everything else is dissolved: the nuclei of radius `r_min` at `p_ref`, as a normal
    /// volume per liquid volume.
    pub fn theta_floor(&self) -> f64 {
        let v = 4.0 / 3.0 * PI * self.r_min.powi(3);
        self.n_nuc * v * (1.0 + 2.0 * self.sigma / (self.r_min * self.p_ref))
    }

    /// Free gas in equilibrium with the liquid at the absolute pressure `p` (Henry's law): θ_tot − α_B·p/p_ref, at
    /// least the nuclei.
    pub fn theta_eq(&self, p: f64) -> f64 {
        (self.theta_tot - self.bunsen * p.max(0.0) / self.p_ref).max(self.theta_floor())
    }

    /// Free gas after a step `h` at the pressure `p` from `theta`: first-order release / absorption towards the
    /// Henry equilibrium with the time constant of the direction, exact for a constant pressure.
    pub fn relax(&self, theta: f64, p: f64, h: f64) -> f64 {
        let eq = self.theta_eq(p);
        let tau = if eq > theta { self.tau_rel } else { self.tau_abs };
        if tau <= 0.0 { eq } else { eq + (theta - eq) * (-h / tau).exp() }
    }
}

/// Rayleigh–Plesset bubbles at the interior nodes of a wave pipe.
///
/// Every interior node i carries N = n·A·Δx equal bubbles (radius R, wall speed Ṙ, gas content c = p_g·V_b^κ).
/// With the characteristic constants of the step the node pressure is an algebraic function of the bubble volume
/// rate: P = P* + (Z/2)·N·dV_b/dt with P* = (C⁺ + C⁻)/2 (the discrete gas cavity model of Wylie (1984) with the
/// gas law replaced by the bubble dynamics). Together with the Rayleigh–Plesset equation
/// ρ·(R·R̈ + 3/2·Ṙ²) = p_v + p_g(R) − 2σ/R − 4μ·Ṙ/R − P this is integrated over the step by backward Euler in adaptive
/// substeps (|ΔR| ≤ 10 % of R per substep; L-stable, which the coupling needs: the node relation damps the bubble on a
/// time scale far below the step). The node keeps the step-mean pressure P̄ = P* + (Z/2)·N·ΔV_b/Δt, so that the flows
/// of the two characteristics change the liquid volume by exactly the bubble volume change. For small bubbles at
/// a pressure well above the vapour pressure the mixture wave speed of Wood / Wylie & Streeter,
/// a_m = a/√(1 + α·ρ·a²/(κ·p)), results.
#[derive(Clone, Debug)]
pub struct Bubbly {
    pub par: GasParams,
    /// bubbles per interior node and the liquid volume of a node [m³]
    pub count: f64,
    pub v_liq: f64,
    pub r: Vec<f64>,
    pub u: Vec<f64>,
    /// gas content p_g·V_b^κ of one bubble
    pub c: Vec<f64>,
    /// free gas, normal volume per liquid volume
    pub theta: Vec<f64>,
    /// largest number of substeps of a node step so far
    pub max_sub: usize,
}

const FOUR3PI: f64 = 4.0 / 3.0 * PI;

/// Equilibrium radius [m] of a bubble with the isothermal gas content `pv_gas` = p_g·V_b [Pa·m³] at the absolute
/// liquid pressure `p`: p_g + p_v − 2σ/R = p (the larger root; near the Blake threshold the radius of the
/// threshold).
pub fn equilibrium_radius(pv_gas: f64, p: f64, p_vap: f64, sigma: f64) -> f64 {
    let f = |r: f64| pv_gas / (FOUR3PI * r.powi(3)) + p_vap - 2.0 * sigma / r - p;
    // ideal-gas start (no surface tension), then Newton on ln R
    let dp = (p - p_vap).max(1e3);
    let mut r = (pv_gas.max(1e-30) / (FOUR3PI * dp)).cbrt().max(1e-9);
    for _ in 0..100 {
        let fr = f(r);
        let df = -3.0 * pv_gas / (FOUR3PI * r.powi(4)) + 2.0 * sigma / (r * r);
        if df >= 0.0 {
            // past the Blake threshold: no stable equilibrium, take the threshold radius
            break;
        }
        let rn = (r - fr / df).clamp(0.5 * r, 2.0 * r);
        if (rn - r).abs() < 1e-12 * r {
            r = rn;
            break;
        }
        r = rn;
    }
    r
}

/// One backward Euler substep `d` of a bubble coupled to its node: returns the new radius and wall speed.
fn be_bubble(
    rk: f64,
    uk: f64,
    c: f64,
    kappa: f64,
    count: f64,
    p_star: f64,
    z: f64,
    d: f64,
    rho: f64,
    mu: f64,
    sigma: f64,
    pv: f64,
    rmin: f64,
) -> (f64, f64) {
    let vk = FOUR3PI * rk.powi(3);
    let pg = |r: f64| c / (FOUR3PI * r.powi(3)).powf(kappa);
    let mut r1 = (rk + d * uk).max(rmin);
    for _ in 0..60 {
        let u1 = (r1 - rk) / d;
        let v1 = FOUR3PI * r1.powi(3);
        let p = p_star + 0.5 * z * count * (v1 - vk) / d;
        let f =
            rho * r1 * (u1 - uk) / d + 1.5 * rho * u1 * u1 - (pv + pg(r1) - 2.0 * sigma / r1 - 4.0 * mu * u1 / r1) + p;
        let du = 1.0 / d;
        let df = rho * (u1 - uk) / d + rho * r1 * du / d + 3.0 * rho * u1 * du
            - (-3.0 * kappa * pg(r1) / r1 + 2.0 * sigma / (r1 * r1) - 4.0 * mu * (du / r1 - u1 / (r1 * r1)))
            + 0.5 * z * count * 4.0 * PI * r1 * r1 / d;
        let rn = if df.is_finite() && df != 0.0 { (r1 - f / df).clamp(0.5 * r1, 2.0 * r1) } else { r1 };
        if (rn - r1).abs() < 1e-12 * r1 {
            r1 = rn;
            break;
        }
        r1 = rn;
    }
    let r1 = r1.max(rmin);
    (r1, (r1 - rk) / d)
}

/// Advances the bubbles of a node over the step `h` with the node relation P = P* + (Z/2)·N·dV_b/dt (absolute
/// pressures). Returns the radius, wall speed, step-mean node pressure and the number of substeps.
pub fn bubble_node_step(
    r0: f64,
    u0: f64,
    c: f64,
    kappa: f64,
    count: f64,
    p_star: f64,
    z: f64,
    h: f64,
    rho: f64,
    mu: f64,
    sigma: f64,
    pv: f64,
    rmin: f64,
) -> (f64, f64, f64, usize) {
    let (mut t, mut r, mut u, mut d, mut n) = (0.0_f64, r0, u0, h, 0usize);
    while t < h * (1.0 - 1e-12) && n < 100_000 {
        d = d.min(h - t);
        let (r1, u1) = be_bubble(r, u, c, kappa, count, p_star, z, d, rho, mu, sigma, pv, rmin);
        if (r1 - r).abs() > 0.1 * r && d > 1e-9 * h {
            d *= 0.25;
            continue;
        }
        r = r1;
        u = u1;
        t += d;
        n += 1;
        d *= 2.0;
    }
    let p_bar = p_star + 0.5 * z * count * FOUR3PI * (r.powi(3) - r0.powi(3)) / h;
    (r, u, p_bar, n)
}

/// A pipe of the method of characteristics.
#[derive(Clone, Debug)]
pub struct Moc {
    pub name: String,
    /// end nodes in the network (inlet x = 0, outlet x = L)
    pub node: [usize; 2],
    /// number of reaches
    pub n: usize,
    pub len: f64,
    pub d: f64,
    pub area: f64,
    pub rough: f64,
    pub corr: Corr,
    /// user-code friction factor that replaces `corr`
    pub user: Option<friction::UserFriction>,
    /// calibration factor on the friction factor, and the sum of the minor losses (spread over the reaches)
    pub f_mult: f64,
    pub k_minor: f64,
    /// rise from inlet to outlet [m]
    pub dz: f64,
    /// reference density [kg/m³], viscosity [Pa·s], vapour pressure [Pa]
    pub rho: f64,
    pub mu: f64,
    pub p_vap: f64,
    /// wave speed after the adjustment to Δx = a·Δt [m/s], and the unadjusted value
    pub a: f64,
    pub a_nominal: f64,
    /// time step [s]
    pub dt: f64,
    /// characteristic impedance Z = ρ·a/A [Pa·s/m³]
    pub z: f64,
    /// piezometric pressure at the nodes 0..=n [Pa]
    pub p: Vec<f64>,
    /// flow leaving each node downstream / arriving from upstream [m³/s] (equal outside a cavity)
    pub qd: Vec<f64>,
    pub qu: Vec<f64>,
    /// cavity volume per node [m³]
    pub cav: Vec<f64>,
    pub cavitation: bool,
    pub psi: f64,
    unsteady: Option<UnsteadyState>,
    visco: Option<Visco>,
    /// bubbles at the interior nodes (replaces the discrete vapour cavities there)
    pub bubbly: Option<Bubbly>,
    // characteristic constants of the current step
    cp: Vec<f64>,
    cm: Vec<f64>,
    /// wall creep source of the step per node, linear in the new piezometric pressure: S·Δt = s0 + s1·P [Pa]
    vs0: Vec<f64>,
    vs1: Vec<f64>,
    /// piezometric offset ρ·g·z of the two end nodes [Pa] and the end constants of the flow out of the node
    pub off: [f64; 2],
    pub c_end: [f64; 2],
    /// peak values over the run
    pub p_min: f64,
    pub p_max: f64,
}

impl Moc {
    /// Builds the pipe for the step `dt`: the number of reaches is round(L/(a·Δt)) (at least one) and the wave
    /// speed becomes L/(N·Δt). The wave speed `a` is the nominal one of the fluid and the pipe wall.
    pub fn new(
        name: &str,
        node: [usize; 2],
        len: f64,
        d: f64,
        rough: f64,
        corr: Corr,
        dz: f64,
        rho: f64,
        mu: f64,
        p_vap: f64,
        a_nominal: f64,
        dt: f64,
    ) -> Moc {
        let area = PI * d * d / 4.0;
        let n = ((len / (a_nominal * dt)).round() as usize).max(1);
        let a = len / (n as f64 * dt);
        let z = rho * a / area;
        Moc {
            name: name.into(),
            node,
            n,
            len,
            d,
            area,
            rough,
            corr,
            user: None,
            f_mult: 1.0,
            k_minor: 0.0,
            dz,
            rho,
            mu,
            p_vap,
            a,
            a_nominal,
            dt,
            z,
            p: vec![0.0; n + 1],
            qd: vec![0.0; n + 1],
            qu: vec![0.0; n + 1],
            cav: vec![0.0; n + 1],
            cavitation: false,
            psi: 0.8,
            unsteady: None,
            visco: None,
            bubbly: None,
            cp: vec![0.0; n + 1],
            cm: vec![0.0; n + 1],
            vs0: vec![0.0; n + 1],
            vs1: vec![0.0; n + 1],
            off: [0.0, rho * G * dz],
            c_end: [0.0; 2],
            p_min: f64::INFINITY,
            p_max: f64::NEG_INFINITY,
        }
    }

    /// Switches the unsteady friction model on; `re_ref` is the Reynolds number that sets the shear decay of the
    /// Vardy–Brown weighting function.
    pub fn set_unsteady(&mut self, model: Unsteady, re_ref: f64, terms: usize) {
        if model == Unsteady::Off {
            self.unsteady = None;
            return;
        }
        let nu = self.mu / self.rho;
        let r2 = (self.d / 2.0).powi(2);
        let tau_min = nu * self.dt / r2;
        let fit = match model {
            Unsteady::VardyBrown => fit_exponentials(&|t| vardy_brown_w(t, re_ref), tau_min, terms),
            Unsteady::Trikha => TRIKHA.to_vec(),
            _ => fit_exponentials(&zielke_w, tau_min, terms),
        };
        let terms: Vec<(f64, f64)> = fit.into_iter().map(|(m, n)| (m, n * nu / r2)).collect();
        let c_u = 16.0 * self.mu * (self.len / self.n as f64) / (self.d * self.d * self.area);
        self.unsteady = Some(UnsteadyState { y: vec![vec![0.0; terms.len()]; self.n + 1], terms, c_u });
    }

    /// Whether unsteady friction is on.
    pub fn has_unsteady(&self) -> bool {
        self.unsteady.is_some()
    }

    /// Viscoelastic wall: Kelvin–Voigt elements (c_k [1/Pa], τ_k [s]) of the retarded hoop strain (see [`Visco`]).
    /// Call before [`Moc::init_steady`], which takes the initial pressures as the unstrained state.
    pub fn set_viscoelastic(&mut self, elems: &[(f64, f64)]) {
        let el: Vec<(f64, f64)> = elems.iter().copied().filter(|(c, t)| *c > 0.0 && *t > 0.0).collect();
        if el.is_empty() {
            self.visco = None;
            return;
        }
        self.visco = Some(Visco { eps: vec![vec![0.0; el.len()]; self.n + 1], p_ref: self.p.clone(), elems: el });
    }

    /// Bubbly liquid: Rayleigh–Plesset nuclei with gas release and absorption at the interior nodes (see [`Bubbly`]).
    /// Call before [`Moc::init_steady`], which puts the bubbles in equilibrium with the initial pressures.
    pub fn set_bubbly(&mut self, par: GasParams) {
        let v_liq = self.area * self.len / self.n as f64;
        let n1 = self.n + 1;
        self.bubbly = Some(Bubbly {
            par,
            count: (par.n_nuc * v_liq).max(1e-30),
            v_liq,
            r: vec![par.r_min; n1],
            u: vec![0.0; n1],
            c: vec![0.0; n1],
            theta: vec![par.theta0.max(par.theta_floor()); n1],
            max_sub: 0,
        });
    }

    /// Reach friction pressure drop R(Q) [Pa] at flow `q` (Darcy–Weisbach and the share of the minor losses).
    fn friction(&self, q: f64) -> f64 {
        let dx = self.len / self.n as f64;
        let re = 4.0 * self.rho * q.abs() / (PI * self.d * self.mu);
        let f = friction::factor(self.corr, self.user.as_ref(), re, self.rough / self.d) * self.f_mult;
        (f * dx / self.d + self.k_minor / self.n as f64) * self.rho / (2.0 * self.area * self.area) * q.abs() * q
    }

    /// Unsteady friction pressure of one reach at node `i` [Pa].
    fn unsteady_p(&self, i: usize) -> f64 {
        match &self.unsteady {
            Some(u) => u.c_u * u.terms.iter().zip(&u.y[i]).map(|((m, _), y)| m * y).sum::<f64>(),
            None => 0.0,
        }
    }

    /// Piezometric offset ρ·g·z of node `i` [Pa].
    fn og(&self, i: usize) -> f64 {
        self.rho * G * self.dz * i as f64 / self.n as f64
    }

    /// Initial steady state: flow `q` everywhere, piezometric pressures linear between the end values; the wall is
    /// unstrained and the bubbles are in equilibrium with these pressures.
    pub fn init_steady(&mut self, p_in: f64, p_out: f64, q: f64) {
        let (pi, po) = (p_in + self.off[0], p_out + self.off[1]);
        for i in 0..=self.n {
            self.p[i] = pi + (po - pi) * i as f64 / self.n as f64;
            self.qd[i] = q;
            self.qu[i] = q;
            self.cav[i] = 0.0;
        }
        if let Some(u) = self.unsteady.as_mut() {
            for y in u.y.iter_mut() {
                y.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        if let Some(v) = self.visco.as_mut() {
            v.p_ref = self.p.clone();
            for e in v.eps.iter_mut() {
                e.iter_mut().for_each(|x| *x = 0.0);
            }
        }
        let pabs: Vec<f64> = (0..=self.n).map(|i| self.pressure(i)).collect();
        let pv = self.p_vap;
        if let Some(b) = self.bubbly.as_mut() {
            for i in 0..=self.n {
                b.theta[i] = b.par.theta0.max(b.par.theta_floor());
                let pv_gas = b.theta[i] * b.v_liq * b.par.p_ref / b.count;
                let r = equilibrium_radius(pv_gas, pabs[i], pv, b.par.sigma);
                let vb = FOUR3PI * r.powi(3);
                b.r[i] = r;
                b.u[i] = 0.0;
                // content p_g·V^κ with the equilibrium gas pressure
                b.c[i] = (pv_gas / vb) * vb.powf(b.par.kappa);
            }
        }
        self.p_min = p_in.min(p_out);
        self.p_max = p_in.max(p_out);
        self.begin();
    }

    /// Characteristic constants of the step from the state at the start of it; sets the end relations
    /// Q_out(node) = g·P + c that the network solver uses.
    pub fn begin(&mut self) {
        let n = self.n;
        for i in 0..=n {
            if i >= 1 {
                self.cp[i] =
                    self.p[i - 1] + self.z * self.qd[i - 1] - self.friction(self.qd[i - 1]) - self.unsteady_p(i - 1);
            }
            if i < n {
                self.cm[i] =
                    self.p[i + 1] - self.z * self.qu[i + 1] + self.friction(self.qu[i + 1]) + self.unsteady_p(i + 1);
            }
        }
        // wall creep over the step: ε_k(new) = c_k·ΔP + (ε_k − c_k·ΔP)·e^(−Δt/τ_k) with the new pressure (implicit,
        // unconditionally stable), so S·Δt = 2ρa²·Σ (c_k·(P − P₀) − ε_k)·(1 − e^(−Δt/τ_k)) = s0 + s1·P
        let k2 = 2.0 * self.rho * self.a * self.a;
        for i in 0..=n {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            if let Some(v) = &self.visco {
                for (k, (c, tau)) in v.elems.iter().enumerate() {
                    let w = 1.0 - (-self.dt / tau).exp();
                    s0 += k2 * (-c * v.p_ref[i] - v.eps[i][k]) * w;
                    s1 += k2 * c * w;
                }
            }
            self.vs0[i] = s0;
            self.vs1[i] = s1;
        }
        self.c_end = [(self.vs0[0] - self.cm[0]) / self.z, (self.vs0[n] - self.cp[n]) / self.z];
    }

    /// Flow out of end node `e` (0 inlet, 1 outlet) into the pipe [m³/s] at node pressure `p` (absolute, at the node).
    pub fn q_out(&self, e: usize, p: f64) -> f64 {
        self.g_end(e) * (p + self.off[e]) + self.c_end[e]
    }

    /// dQ_out/dp of end `e` [m³/(s·Pa)]: 1/Z, more with a creeping wall.
    pub fn g_end(&self, e: usize) -> f64 {
        let i = if e == 0 { 0 } else { self.n };
        (1.0 + self.vs1[i]) / self.z
    }

    /// Advances the interior of the pipe over the step with the end pressures `p_end` (absolute pressures of the two
    /// nodes, solved by the network).
    pub fn finish(&mut self, p_end: [f64; 2]) {
        let n = self.n;
        let z = self.z;
        let mut np = vec![0.0; n + 1];
        let mut nqd = vec![0.0; n + 1];
        let mut nqu = vec![0.0; n + 1];
        let mut ncav = self.cav.clone();
        // ends
        np[0] = p_end[0] + self.off[0];
        let q0 = ((1.0 + self.vs1[0]) * np[0] + self.vs0[0] - self.cm[0]) / z;
        nqd[0] = q0;
        nqu[0] = q0;
        np[n] = p_end[1] + self.off[1];
        let qn = (self.cp[n] - (1.0 + self.vs1[n]) * np[n] - self.vs0[n]) / z;
        nqd[n] = qn;
        nqu[n] = qn;
        let mut bub = self.bubbly.take();
        // interior nodes
        for i in 1..n {
            let (s0, s1) = (self.vs0[i], self.vs1[i]);
            let (cp, cm) = (self.cp[i], self.cm[i]);
            let p_star = (0.5 * (cp + cm) - s0) / (1.0 + s1);
            let qi = (cp - cm) / (2.0 * z);
            np[i] = p_star;
            nqd[i] = qi;
            nqu[i] = qi;
            if let Some(b) = bub.as_mut() {
                // gas release / absorption at the pressure of the start of the step, then the bubbles with the node
                let og = self.og(i);
                let p_old = self.p[i] - og;
                let th = b.par.relax(b.theta[i], p_old, self.dt);
                let vb = FOUR3PI * b.r[i].powi(3);
                let d_pv = (th - b.theta[i]) * b.v_liq * b.par.p_ref / b.count;
                b.c[i] = (b.c[i] + d_pv * vb.powf(b.par.kappa - 1.0)).max(1e-300);
                b.theta[i] = th;
                let z_eff = z / (1.0 + s1);
                let (r, u, p_bar, ns) = bubble_node_step(
                    b.r[i],
                    b.u[i],
                    b.c[i],
                    b.par.kappa,
                    b.count,
                    p_star - og,
                    z_eff,
                    self.dt,
                    self.rho,
                    self.mu,
                    b.par.sigma,
                    self.p_vap,
                    b.par.r_min,
                );
                b.r[i] = r;
                b.u[i] = u;
                b.max_sub = b.max_sub.max(ns);
                let pp = p_bar + og;
                let s = s0 + s1 * pp;
                np[i] = pp;
                nqu[i] = (cp - pp - s) / z;
                nqd[i] = (pp + s - cm) / z;
                continue;
            }
            if self.cavitation {
                let pv = self.p_vap + self.og(i);
                if self.cav[i] > 0.0 || p_star < pv {
                    let s = s0 + s1 * pv;
                    let qu = (cp - pv - s) / z;
                    let qd = (pv + s - cm) / z;
                    let old = self.qd[i] - self.qu[i];
                    let mut v = self.cav[i] + self.dt * (self.psi * (qd - qu) + (1.0 - self.psi) * old);
                    if v <= 0.0 && p_star < pv {
                        // the weighted old flow imbalance would close a cavity that the characteristics still demand
                        // (the liquid cannot hold p < p_v): the implicit form, whose imbalance is positive here
                        v = self.cav[i] + self.dt * (qd - qu);
                    }
                    if v > 0.0 {
                        np[i] = pv;
                        nqu[i] = qu;
                        nqd[i] = qd;
                        ncav[i] = v;
                    } else {
                        ncav[i] = 0.0;
                    }
                }
            }
        }
        self.bubbly = bub;
        // wall creep with the new pressures
        if let Some(v) = self.visco.as_mut() {
            for i in 0..=n {
                for (k, (c, tau)) in v.elems.iter().enumerate() {
                    let e = (-self.dt / tau).exp();
                    let target = c * (np[i] - v.p_ref[i]);
                    v.eps[i][k] = target + (v.eps[i][k] - target) * e;
                }
            }
        }
        // unsteady friction recursion with the flow change of the step
        if let Some(u) = self.unsteady.as_mut() {
            for i in 0..=n {
                let dq = 0.5 * (nqd[i] + nqu[i]) - 0.5 * (self.qd[i] + self.qu[i]);
                for (k, (_, a)) in u.terms.iter().enumerate() {
                    let e = (-a * self.dt).exp();
                    u.y[i][k] = e * u.y[i][k] + dq / self.dt * (1.0 - e) / a;
                }
            }
        }
        self.p = np;
        self.qd = nqd;
        self.qu = nqu;
        self.cav = ncav;
        // absolute pressure extremes of the run (a discrete cavity holds the liquid at the vapour pressure)
        for i in 0..=n {
            let a = self.pressure(i);
            self.p_min = self.p_min.min(if self.cavitation { a.max(self.p_vap) } else { a });
            self.p_max = self.p_max.max(a);
        }
        self.begin();
    }

    /// Total cavity volume [m³].
    pub fn cavity_volume(&self) -> f64 {
        self.cav.iter().sum()
    }

    /// Total free gas / vapour volume of the bubbles [m³] (0 without the bubbly model).
    pub fn gas_volume(&self) -> f64 {
        match &self.bubbly {
            Some(b) => (1..self.n).map(|i| b.count * FOUR3PI * b.r[i].powi(3)).sum(),
            None => 0.0,
        }
    }

    /// Largest void fraction of a node (bubble volume over liquid volume).
    pub fn max_void(&self) -> f64 {
        match &self.bubbly {
            Some(b) => (1..self.n).map(|i| b.count * FOUR3PI * b.r[i].powi(3) / b.v_liq).fold(0.0, f64::max),
            None => 0.0,
        }
    }

    /// Mean free gas content of the interior nodes (normal volume per liquid volume).
    pub fn free_gas(&self) -> f64 {
        match &self.bubbly {
            Some(b) if self.n > 1 => (1..self.n).map(|i| b.theta[i]).sum::<f64>() / (self.n - 1) as f64,
            _ => 0.0,
        }
    }

    /// Whether the wall is viscoelastic.
    pub fn has_viscoelastic(&self) -> bool {
        self.visco.is_some()
    }

    /// Volume [m³] the wall has taken up by creep (retarded strain): Σ 2·ε_r·A·Δx.
    pub fn creep_volume(&self) -> f64 {
        match &self.visco {
            Some(v) => {
                let dx = self.len / self.n as f64;
                (0..=self.n)
                    .map(|i| {
                        v.eps[i].iter().sum::<f64>()
                            * 2.0
                            * self.area
                            * dx
                            * if i == 0 || i == self.n { 0.5 } else { 1.0 }
                    })
                    .sum()
            }
            None => 0.0,
        }
    }

    /// Absolute pressure at node `i` [Pa].
    pub fn pressure(&self, i: usize) -> f64 {
        self.p[i] - self.og(i)
    }

    /// Minimum and maximum absolute pressure along the pipe now [Pa].
    pub fn pressure_range(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..=self.n {
            let p = self.pressure(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo, hi)
    }

    /// Flow into the pipe at the inlet end and out of it at the outlet end [m³/s].
    pub fn end_flows(&self) -> (f64, f64) {
        (self.qd[0], self.qu[self.n])
    }

    /// Joukowsky pressure change ρ·a·Δv [Pa] for a velocity change `dv` [m/s].
    pub fn joukowsky(&self, dv: f64) -> f64 {
        self.rho * self.a * dv
    }
}
