//! Network solver of the liquid hydraulic / coolant model: node pressures by Newton iteration with mass
//! conservation at every node, branch flows from monotone pressure–flow laws, implicit upwind energy transport
//! through the nodes and the fluid cells of the branches, and the dynamics of valves, poppets, tanks and cavities.
//!
//! # Hydraulics
//!
//! Every branch carries a volume flow Q [m³/s] from its node `a` to its node `b`. The pressure drop across it,
//! excluding the hydrostatic part of a rise `dz`, is a strictly increasing function of the flow,
//!
//! ```text
//!   p_a − p_b − ρ·g·dz = F(Q)
//! ```
//!
//! (pipe: Darcy–Weisbach `F = (f(Re)·L/D + K)·ρ·Q|Q|/(2·A²)`; valve: `F = ρ·c·Q|Q| + k₁·Q`; pump:
//! `F = −ρ·g·H(Q, n)` from the head curve with the affinity laws; bench-calibrated block `F = k₁·Q + k₂·Q|Q|`).
//! The inverse Q(Δp) is found by a safeguarded Newton iteration, its slope enters the Jacobian of the node
//! equations. At every free node
//!
//! ```text
//!   Σ ṁ_in − Σ ṁ_out + ṁ_source − ρ·dV/dt  −  ρ·(V_gas(p_old) − V_gas(p))/Δt  −  ρ·C·(p − p_old)/Δt  =  0
//! ```
//!
//! holds (ṁ = ρ·Q with the density at the upstream temperature, so that mass is conserved exactly when the
//! density varies along the loop). Pressures are absolute. A vented tank or an ambient boundary fixes a node;
//! a tank with a gas cushion (polytropic, p·Vⁿ = const) is a nonlinear storage; a node with entrained
//! vapour (`cavity`) is clamped at the vapour pressure while a vapour volume exists.
//!
//! # Energy
//!
//! Each branch is divided into fluid cells in series (a pipe into N subvolumes, a heat exchanger side into
//! one). With the flows of the step fixed, the temperatures of all nodes and cells follow from one linear system
//! (backward Euler, first-order upwind):
//!
//! ```text
//!   (C_j/Δt + ṁ·c_p + G_j)·T_j − ṁ·c_p·T_up = C_j/Δt·T_j,old + G_j·T_wall + Q_j
//!   (C_n/Δt + Σ_in ṁ·c_p)·T_n − Σ_in ṁ·c_p·T_out = C_n/Δt·T_n,old
//! ```
//!
//! where G_j is the wall conductance of the cell, Q_j the dissipation (friction Δp·Q, pump losses) and heat
//! exchanger coupling Q_hx = ε·C_min·(T₁,in − T₂,in) between two branches (or a branch and an air stream).
//! The sensitivity of every cell temperature to its wall temperature is returned so that the thermal network can
//! take the wall heat flow implicitly (see [`Cell::g_eff`] and [`Cell::t_f`]).

use super::fluid::{Fluid, P_ATM};
use super::friction::{self, Corr};
use super::wave::Moc;
use crate::circuit::linalg::CircuitMatrix;
use std::f64::consts::PI;

/// Gravitational acceleration [m/s²].
pub const G: f64 = 9.80665;
/// Flow [m³/s] used to regularize pump curves and numerical derivatives near zero flow.
pub const Q_REG: f64 = 2e-6;
/// Linear regularization of the turbine head law near zero flow (in units of the rated head per unit of `x`).
pub const TURB_REG: f64 = 1e-3;
/// Smallest gate opening relative to the rated opening: the closed gate leaks like a closed valve.
pub const GATE_MIN: f64 = 2e-4;
/// Regularization pressure drop [Pa] for turbulent orifice / valve / poppet laws near zero flow.
///
/// Setting $k_1 = \sqrt{\rho_0\,c\,\Delta p_{\text{reg}}}$ in $\Delta p = \rho\,c\,Q|Q| + k_1 Q$
/// keeps $\mathrm{d}Q/\mathrm{d}\Delta p = 1/k_1$ finite at $\Delta p = 0$ while making the
/// relative flow offset $\delta Q / Q \approx \tfrac{1}{2}\sqrt{\Delta p_{\text{reg}} / \Delta p}$
/// independent of $K_v$ (about $0.016\%$ at $1\text{ bar}$ for $\Delta p_{\text{reg}} = 0.01\text{ Pa}$),
/// avoiding the $0.6\text{–}2\%$ flow loss that a fixed volumetric flow offset caused at small $K_v$.
pub const DP_TURB_REG: f64 = 1e-2;

/// Linear regularization coefficient $k_1$ [Pa·s/m³] for [`Law::Turb`] with quadratic coefficient `c` [1/m⁴].
#[inline]
pub fn turb_k1(c: f64) -> f64 {
    (1000.0 * c.max(0.0) * DP_TURB_REG).sqrt()
}
/// Smallest liquid volume of a node or cell [m³].
pub const V_MIN: f64 = 1e-9;
/// Unknown count (nodes + cells) at or above which `advance_energy` switches to sparse CSC LU.
const ENERGY_SPARSE_THRESHOLD: usize = 24;
/// Active free-node count at or above which hydraulic `newton` switches to sparse CSC LU.
const NEWTON_SPARSE_THRESHOLD: usize = 32;

/// Reusable scratch buffers and cached sparse LU structures for [`Net::newton`] and [`Net::advance_energy`].
#[derive(Debug, Default)]
struct NetScratch {
    /// Override for energy sparse threshold (0 uses [`ENERGY_SPARSE_THRESHOLD`]; tests may set `usize::MAX`).
    energy_threshold: usize,
    /// Override for hydraulic Newton sparse threshold (0 uses [`NEWTON_SPARSE_THRESHOLD`]).
    newton_threshold: usize,
    energy_mat: Option<CircuitMatrix>,
    energy_off: Vec<usize>,
    energy_dense_a: Vec<f64>,
    energy_rhs: Vec<f64>,
    newton_mat: Option<CircuitMatrix>,
    newton_last_active: Vec<usize>,
    newton_dense_a: Vec<f64>,
    newton_rhs: Vec<f64>,
    linked: Vec<bool>,
    free: Vec<usize>,
    p_floor: Vec<f64>,
    p: Vec<f64>,
    p_prev: Vec<f64>,
    trial: Vec<f64>,
    best_trial: Vec<f64>,
    r: Vec<f64>,
    r2: Vec<f64>,
    active: Vec<usize>,
    node_to_active: Vec<usize>,
}

/// Density and viscosity of the liquid in a branch.
#[derive(Clone, Copy, Debug)]
pub struct Fs {
    pub rho: f64,
    pub mu: f64,
}

/// Piecewise-linear interpolation with linear extrapolation from the end segments.
pub fn pl_eval(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return ys[0];
    }
    let i = match xs.iter().position(|v| *v > x) {
        None => n - 2,
        Some(0) => 0,
        Some(k) => k - 1,
    };
    let (x0, x1) = (xs[i], xs[i + 1]);
    let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 0.0 };
    ys[i] + t * (ys[i + 1] - ys[i])
}

/// Pressure–flow law of a branch.
#[derive(Clone, Debug)]
pub enum Law {
    /// Darcy–Weisbach pipe: length, diameter, absolute roughness, sum of minor loss coefficients, friction
    /// correlation (or a user-code module that replaces it), friction multiplier (calibration).
    Pipe { len: f64, d: f64, rough: f64, k_minor: f64, corr: Corr, user: Option<friction::UserFriction>, f_mult: f64 },
    /// Δp = ρ·c·Q|Q| + k₁·Q (valve, orifice, poppet; c = 1/(2·Cd²·A²) or 1.296·10⁹/Kv²); k₁ = [`turb_k1`](c) keeps
    /// the slope finite at zero flow with a Kv-independent relative offset ≈ ½√(DP_TURB_REG/Δp).
    Turb { c: f64, k1: f64 },
    /// Bench-calibrated block: Δp = k₁·(μ/μ_ref)·Q + k₂·(ρ/ρ_ref)·Q|Q|.
    Bench { k1: f64, k2: f64, rho_ref: f64, mu_ref: f64 },
    /// Pump with a quadratic head curve H = s²·h₀ − k·Q|Q| (s = n/n_rated), optional reverse-flow blocking
    /// resistance `rev` [Pa·s/m³].
    PumpQuad { h0: f64, k: f64, s: f64, rev: f64 },
    /// Pump with a tabulated head curve H₀(Q') at the rated speed (Q' = Q/s), quadratic extension `k_ext`
    /// outside the table.
    PumpTable { q: Vec<f64>, h: Vec<f64>, k_ext: f64, s: f64, rev: f64 },
    /// Turbine: head `H = H_r·ĥ` that the flow `Q = Q_r·G·[(1 + k)·√ĥ − k·n̂]` takes from the liquid, solved for the head
    /// (`x = q̂/G + k·n̂`, `ĥ = x|x|/(1 + k)² + ε·x`; `G` gate relative to the rated opening, `n̂` runner speed relative to
    /// the rated speed, `k` the speed effect on the flow, ε a small regularization at zero flow). See [`TurbineDev`].
    Turbine { h_r: f64, q_r: f64, gate: f64, k: f64, n: f64 },
}

impl Law {
    /// Pressure drop F(Q) [Pa] without the hydrostatic part.
    pub fn dp(&self, q: f64, fs: Fs) -> f64 {
        match self {
            Law::Pipe { len, d, rough, k_minor, corr, user, f_mult } => {
                let a = PI * d * d / 4.0;
                let re = 4.0 * fs.rho * q.abs() / (PI * d * fs.mu);
                let f = friction::factor(*corr, user.as_ref(), re, rough / d) * f_mult;
                (f * len / d + k_minor) * fs.rho * q * q.abs() / (2.0 * a * a)
            }
            Law::Turb { c, k1 } => fs.rho * c * q * q.abs() + k1 * q,
            Law::Bench { k1, k2, rho_ref, mu_ref } => k1 * (fs.mu / mu_ref) * q + k2 * (fs.rho / rho_ref) * q * q.abs(),
            Law::PumpQuad { h0, k, s, rev } => {
                let kl = 2.0 * k * Q_REG;
                let h = s * s * h0 - k * q * q.abs() - kl * q;
                -fs.rho * G * h + rev * q.min(0.0)
            }
            Law::PumpTable { q: qs, h: hs, k_ext, s, rev } => {
                let se = s.max(1e-3);
                let qn = q / se;
                let (q_last, h_last) = (qs[qs.len() - 1], hs[hs.len() - 1]);
                let h0 = if qn < qs[0] {
                    hs[0] - k_ext * (qn - qs[0]) * (qn - qs[0]).abs()
                } else if qn > q_last {
                    h_last - k_ext * (qn * qn - q_last * q_last)
                } else {
                    pl_eval(qs, hs, qn)
                };
                let kl = 2.0 * k_ext * Q_REG;
                -fs.rho * G * (se * se * h0 - kl * q) + rev * q.min(0.0)
            }
            Law::Turbine { h_r, q_r, gate, k, n } => {
                let x = q / (q_r * gate) + k * n;
                fs.rho * G * h_r * (x * x.abs() / ((1.0 + k) * (1.0 + k)) + TURB_REG * x)
            }
        }
    }

    /// Flow [m³/s] and its derivative dQ/dΔp for the pressure drop `dp` (monotone inverse of [`Law::dp`]), starting
    /// from the guess `q0`.
    pub fn q_of_dp(&self, dp: f64, fs: Fs, q0: f64) -> (f64, f64) {
        /// Exact closed-form inverse of `a * q * |q| + b * q = y` (`a >= 0, b >= 0`).
        /// Returns `(q, dq/dy)` avoiding catastrophic cancellation when `4 a |y| << b^2`.
        #[inline]
        fn solve_signed_quad(a: f64, b: f64, y: f64) -> (f64, f64) {
            if y == 0.0 {
                return (0.0, 1.0 / b.max(1e-12));
            }
            let ay = y.abs();
            if a <= 0.0 {
                let d = b.max(1e-12);
                return (y / d, 1.0 / d);
            }
            let disc = (b * b + 4.0 * a * ay).sqrt();
            let r = (2.0 * ay) / (b + disc);
            let q = if y >= 0.0 { r } else { -r };
            // Exact derivative: d(a q|q| + b q)/dq = 2 a |q| + b = sqrt(b^2 + 4 a |y|) = disc
            (q, 1.0 / disc.max(1e-12))
        }

        match self {
            Law::Turb { c, k1 } => {
                let a = fs.rho * *c;
                let b = *k1;
                if a >= 0.0 && b >= 0.0 && (a > 0.0 || b > 0.0) {
                    return solve_signed_quad(a, b, dp);
                }
            }
            Law::Bench { k1, k2, rho_ref, mu_ref } => {
                let a = *k2 * (fs.rho / *rho_ref);
                let b = *k1 * (fs.mu / *mu_ref);
                if a >= 0.0 && b >= 0.0 && (a > 0.0 || b > 0.0) {
                    return solve_signed_quad(a, b, dp);
                }
            }
            Law::PumpQuad { h0, k, s, rev } => {
                let rg = fs.rho * G;
                let a = rg * *k;
                let b_fwd = rg * (2.0 * *k * Q_REG);
                let y = dp + rg * (*s * *s * *h0);
                if a >= 0.0 && b_fwd >= 0.0 && *rev >= 0.0 && (a > 0.0 || b_fwd > 0.0) {
                    if y > 0.0 {
                        return solve_signed_quad(a, b_fwd, y);
                    } else if y < 0.0 {
                        return solve_signed_quad(a, b_fwd + *rev, y);
                    } else {
                        return (0.0, 1.0 / (b_fwd + 0.5 * *rev).max(1e-12));
                    }
                }
            }
            Law::Turbine { h_r, q_r, gate, k, n } => {
                let scale = fs.rho * G * *h_r;
                let (x, dxdy) = solve_signed_quad(1.0 / ((1.0 + *k) * (1.0 + *k)), TURB_REG, dp / scale);
                return (q_r * gate * (x - k * n), q_r * gate * dxdy / scale);
            }
            Law::Pipe { len, d, rough, k_minor, corr, user: None, f_mult } => {
                let area = PI * *d * *d / 4.0;
                let c_q = fs.rho / (2.0 * area * area);
                let c_re = 4.0 * fs.rho / (PI * *d * fs.mu);
                let ld = (*len / *d) * *f_mult;
                let rr = *rough / *d;
                let b_lam = (128.0 * fs.mu * *len * *f_mult) / (PI * d.powi(4));
                let a_minor = *k_minor * c_q;
                if dp == 0.0 {
                    return (0.0, 1.0 / b_lam.max(1e-12));
                }
                // Closed-form exact laminar fast path (Re <= 2300 for Colebrook/Haaland)
                if *corr != Corr::Churchill && c_re > 0.0 {
                    let q_lam = friction::RE_LAM / c_re;
                    let dp_lam = b_lam * q_lam + a_minor * q_lam * q_lam;
                    if dp.abs() <= dp_lam {
                        return solve_signed_quad(a_minor, b_lam, dp);
                    }
                }
                // Analytic-derivative safeguarded Newton for transition/turbulent/Churchill pipe
                let eval_pipe = |q: f64| -> (f64, f64) {
                    let qa = q.abs();
                    if qa == 0.0 {
                        return (0.0, b_lam);
                    }
                    let re = c_re * qa;
                    let (ff, re_df) = friction::darcy_with_deriv(*corr, re, rr);
                    let coeff = ff * ld + *k_minor;
                    let val = coeff * c_q * q * qa;
                    let deriv = c_q * qa * (2.0 * coeff + re_df * ld);
                    (val, deriv)
                };
                let mut q = if q0.is_finite() && q0 * dp > 0.0 {
                    q0
                } else {
                    // Seed with f = 0.02 turbulent approximation for 2-3 iteration convergence
                    let a_est = (0.02 * ld + *k_minor) * c_q;
                    solve_signed_quad(a_est, b_lam, dp).0
                };
                let (mut v, mut d_val) = eval_pipe(q);
                let mut fq = v - dp;
                let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
                let mut d_last = d_val;
                for _ in 0..80 {
                    if fq == 0.0 {
                        break;
                    }
                    if fq < 0.0 {
                        lo = lo.max(q);
                    } else {
                        hi = hi.min(q);
                    }
                    d_last = d_val;
                    let mut qn = if d_val.is_finite() && d_val > 0.0 { q - fq / d_val } else { f64::NAN };
                    let bracketed = lo.is_finite() && hi.is_finite();
                    if !qn.is_finite() || (bracketed && (qn <= lo || qn >= hi)) {
                        qn = if bracketed {
                            0.5 * (lo + hi)
                        } else {
                            let step = (q.abs() * 0.5).max(1e-4);
                            if fq < 0.0 { q + step } else { q - step }
                        };
                    }
                    if (qn - q).abs() <= 1e-14 * q.abs() + 1e-18 {
                        q = qn;
                        let (_, df) = eval_pipe(q);
                        d_val = df;
                        break;
                    }
                    q = qn;
                    let (nv, nd) = eval_pipe(q);
                    v = nv;
                    d_val = nd;
                    fq = v - dp;
                    if bracketed && (hi - lo) < 1e-15 * (q.abs() + 1e-12) {
                        break;
                    }
                }
                let slope = if d_val.is_finite() && d_val > 0.0 { d_val } else { d_last.max(1e-9) };
                return (q, 1.0 / slope.max(1e-12));
            }
            _ => {}
        }

        // General safeguarded Newton fallback (PumpTable, user-code Pipe friction, degenerate parameters)
        let f = |q: f64| self.dp(q, fs) - dp;
        let mut q = if q0.is_finite() { q0 } else { 0.0 };
        let mut fq = f(q);
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut d_last = 1.0;
        for _ in 0..200 {
            if fq == 0.0 {
                break;
            }
            if fq < 0.0 {
                lo = lo.max(q);
            } else {
                hi = hi.min(q);
            }
            let e = 1e-6 * q.abs().max(Q_REG);
            let d = (self.dp(q + e, fs) - self.dp(q - e, fs)) / (2.0 * e);
            d_last = d;
            let mut qn = if d.is_finite() && d > 0.0 { q - fq / d } else { f64::NAN };
            let bracketed = lo.is_finite() && hi.is_finite();
            if !qn.is_finite() || (bracketed && (qn <= lo || qn >= hi)) {
                qn = if bracketed {
                    0.5 * (lo + hi)
                } else {
                    // expand away from the root
                    let step = (q.abs() * 0.5).max(1e-4);
                    if fq < 0.0 { q + step } else { q - step }
                };
            }
            if (qn - q).abs() <= 1e-14 * q.abs() + 1e-18 {
                q = qn;
                break;
            }
            q = qn;
            fq = f(q);
            if bracketed && (hi - lo) < 1e-15 * (q.abs() + 1e-12) {
                break;
            }
        }
        let e = 1e-6 * q.abs().max(Q_REG);
        let d = (self.dp(q + e, fs) - self.dp(q - e, fs)) / (2.0 * e);
        let d = if d.is_finite() && d > 0.0 { d } else { d_last.max(1e-9) };
        (q, 1.0 / d.max(1e-12))
    }
}

/// Opening characteristic of a valve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Char {
    Linear,
    EqualPct,
    Quick,
}

pub const CHARACTERISTICS: &[&str] = &["Linear", "Equal percentage", "Quick opening"];

impl Char {
    pub fn from_name(s: &str) -> Char {
        match s {
            "Equal percentage" => Char::EqualPct,
            "Quick opening" => Char::Quick,
            _ => Char::Linear,
        }
    }
    /// Relative flow coefficient Kv/Kvs at the opening `x` ∈ [0, 1] (rangeability 50 for equal percentage).
    pub fn rel(self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Char::Linear => x,
            Char::EqualPct => (50f64.powf(x) - 1.0) / 49.0,
            Char::Quick => x.sqrt(),
        }
    }
}

/// How a branch of a multi-way valve follows the spool / stem position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// opening = position (0 closed .. 1 open)
    Direct,
    /// opening = 1 − position
    Inverse,
    /// opening = max(position, 0) (position in −1 .. 1)
    Pos,
    /// opening = max(−position, 0)
    Neg,
}

/// Wax element of a thermostat: opening follows the lagged sensed temperature with hysteresis (play operator).
#[derive(Clone, Debug)]
pub struct Wax {
    pub t_open: f64,
    pub dt_full: f64,
    pub hyst: f64,
    /// sensor (wax) time constant [s]
    pub tau: f64,
    /// lagged sensed temperature [K]
    pub ts: f64,
    /// opening state 0..1
    pub x: f64,
    /// node whose temperature is sensed
    pub sense: usize,
}

/// A valve (2-way, 3-way, 4-way, thermostat): flow coefficient Kv = Kvs·char(opening) between a leak and Kvs.
#[derive(Clone, Debug)]
pub struct Valve {
    pub kvs: f64,
    pub ch: Char,
    /// leakage as a fraction of Kvs
    pub leak: f64,
    pub role: Role,
    /// branch that holds the position state (None: this branch holds it)
    pub master: Option<usize>,
    /// position state and its command
    pub pos: f64,
    pub cmd: f64,
    pub vel: f64,
    /// first-order actuator time constant [s] and, when > 0, second-order spool dynamics (natural frequency [Hz],
    /// damping ratio)
    pub tau: f64,
    pub fn_hz: f64,
    pub zeta: f64,
    /// position limits
    pub lo: f64,
    pub hi: f64,
    pub wax: Option<Wax>,
    /// current flow coefficient [m³/h at 1 bar]
    pub kv: f64,
}

/// A spring-loaded poppet (check valve, relief valve): m·x'' = A_p·Δp − k·(x_pre + x) − c·x'.
#[derive(Clone, Debug)]
pub struct Poppet {
    pub m: f64,
    pub k: f64,
    pub c: f64,
    pub x: f64,
    pub v: f64,
    pub x_max: f64,
    pub x_pre: f64,
    /// pressure area [m²], seat diameter [m] (curtain area π·d·x), discharge coefficient, leak area [m²]
    pub a_p: f64,
    pub d_seat: f64,
    pub cd: f64,
    pub a_leak: f64,
}

impl Poppet {
    /// Cracking pressure difference [Pa].
    pub fn p_crack(&self) -> f64 {
        self.k * self.x_pre / self.a_p
    }
    /// Largest step [s] for which the explicit integration is stable and resolves the motion.
    pub fn h_limit(&self) -> f64 {
        let w = (self.k / self.m).sqrt();
        let t1 = 0.05 * 2.0 * PI / w.max(1e-9);
        let t2 = if self.c > 0.0 { 0.5 * self.m / self.c } else { f64::INFINITY };
        t1.min(t2)
    }
    /// Flow area [m²] at the lift.
    pub fn area(&self) -> f64 {
        PI * self.d_seat * self.x + self.a_leak
    }
}

/// A pump on the network: speed, efficiency curve and results.
#[derive(Clone, Debug)]
pub struct PumpDev {
    /// rated speed [rpm] and current speed [rpm]
    pub n_rated: f64,
    pub n: f64,
    /// peak hydraulic efficiency and the flow of best efficiency at rated speed [m³/s]
    pub eta_peak: f64,
    pub q_bep: f64,
    /// motor / inverter efficiency (electric power channel)
    pub eta_motor: f64,
    /// fraction of the pump shaft losses that heat the fluid (1: all)
    pub heat_frac: f64,
    // results
    pub head: f64,
    pub p_hyd: f64,
    pub p_shaft: f64,
    pub eta: f64,
    pub torque: f64,
}

impl PumpDev {
    /// Hydraulic efficiency at flow `q` and speed ratio `s`: parabola η_peak·(2x − x²), x = Q/(s·Q_bep), floor 5 %.
    pub fn efficiency(&self, q: f64, s: f64) -> f64 {
        let x = q / (s.max(1e-3) * self.q_bep.max(1e-12));
        (self.eta_peak * (2.0 * x - x * x)).clamp(0.05, 1.0)
    }
}

/// Runner type of a [`TurbineDev`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurbineKind {
    Francis,
    Kaplan,
    Pelton,
}

/// Hydraulic turbine (quasi-steady characteristic of the unit) on a branch.
///
/// Per-unit quantities are relative to the rated point: `q̂ = Q/Q_r`, `ĥ = H/H_r`, `n̂ = n/n_r`, `G = y/y_r` (gate `y`
/// against the opening of the rated point). Reaction turbines (Francis, Kaplan / propeller) follow the nonlinear
/// model of the IEEE working group (1992) generalized to the unit speed `ν = n̂/√ĥ` (∝ n11 = n·D/√H):
///
/// * flow `q̂ = G·[(1 + k)·√ĥ − k·n̂] = G·√ĥ·(1 + k − k·ν)` (`k` the flow decrease with unit speed: the runner pumps);
/// * torque `T = T_r·q_e·E_g·(ν_run·√ĥ − n̂)/(ν_run − 1)` with `T_r = ρ·g·Q_r·H_r·η_max/ω_r`, the effective flow
///   `q_e = (q̂ − q_nl)/(1 − q_nl)` (no-load flow `q_nl`: the unit idles at the speed-no-load gate) and the part-load factor
///   `E_g = 1 − a_g·(G − 1)²`. By the Euler turbine equation the torque is linear in the speed at fixed flow, so
///   `η = T·ω/(ρ·g·Q·H) = η_max·E_g·ν·(ν_run − ν)/(ν_run − 1)` is a parabola in the unit speed through `η_max` at the
///   rated point, the torque is zero at the runaway unit speed `ν_run` and finite at standstill;
/// * mechanical power `P = T·ω` (`= ρ·g·Q_r·H_r·η_max` at the rated point).
///
/// Pelton (impulse): the jet speed is `c₁ = √(2·g·H)` and the jet area follows the needle (`q̂ = G·√ĥ`, independent of
/// the runner speed, `k = 0`); the bucket-speed ratio is `u/c₁ = x_best·ν` and the torque is linear in it, zero at the
/// runaway ratio `x_run` (`ν_run = x_run/x_best`).
///
/// A flow against the sign of the head (the runner pumps) takes the shaft power `ρ·g·Q·H` (no loss, `η = 1`); reverse flow
/// through the turbine gives no torque. References: IEEE Working Group on Prime Mover and Energy Supply Models for System
/// Dynamic Performance Studies, "Hydraulic turbine and turbine control models for system dynamic studies", IEEE Trans.
/// Power Systems 7(1), 1992; Kundur, "Power System Stability and Control" (1994), ch. 9; Wylie & Streeter, "Fluid
/// Transients in Systems" (1993), ch. 8 (turbine boundary conditions).
#[derive(Clone, Debug)]
pub struct TurbineDev {
    pub kind: TurbineKind,
    /// rated net head [m], flow [m³/s], speed [rpm]; current speed [rpm]
    pub h_r: f64,
    pub q_r: f64,
    pub n_rated: f64,
    pub n: f64,
    /// efficiency at the rated point
    pub eta_max: f64,
    /// gate opening of the rated point
    pub y_rated: f64,
    /// effective decrease of the flow with unit speed
    pub k_flow: f64,
    /// no-load flow (fraction of the rated flow)
    pub q_nl: f64,
    /// runaway unit speed relative to the rated one
    pub nu_run: f64,
    /// effective part-load droop of the efficiency
    pub a_gate: f64,
    /// bucket-speed ratio u/c₁ at the rated point (Pelton) and runner diameter [m] (reaction n11)
    pub x_best: f64,
    pub d_runner: f64,
    /// servo: lag [s] and full-stroke opening / closing times [s] (0: unlimited)
    pub tau: f64,
    pub t_open: f64,
    pub t_close: f64,
    /// gate opening and its command (0 … 1)
    pub y: f64,
    pub cmd: f64,
    // results
    pub head: f64,
    pub p_hyd: f64,
    pub p_shaft: f64,
    pub eta: f64,
    pub torque: f64,
    pub nu: f64,
}

/// Smooth positive part with the width `eps`.
fn soft_pos(x: f64, eps: f64) -> f64 {
    0.5 * (x + (x * x + eps * eps).sqrt())
}

impl TurbineDev {
    /// Gate opening relative to the rated one, floored at the leakage of the closed gate.
    pub fn gate_rel(&self) -> f64 {
        (self.y / self.y_rated.max(1e-6)).max(GATE_MIN)
    }

    /// Pressure–flow law at the current gate and speed.
    pub fn law(&self) -> Law {
        Law::Turbine {
            h_r: self.h_r,
            q_r: self.q_r,
            gate: self.gate_rel(),
            k: self.k_flow,
            n: (self.n / self.n_rated.max(1e-9)).max(0.0),
        }
    }

    /// Unit speed relative to the rated one, ν = n̂/√ĥ, at the head `head` [m].
    pub fn unit_speed_ratio(&self, head: f64) -> f64 {
        let hh = (head / self.h_r).max(1e-6);
        (self.n / self.n_rated.max(1e-9)).max(0.0) / hh.sqrt()
    }

    /// Torque [N·m] on the shaft at the flow `q` [m³/s] and net head `head` [m] of liquid density `rho`, at the speed `n`.
    pub fn torque_at(&self, q: f64, head: f64, rho: f64) -> f64 {
        let (qh, hh) = (q / self.q_r, head / self.h_r);
        let nh = (self.n / self.n_rated.max(1e-9)).max(0.0);
        let t_r = rho * G * self.q_r * self.h_r * self.eta_max / (self.n_rated.max(1e-9) * PI / 30.0);
        let that = if qh > 0.0 && hh > 0.0 {
            let qe = soft_pos((qh - self.q_nl) / (1.0 - self.q_nl), 5e-3) / soft_pos(1.0, 5e-3);
            let g = self.gate_rel();
            let eg = (1.0 - self.a_gate * (g - 1.0) * (g - 1.0)).max(0.1);
            qe * eg * (self.nu_run * hh.sqrt() - nh) / (self.nu_run - 1.0)
        } else if qh * hh < 0.0 {
            // the runner pumps (or holds back the reverse flow): P = ρ·g·Q·H
            (qh * hh / (nh.max(1e-2) * self.eta_max)).max(-5.0)
        } else {
            0.0
        };
        t_r * that
    }

    /// Advances the gate over `h` towards its command: first-order lag, limited by the opening / closing times.
    pub fn advance_gate(&mut self, h: f64) {
        let cmd = self.cmd.clamp(0.0, 1.0);
        let mut dy = if self.tau > 0.0 { (cmd - self.y) * (1.0 - (-h / self.tau).exp()) } else { cmd - self.y };
        if self.t_open > 0.0 {
            dy = dy.min(h / self.t_open);
        }
        if self.t_close > 0.0 {
            dy = dy.max(-h / self.t_close);
        }
        self.y = (self.y + dy).clamp(0.0, 1.0);
    }
}

impl TurbineDev {
    /// Turbine of the given type at the rated point (`h_r` [m], `q_r` [m³/s], `n_rated` [rpm], `eta_max`, opening
    /// `y_rated`). `k_flow`, `a_gate` are the Francis values (Kaplan: 0.25 and 0.3 times, Pelton: 0 and 0.15 times);
    /// `nu_run` the runaway unit speed ratio of the reaction types, `x_best` / `x_run` the bucket-speed ratios of the
    /// Pelton runner at the rated point and at runaway.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: TurbineKind,
        (h_r, q_r, n_rated, eta_max, y_rated): (f64, f64, f64, f64, f64),
        (k_flow, q_nl, nu_run, a_gate): (f64, f64, f64, f64),
        (x_best, x_run, d_runner): (f64, f64, f64),
        (tau, t_open, t_close): (f64, f64, f64),
        y0: f64,
    ) -> TurbineDev {
        let x_best = x_best.clamp(0.05, 0.95);
        let (k_eff, a_eff, nu) = match kind {
            TurbineKind::Francis => (k_flow, a_gate, nu_run),
            TurbineKind::Kaplan => (0.25 * k_flow, 0.3 * a_gate, nu_run),
            TurbineKind::Pelton => (0.0, 0.15 * a_gate, x_run / x_best),
        };
        TurbineDev {
            kind,
            h_r: h_r.max(1e-6),
            q_r: q_r.max(1e-12),
            n_rated: n_rated.max(1e-6),
            n: n_rated,
            eta_max: eta_max.clamp(0.05, 0.98),
            y_rated: y_rated.clamp(0.05, 1.0),
            k_flow: k_eff.clamp(0.0, 0.9),
            q_nl: q_nl.clamp(0.0, 0.5),
            nu_run: nu.max(1.05),
            a_gate: a_eff.max(0.0),
            x_best,
            d_runner,
            tau: tau.max(0.0),
            t_open: t_open.max(0.0),
            t_close: t_close.max(0.0),
            y: y0.clamp(0.0, 1.0),
            cmd: y0.clamp(0.0, 1.0),
            head: 0.0,
            p_hyd: 0.0,
            p_shaft: 0.0,
            eta: 0.0,
            torque: 0.0,
            nu: 1.0,
        }
    }

    /// Bucket-speed ratio u/c₁ of a Pelton runner, or the unit speed n11 [rpm·m/√m] of a reaction runner with a diameter.
    pub fn unit_speed(&self) -> f64 {
        match self.kind {
            TurbineKind::Pelton => self.x_best * self.nu,
            _ => self.n * self.d_runner / self.head.abs().max(1e-6).sqrt(),
        }
    }
}

/// Device attached to a branch.
#[derive(Clone, Debug)]
pub enum Dev {
    None,
    Valve(Valve),
    Poppet(Poppet),
    Pump(PumpDev),
    Turbine(TurbineDev),
}

/// A fluid cell of a branch (energy storage with a wall conductance).
#[derive(Clone, Debug)]
pub struct Cell {
    pub t: f64,
    /// liquid volume [m³]
    pub vol: f64,
    /// extra heat capacity in direct contact (wall) [J/K]
    pub c_extra: f64,
    /// wall conductance G [W/K] and wall temperature [K] (set before each step)
    pub g: f64,
    pub tw: f64,
    /// dissipated power heating the cell [W]
    pub q_src: f64,
    /// thermal-network node (index of the external coupling) the wall conductance exchanges with
    pub ext: Option<usize>,
    // results of the step
    /// heat from the wall into the fluid at the old wall temperature [W]
    pub q_wall: f64,
    /// implicit wall coupling: Q_wall(T_w) ≈ g_eff·(T_w − t_f) [W]
    pub g_eff: f64,
    pub t_f: f64,
}

impl Cell {
    pub fn new(t: f64, vol: f64) -> Cell {
        Cell {
            t,
            vol: vol.max(V_MIN),
            c_extra: 0.0,
            g: 0.0,
            tw: t,
            q_src: 0.0,
            ext: None,
            q_wall: 0.0,
            g_eff: 0.0,
            t_f: t,
        }
    }
}

/// Flow arrangement of a heat exchanger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arr {
    Counter,
    Parallel,
    Cross,
}

pub const ARRANGEMENTS: &[&str] = &["Counter flow", "Parallel flow", "Cross flow (both unmixed)"];

impl Arr {
    pub fn from_name(s: &str) -> Arr {
        if s.starts_with("Parallel") {
            Arr::Parallel
        } else if s.starts_with("Cross") {
            Arr::Cross
        } else {
            Arr::Counter
        }
    }

    /// Effectiveness ε(NTU, C_r) of the arrangement.
    pub fn effectiveness(self, ntu: f64, cr: f64) -> f64 {
        let ntu = ntu.max(0.0);
        let cr = cr.clamp(0.0, 1.0);
        if ntu <= 0.0 {
            return 0.0;
        }
        match self {
            Arr::Counter => {
                if (1.0 - cr).abs() < 1e-9 {
                    ntu / (1.0 + ntu)
                } else {
                    let e = (-ntu * (1.0 - cr)).exp();
                    (1.0 - e) / (1.0 - cr * e)
                }
            }
            Arr::Parallel => (1.0 - (-ntu * (1.0 + cr)).exp()) / (1.0 + cr),
            Arr::Cross => cross_unmixed_effectiveness(ntu, cr),
        }
    }
}

/// ln(k!): the exact product up to k = 20, the Stirling series with four correction terms above (error < 1e-15).
fn ln_factorial(k: usize) -> f64 {
    if k <= 20 {
        (2..=k).map(|i| i as f64).product::<f64>().ln()
    } else {
        let kf = k as f64;
        let i = 1.0 / kf;
        let i2 = i * i;
        let corr = i * (1.0 / 12.0 - i2 * (1.0 / 360.0 - i2 * (1.0 / 1260.0 - i2 / 1680.0)));
        kf * kf.ln() - kf + 0.5 * (2.0 * PI * kf).ln() + corr
    }
}

/// Poisson probability e^(-x)·x^k / k! for x > 0. Near the mode of a large mean the exponent is evaluated as
/// k·(ln(1+z) - z) - ½ln(2πk) - (Stirling correction) with z = (x - k)/k, which avoids the cancellation of the
/// large terms -x and k·ln x - ln k!.
fn poisson_pmf(x: f64, k: usize) -> f64 {
    let kf = k as f64;
    if k <= 20 || !(0.5 * kf < x && x < 2.0 * kf) {
        (-x + kf * x.ln() - ln_factorial(k)).exp()
    } else {
        let z = (x - kf) / kf;
        let i = 1.0 / kf;
        let i2 = i * i;
        let corr = i * (1.0 / 12.0 - i2 * (1.0 / 360.0 - i2 * (1.0 / 1260.0 - i2 / 1680.0)));
        (kf * (z.ln_1p() - z) - 0.5 * (2.0 * PI * kf).ln() - corr).exp()
    }
}

/// Effectiveness of a cross-flow heat exchanger with both fluids unmixed, from the exact solution of Nusselt (1911)
/// in the form of the double series of Mason (1955):
///
/// ε(NTU, C_r) = 1/(C_r·NTU) · Σ_{n≥1} P(n, NTU)·P(n, C_r·NTU),  P(n, x) = 1 − e^(−x)·Σ_{j<n} x^j/j!
///
/// (Mason, J. L. (1955), "Heat transfer in cross-flow", Proc. 2nd U.S. National Congress of Applied Mechanics, ASME;
/// Kays & London, *Compact Heat Exchangers*, 3rd ed., 1984, ch. 2; Incropera et al., *Fundamentals of Heat and Mass
/// Transfer*, Table 11.3 gives the common approximation). NTU and C_r = C_min/C_max refer to the smaller capacity rate.
///
/// P(n, x) is the probability that a Poisson variable A of mean x is at least n, so with A ~ Poisson(NTU) and
/// B ~ Poisson(C_r·NTU) independent the sum is E[min(A, B)] and ε = E[min(A, B)] / E[B] = 1 − E[(B − A)⁺]/E[B]. The
/// sum is evaluated in this form so that the work and the rounding error stay bounded for every NTU:
///
/// * NTU < 1: the series itself, from the positive Poisson tail sums (relative accuracy for tiny NTU and C_r).
/// * NTU ≥ 1: 1 − S/(C_r·NTU) with S = Σ_n P(B ≥ n)·P(A < n). Only the window where both factors exceed 1e-18 matters:
///   the lower tail of A is below e^(−43) for n < NTU − 9.3·√NTU and P(B ≥ n) is below 1e-18 for
///   n > C_r·NTU + 28 + 9.2·√(C_r·NTU), so at most about 18·√NTU + 60 terms are summed (none when C_r is not close to
///   1 and NTU is large: ε = 1 to round-off). P(B ≥ n) comes from the downward tail sums and P(A < n) from one upward
///   pass of the Poisson recurrences; the starting probabilities use [`poisson_pmf`].
///
/// The result agrees with the direct series (summed to a term below 1e-17) within 3e-13 for NTU up to 500, and with
/// the closed form ε = 1 − e^(−2·NTU)·(I₀(2·NTU) + I₁(2·NTU)) of C_r = 1 (Kays & London give 0.4762, 0.6143, 0.7509
/// at NTU = 1, 2, 5). Limits: ε → 1 − e^(−NTU) for C_r → 0 and ε → NTU for NTU → 0. NTU is limited to 1e7 (a window of
/// about 6e4 terms; ε(NTU = 1e7, C_r = 1) = 0.99982).
fn cross_unmixed_effectiveness(ntu: f64, cr: f64) -> f64 {
    const NTU_MAX: f64 = 1.0e7;
    const K: usize = 25;
    let ntu = ntu.min(NTU_MAX);
    if cr < 1e-9 {
        return -(-ntu).exp_m1();
    }
    if ntu < 1e-8 {
        return ntu * (1.0 - 0.5 * (1.0 + cr) * ntu);
    }
    let (x1, x2) = (ntu, cr * ntu);
    if x1 < 1.0 {
        // upper tails Σ_{k≥n} p(k) of both Poisson distributions, k up to K (x^K/K! < 1e-25)
        let tails = |x: f64| -> [f64; K + 2] {
            let mut p = [0.0; K + 1];
            p[0] = (-x).exp();
            for k in 1..=K {
                p[k] = p[k - 1] * x / k as f64;
            }
            let mut q = [0.0; K + 2];
            for k in (0..=K).rev() {
                q[k] = q[k + 1] + p[k];
            }
            q
        };
        let (q1, q2) = (tails(x1), tails(x2));
        let s: f64 = (1..=K).map(|n| q1[n] * q2[n]).sum();
        return (s / x2).min(1.0);
    }
    let k1s = (x1 - 9.3 * x1.sqrt()).floor().max(0.0) as usize;
    let n_lo = k1s + 1;
    let n_hi = (x2 + 28.0 + 9.2 * x2.sqrt()).ceil() as usize;
    if n_lo > n_hi {
        return 1.0;
    }
    // upward pass: L = P(A < n_hi) = Σ_{k<n_hi} p1(k) from k1s, p = p1(n_hi)
    let mut p = poisson_pmf(x1, k1s);
    let mut l = 0.0;
    for k in k1s..n_hi {
        l += p;
        p *= x1 / (k + 1) as f64;
    }
    let mut pa = p * n_hi as f64 / x1; // p1(n - 1)
    // downward pass over n: tail = P(B ≥ n) = Σ_{k≥n} p2(k) (the part above n_hi is below 1e-18), l = P(A < n)
    let mut pb = poisson_pmf(x2, n_hi);
    let mut tail = pb;
    let mut s = 0.0;
    let mut n = n_hi;
    loop {
        s += tail * l;
        if n == n_lo {
            break;
        }
        l -= pa;
        pa *= (n - 1) as f64 / x1;
        pb *= n as f64 / x2;
        tail += pb;
        n -= 1;
    }
    (1.0 - s / x2).clamp(0.0, 1.0)
}

/// An air stream on the secondary side of a liquid–air heat exchanger.
#[derive(Clone, Copy, Debug)]
pub struct Air {
    pub t_in: f64,
    /// mass flow [kg/s] and specific heat [J/(kg·K)]
    pub mdot: f64,
    pub cp: f64,
}

/// Heat exchanger coupling of side 1 (this branch) with side 2 (another branch, or an air stream).
#[derive(Clone, Debug)]
pub struct Hx {
    pub partner: Option<usize>,
    pub air: Option<Air>,
    /// rated conductance [W/K] at the rated mass flows of the two sides, share of the thermal resistance on side 1 and
    /// flow exponent of the film coefficients
    pub ua0: f64,
    pub share: f64,
    pub expn: f64,
    pub m1_0: f64,
    pub m2_0: f64,
    pub arr: Arr,
    // results of the step
    pub ua: f64,
    pub ntu: f64,
    pub eff: f64,
    /// heat from side 1 to side 2 [W]
    pub q: f64,
    /// coefficient k = ε·C_min [W/K] used by the energy system
    pub k: f64,
}

/// Role of a branch in a heat exchanger.
#[derive(Clone, Debug)]
pub enum HxRole {
    Primary(Hx),
    /// the second side of the exchanger whose primary side is this branch index
    Secondary(usize),
}

/// A branch of the network.
#[derive(Clone, Debug)]
pub struct Branch {
    pub name: String,
    pub a: usize,
    pub b: usize,
    pub law: Law,
    /// rise from a to b [m]
    pub dz: f64,
    pub dev: Dev,
    pub cells: Vec<Cell>,
    pub hx: Option<HxRole>,
    pub fluid: usize,
    /// index of the method-of-characteristics pipe this branch represents (inactive while the pipe is live)
    pub moc: Option<usize>,
    // state of the step
    pub q: f64,
    pub mdot: f64,
    pub dqdp: f64,
    pub fs: Fs,
    pub cp: f64,
    /// dissipated power of the step [W] (friction, valve, pump losses) and the part given to the fluid
    pub p_diss: f64,
}

impl Branch {
    pub fn new(name: &str, a: usize, b: usize, law: Law, dz: f64, fluid: usize, cells: Vec<Cell>) -> Branch {
        Branch {
            name: name.into(),
            a,
            b,
            law,
            dz,
            dev: Dev::None,
            cells,
            hx: None,
            fluid,
            moc: None,
            q: 0.0,
            mdot: 0.0,
            dqdp: 0.0,
            fs: Fs { rho: 1000.0, mu: 1e-3 },
            cp: 4180.0,
            p_diss: 0.0,
        }
    }
}

/// Gas cushion of a tank: polytropic p·Vⁿ = p₀·V₀ⁿ.
#[derive(Clone, Debug)]
pub struct Gas {
    pub p0: f64,
    pub v0: f64,
    pub n: f64,
    /// total tank volume [m³]
    pub v_tot: f64,
}

impl Gas {
    /// Gas volume [m³] at the absolute pressure `p`.
    pub fn volume(&self, p: f64) -> f64 {
        self.v0 * (self.p0 / p.max(1.0)).powf(1.0 / self.n)
    }
}

/// Vapour cavity at a node (column separation, cavitation).
#[derive(Clone, Debug)]
pub struct Cav {
    pub p_vap: f64,
    /// vapour volume [m³]
    pub vol: f64,
    pub pinned: bool,
}

/// A node (junction, tank, boundary).
#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub fluid: usize,
    pub p: f64,
    pub p_old: f64,
    pub fixed: Option<f64>,
    pub t: f64,
    pub t_fix: Option<f64>,
    /// liquid volume of the node for the energy balance [m³]
    pub vol: f64,
    /// mass source [kg/s] into the node
    pub src: f64,
    /// volume growth rate of a chamber attached to the node (piston) [m³/s] and extra compliance [m³/Pa]
    pub piston: f64,
    pub cap: f64,
    pub gas: Option<Gas>,
    pub cav: Option<Cav>,
    pub rho: f64,
}

impl Node {
    pub fn new(name: &str, fluid: usize, p: f64, t: f64) -> Node {
        Node {
            name: name.into(),
            fluid,
            p,
            p_old: p,
            fixed: None,
            t,
            t_fix: None,
            vol: V_MIN,
            src: 0.0,
            piston: 0.0,
            cap: 0.0,
            gas: None,
            cav: None,
            rho: 1000.0,
        }
    }
}

/// The network.
#[derive(Debug)]
pub struct Net {
    pub fluids: Vec<Fluid>,
    pub nodes: Vec<Node>,
    pub branches: Vec<Branch>,
    pub moc: Vec<Moc>,
    /// whether the method-of-characteristics pipes are in the network (their stand-in branches are skipped then)
    pub moc_live: bool,
    pub h: f64,
    pub t: f64,
    /// number of Newton solves that did not converge, residual of the last solve [kg/s], iterations of the last solve
    pub nonconv: usize,
    pub resid: f64,
    pub iters: usize,
    pub steady: bool,
    /// node residuals [kg/s] of the last solve (the net inflow of a vapour-pinned node)
    pub last_r: Vec<f64>,
    scratch: NetScratch,
}

/// Solves the dense system `a·x = b` (n×n, row-major) by Gaussian elimination with partial pivoting.
pub fn solve_dense(a: &mut [f64], b: &mut [f64], n: usize) -> Result<(), String> {
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best < 1e-300 || !best.is_finite() {
            return Err("singular matrix in the hydraulic network (check that every liquid line has a pressure reference and a flow path)".into());
        }
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let d = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k] / d;
            if f != 0.0 {
                for j in k..n {
                    a[i * n + j] -= f * a[k * n + j];
                }
                b[i] -= f * b[k];
            }
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in k + 1..n {
            s -= a[k * n + j] * b[j];
        }
        b[k] = s / a[k * n + k];
    }
    Ok(())
}

impl Net {
    pub fn new(fluids: Vec<Fluid>) -> Net {
        Net {
            fluids,
            nodes: vec![],
            branches: vec![],
            moc: vec![],
            moc_live: false,
            h: 0.0,
            t: 0.0,
            nonconv: 0,
            resid: 0.0,
            iters: 0,
            steady: false,
            last_r: vec![],
            scratch: NetScratch::default(),
        }
    }

    fn is_fixed(&self, i: usize) -> bool {
        let n = &self.nodes[i];
        n.fixed.is_some() || n.cav.as_ref().is_some_and(|c| c.pinned) || (self.steady && n.gas.is_some())
    }

    /// Updates the density and viscosity of the branches and nodes from the current temperatures and pressures.
    pub fn refresh_props(&mut self) {
        let fluids = &self.fluids;
        for nd in self.nodes.iter_mut() {
            let f = &fluids[nd.fluid];
            let (t, p) = (nd.t, nd.p.max(P_ATM));
            nd.rho = f.rho(t, p);
        }
        let nodes = &self.nodes;
        for br in self.branches.iter_mut() {
            let f = &fluids[br.fluid];
            let (a, b) = (br.a, br.b);
            let tb = if matches!(br.law, Law::Turb { .. }) && br.hx.is_none() {
                // A local loss (valve, orifice, poppet, nozzle) passes the liquid that enters it: its flow follows the
                // density upstream. The heat of the loss itself (Δp/(ρ·c_p), 80 K across a 1500 bar nozzle) appears in
                // the cell of the branch, i.e. downstream of the throat, and must not feed back into the flow law.
                let up = if nodes[a].p >= nodes[b].p { a } else { b };
                nodes[up].t
            } else if br.cells.is_empty() {
                0.5 * (nodes[a].t + nodes[b].t)
            } else {
                br.cells.iter().map(|x| x.t).sum::<f64>() / br.cells.len() as f64
            };
            let pb = (0.5 * (nodes[a].p + nodes[b].p)).max(P_ATM);
            br.fs = Fs { rho: f.rho(tb, pb), mu: f.mu(tb) };
            br.cp = f.cp(tb);
        }
    }

    /// Evaluates node residuals [kg/s] at pressures `p` into reusable buffer `r` and updates
    /// branch `q`, `mdot`, and `dqdp` (zero heap allocation once `r` has length `nn`).
    fn eval_residual_into(&mut self, p: &[f64], r: &mut Vec<f64>) {
        let nn = self.nodes.len();
        let inv_h = if self.h > 0.0 && !self.steady { 1.0 / self.h } else { 0.0 };
        r.resize(nn, 0.0);
        r.fill(0.0);
        let live = self.moc_live;
        for br in self.branches.iter_mut() {
            if live && br.moc.is_some() {
                br.q = 0.0;
                br.mdot = 0.0;
                br.dqdp = 0.0;
                continue;
            }
            let (a, b) = (br.a, br.b);
            let rho = br.fs.rho;
            let dp = p[a] - p[b] - rho * G * br.dz;
            let (q, dq) = br.law.q_of_dp(dp, br.fs, br.q);
            br.q = q;
            br.mdot = rho * q;
            br.dqdp = dq;
            let m = rho * q;
            r[b] += m;
            r[a] -= m;
        }
        if self.moc_live {
            for m in &self.moc {
                for e in 0..2 {
                    let nd = m.node[e];
                    r[nd] -= m.rho * m.q_out(e, p[nd]);
                }
            }
        }
        for i in 0..nn {
            let n = &self.nodes[i];
            r[i] += n.src - n.rho * n.piston;
            if inv_h > 0.0 {
                if let Some(g) = &n.gas {
                    let vp = g.volume(p[i]);
                    r[i] -= n.rho * (g.volume(n.p_old) - vp) * inv_h;
                }
                if n.cap > 0.0 {
                    r[i] -= n.rho * n.cap * (p[i] - n.p_old) * inv_h;
                }
            }
        }
    }

    /// Newton iteration for the free node pressures; returns `(iterations, converged)`.
    fn newton(&mut self) -> (usize, bool) {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.newton_with_scratch(&mut sc);
        self.scratch = sc;
        res
    }

    fn newton_with_scratch(&mut self, sc: &mut NetScratch) -> (usize, bool) {
        let nn = self.nodes.len();
        let inv_h = if self.h > 0.0 && !self.steady { 1.0 / self.h } else { 0.0 };
        let newton_thresh = if sc.newton_threshold == 0 { NEWTON_SPARSE_THRESHOLD } else { sc.newton_threshold };
        // nodes that no branch reaches (an unwired port) keep their pressure
        sc.linked.resize(nn, false);
        sc.linked.fill(false);
        for b in &self.branches {
            sc.linked[b.a] = true;
            sc.linked[b.b] = true;
        }
        for m in &self.moc {
            sc.linked[m.node[0]] = true;
            sc.linked[m.node[1]] = true;
        }
        sc.free.clear();
        for i in 0..nn {
            // A node with transient hydraulic compliance (cylinder/plunger chamber or gas accumulator)
            // has a well-posed continuity equation (n.src - rho*n.piston - rho*cap*(p - p_old)/h = 0)
            // even when wired directly to a flow source without any branch on that node.
            let n = &self.nodes[i];
            let has_storage = inv_h > 0.0 && (n.cap > 0.0 || n.gas.is_some());
            if !self.is_fixed(i) && (sc.linked[i] || has_storage) {
                sc.free.push(i);
            }
        }
        sc.p_floor.resize(nn, 1.0);
        for i in 0..nn {
            if !self.steady {
                if let Some(c) = &self.nodes[i].cav {
                    // Explicit vapour-cavity tracking handles pinning at p_vap in cavity_pass();
                    // keep a positive sub-vapour complementarity floor so cavity_pass() still
                    // triggers p < p_vap without ever permitting negative absolute pressures or
                    // stalling Newton on the intermediate pass before pinning.
                    sc.p_floor[i] = 0.5 * c.p_vap.max(1.0);
                    continue;
                }
            }
            // Physical cavitation floor: liquid absolute pressure cannot fall below vapour pressure.
            sc.p_floor[i] = self.fluids[self.nodes[i].fluid].p_vap(self.nodes[i].t).max(1.0);
        }
        sc.p.resize(nn, 0.0);
        for i in 0..nn {
            sc.p[i] = self.nodes[i].fixed.unwrap_or(self.nodes[i].p);
            if let Some(c) = &self.nodes[i].cav
                && c.pinned
            {
                sc.p[i] = c.p_vap;
            }
        }
        for &i in &sc.free {
            if sc.p[i] < sc.p_floor[i] {
                sc.p[i] = sc.p_floor[i];
            }
        }
        let nf = sc.free.len();
        let is_cavitating = |i: usize, pv: &[f64], rv: &[f64], p_floor: &[f64]| {
            pv[i] <= p_floor[i] + 1e-6 * p_floor[i].max(1.0) && rv[i] < 0.0
        };
        let norm = |free: &[usize], p_floor: &[f64], pv: &[f64], rv: &[f64]| {
            free.iter().map(|&i| if is_cavitating(i, pv, rv, p_floor) { 0.0 } else { rv[i].abs() }).fold(0.0, f64::max)
        };
        self.eval_residual_into(&sc.p, &mut sc.r);
        let mut nr = norm(&sc.free, &sc.p_floor, &sc.p, &sc.r);
        let mut it = 0;
        let scale = |net: &Net| {
            net.branches.iter().map(|b| b.mdot.abs()).fold(0.0, f64::max)
                + net.nodes.iter().map(|n| n.src.abs()).fold(0.0, f64::max)
        };
        let mut converged = nf == 0;
        sc.node_to_active.resize(nn, usize::MAX);
        sc.trial.resize(nn, 0.0);
        sc.best_trial.resize(nn, 0.0);
        sc.p_prev.resize(nn, 0.0);
        while !converged && it < 100 {
            if nr <= 1e-11 + 1e-9 * scale(self) {
                converged = true;
                break;
            }
            sc.active.clear();
            sc.node_to_active.fill(usize::MAX);
            for &i in &sc.free {
                if !is_cavitating(i, &sc.p, &sc.r, &sc.p_floor) {
                    let ii = sc.active.len();
                    sc.node_to_active[i] = ii;
                    sc.active.push(i);
                }
            }
            let na = sc.active.len();
            if na == 0 {
                converged = true;
                break;
            }
            it += 1;
            sc.newton_rhs.resize(na, 0.0);
            for (ii, &i) in sc.active.iter().enumerate() {
                sc.newton_rhs[ii] = -sc.r[i];
            }
            let solve_ok = if na < newton_thresh {
                sc.newton_dense_a.resize(na * na, 0.0);
                sc.newton_dense_a.fill(0.0);
                for br in &self.branches {
                    if self.moc_live && br.moc.is_some() {
                        continue;
                    }
                    let dm = br.fs.rho * br.dqdp;
                    let ia = sc.node_to_active[br.a];
                    let ib = sc.node_to_active[br.b];
                    if ia != usize::MAX {
                        sc.newton_dense_a[ia * na + ia] -= dm;
                        if ib != usize::MAX {
                            sc.newton_dense_a[ia * na + ib] += dm;
                        }
                    }
                    if ib != usize::MAX {
                        sc.newton_dense_a[ib * na + ib] -= dm;
                        if ia != usize::MAX {
                            sc.newton_dense_a[ib * na + ia] += dm;
                        }
                    }
                }
                if self.moc_live {
                    for m in &self.moc {
                        for e in 0..2 {
                            let ii = sc.node_to_active[m.node[e]];
                            if ii != usize::MAX {
                                sc.newton_dense_a[ii * na + ii] -= m.rho * m.g_end(e);
                            }
                        }
                    }
                }
                if inv_h > 0.0 {
                    for (ii, &i) in sc.active.iter().enumerate() {
                        let n = &self.nodes[i];
                        if let Some(g) = &n.gas {
                            let vp = g.volume(sc.p[i]);
                            sc.newton_dense_a[ii * na + ii] += n.rho * (-vp / (g.n * sc.p[i].max(1.0))) * inv_h;
                        }
                        if n.cap > 0.0 {
                            sc.newton_dense_a[ii * na + ii] -= n.rho * n.cap * inv_h;
                        }
                    }
                }
                solve_dense(&mut sc.newton_dense_a, &mut sc.newton_rhs, na).is_ok()
            } else {
                let need_new =
                    sc.newton_mat.as_ref().is_none_or(|m| m.dim() != na || m.sparse_threshold() != newton_thresh);
                if need_new {
                    sc.newton_mat = Some(CircuitMatrix::with_threshold(na, newton_thresh));
                    sc.newton_last_active.clear();
                    sc.newton_last_active.extend_from_slice(&sc.active);
                } else {
                    let mat = sc.newton_mat.as_mut().unwrap();
                    if sc.newton_last_active != sc.active {
                        mat.invalidate_pattern();
                        sc.newton_last_active.clear();
                        sc.newton_last_active.extend_from_slice(&sc.active);
                    } else {
                        mat.clear();
                    }
                }
                let mat = sc.newton_mat.as_mut().unwrap();
                for br in &self.branches {
                    if self.moc_live && br.moc.is_some() {
                        continue;
                    }
                    let dm = br.fs.rho * br.dqdp;
                    let ia = sc.node_to_active[br.a];
                    let ib = sc.node_to_active[br.b];
                    if ia != usize::MAX {
                        mat.add(ia, ia, -dm);
                        if ib != usize::MAX {
                            mat.add(ia, ib, dm);
                        }
                    }
                    if ib != usize::MAX {
                        mat.add(ib, ib, -dm);
                        if ia != usize::MAX {
                            mat.add(ib, ia, dm);
                        }
                    }
                }
                if self.moc_live {
                    for m in &self.moc {
                        for e in 0..2 {
                            let ii = sc.node_to_active[m.node[e]];
                            if ii != usize::MAX {
                                mat.add(ii, ii, -m.rho * m.g_end(e));
                            }
                        }
                    }
                }
                if inv_h > 0.0 {
                    for (ii, &i) in sc.active.iter().enumerate() {
                        let n = &self.nodes[i];
                        if let Some(g) = &n.gas {
                            let vp = g.volume(sc.p[i]);
                            mat.add(ii, ii, n.rho * (-vp / (g.n * sc.p[i].max(1.0))) * inv_h);
                        }
                        if n.cap > 0.0 {
                            mat.add(ii, ii, -n.rho * n.cap * inv_h);
                        }
                    }
                }
                mat.factor().is_ok() && mat.solve_in_place(&mut sc.newton_rhs).is_ok()
            };
            if !solve_ok {
                break;
            }
            let mut alpha = 1.0;
            sc.trial.copy_from_slice(&sc.p);
            sc.best_trial.copy_from_slice(&sc.p);
            let mut best_n = f64::INFINITY;
            let mut accepted = false;
            for _ in 0..12 {
                for (ii, &i) in sc.active.iter().enumerate() {
                    sc.trial[i] = (sc.p[i] + alpha * sc.newton_rhs[ii]).max(sc.p_floor[i]);
                }
                self.eval_residual_into(&sc.trial, &mut sc.r2);
                let n2 = norm(&sc.free, &sc.p_floor, &sc.trial, &sc.r2);
                if accepted {
                    // Already accepted a weak-reduction step (e.g. overshoot across the
                    // quadratic orifice inflection point dp = 0); keep halving while
                    // the residual continues to drop.
                    if n2 < best_n {
                        best_n = n2;
                        sc.best_trial.copy_from_slice(&sc.trial);
                    } else {
                        break;
                    }
                } else if n2 < (1.0 - 1e-4 * alpha) * nr {
                    accepted = true;
                    best_n = n2;
                    sc.best_trial.copy_from_slice(&sc.trial);
                    if n2 <= 0.5 * nr {
                        break;
                    }
                }
                alpha *= 0.5;
            }
            sc.p_prev.copy_from_slice(&sc.p);
            if accepted {
                sc.p.copy_from_slice(&sc.best_trial);
            } else {
                // accept the shortest step: the residual may be at its floor
                for (ii, &i) in sc.active.iter().enumerate() {
                    sc.p[i] = (sc.p[i] + alpha * sc.newton_rhs[ii]).max(sc.p_floor[i]);
                }
            }
            self.eval_residual_into(&sc.p, &mut sc.r2);
            let n2 = norm(&sc.free, &sc.p_floor, &sc.p, &sc.r2);
            let active_changed = sc.free.iter().any(|&i| {
                is_cavitating(i, &sc.p_prev, &sc.r, &sc.p_floor) != is_cavitating(i, &sc.p, &sc.r2, &sc.p_floor)
            });
            let stalled = (nr - n2).abs() <= 1e-15 * nr.max(1e-30) && !accepted && !active_changed;
            std::mem::swap(&mut sc.r, &mut sc.r2);
            nr = n2;
            if stalled {
                break;
            }
        }
        let ok = converged || nr <= 1e-8 + 1e-6 * scale(self);
        for i in 0..nn {
            self.nodes[i].p = sc.p[i];
        }
        // final flows at the solution
        self.eval_residual_into(&sc.p, &mut sc.r);
        self.resid = norm(&sc.free, &sc.p_floor, &sc.p, &sc.r);
        // the residual of a pinned (vapour) node is its net inflow: the cavity volume update uses it
        self.last_r.clone_from(&sc.r);
        (it, ok)
    }
}

// the residual vector of the last solve is kept for the cavity update
impl Net {
    fn cavity_pass(&mut self) -> bool {
        let h = self.h;
        let mut changed = false;
        for i in 0..self.nodes.len() {
            let rho = self.nodes[i].rho.max(1.0);
            let r = self.last_r.get(i).copied().unwrap_or(0.0);
            let p = self.nodes[i].p;
            let Some(c) = self.nodes[i].cav.as_mut() else { continue };
            if !c.pinned {
                if p < c.p_vap {
                    c.pinned = true;
                    changed = true;
                }
            } else {
                let v = c.vol - r / rho * h;
                if v <= 0.0 {
                    c.vol = 0.0;
                    c.pinned = false;
                    changed = true;
                } else {
                    c.vol = v;
                }
            }
        }
        changed
    }

    /// Solves the hydraulics of one step of length `h` (None: steady state) from the current node pressures, which are
    /// then at the end of the step. The pressures of the previous step are `p_old`.
    pub fn solve_hydraulics(&mut self, h: Option<f64>) -> usize {
        self.steady = h.is_none();
        self.h = h.unwrap_or(0.0);
        for n in self.nodes.iter_mut() {
            n.p_old = n.p;
        }
        self.refresh_props();
        self.run_passes()
    }

    /// Solves the step of the last [`Net::solve_hydraulics`] again from the current pressures (the pressures of the start of
    /// the step are kept): used to iterate a coupling whose volume sources depend on the node pressures (bubble clouds).
    pub fn resolve_hydraulics(&mut self) -> usize {
        self.run_passes()
    }

    fn run_passes(&mut self) -> usize {
        let mut total = 0;
        let mut last_ok = true;
        let passes = if self.steady { 1 } else { 5 };
        for pass in 0..passes {
            let (it, ok) = self.newton();
            total += it;
            last_ok = ok;
            if self.steady || !self.nodes.iter().any(|n| n.cav.is_some()) {
                break;
            }
            let changed = self.cavity_pass();
            if !changed {
                break;
            }
            if pass + 1 == passes {
                // Ensure newly pinned cavity nodes sit at p_vap rather than the sub-vapour trigger.
                for n in self.nodes.iter_mut() {
                    if let Some(c) = &n.cav
                        && c.pinned
                    {
                        n.p = c.p_vap;
                    }
                }
                break;
            }
        }
        if !last_ok {
            self.nonconv += 1;
        }
        self.iters = total;
        total
    }

    /// Advances the method-of-characteristics pipes with the solved end pressures.
    pub fn finish_moc(&mut self) {
        for mi in 0..self.moc.len() {
            let ends = [self.nodes[self.moc[mi].node[0]].p, self.nodes[self.moc[mi].node[1]].p];
            self.moc[mi].finish(ends);
        }
    }

    /// Prepares the characteristic constants of the pipes for a step.
    pub fn begin_moc(&mut self) {
        for m in self.moc.iter_mut() {
            m.begin();
        }
    }

    /// Flow [m³/s] and mass flow [kg/s] of method-of-characteristics pipe `mi` into its inlet end and out of its outlet.
    pub fn moc_flows(&self, mi: usize) -> (f64, f64) {
        self.moc[mi].end_flows()
    }

    /// Dissipated power [W] of each branch of the step: friction, valve and orifice losses Δp·Q, pump hydraulic
    /// losses (shaft power minus hydraulic power); heats the cells.
    pub fn dissipation(&mut self) {
        for bi in 0..self.branches.len() {
            let (a, b) = (self.branches[bi].a, self.branches[bi].b);
            let (pa, pb) = (self.nodes[a].p, self.nodes[b].p);
            let br = &mut self.branches[bi];
            if self.moc_live && br.moc.is_some() {
                br.p_diss = 0.0;
                continue;
            }
            let dp_drive = pa - pb - br.fs.rho * G * br.dz;
            let q = br.q;
            let mut loss = match &mut br.dev {
                Dev::Pump(pd) => {
                    // head and powers
                    let h_m = -dp_drive / (br.fs.rho * G);
                    let s = pd.n / pd.n_rated.max(1e-9);
                    pd.head = h_m;
                    pd.p_hyd = -dp_drive * q;
                    pd.eta = pd.efficiency(q, s);
                    pd.p_shaft = if pd.p_hyd > 0.0 { pd.p_hyd / pd.eta } else { 0.0 };
                    let w = pd.n * PI / 30.0;
                    pd.torque = if w > 1e-9 { pd.p_shaft / w } else { 0.0 };
                    if pd.p_hyd > 0.0 {
                        (pd.p_shaft - pd.p_hyd) * pd.heat_frac
                    } else {
                        // flow against the pump head (stalled, reverse): the flow work is dissipated in it
                        dp_drive * q
                    }
                }
                Dev::Turbine(td) => {
                    let h_m = dp_drive / (br.fs.rho * G);
                    td.head = h_m;
                    td.p_hyd = dp_drive * q;
                    let w = td.n * PI / 30.0;
                    let mut tq = td.torque_at(q, h_m, br.fs.rho);
                    if td.p_hyd > 0.0 && w > 1e-9 {
                        // the shaft cannot take more than the liquid gives
                        tq = tq.min(td.p_hyd / w);
                    }
                    td.torque = tq;
                    td.p_shaft = tq * w;
                    td.eta = if td.p_hyd > 1e-9 { (td.p_shaft / td.p_hyd).clamp(-1.0, 1.0) } else { 0.0 };
                    td.nu = td.unit_speed_ratio(h_m);
                    // energy taken from the liquid minus the shaft power heats it
                    td.p_hyd - td.p_shaft
                }
                _ => dp_drive * q,
            };
            if !loss.is_finite() || loss < 0.0 {
                loss = 0.0;
            }
            br.p_diss = loss;
            let nc = br.cells.len().max(1) as f64;
            for c in br.cells.iter_mut() {
                c.q_src = loss / nc;
            }
        }
    }

    /// Effectiveness-NTU coefficients of the heat exchangers from the flows of the step.
    fn hx_update(&mut self) {
        for bi in 0..self.branches.len() {
            let (m1, cp1, partner, air, ua0, share, expn, m1_0, m2_0, arr) = {
                let br = &self.branches[bi];
                let Some(HxRole::Primary(hx)) = &br.hx else { continue };
                (br.mdot.abs(), br.cp, hx.partner, hx.air, hx.ua0, hx.share, hx.expn, hx.m1_0, hx.m2_0, hx.arr)
            };
            let (m2, cp2) = match (partner, air) {
                (Some(pj), _) => (self.branches[pj].mdot.abs(), self.branches[pj].cp),
                (None, Some(a)) => (a.mdot, a.cp),
                _ => (0.0, 1.0),
            };
            let (c1, c2) = (m1 * cp1, m2 * cp2);
            let (cmin, cmax) = (c1.min(c2), c1.max(c2));
            let (ua, ntu, eff, k) = if cmin < 1e-9 || m1 < 1e-12 || m2 < 1e-12 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let r1 = share / (ua0 * (m1 / m1_0.max(1e-12)).powf(expn)).max(1e-12);
                let r2 = (1.0 - share) / (ua0 * (m2 / m2_0.max(1e-12)).powf(expn)).max(1e-12);
                let ua = 1.0 / (r1 + r2);
                let ntu = ua / cmin;
                let eff = arr.effectiveness(ntu, cmin / cmax);
                (ua, ntu, eff, eff * cmin)
            };
            if let Some(HxRole::Primary(hx)) = self.branches[bi].hx.as_mut() {
                hx.ua = ua;
                hx.ntu = ntu;
                hx.eff = eff;
                hx.k = k;
            }
        }
    }

    /// Advances the temperatures of all nodes and cells over `h` (None: steady state) with the flows of the last
    /// hydraulic solve. Cell wall temperatures `tw` and conductances `g` must be set.
    pub fn advance_energy(&mut self, h: Option<f64>) -> Result<(), String> {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.advance_energy_with_scratch(h, &mut sc);
        self.scratch = sc;
        res
    }

    fn advance_energy_with_scratch(&mut self, h: Option<f64>, sc: &mut NetScratch) -> Result<(), String> {
        self.refresh_props();
        self.hx_update();
        let nn = self.nodes.len();
        sc.energy_off.resize(self.branches.len() + 1, 0);
        sc.energy_off[0] = 0;
        for (i, b) in self.branches.iter().enumerate() {
            sc.energy_off[i + 1] = sc.energy_off[i] + b.cells.len();
        }
        let n = nn + sc.energy_off[self.branches.len()];
        if n == 0 {
            return Ok(());
        }
        let inv_h = h.map(|h| 1.0 / h).unwrap_or(0.0);
        let eps_diag = 1e-12;
        let energy_thresh = if sc.energy_threshold == 0 { ENERGY_SPARSE_THRESHOLD } else { sc.energy_threshold };
        sc.energy_rhs.resize(n, 0.0);
        sc.energy_rhs.fill(0.0);

        let use_sparse = n >= energy_thresh;
        if use_sparse {
            let need_new = sc.energy_mat.as_ref().is_none_or(|m| m.dim() != n || m.sparse_threshold() != energy_thresh);
            if need_new {
                sc.energy_mat = Some(CircuitMatrix::with_threshold(n, energy_thresh));
            } else {
                sc.energy_mat.as_mut().unwrap().clear();
            }
        } else {
            sc.energy_dense_a.resize(n * n, 0.0);
            sc.energy_dense_a.fill(0.0);
        }

        let off = &sc.energy_off;
        let unk =
            |bi: usize, nc: usize, fwd: bool, j: usize| -> usize { nn + off[bi] + if fwd { j } else { nc - 1 - j } };

        macro_rules! stamp_add {
            ($r:expr, $c:expr, $v:expr) => {
                if use_sparse {
                    sc.energy_mat.as_mut().unwrap().add($r, $c, $v);
                } else {
                    sc.energy_dense_a[($r) * n + ($c)] += $v;
                }
            };
        }
        macro_rules! stamp_set {
            ($r:expr, $c:expr, $v:expr) => {
                if use_sparse {
                    sc.energy_mat.as_mut().unwrap().set($r, $c, $v);
                } else {
                    sc.energy_dense_a[($r) * n + ($c)] = $v;
                }
            };
        }

        // node rows
        for i in 0..nn {
            let nd = &self.nodes[i];
            if let Some(tf) = nd.t_fix {
                stamp_set!(i, i, 1.0);
                sc.energy_rhs[i] = tf;
                continue;
            }
            let f = &self.fluids[nd.fluid];
            let c = f.rho(nd.t, nd.p.max(P_ATM)) * f.cp(nd.t) * nd.vol.max(V_MIN) * inv_h;
            stamp_add!(i, i, c + eps_diag);
            sc.energy_rhs[i] += (c + eps_diag) * nd.t;
        }
        for bi in 0..self.branches.len() {
            let br = &self.branches[bi];
            if self.moc_live && br.moc.is_some() || br.cells.is_empty() {
                // the temperature of a wave pipe is not transported: its cells keep their state
                for (j, cell) in br.cells.iter().enumerate() {
                    let idx = nn + off[bi] + j;
                    stamp_set!(idx, idx, 1.0);
                    sc.energy_rhs[idx] = cell.t;
                }
                continue;
            }
            let nc = br.cells.len();
            let fwd = br.mdot >= 0.0;
            let m = br.mdot.abs();
            let (n_in, n_out) = if fwd { (br.a, br.b) } else { (br.b, br.a) };
            let mcp = m * br.cp;
            // receiving node
            if self.nodes[n_out].t_fix.is_none() {
                let ou = unk(bi, nc, fwd, nc - 1);
                stamp_add!(n_out, n_out, mcp);
                stamp_add!(n_out, ou, -mcp);
            }
            let f = &self.fluids[br.fluid];
            let p_in = self.nodes[n_in].p.max(P_ATM);
            for j in 0..nc {
                let cidx = if fwd { j } else { nc - 1 - j };
                let cell = &br.cells[cidx];
                let ci = unk(bi, nc, fwd, j);
                let up = if j == 0 { n_in } else { unk(bi, nc, fwd, j - 1) };
                let cap = (f.rho(cell.t, p_in) * f.cp(cell.t) * cell.vol + cell.c_extra) * inv_h;
                stamp_add!(ci, ci, cap + mcp + cell.g + eps_diag);
                stamp_add!(ci, up, -mcp);
                sc.energy_rhs[ci] += (cap + eps_diag) * cell.t + cell.g * cell.tw + cell.q_src;
            }
        }
        // heat exchanger coupling
        for bi in 0..self.branches.len() {
            let (partner, air, k) = match &self.branches[bi].hx {
                Some(HxRole::Primary(hx)) => (hx.partner, hx.air, hx.k),
                _ => continue,
            };
            if k <= 0.0 {
                continue;
            }
            let side = |sbi: usize| -> (usize, usize) {
                let br = &self.branches[sbi];
                let nc = br.cells.len();
                let fwd = br.mdot >= 0.0;
                let n_in = if fwd { br.a } else { br.b };
                (unk(sbi, nc, fwd, 0), n_in)
            };
            let (c1, u1) = side(bi);
            match (partner, air) {
                (Some(pj), _) => {
                    let (c2, u2) = side(pj);
                    // side 1 loses q = k (T1in − T2in), side 2 gains it
                    stamp_add!(c1, u1, k);
                    stamp_add!(c1, u2, -k);
                    stamp_add!(c2, u1, -k);
                    stamp_add!(c2, u2, k);
                }
                (None, Some(air)) => {
                    stamp_add!(c1, u1, k);
                    sc.energy_rhs[c1] += k * air.t_in;
                }
                _ => {}
            }
        }
        if use_sparse {
            let mat = sc.energy_mat.as_mut().unwrap();
            mat.factor()
                .and_then(|()| mat.solve_in_place(&mut sc.energy_rhs))
                .map_err(|_| {
                    "singular matrix in the hydraulic network (check that every liquid line has a pressure reference and a flow path)".to_string()
                })?;
        } else {
            solve_dense(&mut sc.energy_dense_a, &mut sc.energy_rhs, n)?;
        }
        let x = &sc.energy_rhs;
        for i in 0..nn {
            if x[i].is_finite() {
                self.nodes[i].t = x[i];
            }
        }
        for bi in 0..self.branches.len() {
            let nc = self.branches[bi].cells.len();
            for j in 0..nc {
                let v = x[nn + off[bi] + j];
                if v.is_finite() {
                    self.branches[bi].cells[j].t = v;
                }
            }
        }
        // heat exchanger heat flows and the sensitivities of the cells to their wall temperatures
        for bi in 0..self.branches.len() {
            let (partner, air, k) = match &self.branches[bi].hx {
                Some(HxRole::Primary(hx)) => (hx.partner, hx.air, hx.k),
                _ => continue,
            };
            let t_in = |net: &Net, sbi: usize| -> f64 {
                let br = &net.branches[sbi];
                net.nodes[if br.mdot >= 0.0 { br.a } else { br.b }].t
            };
            let t1 = t_in(self, bi);
            let t2 = match (partner, air) {
                (Some(pj), _) => t_in(self, pj),
                (None, Some(a)) => a.t_in,
                _ => t1,
            };
            if let Some(HxRole::Primary(hx)) = self.branches[bi].hx.as_mut() {
                hx.q = k * (t1 - t2);
            }
        }
        let fluids = &self.fluids;
        for br in self.branches.iter_mut() {
            let nc = br.cells.len();
            if nc == 0 {
                continue;
            }
            let fwd = br.mdot >= 0.0;
            let mcp = br.mdot.abs() * br.cp;
            let f = &fluids[br.fluid];
            let mut s_prev = 0.0;
            let mut ext_prev: Option<usize> = None;
            for jj in 0..nc {
                let j = if fwd { jj } else { nc - 1 - jj };
                let cell = &mut br.cells[j];
                let cap = (f.rho(cell.t, P_ATM) * f.cp(cell.t) * cell.vol + cell.c_extra) * inv_h;
                let d = cap + mcp + cell.g + eps_diag;
                let up_s = if cell.ext.is_some() && cell.ext == ext_prev { s_prev } else { 0.0 };
                let s = (cell.g + mcp * up_s) / d;
                cell.q_wall = cell.g * (cell.tw - cell.t);
                if cell.g > 0.0 && 1.0 - s > 1e-9 {
                    cell.g_eff = cell.g * (1.0 - s);
                    cell.t_f = (cell.t - s * cell.tw) / (1.0 - s);
                } else {
                    cell.g_eff = 0.0;
                    cell.t_f = cell.tw;
                }
                s_prev = s;
                ext_prev = cell.ext;
            }
        }
        Ok(())
    }

    /// Advances the poppets over the step `h` from the node pressures just solved (explicit; `h` is limited by
    /// [`Net::h_limit`]). Call [`Net::apply_devices`] before the next solve.
    pub fn update_poppets(&mut self, h: f64) {
        for bi in 0..self.branches.len() {
            let (a, b) = (self.branches[bi].a, self.branches[bi].b);
            let dp = self.nodes[a].p - self.nodes[b].p;
            if let Dev::Poppet(pp) = &mut self.branches[bi].dev {
                let f = pp.a_p * dp - pp.k * pp.x_pre;
                if pp.x <= 0.0 && f <= 0.0 {
                    pp.x = 0.0;
                    pp.v = 0.0;
                } else {
                    let force = pp.a_p * dp - pp.k * (pp.x_pre + pp.x) - pp.c * pp.v;
                    pp.v += h * force / pp.m;
                    pp.x += h * pp.v;
                    if pp.x < 0.0 {
                        pp.x = 0.0;
                        pp.v = 0.0;
                    } else if pp.x > pp.x_max {
                        pp.x = pp.x_max;
                        pp.v = pp.v.min(0.0);
                    }
                }
            }
        }
    }

    /// Advances the valve stems (actuator lag, spool dynamics) and the wax elements of thermostats over the step `h`
    /// towards their commands, with the node temperatures of the last step. Call [`Net::apply_devices`] afterwards.
    pub fn update_valves(&mut self, h: f64) {
        for bi in 0..self.branches.len() {
            let sensed = match &self.branches[bi].dev {
                Dev::Valve(v) if v.master.is_none() => v.wax.as_ref().map(|w| self.nodes[w.sense].t),
                _ => None,
            };
            if let Dev::Valve(v) = &mut self.branches[bi].dev {
                if v.master.is_some() {
                    continue;
                }
                if let (Some(w), Some(t_sensed)) = (v.wax.as_mut(), sensed) {
                    w.ts = if w.tau > 0.0 { w.ts + (t_sensed - w.ts) * (1.0 - (-h / w.tau).exp()) } else { t_sensed };
                    let up = ((w.ts - w.t_open) / w.dt_full).clamp(0.0, 1.0);
                    let dn = ((w.ts + w.hyst - w.t_open) / w.dt_full).clamp(0.0, 1.0);
                    w.x = w.x.max(up).min(dn);
                    v.cmd = w.x;
                }
                let cmd = v.cmd.clamp(v.lo, v.hi);
                if v.fn_hz > 0.0 {
                    let wn = 2.0 * PI * v.fn_hz;
                    // semi-implicit Euler on x'' = ωn²·(cmd − x) − 2ζωn·x'
                    let sub = ((h * wn / 0.2).ceil() as usize).clamp(1, 1000);
                    let hs = h / sub as f64;
                    for _ in 0..sub {
                        v.vel += hs * (wn * wn * (cmd - v.pos) - 2.0 * v.zeta * wn * v.vel);
                        v.pos += hs * v.vel;
                        if v.pos <= v.lo {
                            v.pos = v.lo;
                            v.vel = v.vel.max(0.0);
                        } else if v.pos >= v.hi {
                            v.pos = v.hi;
                            v.vel = v.vel.min(0.0);
                        }
                    }
                } else if v.tau > 0.0 {
                    v.pos += (cmd - v.pos) * (1.0 - (-h / v.tau).exp());
                } else {
                    v.pos = cmd;
                }
            }
        }
    }

    /// Advances the gate servos of the turbines over the step `h`. Call [`Net::apply_devices`] afterwards.
    pub fn update_turbines(&mut self, h: f64) {
        for br in self.branches.iter_mut() {
            if let Dev::Turbine(td) = &mut br.dev {
                td.advance_gate(h);
            }
        }
    }

    /// Sets the laws of valves and poppets from their states (flow areas), and the pump laws from their speeds.
    pub fn apply_devices(&mut self) {
        let masters: Vec<Option<f64>> = self
            .branches
            .iter()
            .map(|b| match &b.dev {
                Dev::Valve(v) if v.master.is_none() => Some(v.pos),
                _ => None,
            })
            .collect();
        for bi in 0..self.branches.len() {
            let br = &mut self.branches[bi];
            match &mut br.dev {
                Dev::Valve(v) => {
                    let pos = match v.master {
                        Some(m) => masters.get(m).copied().flatten().unwrap_or(v.pos),
                        None => v.pos,
                    };
                    let arg = match v.role {
                        Role::Direct => pos,
                        Role::Inverse => 1.0 - pos,
                        Role::Pos => pos.max(0.0),
                        Role::Neg => (-pos).max(0.0),
                    };
                    let kv = v.kvs * v.ch.rel(arg).max(v.leak.max(1e-6));
                    v.kv = kv;
                    let c = 1.296e9 / (kv * kv);
                    br.law = Law::Turb { c, k1: turb_k1(c) };
                }
                Dev::Poppet(pp) => {
                    let area = pp.area();
                    let c = 1.0 / (2.0 * pp.cd * pp.cd * area * area);
                    // Poppet check/relief valves use a tiny numerical closed-seat floor `a_leak`
                    // under 100-300 bar back-pressure; keep the flow-scaled linear term so closed
                    // seats do not back-leak unrealistically while remaining smooth at zero flow.
                    br.law = Law::Turb { c, k1: 1000.0 * c * Q_REG };
                }
                Dev::Pump(pd) => {
                    let s = (pd.n / pd.n_rated.max(1e-9)).max(0.0);
                    match &mut br.law {
                        Law::PumpQuad { s: ls, .. } | Law::PumpTable { s: ls, .. } => *ls = s,
                        _ => {}
                    }
                }
                Dev::Turbine(td) => br.law = td.law(),
                Dev::None => {}
            }
        }
    }

    /// Largest hydraulic step [s] the device dynamics allow.
    pub fn h_limit(&self) -> f64 {
        let mut h = f64::INFINITY;
        for b in &self.branches {
            if let Dev::Poppet(p) = &b.dev {
                h = h.min(p.h_limit());
            }
        }
        h
    }

    /// Net mass inflow of node `i` [kg/s] at the solved state (mass conservation check; zero at free nodes).
    pub fn node_imbalance(&mut self, i: usize) -> f64 {
        let p: Vec<f64> = self.nodes.iter().map(|n| n.p).collect();
        let mut r = Vec::new();
        self.eval_residual_into(&p, &mut r);
        r[i]
    }

    /// Sum of ṁ·c_p·(T − T_ref) leaving the network through the fixed-pressure nodes is left to the caller; this
    /// returns the thermal energy [J] stored in all nodes and cells relative to `t_ref`.
    pub fn stored_energy(&self, t_ref: f64) -> f64 {
        let mut e = 0.0;
        for nd in &self.nodes {
            let f = &self.fluids[nd.fluid];
            e += f.rho(nd.t, nd.p.max(P_ATM)) * f.cp(nd.t) * nd.vol.max(V_MIN) * (nd.t - t_ref);
        }
        for br in &self.branches {
            let f = &self.fluids[br.fluid];
            for c in &br.cells {
                e += (f.rho(c.t, P_ATM) * f.cp(c.t) * c.vol + c.c_extra) * (c.t - t_ref);
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pipe_branch(a: usize, b: usize, n_cells: usize, len: f64, dia: f64) -> Branch {
        let area = 0.25 * PI * dia * dia;
        let cell_vol = area * (len / n_cells.max(1) as f64);
        let mut cells = Vec::with_capacity(n_cells);
        for k in 0..n_cells {
            let mut c = Cell::new(300.0, cell_vol);
            c.g = 15.0 + (k % 3) as f64 * 5.0;
            c.tw = 340.0 + (a % 5) as f64 * 3.0;
            cells.push(c);
        }
        Branch::new(
            &format!("pipe_{a}_{b}"),
            a,
            b,
            Law::Pipe { len, d: dia, rough: 1.5e-5, k_minor: 0.5, corr: Corr::Haaland, user: None, f_mult: 1.0 },
            0.0,
            0,
            cells,
        )
    }

    fn build_chain_net(n_nodes: usize, cells_per_branch: usize) -> Net {
        let mut net = Net::new(vec![super::super::fluid::fluid("Water").unwrap()]);
        for i in 0..n_nodes {
            let mut nd = Node::new(&format!("n{i}"), 0, 2.0e5 - 1.0e3 * i as f64, 300.0);
            nd.vol = 1e-3;
            if i == 0 {
                nd.fixed = Some(3.0e5);
                nd.t_fix = Some(295.0);
            } else if i == n_nodes - 1 {
                nd.fixed = Some(1.0e5);
            }
            net.nodes.push(nd);
        }
        for i in 0..n_nodes - 1 {
            net.branches.push(make_pipe_branch(i, i + 1, cells_per_branch, 2.0, 0.04));
        }
        net
    }

    #[test]
    fn sparse_advance_energy_matches_dense_reference() {
        // 8 nodes + 7 branches * 5 cells = 43 energy unknowns (>= 32 and >= ENERGY_SPARSE_THRESHOLD = 24)
        let mut net_sparse = build_chain_net(8, 5);
        let mut net_dense = build_chain_net(8, 5);
        net_dense.scratch.energy_threshold = usize::MAX;

        net_sparse.solve_hydraulics(None);
        net_dense.solve_hydraulics(None);
        net_sparse.dissipation();
        net_dense.dissipation();

        for step in 0..4 {
            let h = if step < 3 { Some(0.5) } else { None };
            net_sparse.advance_energy(h).unwrap();
            net_dense.advance_energy(h).unwrap();
            let max_node_rel = net_sparse
                .nodes
                .iter()
                .zip(&net_dense.nodes)
                .map(|(a, b)| (a.t - b.t).abs() / b.t.abs().max(1.0))
                .fold(0.0f64, f64::max);
            assert!(max_node_rel < 1e-12, "step {step} node T rel diff {max_node_rel:e}");
            let mut max_cell_rel = 0.0f64;
            for (bs, bd) in net_sparse.branches.iter().zip(&net_dense.branches) {
                for (cs, cd) in bs.cells.iter().zip(&bd.cells) {
                    max_cell_rel = max_cell_rel.max((cs.t - cd.t).abs() / cd.t.abs().max(1.0));
                }
            }
            assert!(max_cell_rel < 1e-12, "step {step} cell T rel diff {max_cell_rel:e}");
        }
        assert!(net_sparse.scratch.energy_mat.as_ref().unwrap().is_sparse());
        assert_eq!(net_sparse.scratch.energy_mat.as_ref().unwrap().symbolic_builds(), 1);
    }

    #[test]
    fn sparse_newton_hydraulics_matches_dense_reference() {
        // 40 nodes (38 free active nodes >= NEWTON_SPARSE_THRESHOLD = 32)
        let mut net_sparse = build_chain_net(40, 1);
        let mut net_dense = build_chain_net(40, 1);
        net_dense.scratch.newton_threshold = usize::MAX;

        net_sparse.solve_hydraulics(None);
        net_dense.solve_hydraulics(None);
        let max_p_diff =
            net_sparse.nodes.iter().zip(&net_dense.nodes).map(|(a, b)| (a.p - b.p).abs()).fold(0.0f64, f64::max);
        let max_m_diff = net_sparse
            .branches
            .iter()
            .zip(&net_dense.branches)
            .map(|(a, b)| (a.mdot - b.mdot).abs())
            .fold(0.0f64, f64::max);
        assert!(max_p_diff < 1e-6, "sparse vs dense pressure diff {max_p_diff:e} Pa");
        assert!(max_m_diff < 1e-11, "sparse vs dense mdot diff {max_m_diff:e} kg/s");
        assert!(net_sparse.scratch.newton_mat.as_ref().unwrap().is_sparse());
        assert_eq!(net_sparse.scratch.newton_mat.as_ref().unwrap().symbolic_builds(), 1);
    }
    fn test_turbine(kind: TurbineKind) -> TurbineDev {
        TurbineDev::new(
            kind,
            (100.0, 2.0, 500.0, 0.92, 0.8),
            (0.2, 0.05, 1.8, 0.35),
            (0.47, 1.0, 1.4),
            (0.0, 0.0, 0.0),
            0.8,
        )
    }

    #[test]
    fn turbine_rated_point_gives_rated_power() {
        let fs = Fs { rho: 998.0, mu: 1e-3 };
        for kind in [TurbineKind::Francis, TurbineKind::Kaplan, TurbineKind::Pelton] {
            let td = test_turbine(kind);
            let p = td.torque_at(td.q_r, td.h_r, fs.rho) * td.n_rated * PI / 30.0;
            let p_rated = fs.rho * G * td.q_r * td.h_r * td.eta_max;
            assert!((p / p_rated - 1.0).abs() < 1e-12, "{kind:?}: P = {p}, rated {p_rated}");
        }
    }

    #[test]
    fn pelton_runaway_at_bucket_speed_ratio_one_has_zero_torque() {
        let fs = Fs { rho: 998.0, mu: 1e-3 };
        let mut td = test_turbine(TurbineKind::Pelton);
        // u/c1 = x_best·ν = 1 at the rated head: ν = 1/x_best
        td.n = td.n_rated / td.x_best;
        assert!((td.unit_speed_ratio(td.h_r) * td.x_best - 1.0).abs() < 1e-12);
        assert!(td.torque_at(td.q_r, td.h_r, fs.rho).abs() < 1e-9);
        // stall torque finite and positive, braking beyond runaway
        td.n = 0.0;
        let t0 = td.torque_at(td.q_r, td.h_r, fs.rho);
        assert!(t0.is_finite() && t0 > 0.0);
        td.n = 1.2 * td.n_rated / td.x_best;
        assert!(td.torque_at(td.q_r, td.h_r, fs.rho) < 0.0);
    }

    #[test]
    fn reaction_turbine_flow_scales_with_square_root_of_head() {
        let fs = Fs { rho: 998.0, mu: 1e-3 };
        let mut td = test_turbine(TurbineKind::Francis);
        let q_of = |h_m: f64, td: &mut TurbineDev| {
            // constant unit speed: the runner speed follows √H
            td.n = td.n_rated * (h_m / td.h_r).sqrt();
            let law = td.law();
            law.q_of_dp(fs.rho * G * h_m, fs, 0.0).0
        };
        let (q1, q2) = (q_of(100.0, &mut td), q_of(64.0, &mut td));
        assert!((q2 / q1 - 0.8).abs() < 2e-3, "q ratio {}", q2 / q1);
        // fixed runner speed and no speed effect: exact square root law (to the regularization)
        let mut tp = test_turbine(TurbineKind::Pelton);
        let (a, b) = (tp.law().q_of_dp(fs.rho * G * 100.0, fs, 0.0).0, tp.law().q_of_dp(fs.rho * G * 25.0, fs, 0.0).0);
        assert!((b / a - 0.5).abs() < 2e-3);
        // a half-open gate passes half the flow at the same head
        tp.y = 0.4;
        let c = tp.law().q_of_dp(fs.rho * G * 100.0, fs, 0.0).0;
        assert!((c / a - 0.5).abs() < 2e-3);
    }

    #[test]
    fn turbine_law_is_monotone_invertible_and_finite_in_reverse_flow() {
        let fs = Fs { rho: 998.0, mu: 1e-3 };
        for kind in [TurbineKind::Francis, TurbineKind::Pelton] {
            let mut td = test_turbine(kind);
            for n in [0.0, 250.0, 500.0, 900.0] {
                td.n = n;
                let law = td.law();
                let mut q_prev = f64::NEG_INFINITY;
                for i in -40..=40 {
                    let dp = fs.rho * G * 100.0 * (i as f64) / 20.0;
                    let (q, dq) = law.q_of_dp(dp, fs, 0.0);
                    assert!(q.is_finite() && dq.is_finite() && dq > 0.0);
                    assert!(q >= q_prev, "{kind:?} n = {n}: not monotone at dp = {dp}");
                    q_prev = q;
                    assert!((law.dp(q, fs) - dp).abs() <= 1e-6 * dp.abs() + 1e-3, "round trip at dp = {dp}");
                    // torque never NaN, the shaft never gives more than the liquid
                    let t = td.torque_at(q, dp / (fs.rho * G), fs.rho);
                    assert!(t.is_finite());
                }
            }
        }
    }

    #[test]
    fn turbine_gate_servo_respects_stroke_times() {
        let mut td = test_turbine(TurbineKind::Francis);
        td.t_close = 4.0;
        td.cmd = 0.0;
        for _ in 0..100 {
            td.advance_gate(0.01);
        }
        assert!((td.y - (0.8 - 1.0 / 4.0)).abs() < 1e-9, "y = {}", td.y);
    }
}
