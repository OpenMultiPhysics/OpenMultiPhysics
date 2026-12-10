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
use std::f64::consts::PI;

/// Gravitational acceleration [m/s²].
pub const G: f64 = 9.80665;
/// Flow [m³/s] below which the quadratic laws are regularized by a laminar term.
pub const Q_REG: f64 = 2e-6;
/// Smallest liquid volume of a node or cell [m³].
pub const V_MIN: f64 = 1e-9;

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
    /// Δp = ρ·c·Q|Q| + k₁·Q (valve, orifice, poppet; c = 1/(2·Cd²·A²) or 1.296·10⁹/Kv²); k₁ = 1000·c·[`Q_REG`] is a small
    /// regularization that keeps the slope finite at zero flow (relative size Q_REG/Q).
    Turb { c: f64, k1: f64 },
    /// Bench-calibrated block: Δp = k₁·(μ/μ_ref)·Q + k₂·(ρ/ρ_ref)·Q|Q|.
    Bench { k1: f64, k2: f64, rho_ref: f64, mu_ref: f64 },
    /// Pump with a quadratic head curve H = s²·h₀ − k·Q|Q| (s = n/n_rated), optional reverse-flow blocking
    /// resistance `rev` [Pa·s/m³].
    PumpQuad { h0: f64, k: f64, s: f64, rev: f64 },
    /// Pump with a tabulated head curve H₀(Q') at the rated speed (Q' = Q/s), quadratic extension `k_ext`
    /// outside the table.
    PumpTable { q: Vec<f64>, h: Vec<f64>, k_ext: f64, s: f64, rev: f64 },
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
        }
    }

    /// Flow [m³/s] and its derivative dQ/dΔp for the pressure drop `dp` (monotone inverse of [`Law::dp`]), starting
    /// from the guess `q0`.
    pub fn q_of_dp(&self, dp: f64, fs: Fs, q0: f64) -> (f64, f64) {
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

/// Device attached to a branch.
#[derive(Clone, Debug)]
pub enum Dev {
    None,
    Valve(Valve),
    Poppet(Poppet),
    Pump(PumpDev),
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
        Cell { t, vol: vol.max(V_MIN), c_extra: 0.0, g: 0.0, tw: t, q_src: 0.0, ext: None, q_wall: 0.0, g_eff: 0.0, t_f: t }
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
            Arr::Cross => {
                if cr < 1e-9 {
                    1.0 - (-ntu).exp()
                } else {
                    1.0 - ((ntu.powf(0.22) / cr) * ((-cr * ntu.powf(0.78)).exp() - 1.0)).exp()
                }
            }
        }
    }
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
        Branch { name: name.into(), a, b, law, dz, dev: Dev::None, cells, hx: None, fluid, moc: None, q: 0.0, mdot: 0.0, dqdp: 0.0, fs: Fs { rho: 1000.0, mu: 1e-3 }, cp: 4180.0, p_diss: 0.0 }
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
        Node { name: name.into(), fluid, p, p_old: p, fixed: None, t, t_fix: None, vol: V_MIN, src: 0.0, piston: 0.0, cap: 0.0, gas: None, cav: None, rho: 1000.0 }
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
        Net { fluids, nodes: vec![], branches: vec![], moc: vec![], moc_live: false, h: 0.0, t: 0.0, nonconv: 0, resid: 0.0, iters: 0, steady: false, last_r: vec![] }
    }

    fn is_fixed(&self, i: usize) -> bool {
        let n = &self.nodes[i];
        n.fixed.is_some() || n.cav.as_ref().is_some_and(|c| c.pinned) || (self.steady && n.gas.is_some())
    }

    /// Updates the density and viscosity of the branches and nodes from the current temperatures and pressures.
    pub fn refresh_props(&mut self) {
        for i in 0..self.nodes.len() {
            let f = self.fluids[self.nodes[i].fluid].clone();
            let (t, p) = (self.nodes[i].t, self.nodes[i].p.max(P_ATM));
            self.nodes[i].rho = f.rho(t, p);
        }
        for bi in 0..self.branches.len() {
            let f = self.fluids[self.branches[bi].fluid].clone();
            let (a, b) = (self.branches[bi].a, self.branches[bi].b);
            let tb = {
                let br = &self.branches[bi];
                if matches!(br.law, Law::Turb { .. }) && br.hx.is_none() {
                    // A local loss (valve, orifice, poppet, nozzle) passes the liquid that enters it: its flow follows the
                    // density upstream. The heat of the loss itself (Δp/(ρ·c_p), 80 K across a 1500 bar nozzle) appears in
                    // the cell of the branch, i.e. downstream of the throat, and must not feed back into the flow law.
                    let up = if self.nodes[a].p >= self.nodes[b].p { a } else { b };
                    self.nodes[up].t
                } else if br.cells.is_empty() {
                    0.5 * (self.nodes[a].t + self.nodes[b].t)
                } else {
                    br.cells.iter().map(|x| x.t).sum::<f64>() / br.cells.len() as f64
                }
            };
            let pb = (0.5 * (self.nodes[a].p + self.nodes[b].p)).max(P_ATM);
            let br = &mut self.branches[bi];
            br.fs = Fs { rho: f.rho(tb, pb), mu: f.mu(tb) };
            br.cp = f.cp(tb);
        }
    }

    /// Residual of the node equations at the pressures `p` and, when `jac`, the Jacobian (nn×nn row-major).
    /// Residual in kg/s: inflow − outflow + source − storage.
    fn eval(&mut self, p: &[f64], jac: bool) -> (Vec<f64>, Vec<f64>) {
        let nn = self.nodes.len();
        let inv_h = if self.h > 0.0 && !self.steady { 1.0 / self.h } else { 0.0 };
        let mut r = vec![0.0; nn];
        let mut j = if jac { vec![0.0; nn * nn] } else { vec![] };
        for bi in 0..self.branches.len() {
            let live = self.moc_live;
            let br = &mut self.branches[bi];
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
            let (m, dm) = (rho * q, rho * dq);
            r[b] += m;
            r[a] -= m;
            if jac {
                j[b * nn + a] += dm;
                j[b * nn + b] -= dm;
                j[a * nn + a] -= dm;
                j[a * nn + b] += dm;
            }
        }
        if self.moc_live {
            for m in &self.moc {
                for e in 0..2 {
                    let nd = m.node[e];
                    r[nd] -= m.rho * m.q_out(e, p[nd]);
                    if jac {
                        j[nd * nn + nd] -= m.rho * m.g_end(e);
                    }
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
                    if jac {
                        j[i * nn + i] += n.rho * (-vp / (g.n * p[i].max(1.0))) * inv_h;
                    }
                }
                if n.cap > 0.0 {
                    r[i] -= n.rho * n.cap * (p[i] - n.p_old) * inv_h;
                    if jac {
                        j[i * nn + i] -= n.rho * n.cap * inv_h;
                    }
                }
            }
        }
        (r, j)
    }

    /// Newton iteration for the free node pressures; returns `(iterations, converged)`.
    fn newton(&mut self) -> (usize, bool) {
        let nn = self.nodes.len();
        // nodes that no branch reaches (an unwired port) keep their pressure
        let mut linked = vec![false; nn];
        for b in &self.branches {
            linked[b.a] = true;
            linked[b.b] = true;
        }
        for m in &self.moc {
            linked[m.node[0]] = true;
            linked[m.node[1]] = true;
        }
        let free: Vec<usize> = (0..nn).filter(|&i| !self.is_fixed(i) && linked[i]).collect();
        let mut p_floor = vec![1.0_f64; nn];
        for i in 0..nn {
            if !self.steady {
                if let Some(c) = &self.nodes[i].cav {
                    // Explicit vapour-cavity tracking handles pinning at p_vap in cavity_pass();
                    // keep a positive sub-vapour complementarity floor so cavity_pass() still
                    // triggers p < p_vap without ever permitting negative absolute pressures or
                    // stalling Newton on the intermediate pass before pinning.
                    p_floor[i] = 0.5 * c.p_vap.max(1.0);
                    continue;
                }
            }
            // Physical cavitation floor: liquid absolute pressure cannot fall below vapour pressure.
            p_floor[i] = self.fluids[self.nodes[i].fluid].p_vap(self.nodes[i].t).max(1.0);
        }
        let mut p: Vec<f64> = (0..nn).map(|i| self.nodes[i].fixed.unwrap_or(self.nodes[i].p)).collect();
        for i in 0..nn {
            if let Some(c) = &self.nodes[i].cav {
                if c.pinned {
                    p[i] = c.p_vap;
                }
            }
        }
        for &i in &free {
            if p[i] < p_floor[i] {
                p[i] = p_floor[i];
            }
        }
        let nf = free.len();
        let is_cavitating = |i: usize, pv: &[f64], rv: &[f64]| {
            pv[i] <= p_floor[i] + 1e-6 * p_floor[i].max(1.0) && rv[i] < 0.0
        };
        let norm = |pv: &[f64], rv: &[f64]| {
            free.iter()
                .map(|&i| if is_cavitating(i, pv, rv) { 0.0 } else { rv[i].abs() })
                .fold(0.0, f64::max)
        };
        let (mut r, mut jm) = self.eval(&p, true);
        let mut nr = norm(&p, &r);
        let mut it = 0;
        let scale = |net: &Net| net.branches.iter().map(|b| b.mdot.abs()).fold(0.0, f64::max) + net.nodes.iter().map(|n| n.src.abs()).fold(0.0, f64::max);
        let mut converged = nf == 0;
        while !converged && it < 100 {
            if nr <= 1e-11 + 1e-9 * scale(self) {
                converged = true;
                break;
            }
            let active: Vec<usize> = free.iter().copied().filter(|&i| !is_cavitating(i, &p, &r)).collect();
            let na = active.len();
            if na == 0 {
                converged = true;
                break;
            }
            it += 1;
            let mut a = vec![0.0; na * na];
            let mut rhs = vec![0.0; na];
            for (ii, &i) in active.iter().enumerate() {
                rhs[ii] = -r[i];
                for (jj, &j) in active.iter().enumerate() {
                    a[ii * na + jj] = jm[i * nn + j];
                }
            }
            if solve_dense(&mut a, &mut rhs, na).is_err() {
                break;
            }
            let mut alpha = 1.0;
            let mut trial = p.clone();
            let mut accepted = false;
            for _ in 0..12 {
                for (ii, &i) in active.iter().enumerate() {
                    trial[i] = (p[i] + alpha * rhs[ii]).max(p_floor[i]);
                }
                let (r2, _) = self.eval(&trial, false);
                if norm(&trial, &r2) < (1.0 - 1e-4 * alpha) * nr {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                // accept the shortest step: the residual may be at its floor
                for (ii, &i) in active.iter().enumerate() {
                    trial[i] = (p[i] + alpha * rhs[ii]).max(p_floor[i]);
                }
            }
            let p_prev = p;
            p = trial;
            let (r2, j2) = self.eval(&p, true);
            let n2 = norm(&p, &r2);
            let active_changed = free.iter().any(|&i| is_cavitating(i, &p_prev, &r) != is_cavitating(i, &p, &r2));
            let stalled = (nr - n2).abs() <= 1e-15 * nr.max(1e-30) && !accepted && !active_changed;
            r = r2;
            jm = j2;
            nr = n2;
            if stalled {
                break;
            }
        }
        let ok = converged || nr <= 1e-8 + 1e-6 * scale(self);
        for i in 0..nn {
            self.nodes[i].p = p[i];
        }
        // final flows at the solution
        let (r, _) = self.eval(&p, false);
        self.resid = norm(&p, &r);
        // the residual of a pinned (vapour) node is its net inflow: the cavity volume update uses it
        self.last_r = r;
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
        self.refresh_props();
        self.hx_update();
        let nn = self.nodes.len();
        let mut off = vec![0usize; self.branches.len() + 1];
        for (i, b) in self.branches.iter().enumerate() {
            off[i + 1] = off[i] + b.cells.len();
        }
        let n = nn + off[self.branches.len()];
        if n == 0 {
            return Ok(());
        }
        let inv_h = h.map(|h| 1.0 / h).unwrap_or(0.0);
        let eps_diag = 1e-12;
        let mut a = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        // node rows
        for i in 0..nn {
            let nd = &self.nodes[i];
            if let Some(tf) = nd.t_fix {
                a[i * n + i] = 1.0;
                rhs[i] = tf;
                continue;
            }
            let f = &self.fluids[nd.fluid];
            let c = f.rho(nd.t, nd.p.max(P_ATM)) * f.cp(nd.t) * nd.vol.max(V_MIN) * inv_h;
            a[i * n + i] += c + eps_diag;
            rhs[i] += (c + eps_diag) * nd.t;
        }
        let unk = |bi: usize, nc: usize, fwd: bool, j: usize| -> usize { nn + off[bi] + if fwd { j } else { nc - 1 - j } };
        for bi in 0..self.branches.len() {
            let br = &self.branches[bi];
            if self.moc_live && br.moc.is_some() || br.cells.is_empty() {
                // the temperature of a wave pipe is not transported: its cells keep their state
                for (j, cell) in br.cells.iter().enumerate() {
                    a[(nn + off[bi] + j) * n + nn + off[bi] + j] = 1.0;
                    rhs[nn + off[bi] + j] = cell.t;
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
                a[n_out * n + n_out] += mcp;
                a[n_out * n + ou] -= mcp;
            }
            for j in 0..nc {
                let cell = &br.cells[j];
                let ci = unk(bi, nc, fwd, j);
                let up = if j == 0 { n_in } else { unk(bi, nc, fwd, j - 1) };
                let f = &self.fluids[br.fluid];
                let cap = (f.rho(cell.t, self.nodes[n_in].p.max(P_ATM)) * f.cp(cell.t) * cell.vol + cell.c_extra) * inv_h;
                a[ci * n + ci] += cap + mcp + cell.g + eps_diag;
                a[ci * n + up] -= mcp;
                rhs[ci] += (cap + eps_diag) * cell.t + cell.g * cell.tw + cell.q_src;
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
                    a[c1 * n + u1] += k;
                    a[c1 * n + u2] -= k;
                    a[c2 * n + u1] -= k;
                    a[c2 * n + u2] += k;
                }
                (None, Some(air)) => {
                    a[c1 * n + u1] += k;
                    rhs[c1] += k * air.t_in;
                }
                _ => {}
            }
        }
        let mut x = rhs.clone();
        solve_dense(&mut a, &mut x, n)?;
        for i in 0..nn {
            if x[i].is_finite() {
                self.nodes[i].t = x[i];
            }
        }
        for bi in 0..self.branches.len() {
            let nc = self.branches[bi].cells.len();
            let fwd = self.branches[bi].mdot >= 0.0;
            for j in 0..nc {
                let v = x[unk(bi, nc, fwd, j)];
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
        for bi in 0..self.branches.len() {
            let br = &mut self.branches[bi];
            let nc = br.cells.len();
            if nc == 0 {
                continue;
            }
            let fwd = br.mdot >= 0.0;
            let mcp = br.mdot.abs() * br.cp;
            let f = self.fluids[br.fluid].clone();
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
                    br.law = Law::Turb { c, k1: 1000.0 * c * Q_REG };
                }
                Dev::Poppet(pp) => {
                    let area = pp.area();
                    let c = 1.0 / (2.0 * pp.cd * pp.cd * area * area);
                    br.law = Law::Turb { c, k1: 1000.0 * c * Q_REG };
                }
                Dev::Pump(pd) => {
                    let s = (pd.n / pd.n_rated.max(1e-9)).max(0.0);
                    match &mut br.law {
                        Law::PumpQuad { s: ls, .. } | Law::PumpTable { s: ls, .. } => *ls = s,
                        _ => {}
                    }
                }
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
        let (r, _) = self.eval(&p, false);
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
