//! Hydrodynamic journal bearing: fluid-film force of a plain cylindrical bearing from the
//! Reynolds equation, for the dynamic (translating, whirling) journal.
//!
//! # Equations
//! Film thickness of the journal displaced by $\mathbf e = (x, y)$ in the bearing frame (z = axis):
//! $h(\Theta) = c - x\cos\Theta - y\sin\Theta$ (radial clearance c). Reynolds equation for an
//! incompressible, isoviscous film with the journal surface speed $U = \omega R$ (ω the spin of the
//! journal relative to the bearing):
//! $$\frac{\partial}{\partial s}\Big(h^3 \frac{\partial p}{\partial s}\Big) + \frac{\partial}{\partial z}\Big(h^3\frac{\partial p}{\partial z}\Big)
//!   = 6\mu U \frac{\partial h}{\partial s} + 12 \mu \frac{\partial h}{\partial t}, \quad s = R\Theta.$$
//!
//! * **Short bearing** (Ocvirk & DuBois 1953, the dynamic form of e.g. Childs, *Turbomachinery
//!   Rotordynamics*, ch. 3): the circumferential flow term is dropped, so with $p(\pm L/2) = 0$
//!   $\int p\,dz = -\mu L^3 G(\Theta)/h^3$ with $G = \tfrac{\omega}{2}(x\sin\Theta - y\cos\Theta) - \dot x\cos\Theta - \dot y\sin\Theta$.
//!   The film ruptures where the pressure would be negative (Gümbel / π-film): since G is a pure
//!   sinusoid, the pressurized region is exactly the half circle where G < 0, integrated here by
//!   Gauss–Legendre quadrature. Steady load capacity
//!   $W = \frac{\mu U L^3}{4c^2}\frac{\varepsilon}{(1-\varepsilon^2)^2}\sqrt{\pi^2(1-\varepsilon^2) + 16\varepsilon^2}$,
//!   attitude angle $\tan\phi = \pi\sqrt{1-\varepsilon^2}/(4\varepsilon)$ and Sommerfeld number
//!   $S = \frac{\mu N L D}{W}\big(\frac{R}{c}\big)^2$, $S (L/D)^2 = \frac{(1-\varepsilon^2)^2}{\pi\varepsilon\sqrt{\pi^2(1-\varepsilon^2)+16\varepsilon^2}}$.
//!   Valid for L/D ≲ 0.5.
//! * **Finite length**: the full equation by second-order finite differences on an
//!   $n_\Theta \times n_z$ grid (reduced by midplane symmetry to $n_\Theta \times \lfloor n_z/2\rfloor$),
//!   solved by Primal–Dual Active Set (PDAS / semi-smooth Newton; Hintermüller, Ito & Kunisch 2002)
//!   with exact banded $LDL^T$ + Woodbury periodic wrap and warm-started active set for the
//!   Reynolds / Swift–Stieber cavitation condition ($p \ge 0$, $Lp - b \ge 0$, $p^\top(Lp - b) = 0$).
//!   Exact 4-DOF active-set tangent stiffness and damping ($K_{2\times 2}, C_{2\times 2}$) are
//!   obtained by differentiating $L(h)p = b$ on the converged active set and reusing the same
//!   factorization for four triangular back-substitutions.
//!
//! Force on the journal $\mathbf F = -R\iint p\,(\cos\Theta, \sin\Theta)\,d\Theta\,dz$. Friction torque on the
//! journal (Couette shear of the full film plus the pressure term): $T = 2\pi\mu\omega R^3 L/(c\sqrt{1-\varepsilon^2}) + \tfrac{e}{2} W\sin\phi$,
//! opposing the spin. Beyond the clearance a penalty spring models metal contact.
//!
//! The bearing carries radial loads only: give an axial and a tilt stiffness, or support the shaft
//! axially and by a second bearing.

use super::law::{BodyLaw, RelState};
use std::f64::consts::PI;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

/// Film model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Film {
    /// Ocvirk short bearing, π-film
    Short,
    /// finite-difference Reynolds solution with the Reynolds cavitation condition
    Finite { n_theta: usize, n_z: usize },
}

/// Reusable scratch workspace and warm active-set cache for the finite-length PDAS Reynolds solver.
#[derive(Debug, Default)]
struct FiniteScratch {
    nt: usize,
    nz: usize,
    m: usize,
    cos_t: Vec<f64>,
    sin_t: Vec<f64>,
    s_row: Vec<f64>,
    w_z: Vec<f64>,
    h: Vec<f64>,
    rhs: Vec<f64>,
    ap: Vec<f64>,
    am: Vec<f64>,
    az: Vec<f64>,
    dg: Vec<f64>,
    dap: Vec<f64>,
    daz: Vec<f64>,
    active: Vec<bool>,
    warm_active: Vec<bool>,
    band: Vec<f64>,
    sol_s: Vec<f64>,
    p_phys: Vec<f64>,
    wrap_u: Vec<usize>,
    wrap_v: Vec<usize>,
    wrap_w: Vec<f64>,
    wrap_z: Vec<f64>,
    cap_s: Vec<f64>,
    cap_g: Vec<f64>,
    has_wrap_j: Vec<bool>,
}

impl FiniteScratch {
    fn ensure_grid(&mut self, nt: usize, nz: usize) {
        if self.nt == nt && self.nz == nz {
            return;
        }
        let m = nz / 2;
        let n_unk = nt * m;
        let stride = m + 1;
        self.nt = nt;
        self.nz = nz;
        self.m = m;
        let dt = 2.0 * PI / nt as f64;
        self.cos_t.resize(nt, 0.0);
        self.sin_t.resize(nt, 0.0);
        for i in 0..nt {
            let (s, c) = (i as f64 * dt).sin_cos();
            self.sin_t[i] = s;
            self.cos_t[i] = c;
        }
        self.s_row.resize(m, 1.0);
        self.w_z.resize(m, 2.0);
        for jl in 0..m {
            if nz % 2 == 0 && jl + 1 == m {
                self.s_row[jl] = 0.5;
                self.w_z[jl] = 1.0;
            } else {
                self.s_row[jl] = 1.0;
                self.w_z[jl] = 2.0;
            }
        }
        self.h.resize(nt, 0.0);
        self.rhs.resize(nt, 0.0);
        self.ap.resize(nt, 0.0);
        self.am.resize(nt, 0.0);
        self.az.resize(nt, 0.0);
        self.dg.resize(nt, 0.0);
        self.dap.resize(nt, 0.0);
        self.daz.resize(nt, 0.0);
        self.active.resize(n_unk, false);
        self.warm_active.clear();
        self.band.resize(n_unk * stride, 0.0);
        self.sol_s.resize(n_unk, 0.0);
        self.p_phys.resize(n_unk, 0.0);
        self.wrap_u.clear();
        self.wrap_v.clear();
        self.wrap_w.clear();
        self.wrap_z.resize(m * n_unk, 0.0);
        self.cap_s.resize(m * m, 0.0);
        self.cap_g.resize(m, 0.0);
        self.has_wrap_j.resize(m, false);
    }
}

/// Column-oriented in-place banded LDL^T factorization (`band[col * (bw + 1) + off]` stores
/// lower-triangle entry `(col + off, col)` for `0 <= off <= bw`).
fn banded_ldlt_factor(band: &mut [f64], n: usize, bw: usize) {
    let stride = bw + 1;
    for j in 0..n {
        let j_base = j * stride;
        let dj = band[j_base];
        if dj <= 1e-300 {
            continue;
        }
        let inv_dj = 1.0 / dj;
        let max_o = bw.min(n - 1 - j);
        for o in 1..=max_o {
            let v_o = band[j_base + o];
            if v_o != 0.0 {
                let l_o = v_o * inv_dj;
                let c_base = (j + o) * stride;
                for p in o..=max_o {
                    band[c_base + (p - o)] -= l_o * band[j_base + p];
                }
            }
        }
        for o in 1..=max_o {
            band[j_base + o] *= inv_dj;
        }
    }
}

/// Solves `L D L^T x = b` in-place using the factorized lower band from [`banded_ldlt_factor`].
fn banded_ldlt_solve(band: &[f64], n: usize, bw: usize, x: &mut [f64]) {
    let stride = bw + 1;
    // Forward substitution: L y = b
    for j in 0..n {
        let xj = x[j];
        if xj != 0.0 {
            let j_base = j * stride;
            let max_o = bw.min(n - 1 - j);
            for o in 1..=max_o {
                x[j + o] -= band[j_base + o] * xj;
            }
        }
    }
    // Diagonal scaling: D z = y
    for j in 0..n {
        let dj = band[j * stride];
        if dj > 1e-300 {
            x[j] /= dj;
        }
    }
    // Backward substitution: L^T x = z
    for j in (0..n).rev() {
        let j_base = j * stride;
        let max_o = bw.min(n - 1 - j);
        let mut s = x[j];
        for o in 1..=max_o {
            s -= band[j_base + o] * x[j + o];
        }
        x[j] = s;
    }
}

/// In-place dense SPD LDL^T factorization on lower triangle of row-major `r x r` matrix `a`.
fn dense_ldlt_factor(a: &mut [f64], r: usize) {
    for j in 0..r {
        let mut dj = a[j * r + j];
        for k in 0..j {
            let ljk = a[j * r + k];
            dj -= ljk * ljk * a[k * r + k];
        }
        a[j * r + j] = dj;
        if dj <= 1e-300 {
            continue;
        }
        let inv_dj = 1.0 / dj;
        for i in (j + 1)..r {
            let mut s = a[i * r + j];
            for k in 0..j {
                s -= a[i * r + k] * a[j * r + k] * a[k * r + k];
            }
            a[i * r + j] = s * inv_dj;
        }
    }
}

/// Solves `L D L^T x = b` in-place for dense `r x r` factor from [`dense_ldlt_factor`].
fn dense_ldlt_solve(a: &[f64], r: usize, x: &mut [f64]) {
    for i in 0..r {
        let mut s = x[i];
        for k in 0..i {
            s -= a[i * r + k] * x[k];
        }
        x[i] = s;
    }
    for i in 0..r {
        let di = a[i * r + i];
        if di > 1e-300 {
            x[i] /= di;
        }
    }
    for i in (0..r).rev() {
        let mut s = x[i];
        for k in (i + 1)..r {
            s -= a[k * r + i] * x[k];
        }
        x[i] = s;
    }
}

/// Plain journal bearing.
#[derive(Debug)]
pub struct JournalBearing {
    /// journal radius R [m]
    pub r: f64,
    /// bearing length L [m]
    pub l: f64,
    /// radial clearance c [m]
    pub c: f64,
    /// dynamic viscosity μ [Pa s] at `t_ref`
    pub mu: f64,
    /// Arrhenius viscosity-temperature exponent β [K] in μ(T) = μ·exp(β·(1/T − 1/t_ref)) (0 = constant)
    pub visc_beta: f64,
    /// reference temperature for viscosity [K]
    pub t_ref: f64,
    /// optional live thermal-node temperature [K] (f64 bits) pushed from ThermalNet
    pub temp_k: Option<Arc<AtomicU64>>,
    /// optional live radial wear clearance increment Δc ≥ 0 [m] (f64 bits) pushed from life/wear monitor
    pub wear_clearance: Option<Arc<AtomicU64>>,
    pub film: Film,
    /// contact stiffness beyond the clearance [N/m]
    pub k_contact: f64,
    /// axial stiffness [N/m] and tilt stiffness [N m/rad] (thrust and moment support, 0: none)
    pub k_axial: f64,
    pub k_tilt: f64,
    /// apply the viscous friction torque
    pub friction: bool,
    gl: Vec<(f64, f64)>,
    scratch: Mutex<FiniteScratch>,
}

/// Largest eccentricity ratio used by the film model (the penalty contact takes over beyond c).
const EPS_MAX: f64 = 0.99;

/// Gauss–Legendre nodes and weights on [-1, 1].
pub fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0f64, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 0 { 1.0 } else { p1 };
            let pm = if n <= 1 { 1.0 } else { p0 };
            dp = n as f64 * (x * pn - pm) / (x * x - 1.0);
            let dx = pn / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

/// Steady short-bearing film force components [N]: along the line of centres (toward the bearing
/// centre, positive) and perpendicular to it (in the direction of rotation).
pub fn ocvirk_load(mu: f64, omega: f64, r: f64, l: f64, c: f64, eps: f64) -> (f64, f64) {
    let a = mu * omega.abs() * r * l.powi(3) / (c * c);
    let e2 = 1.0 - eps * eps;
    (a * eps * eps / (e2 * e2), PI * a * eps / (4.0 * e2.powf(1.5)))
}

/// Short-bearing attitude angle [rad].
pub fn ocvirk_attitude(eps: f64) -> f64 {
    (PI * (1.0 - eps * eps).sqrt() / (4.0 * eps)).atan()
}

/// Short-bearing Sommerfeld number $S = \mu N L D / W (R/c)^2$ at the eccentricity ratio `eps`.
pub fn sommerfeld_short(eps: f64, l_over_d: f64) -> f64 {
    let e2 = 1.0 - eps * eps;
    e2 * e2 / (PI * eps * (PI * PI * e2 + 16.0 * eps * eps).sqrt()) / (l_over_d * l_over_d)
}

/// Eccentricity ratio of the short bearing at the Sommerfeld number `s` (bisection; S decreases
/// monotonically with ε).
pub fn eccentricity_from_sommerfeld(s: f64, l_over_d: f64) -> f64 {
    let (mut lo, mut hi) = (1e-9f64, 1.0 - 1e-12);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if sommerfeld_short(mid, l_over_d) > s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Dimensionless stiffness $k = K c / W$ and damping $b = C c \omega / W$ of the Ocvirk short bearing
/// at the eccentricity ratio `eps`, in the load frame: x' along the static load W on the journal,
/// y' = z × x' (90° ahead in the direction of rotation). Closed form of e.g. Friswell, Penny, Garvey
/// & Lees, *Dynamics of Rotating Machines* (2010), eqs. (5.79)–(5.80), rotated to this frame.
pub fn ocvirk_coefficients(eps: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let e2 = eps * eps;
    let s = (1.0 - e2).sqrt();
    let pi2 = PI * PI;
    let h0 = 1.0 / (pi2 * (1.0 - e2) + 16.0 * e2).powf(1.5);
    // Friswell frame: u perpendicular to the load (= y'), v against the load (= -x')
    let a_uu = 4.0 * (pi2 * (2.0 - e2) + 16.0 * e2) * h0;
    let a_uv = PI * (pi2 * (1.0 - e2).powi(2) - 16.0 * e2 * e2) / (eps * s) * h0;
    let a_vu = -PI * (pi2 * (1.0 - e2) * (1.0 + 2.0 * e2) + 32.0 * e2 * (1.0 + e2)) / (eps * s) * h0;
    let a_vv = 4.0 * (pi2 * (1.0 + 2.0 * e2) + 32.0 * e2 * (1.0 + e2) / (1.0 - e2)) * h0;
    let b_uu = 2.0 * PI * s * (pi2 * (1.0 + 2.0 * e2) - 16.0 * e2) / eps * h0;
    let b_uv = -8.0 * (pi2 * (1.0 + 2.0 * e2) - 16.0 * e2) * h0;
    let b_vv = 2.0 * PI * (pi2 * (1.0 - e2).powi(2) + 48.0 * e2) / (eps * s) * h0;
    ([[a_vv, -a_vu], [-a_uv, a_uu]], [[b_vv, -b_uv], [-b_uv, b_uu]])
}

/// Linearized journal bearing at its static equilibrium (see [`JournalBearing::linearize`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JournalLinearization {
    /// static journal position in the bearing frame [m]
    pub e: [f64; 2],
    /// eccentricity ratio |e| / c [-]
    pub eps: f64,
    /// attitude angle between the load line and the line of centres [rad]
    pub attitude: f64,
    /// Sommerfeld number μ N L D / W (R/c)² [-]
    pub sommerfeld: f64,
    /// stiffness K_ij = -∂F_i/∂x_j [N/m]
    pub k: [[f64; 2]; 2],
    /// damping C_ij = -∂F_i/∂ẋ_j [N s/m]
    pub c: [[f64; 2]; 2],
}

impl JournalBearing {
    /// Static journal position `e` [m] in the bearing frame where the film force balances the
    /// external load `load` [N] acting on the journal (F(e) + load = 0), at the spin `omega` [rad/s].
    /// Newton iteration on the analytic tangent stiffness, started from the closed-form Ocvirk
    /// eccentricity and attitude angle, with step halving inside the clearance.
    pub fn static_equilibrium(&self, load: [f64; 2], omega: f64) -> Result<[f64; 2], String> {
        let w = load[0].hypot(load[1]);
        if w == 0.0 {
            return Ok([0.0; 2]);
        }
        if omega == 0.0 || !omega.is_finite() {
            return Err("a journal bearing carries no load at zero speed (no hydrodynamic film)".into());
        }
        let c_eff = self.c_eff();
        let s = self.mu_eff() * (omega.abs() / (2.0 * PI)) * self.l * 2.0 * self.r / w * (self.r / c_eff).powi(2);
        let eps0 = eccentricity_from_sommerfeld(s, self.l / (2.0 * self.r)).min(0.95);
        let th = load[1].atan2(load[0]) + omega.signum() * ocvirk_attitude(eps0);
        let mut e = [eps0 * c_eff * th.cos(), eps0 * c_eff * th.sin()];
        let resid = |e: [f64; 2]| -> [f64; 2] {
            let f = self.film_force_ex(e, [0.0; 2], omega, false);
            [f[0] + load[0], f[1] + load[1]]
        };
        let mut r = resid(e);
        for _ in 0..60 {
            let rn = r[0].hypot(r[1]);
            if rn <= 1e-10 * w {
                return Ok(e);
            }
            let (k, _) = self.coefficients(e, omega);
            let det = k[0][0] * k[1][1] - k[0][1] * k[1][0];
            if det == 0.0 || !det.is_finite() {
                break;
            }
            // F(e + d) ≈ F(e) - K d = -load  =>  d = K⁻¹ r
            let d = [(k[1][1] * r[0] - k[0][1] * r[1]) / det, (-k[1][0] * r[0] + k[0][0] * r[1]) / det];
            let mut step = 1.0;
            loop {
                let en = [e[0] + step * d[0], e[1] + step * d[1]];
                let inside = en[0].hypot(en[1]) < EPS_MAX * c_eff;
                let rn_new = if inside { resid(en) } else { [f64::INFINITY; 2] };
                if inside && rn_new[0].hypot(rn_new[1]) < rn {
                    e = en;
                    r = rn_new;
                    break;
                }
                step *= 0.5;
                if step < 1e-6 {
                    return Err(format!(
                        "journal equilibrium did not converge (load {w:.3e} N, ε ≈ {:.3})",
                        e[0].hypot(e[1]) / c_eff
                    ));
                }
            }
        }
        let rn = r[0].hypot(r[1]);
        if rn <= 1e-6 * w {
            Ok(e)
        } else {
            Err(format!("journal equilibrium did not converge (residual {rn:.3e} N of {w:.3e} N)"))
        }
    }

    /// Static equilibrium under `load` [N] at `omega` [rad/s] and the eight linearized film
    /// coefficients there (Lund 1987; the stiffness and damping are the exact tangent of the film
    /// model, see [`JournalBearing::coefficients`]).
    pub fn linearize(&self, load: [f64; 2], omega: f64) -> Result<JournalLinearization, String> {
        let e = self.static_equilibrium(load, omega)?;
        let (k, c) = self.coefficients(e, omega);
        let c_eff = self.c_eff();
        let w = load[0].hypot(load[1]);
        let f = [-load[0], -load[1]];
        let en = e[0].hypot(e[1]);
        let n = omega.abs() / (2.0 * PI);
        Ok(JournalLinearization {
            e,
            eps: en / c_eff,
            attitude: if en > 0.0 && w > 0.0 { attitude(e, f) } else { 0.0 },
            sommerfeld: if w > 0.0 {
                self.mu_eff() * n * self.l * 2.0 * self.r / w * (self.r / c_eff).powi(2)
            } else {
                f64::INFINITY
            },
            k,
            c,
        })
    }

    pub fn new(r: f64, l: f64, c: f64, mu: f64, film: Film) -> JournalBearing {
        JournalBearing {
            r,
            l,
            c,
            mu,
            visc_beta: 0.0,
            t_ref: 313.15,
            temp_k: None,
            wear_clearance: None,
            film,
            k_contact: 0.0,
            k_axial: 0.0,
            k_tilt: 0.0,
            friction: false,
            gl: gauss_legendre(48),
            scratch: Mutex::new(FiniteScratch::default()),
        }
    }

    /// Effective radial clearance c + Δc_wear [m] including live wear growth.
    #[inline]
    pub fn c_eff(&self) -> f64 {
        let dc = self.wear_clearance.as_ref().map(|a| f64::from_bits(a.load(Ordering::Relaxed))).unwrap_or(0.0);
        self.c + if dc.is_finite() { dc.max(0.0) } else { 0.0 }
    }

    /// Effective lubricant dynamic viscosity μ(T) [Pa·s] at the current coupled thermal temperature.
    #[inline]
    pub fn mu_eff(&self) -> f64 {
        if self.visc_beta == 0.0 {
            return self.mu;
        }
        let Some(tk) = self.temp_k.as_ref() else { return self.mu };
        let t = f64::from_bits(tk.load(Ordering::Relaxed)).max(1.0);
        let fac = (self.visc_beta * (1.0 / t - 1.0 / self.t_ref.max(1.0))).exp().clamp(0.01, 100.0);
        self.mu * fac
    }

    /// Short-bearing film force on the journal [N] (|e| < c).
    pub fn short_force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        let a = -0.5 * omega * e[1] - v[0];
        let b = 0.5 * omega * e[0] - v[1];
        if a == 0.0 && b == 0.0 {
            return [0.0; 2];
        }
        // G = a cos Θ + b sin Θ = M cos(Θ - t0) < 0 on (t0 + π/2, t0 + 3π/2)
        let t0 = b.atan2(a);
        let (lo, hi) = (t0 + 0.5 * PI, t0 + 1.5 * PI);
        let (half, mid) = (0.5 * (hi - lo), 0.5 * (hi + lo));
        let l3 = self.l.powi(3);
        let c_eff = self.c_eff();
        let (mut fx, mut fy) = (0.0, 0.0);
        for &(xg, wg) in &self.gl {
            let t = mid + half * xg;
            let (s, c) = t.sin_cos();
            let g = a * c + b * s;
            let h = c_eff - e[0] * c - e[1] * s;
            let p = -self.mu_eff() * g * l3 / (h * h * h);
            fx += wg * p * c;
            fy += wg * p * s;
        }
        [-self.r * half * fx, -self.r * half * fy]
    }

    /// Short-bearing film force [N] and exact analytic 2×2 stiffness `K = -∂F/∂e` and damping
    /// `C = -∂F/∂v` (|e| < c). Leibniz boundary derivatives vanish identically because `p = 0` at
    /// both endpoints `t0 + π/2` and `t0 + 3π/2`.
    fn short_force_and_jac(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> ([f64; 2], [[f64; 2]; 2], [[f64; 2]; 2]) {
        let a = -0.5 * omega * e[1] - v[0];
        let b = 0.5 * omega * e[0] - v[1];
        let l3 = self.l.powi(3);
        let c_eff = self.c_eff();
        if a == 0.0 && b == 0.0 {
            // Centered π-film limit (h = c): exact half-circle damping and cross-coupled stiffness
            let c0 = 0.5 * PI * self.mu_eff() * self.r * l3 / c_eff.powi(3);
            let k_xy = 0.5 * omega * c0;
            return ([0.0; 2], [[0.0, k_xy], [-k_xy, 0.0]], [[c0, 0.0], [0.0, c0]]);
        }
        let t0 = b.atan2(a);
        let (lo, hi) = (t0 + 0.5 * PI, t0 + 1.5 * PI);
        let (half, mid) = (0.5 * (hi - lo), 0.5 * (hi + lo));
        let pre = self.r * half;
        let mul3 = self.mu_eff() * l3;
        let (mut fx, mut fy) = (0.0, 0.0);
        let (mut k00, mut k01, mut k10, mut k11) = (0.0, 0.0, 0.0, 0.0);
        let (mut c00, mut c01, mut c11) = (0.0, 0.0, 0.0);
        for &(xg, wg) in &self.gl {
            let t = mid + half * xg;
            let (s, c) = t.sin_cos();
            let g = a * c + b * s;
            let h = c_eff - e[0] * c - e[1] * s;
            let inv_h = 1.0 / h;
            let inv_h3 = inv_h * inv_h * inv_h;
            let q_fac = wg * mul3 * inv_h3;
            let p = -q_fac * g;
            fx += p * c;
            fy += p * s;
            // dp/de_x = -mul3/h^3 * (0.5*omega*s + 3*g*c/h)
            // dp/de_y = -mul3/h^3 * (-0.5*omega*c + 3*g*s/h)
            let dpx = -q_fac * (0.5 * omega * s + 3.0 * g * c * inv_h);
            let dpy = -q_fac * (-0.5 * omega * c + 3.0 * g * s * inv_h);
            k00 += dpx * c;
            k10 += dpx * s;
            k01 += dpy * c;
            k11 += dpy * s;
            // dp/dv_x = +mul3/h^3 * c, dp/dv_y = +mul3/h^3 * s
            c00 += q_fac * c * c;
            c01 += q_fac * c * s;
            c11 += q_fac * s * s;
        }
        (
            [-pre * fx, -pre * fy],
            [[pre * k00, pre * k01], [pre * k10, pre * k11]],
            [[pre * c00, pre * c01], [pre * c01, pre * c11]],
        )
    }

    /// Finite-length Reynolds LCP solve by Primal–Dual Active Set (PDAS) with exact banded LDL^T
    /// and Woodbury periodic wrap, plus optional exact 4-DOF active-set tangent `(K, C)` reusing
    /// the converged factorization.
    fn finite_solve_pdas(
        &self,
        e: [f64; 2],
        v: [f64; 2],
        omega: f64,
        n_theta: usize,
        n_z: usize,
        want_jac: bool,
        update_warm: bool,
    ) -> ([f64; 2], Option<([[f64; 2]; 2], [[f64; 2]; 2])>, bool) {
        let (nt, nz) = (n_theta.max(8), n_z.max(2));
        let dt = 2.0 * PI / nt as f64;
        let dz = self.l / nz as f64;
        let inv_rd2 = 1.0 / (self.r * dt).powi(2);
        let inv_dz2 = 1.0 / (dz * dz);
        let nz_even = nz % 2 == 0;

        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *guard;
        sc.ensure_grid(nt, nz);
        let m = sc.m;
        let n_unk = nt * m;
        let stride = m + 1;

        let c_eff = self.c_eff();
        let mu = self.mu_eff();
        let mut b_scale = 0.0f64;
        let mut any_pos_rhs = false;
        for i in 0..nt {
            let s = sc.sin_t[i];
            let c = sc.cos_t[i];
            sc.h[i] = c_eff - e[0] * c - e[1] * s;
            let dhdt_theta = e[0] * s - e[1] * c;
            let dhdt = -v[0] * c - v[1] * s;
            let r_i = 6.0 * mu * omega * dhdt_theta + 12.0 * mu * dhdt;
            sc.rhs[i] = r_i;
            b_scale = b_scale.max(r_i.abs());
            if r_i < 0.0 {
                any_pos_rhs = true;
            }
        }

        // Trivial zero-pressure state (e.g., centered stationary journal at t = 0)
        if !any_pos_rhs || b_scale == 0.0 {
            sc.p_phys.fill(0.0);
            if update_warm {
                sc.warm_active.resize(n_unk, false);
                sc.warm_active.fill(false);
            }
            return ([0.0; 2], None, false);
        }

        for i in 0..nt {
            let ip = if i + 1 < nt { i + 1 } else { 0 };
            let im = if i > 0 { i - 1 } else { nt - 1 };
            let hp = 0.5 * (sc.h[i] + sc.h[ip]);
            let hm = 0.5 * (sc.h[i] + sc.h[im]);
            let ap_i = hp * hp * hp * inv_rd2;
            let am_i = hm * hm * hm * inv_rd2;
            let az_i = sc.h[i] * sc.h[i] * sc.h[i] * inv_dz2;
            sc.ap[i] = ap_i;
            sc.am[i] = am_i;
            sc.az[i] = az_i;
            sc.dg[i] = ap_i + am_i + 2.0 * az_i;
        }

        // Initialize active (pressurized) set from warm cache or positive RHS (-rhs > 0)
        let warm_ok = sc.warm_active.len() == n_unk && sc.warm_active.iter().any(|&a| a);
        if warm_ok {
            sc.active.copy_from_slice(&sc.warm_active);
        } else {
            for i in 0..nt {
                let on = sc.rhs[i] < 0.0;
                for jl in 0..m {
                    sc.active[i * m + jl] = on;
                }
            }
        }

        let tol_lam = 1e-13 * b_scale;
        let mut shift = 0usize;
        let mut n_wrap = 0usize;

        for iter in 0..64 {
            // Pick a completely cavitated theta-column for the cut so periodic wrap vanishes (r = 0)
            shift = 0;
            for i_cut in 0..nt {
                let base = i_cut * m;
                if (0..m).all(|jl| !sc.active[base + jl]) {
                    shift = if i_cut + 1 < nt { i_cut + 1 } else { 0 };
                    break;
                }
            }

            // Detect any active periodic wrap edges between shifted column 0 and shifted column nt - 1
            sc.wrap_u.clear();
            sc.wrap_v.clear();
            sc.wrap_w.clear();
            sc.has_wrap_j.fill(false);
            let i_first = shift;
            let i_last = if shift > 0 { shift - 1 } else { nt - 1 };
            let w_cut = sc.am[i_first]; // equals sc.ap[i_last]
            for jl in 0..m {
                if sc.active[i_first * m + jl] && sc.active[i_last * m + jl] {
                    sc.has_wrap_j[jl] = true;
                    sc.wrap_u.push(jl);
                    sc.wrap_v.push((nt - 1) * m + jl);
                    sc.wrap_w.push(sc.s_row[jl] * w_cut);
                }
            }
            n_wrap = sc.wrap_u.len();

            // Assemble banded SPD matrix B (active rows/cols, with wrap edges moved to Woodbury)
            sc.band.fill(0.0);
            for si in 0..nt {
                let i = (shift + si) % nt;
                let i_next = if i + 1 < nt { i + 1 } else { 0 };
                let p_base = i * m;
                let pn_base = i_next * m;
                let s_base = si * m;
                for jl in 0..m {
                    let col = s_base + jl;
                    let c_off = col * stride;
                    if !sc.active[p_base + jl] {
                        sc.band[c_off] = 1.0;
                        sc.sol_s[col] = 0.0;
                        continue;
                    }
                    let sr = sc.s_row[jl];
                    let mut diag = if nz_even {
                        sr * sc.dg[i]
                    } else if jl + 1 == m {
                        sc.dg[i] - sc.az[i]
                    } else {
                        sc.dg[i]
                    };
                    if (si == 0 || si + 1 == nt) && sc.has_wrap_j[jl] {
                        diag -= sr * w_cut;
                    }
                    sc.band[c_off] = diag;
                    if jl + 1 < m && sc.active[p_base + jl + 1] {
                        sc.band[c_off + 1] = -sc.az[i];
                    }
                    if si + 1 < nt && sc.active[pn_base + jl] {
                        sc.band[c_off + m] = -sr * sc.ap[i];
                    }
                    sc.sol_s[col] = -sr * sc.rhs[i];
                }
            }

            banded_ldlt_factor(&mut sc.band, n_unk, m);

            if n_wrap > 0 {
                // Woodbury exact periodic correction: A = B + C diag(w) C^T, C_k = e_{u_k} - e_{v_k}
                for k in 0..n_wrap {
                    let z_slice = &mut sc.wrap_z[k * n_unk..(k + 1) * n_unk];
                    z_slice.fill(0.0);
                    z_slice[sc.wrap_u[k]] = 1.0;
                    z_slice[sc.wrap_v[k]] = -1.0;
                    banded_ldlt_solve(&sc.band, n_unk, m, z_slice);
                }
                for a in 0..n_wrap {
                    let ua = sc.wrap_u[a];
                    let va = sc.wrap_v[a];
                    for b in 0..=a {
                        let zb = &sc.wrap_z[b * n_unk..(b + 1) * n_unk];
                        let val = zb[ua] - zb[va] + if a == b { 1.0 / sc.wrap_w[a] } else { 0.0 };
                        sc.cap_s[a * n_wrap + b] = val;
                        sc.cap_s[b * n_wrap + a] = val;
                    }
                }
                dense_ldlt_factor(&mut sc.cap_s, n_wrap);
            }

            // Solve A p = b in shifted coordinates
            banded_ldlt_solve(&sc.band, n_unk, m, &mut sc.sol_s);
            if n_wrap > 0 {
                for a in 0..n_wrap {
                    sc.cap_g[a] = sc.sol_s[sc.wrap_u[a]] - sc.sol_s[sc.wrap_v[a]];
                }
                dense_ldlt_solve(&sc.cap_s, n_wrap, &mut sc.cap_g[..n_wrap]);
                for a in 0..n_wrap {
                    let ga = sc.cap_g[a];
                    let za = &sc.wrap_z[a * n_unk..(a + 1) * n_unk];
                    for idx in 0..n_unk {
                        sc.sol_s[idx] -= ga * za[idx];
                    }
                }
            }

            // Scatter shifted solution to physical indexing
            for si in 0..nt {
                let i = (shift + si) % nt;
                let s_base = si * m;
                let p_base = i * m;
                for jl in 0..m {
                    sc.p_phys[p_base + jl] = if sc.active[p_base + jl] { sc.sol_s[s_base + jl] } else { 0.0 };
                }
            }

            // Update PDAS active set using primal positivity and dual residual lambda = L p - b
            let mut changed = false;
            for i in 0..nt {
                let ip = if i + 1 < nt { i + 1 } else { 0 };
                let im = if i > 0 { i - 1 } else { nt - 1 };
                let p_base = i * m;
                let pip = ip * m;
                let pim = im * m;
                for jl in 0..m {
                    let k = p_base + jl;
                    if sc.active[k] {
                        if sc.p_phys[k] <= 0.0 {
                            sc.active[k] = false;
                            changed = true;
                        }
                    } else {
                        let p_dn = if jl > 0 { sc.p_phys[k - 1] } else { 0.0 };
                        let p_up = if jl + 1 < m { sc.p_phys[k + 1] } else { 0.0 };
                        let sr = sc.s_row[jl];
                        let lp = -sr * (sc.ap[i] * sc.p_phys[pip + jl] + sc.am[i] * sc.p_phys[pim + jl])
                            - sc.az[i] * (p_dn + p_up);
                        let lam = lp + sr * sc.rhs[i];
                        if lam < -tol_lam {
                            sc.active[k] = true;
                            changed = true;
                        }
                    }
                }
            }

            if !changed || iter == 63 {
                if changed {
                    for p in &mut sc.p_phys {
                        if *p < 0.0 {
                            *p = 0.0;
                        }
                    }
                }
                break;
            }
        }

        if update_warm {
            sc.warm_active.resize(n_unk, false);
            sc.warm_active.copy_from_slice(&sc.active);
        }

        // Integrate film force F = -R dt dz sum_i (cos_i, sin_i) sum_jl w_z[jl] p[i, jl]
        let (mut fx, mut fy) = (0.0, 0.0);
        let mut pmax = 0.0f64;
        for i in 0..nt {
            let p_base = i * m;
            let mut pz = 0.0;
            for jl in 0..m {
                let pv = sc.p_phys[p_base + jl];
                pmax = pmax.max(pv);
                pz += sc.w_z[jl] * pv;
            }
            fx += pz * sc.cos_t[i];
            fy += pz * sc.sin_t[i];
        }
        let scale_f = self.r * dt * dz;
        let force = [-scale_f * fx, -scale_f * fy];

        if !want_jac || pmax <= 0.0 {
            return (force, None, pmax > 0.0);
        }

        // Exact 4-DOF active-set tangent via 4 back-substitutions reusing the converged LDLT + Woodbury factor!
        let solve_and_integrate = |sc: &mut FiniteScratch| -> [f64; 2] {
            banded_ldlt_solve(&sc.band, n_unk, m, &mut sc.sol_s);
            if n_wrap > 0 {
                for a in 0..n_wrap {
                    sc.cap_g[a] = sc.sol_s[sc.wrap_u[a]] - sc.sol_s[sc.wrap_v[a]];
                }
                dense_ldlt_solve(&sc.cap_s, n_wrap, &mut sc.cap_g[..n_wrap]);
                for a in 0..n_wrap {
                    let ga = sc.cap_g[a];
                    let za = &sc.wrap_z[a * n_unk..(a + 1) * n_unk];
                    for idx in 0..n_unk {
                        sc.sol_s[idx] -= ga * za[idx];
                    }
                }
            }
            let (mut gx, mut gy) = (0.0, 0.0);
            for si in 0..nt {
                let i = (shift + si) % nt;
                let s_base = si * m;
                let p_base = i * m;
                let mut pz = 0.0;
                for jl in 0..m {
                    if sc.active[p_base + jl] {
                        pz += sc.w_z[jl] * sc.sol_s[s_base + jl];
                    }
                }
                gx += pz * sc.cos_t[i];
                gy += pz * sc.sin_t[i];
            }
            // -dF/dxi = +R dt dz sum (cos, sin) sum w_z dp/dxi
            [scale_f * gx, scale_f * gy]
        };

        // Velocity tangents: C_ij = -dF_i/dv_j (L is independent of v)
        let mut c_mat = [[0.0f64; 2]; 2];
        for axis in 0..2 {
            for si in 0..nt {
                let i = (shift + si) % nt;
                let trig = if axis == 0 { sc.cos_t[i] } else { sc.sin_t[i] };
                let db = 12.0 * self.mu_eff() * trig;
                let s_base = si * m;
                let p_base = i * m;
                for jl in 0..m {
                    sc.sol_s[s_base + jl] = if sc.active[p_base + jl] { sc.s_row[jl] * db } else { 0.0 };
                }
            }
            let col = solve_and_integrate(sc);
            c_mat[0][axis] = col[0];
            c_mat[1][axis] = col[1];
        }

        // Position tangents: K_ij = -dF_i/de_j (both b and L(h) depend on e)
        let mut k_mat = [[0.0f64; 2]; 2];
        for axis in 0..2 {
            // dh/de_x = -cos, dh/de_y = -sin
            for i in 0..nt {
                let ip = if i + 1 < nt { i + 1 } else { 0 };
                let dh_i = if axis == 0 { -sc.cos_t[i] } else { -sc.sin_t[i] };
                let dh_ip = if axis == 0 { -sc.cos_t[ip] } else { -sc.sin_t[ip] };
                let hp = 0.5 * (sc.h[i] + sc.h[ip]);
                sc.dap[i] = 3.0 * hp * hp * (0.5 * (dh_i + dh_ip)) * inv_rd2;
                sc.daz[i] = 3.0 * sc.h[i] * sc.h[i] * dh_i * inv_dz2;
            }
            for si in 0..nt {
                let i = (shift + si) % nt;
                let ip = if i + 1 < nt { i + 1 } else { 0 };
                let im = if i > 0 { i - 1 } else { nt - 1 };
                let mu = self.mu_eff();
                let db_i = if axis == 0 { -6.0 * mu * omega * sc.sin_t[i] } else { 6.0 * mu * omega * sc.cos_t[i] };
                let dap_i = sc.dap[i];
                let dam_i = sc.dap[im];
                let daz_i = sc.daz[i];
                let s_base = si * m;
                let p_base = i * m;
                let pip = ip * m;
                let pim = im * m;
                for jl in 0..m {
                    let k = p_base + jl;
                    if !sc.active[k] {
                        sc.sol_s[s_base + jl] = 0.0;
                        continue;
                    }
                    let pk = sc.p_phys[k];
                    let sr = sc.s_row[jl];
                    let dlp_theta = sr * (dap_i * (pk - sc.p_phys[pip + jl]) + dam_i * (pk - sc.p_phys[pim + jl]));
                    let p_dn = if jl > 0 { sc.p_phys[k - 1] } else { 0.0 };
                    let mut dlp_z = pk - p_dn;
                    if jl + 1 < m {
                        dlp_z += pk - sc.p_phys[k + 1];
                    }
                    sc.sol_s[s_base + jl] = sr * db_i - (dlp_theta + daz_i * dlp_z);
                }
            }
            let col = solve_and_integrate(sc);
            k_mat[0][axis] = col[0];
            k_mat[1][axis] = col[1];
        }

        (force, Some((k_mat, c_mat)), true)
    }

    /// Finite-length film force on the journal [N] (|e| < c).
    pub fn finite_force(&self, e: [f64; 2], v: [f64; 2], omega: f64, n_theta: usize, n_z: usize) -> [f64; 2] {
        self.finite_solve_pdas(e, v, omega, n_theta, n_z, false, true).0
    }

    /// Film force on the journal with the eccentricity limited to `EPS_MAX` c [N].
    pub fn film_force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        self.film_force_ex(e, v, omega, true)
    }

    fn film_force_ex(&self, e: [f64; 2], v: [f64; 2], omega: f64, update_warm: bool) -> [f64; 2] {
        let c_eff = self.c_eff();
        let en = e[0].hypot(e[1]);
        let e = if en > EPS_MAX * c_eff { [e[0] * EPS_MAX * c_eff / en, e[1] * EPS_MAX * c_eff / en] } else { e };
        match self.film {
            Film::Short => self.short_force(e, v, omega),
            Film::Finite { n_theta, n_z } => self.finite_solve_pdas(e, v, omega, n_theta, n_z, false, update_warm).0,
        }
    }

    /// Film force plus the contact penalty beyond the clearance [N].
    pub fn force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        self.force_ex(e, v, omega, true)
    }

    fn force_ex(&self, e: [f64; 2], v: [f64; 2], omega: f64, update_warm: bool) -> [f64; 2] {
        let c_eff = self.c_eff();
        let mut f = self.film_force_ex(e, v, omega, update_warm);
        let en = e[0].hypot(e[1]);
        if en > c_eff && self.k_contact > 0.0 {
            let pen = self.k_contact * (en - c_eff);
            f[0] -= pen * e[0] / en;
            f[1] -= pen * e[1] / en;
        }
        f
    }

    /// Viscous friction torque magnitude on the journal [N m] for the film force `w` [N] and the
    /// attitude angle `phi` [rad].
    pub fn friction_torque(&self, eps: f64, omega: f64, w: f64, phi: f64) -> f64 {
        let c_eff = self.c_eff();
        let eps = eps.min(EPS_MAX);
        2.0 * PI * self.mu_eff() * omega.abs() * self.r.powi(3) * self.l / (c_eff * (1.0 - eps * eps).sqrt())
            + 0.5 * eps * c_eff * w * phi.sin().abs()
    }

    /// Stiffness $K_{ij} = -\partial F_i/\partial x_j$ [N/m] and damping $C_{ij} = -\partial F_i/\partial \dot x_j$
    /// [N s/m] at the static position `e` (analytic active-set tangent for finite-length and short
    /// bearings; does not disturb warm-start state).
    pub fn coefficients(&self, e: [f64; 2], omega: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        let c_eff = self.c_eff();
        let en = e[0].hypot(e[1]);
        let ec = if en > EPS_MAX * c_eff { [e[0] * EPS_MAX * c_eff / en, e[1] * EPS_MAX * c_eff / en] } else { e };
        match self.film {
            Film::Short => {
                let (_, k, cc) = self.short_force_and_jac(ec, [0.0; 2], omega);
                (k, cc)
            }
            Film::Finite { n_theta, n_z } => {
                if let (_, Some((k, cc)), _) = self.finite_solve_pdas(ec, [0.0; 2], omega, n_theta, n_z, true, false) {
                    return (k, cc);
                }
                let h = 1e-5 * c_eff;
                let hv = 1e-5 * c_eff * omega.abs().max(1.0);
                let (mut k, mut cc) = ([[0.0f64; 2]; 2], [[0.0f64; 2]; 2]);
                for j in 0..2 {
                    let (mut ep, mut em) = (e, e);
                    ep[j] += h;
                    em[j] -= h;
                    let (fp, fm) = (
                        self.film_force_ex(ep, [0.0; 2], omega, false),
                        self.film_force_ex(em, [0.0; 2], omega, false),
                    );
                    let mut vp = [0.0f64; 2];
                    vp[j] = hv;
                    let vm = [-vp[0], -vp[1]];
                    let (gp, gm) = (self.film_force_ex(e, vp, omega, false), self.film_force_ex(e, vm, omega, false));
                    for i in 0..2 {
                        k[i][j] = -(fp[i] - fm[i]) / (2.0 * h);
                        cc[i][j] = -(gp[i] - gm[i]) / (2.0 * hv);
                    }
                }
                (k, cc)
            }
        }
    }
}

/// Names and units of the diagnostic channels of [`JournalBearing`] as a [`BodyLaw`].
pub const CHANNELS: &[(&str, &str)] = &[
    ("radial force Fr", "N"),
    ("force x (bearing frame)", "N"),
    ("force y (bearing frame)", "N"),
    ("eccentricity ratio", "-"),
    ("attitude angle", "deg"),
    ("min film thickness", "m"),
    ("Sommerfeld number", "-"),
    ("friction torque", "N·m"),
    ("power loss", "W"),
    ("speed (rpm)", "rpm"),
];

impl BodyLaw for JournalBearing {
    fn wrench(&self, s: &RelState) -> [f64; 6] {
        let e = [s.pos[0], s.pos[1]];
        let omega = s.angvel[2];
        let f = self.force(e, [s.vel[0], s.vel[1]], omega);
        let mut w = [f[0], f[1], -self.k_axial * s.pos[2], -self.k_tilt * s.rot[0], -self.k_tilt * s.rot[1], 0.0];
        if self.friction && omega != 0.0 {
            let fm = f[0].hypot(f[1]);
            let en = e[0].hypot(e[1]);
            let c_eff = self.c_eff();
            let en_floor = (1e-10 * c_eff).max(1e-14);
            let phi = if fm > 1e-9 && en > en_floor { attitude(e, f) } else { 0.0 };
            w[5] = -omega.signum() * self.friction_torque(en / c_eff, omega, fm, phi);
        }
        w
    }

    fn channels(&self) -> Vec<(&'static str, &'static str)> {
        CHANNELS.to_vec()
    }

    fn diagnostics(&self, s: &RelState, out: &mut [f64]) {
        let c_eff = self.c_eff();
        let e = [s.pos[0], s.pos[1]];
        let omega = s.angvel[2];
        let f = self.force_ex(e, [s.vel[0], s.vel[1]], omega, false);
        let fm = f[0].hypot(f[1]);
        let en = e[0].hypot(e[1]);
        let eps = en / c_eff;
        // S = μ N L D / W (R/c)², N in rev/s
        let n = omega.abs() / (2.0 * PI);
        let f_ref = self.mu_eff() * n * self.l * 2.0 * self.r * (self.r / c_eff).powi(2);
        let en_floor = (1e-10 * c_eff).max(1e-14);
        let fm_floor = (1e-9 * f_ref).max(1e-9);
        let phi = if fm > fm_floor && en > en_floor { attitude(e, f) } else { 0.0 };
        let som = if fm > fm_floor { f_ref / fm } else { 0.0 };
        let t = if omega != 0.0 { self.friction_torque(eps, omega, fm, phi) } else { 0.0 };
        let vals = [
            fm,
            f[0],
            f[1],
            eps,
            phi.to_degrees(),
            (c_eff - en).max(0.0),
            som,
            t,
            t * omega.abs(),
            omega * 60.0 / (2.0 * PI),
        ];
        for (o, v) in out.iter_mut().zip(vals.iter()) {
            *o = *v;
        }
    }

    fn wrench_and_jacobian(&self, s: &RelState) -> Option<([f64; 6], [[f64; 6]; 6], [[f64; 6]; 6])> {
        let c_eff = self.c_eff();
        let e = [s.pos[0], s.pos[1]];
        let v = [s.vel[0], s.vel[1]];
        let omega = s.angvel[2];
        let en = e[0].hypot(e[1]);
        let emax = EPS_MAX * c_eff;
        let clamped = en > emax;
        let ec = if clamped { [e[0] * emax / en, e[1] * emax / en] } else { e };

        let (mut f, mut k2, c2) = match self.film {
            Film::Short => self.short_force_and_jac(ec, v, omega),
            Film::Finite { n_theta, n_z } => {
                let (ff, kc_opt, has_p) = self.finite_solve_pdas(ec, v, omega, n_theta, n_z, true, true);
                if !has_p {
                    // Exact centered zero-pressure state: fall back to FD for this single step
                    return None;
                }
                let (kk, cc) = kc_opt?;
                (ff, kk, cc)
            }
        };

        // Chain rule when eccentricity is clamped to EPS_MAX * c: de_c / de = (emax/en) (I - e e^T / en^2)
        if clamped {
            let inv_en = 1.0 / en;
            let ex = e[0] * inv_en;
            let ey = e[1] * inv_en;
            let sc = emax * inv_en;
            let j00 = sc * (1.0 - ex * ex);
            let j01 = -sc * ex * ey;
            let j11 = sc * (1.0 - ey * ey);
            k2 = [
                [k2[0][0] * j00 + k2[0][1] * j01, k2[0][0] * j01 + k2[0][1] * j11],
                [k2[1][0] * j00 + k2[1][1] * j01, k2[1][0] * j01 + k2[1][1] * j11],
            ];
        }

        // Contact penalty beyond radial clearance c
        if en > c_eff && self.k_contact > 0.0 {
            let inv_en = 1.0 / en;
            let ex = e[0] * inv_en;
            let ey = e[1] * inv_en;
            let pen = self.k_contact * (en - c_eff);
            f[0] -= pen * ex;
            f[1] -= pen * ey;
            let c_over_en = c_eff * inv_en;
            let kt = self.k_contact * (1.0 - c_over_en);
            let kr = self.k_contact * c_over_en;
            k2[0][0] += kt + kr * ex * ex;
            k2[0][1] += kr * ex * ey;
            k2[1][0] += kr * ex * ey;
            k2[1][1] += kt + kr * ey * ey;
        }

        let mut w = [f[0], f[1], -self.k_axial * s.pos[2], -self.k_tilt * s.rot[0], -self.k_tilt * s.rot[1], 0.0];
        let mut k6 = [[0.0f64; 6]; 6];
        let mut c6 = [[0.0f64; 6]; 6];

        k6[0][0] = k2[0][0];
        k6[0][1] = k2[0][1];
        k6[1][0] = k2[1][0];
        k6[1][1] = k2[1][1];
        k6[2][2] = self.k_axial;
        k6[3][3] = self.k_tilt;
        k6[4][4] = self.k_tilt;

        c6[0][0] = c2[0][0];
        c6[0][1] = c2[0][1];
        c6[1][0] = c2[1][0];
        c6[1][1] = c2[1][1];
        // Exact spin sensitivity via half-frequency whirl identity: d(rhs)/d(omega) = 0.5*(e_y d/dv_x - e_x d/dv_y)
        c6[0][5] = 0.5 * (ec[1] * c2[0][0] - ec[0] * c2[0][1]);
        c6[1][5] = 0.5 * (ec[1] * c2[1][0] - ec[0] * c2[1][1]);

        if self.friction && omega != 0.0 {
            let fm = f[0].hypot(f[1]);
            let en_floor = (1e-10 * c_eff).max(1e-14);
            let phi = if fm > 1e-9 && en > en_floor { attitude(e, f) } else { 0.0 };
            let eps = (en / c_eff).min(EPS_MAX);
            let sgn_w = omega.signum();
            w[5] = -sgn_w * self.friction_torque(eps, omega, fm, phi);
            // Petroff viscous spin damping + pressure-moment spin sensitivity
            let pet_c = 2.0 * PI * self.mu_eff() * self.r.powi(3) * self.l / (c_eff * (1.0 - eps * eps).sqrt());
            let mut c55 = pet_c;
            if fm > 1e-9 && en > en_floor {
                let cross_ef = e[0] * f[1] - e[1] * f[0];
                if cross_ef != 0.0 {
                    let sgn_c = cross_ef.signum();
                    let dcross_dw = -e[0] * c6[1][5] + e[1] * c6[0][5];
                    c55 += 0.5 * (eps * c_eff / en) * sgn_w * sgn_c * dcross_dw;
                }
            }
            c6[5][5] = c55;
        }

        Some((w, k6, c6))
    }
}

/// Angle between the load line (the external load on the journal, opposite to the film force `f`)
/// and the line of centres `e` [rad].
fn attitude(e: [f64; 2], f: [f64; 2]) -> f64 {
    let (lx, ly) = (-f[0], -f[1]);
    (e[0] * ly - e[1] * lx).abs().atan2(e[0] * lx + e[1] * ly)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 50 mm journal, 12.5 mm long (L/D = 0.25), 50 µm radial clearance, μ = 0.01 Pa s, 300 rad/s
    const R: f64 = 0.025;
    const L: f64 = 0.0125;
    const C: f64 = 50e-6;
    const MU: f64 = 0.01;
    const W: f64 = 300.0;

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let g = gauss_legendre(48);
        let s: f64 = g.iter().map(|(_, w)| w).sum();
        assert!((s - 2.0).abs() < 1e-13);
        let x8: f64 = g.iter().map(|(x, w)| w * x.powi(8)).sum();
        assert!((x8 - 2.0 / 9.0).abs() < 1e-13);
    }

    #[test]
    fn short_bearing_matches_ocvirk() {
        let b = JournalBearing::new(R, L, C, MU, Film::Short);
        let eps = 0.5;
        let f = b.short_force([eps * C, 0.0], [0.0; 2], W);
        let (wr, wt) = ocvirk_load(MU, W, R, L, C, eps);
        // radial component pushes back toward the centre, the tangential one leads in the direction of rotation
        assert!((f[0] + wr).abs() < 1e-10 * wr, "{} vs {}", f[0], -wr);
        assert!((f[1] - wt).abs() < 1e-10 * wt, "{} vs {wt}", f[1]);
        let w_total = MU * W * R * L.powi(3) / (4.0 * C * C) * eps / (1.0 - eps * eps).powi(2)
            * (PI * PI * (1.0 - eps * eps) + 16.0 * eps * eps).sqrt();
        assert!((f[0].hypot(f[1]) / w_total - 1.0).abs() < 1e-10);
        assert!((attitude([eps * C, 0.0], f) - ocvirk_attitude(eps)).abs() < 1e-10);
        assert!((ocvirk_attitude(0.5).to_degrees() - 53.680).abs() < 1e-3);
        // Sommerfeld number of the computed load and its inversion
        let s = MU * (W / (2.0 * PI)) * L * 2.0 * R / w_total * (R / C).powi(2);
        assert!((s / sommerfeld_short(eps, L / (2.0 * R)) - 1.0).abs() < 1e-10);
        for e in [0.1, 0.5, 0.8, 0.95] {
            assert!((eccentricity_from_sommerfeld(sommerfeld_short(e, 0.5), 0.5) - e).abs() < 1e-9);
        }
    }

    #[test]
    fn short_bearing_whirl_and_coefficients() {
        let b = JournalBearing::new(R, L, C, MU, Film::Short);
        let e = 0.5 * C;
        // a tangential velocity v_t acts like the spin ω - 2 v_t / e: no load at the half-frequency whirl
        let vt = 0.3 * W * e;
        let f1 = b.short_force([e, 0.0], [0.0, vt], W);
        let f2 = b.short_force([e, 0.0], [0.0, 0.0], W - 2.0 * vt / e);
        assert!((f1[0] - f2[0]).abs() < 1e-10 * f2[0].abs() && (f1[1] - f2[1]).abs() < 1e-10 * f2[1].abs());
        let fw = b.short_force([e, 0.0], [0.0, 0.5 * W * e], W);
        assert!(fw[0].abs() < 1e-12 && fw[1].abs() < 1e-12, "{fw:?}");
        // stiffness against the derivatives of the closed form: K_xx = -dF_r/de, K_yx = -dF_t/de,
        // K_xy = F_t/e, K_yy = -F_r/e (rotation of the force with the line of centres)
        let (k, c) = b.coefficients([e, 0.0], W);
        let fr = |eps: f64| -ocvirk_load(MU, W, R, L, C, eps).0;
        let ft = |eps: f64| ocvirk_load(MU, W, R, L, C, eps).1;
        let d = 1e-6;
        let kxx = -(fr(0.5 + d) - fr(0.5 - d)) / (2.0 * d * C);
        let kyx = -(ft(0.5 + d) - ft(0.5 - d)) / (2.0 * d * C);
        let (kxy, kyy) = (ft(0.5) / e, -fr(0.5) / e);
        for (got, exp) in [(k[0][0], kxx), (k[1][0], kyx), (k[0][1], kxy), (k[1][1], kyy)] {
            assert!((got / exp - 1.0).abs() < 1e-5, "{got} vs {exp}");
        }
        // the short-bearing damping matrix is symmetric and positive definite
        assert!((c[0][1] - c[1][0]).abs() < 1e-5 * c[0][0]);
        assert!(c[0][0] > 0.0 && c[1][1] > 0.0 && c[0][0] * c[1][1] > c[0][1] * c[1][0]);
    }

    #[test]
    fn static_equilibrium_and_linearization_match_ocvirk_closed_form() {
        let b = JournalBearing::new(R, L, C, MU, Film::Short);
        for w in [50.0f64, 200.0, 1000.0] {
            // load on the journal straight down (gravity), spin +z
            let load = [0.0, -w];
            let lin = b.linearize(load, W).expect("equilibrium");
            let f = b.film_force(lin.e, [0.0; 2], W);
            assert!((f[0] + load[0]).hypot(f[1] + load[1]) < 1e-8 * w, "{f:?}");
            // eccentricity and attitude of Ocvirk's closed form at the same Sommerfeld number
            let eps = eccentricity_from_sommerfeld(lin.sommerfeld, L / (2.0 * R));
            assert!((lin.eps - eps).abs() < 1e-7, "{} vs {eps}", lin.eps);
            assert!((lin.attitude - ocvirk_attitude(eps)).abs() < 1e-6);
            // coefficients in the load frame (x' along the load, y' = z × x') against the closed form
            let (xh, yh) = ([0.0, -1.0], [1.0, 0.0]);
            let rot = |m: [[f64; 2]; 2], a: [f64; 2], c: [f64; 2]| -> f64 {
                a[0] * (m[0][0] * c[0] + m[0][1] * c[1]) + a[1] * (m[1][0] * c[0] + m[1][1] * c[1])
            };
            let (kd, bd) = ocvirk_coefficients(lin.eps);
            for (i, a) in [xh, yh].iter().enumerate() {
                for (j, c) in [xh, yh].iter().enumerate() {
                    let k = rot(lin.k, *a, *c) * C / w;
                    let d = rot(lin.c, *a, *c) * C * W / w;
                    assert!((k - kd[i][j]).abs() < 1e-6 * kd[i][j].abs().max(1.0), "K[{i}][{j}] {k} vs {}", kd[i][j]);
                    assert!((d - bd[i][j]).abs() < 1e-6 * bd[i][j].abs().max(1.0), "C[{i}][{j}] {d} vs {}", bd[i][j]);
                }
            }
        }
        // prototype reference values at W = 50 N (ε = 0.5257)
        let (k, c) = ocvirk_coefficients(0.525_7);
        assert!((k[0][0] - 3.1452).abs() < 2e-3 && (k[0][1] - 3.9976).abs() < 2e-3);
        assert!((k[1][0] + 0.7052).abs() < 2e-3 && (k[1][1] - 2.1803).abs() < 2e-3);
        assert!((c[0][0] - 6.5863).abs() < 2e-3 && (c[0][1] - 2.2181).abs() < 2e-3 && (c[1][1] - 2.8193).abs() < 2e-3);
        assert!(b.static_equilibrium([0.0, -10.0], 0.0).is_err());
    }

    #[test]
    fn finite_length_tends_to_short_bearing() {
        // L/D = 0.1: the finite-difference Reynolds solution approaches the short bearing from below
        // (0.987 on the 72 × 16 grid, 0.989 on 144 × 32); at L/D = 0.25 it is 0.943
        let eps = 0.5;
        for (ld, lo, hi) in [(0.1f64, 0.975f64, 0.995f64), (0.25, 0.93, 0.955)] {
            let l = ld * 2.0 * R;
            let b = JournalBearing::new(R, l, C, MU, Film::Finite { n_theta: 72, n_z: 16 });
            let s = JournalBearing::new(R, l, C, MU, Film::Short);
            let ff = b.film_force([eps * C, 0.0], [0.0; 2], W);
            let fs = s.film_force([eps * C, 0.0], [0.0; 2], W);
            let ratio = ff[0].hypot(ff[1]) / fs[0].hypot(fs[1]);
            assert!(ratio > lo && ratio < hi, "L/D = {ld}: finite / short = {ratio}");
            // warm start: the second solve gives the same force
            let ff2 = b.film_force([eps * C, 0.0], [0.0; 2], W);
            assert!((ff2[0] - ff[0]).abs() < 1e-6 * ff[0].abs());
        }
    }

    #[test]
    fn law_wrench_contact_and_friction() {
        let mut b = JournalBearing::new(R, L, C, MU, Film::Short);
        b.k_contact = 1e9;
        b.k_axial = 1e6;
        b.friction = true;
        let s = RelState { pos: [0.5 * C, 0.0, 1e-5], angvel: [0.0, 0.0, W], ..Default::default() };
        let w = b.wrench(&s);
        assert!(w[0] < 0.0 && w[1] > 0.0);
        assert!((w[2] + 10.0).abs() < 1e-9);
        // friction opposes the spin; Petroff torque 2π μ ω R³ L / c at ε → 0 is the lower bound
        let petroff = 2.0 * PI * MU * W * R.powi(3) * L / C;
        assert!(w[5] < -petroff);
        // beyond the clearance the contact spring adds k (|e| - c)
        let wc = b.wrench(&RelState { pos: [1.1 * C, 0.0, 0.0], ..Default::default() });
        assert!((wc[0] + 1e9 * 0.1 * C).abs() < 1e-6, "{}", wc[0]);
        let mut d = vec![0.0f64; CHANNELS.len()];
        b.diagnostics(&s, &mut d);
        assert!((d[3] - 0.5).abs() < 1e-12 && (d[4] - ocvirk_attitude(0.5).to_degrees()).abs() < 1e-8);
        assert!((d[6] - sommerfeld_short(0.5, L / (2.0 * R))).abs() < 1e-9 * d[6]);
    }
}
