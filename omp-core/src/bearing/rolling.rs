//! Quasi-static rolling-element bearing with Hertzian contacts summed over the rolling elements
//! (5 degrees of freedom: radial x, y, axial z and the tilts about x and y of the inner ring
//! relative to the outer ring).
//!
//! # Model
//! Rigid rings, massless rolling elements at the angles $\psi_j = \psi_c + 2\pi j / Z$ ($\psi_c$ the
//! cage angle), no centrifugal or gyroscopic element loads (low and moderate speeds), after
//! Jones (1960), Harris & Kotzalas (*Rolling Bearing Analysis*, 5th ed., ch. 7) and
//! Lim & Singh (*J. Sound Vib.* 139 (1990) 179–199):
//!
//! * displacement of element $j$: $\delta_r = x\cos\psi + y\sin\psi - r_L$ (radial clearance
//!   $r_L = P_d/2$), $\delta_z = z + r_i(\gamma_x \sin\psi - \gamma_y \cos\psi)$ with the radius $r_i$ of
//!   the inner-raceway groove curvature centres;
//! * ball: distance of the groove curvature centres $A = \sqrt{(A_0\sin\alpha_0 + \delta_z)^2 +
//!   (A_0\cos\alpha_0 + \delta_r)^2}$, $A_0 = (f_i + f_o - 1)D$, contact deflection $\delta = A - A_0$
//!   and the operating contact angle $\tan\alpha = (A_0\sin\alpha_0 + \delta_z)/(A_0\cos\alpha_0 + \delta_r)$.
//!   Deep groove bearings contact on either groove shoulder (the larger deflection of $\pm\alpha_0$),
//!   angular contact bearings on one side only;
//! * roller (rigid line contact): $\delta = \delta_r \cos\alpha_0 + \delta_z \sin\alpha_0$, $\alpha = \alpha_0$
//!   (cylindrical rollers $\alpha_0 = 0$ carry no axial load; tilt misalignment along the roller is
//!   not resolved);
//! * load $Q = K \delta^n$ for $\delta > 0$ with $n = 3/2$ (point contact) or $10/9$ (line contact), plus
//!   a viscous contact damping $c\,\dot\delta$ while the element is loaded; $K$ combines the inner and
//!   outer contacts in series, $K = (K_i^{-1/n} + K_o^{-1/n})^{-n}$;
//! * point-contact stiffness from Hertz theory with the Hamrock–Brewe (1983) approximations of the
//!   elliptic integrals: $K_{p} = \pi \bar k E' \sqrt{2 \bar{\mathcal E} R / (9 \bar{\mathcal F}^3)}$,
//!   $\bar k = \alpha_r^{2/\pi}$, $\bar{\mathcal E} = 1 + q/\alpha_r$, $\bar{\mathcal F} = \pi/2 + q \ln \alpha_r$,
//!   $q = \pi/2 - 1$, $\alpha_r = R_y/R_x$, $1/R = 1/R_x + 1/R_y$ (exact for circular contacts);
//!   raceway radii $R_x = D(1 \mp \gamma)/2$, $R_y = f D/(2f - 1)$, $\gamma = D\cos\alpha_0/d_m$;
//! * line-contact stiffness after Palmgren, $\delta = 3.84\cdot10^{-5} Q^{0.9}/l^{0.8}$ [mm, N] for steel,
//!   i.e. $K = 8.06\cdot10^{10}\, l^{8/9}$ [N/m^(10/9), l in m] per raceway, scaled with $E'$;
//! * the elements ride with the cage at $\psi_c = \theta (1 - \gamma)/2$ for the spin $\theta$ of the inner
//!   ring relative to the outer ring (varying compliance at the ball-pass frequency $Z f_c$).
//!
//! Force on the inner ring: $\mathbf f_j = -Q_j(\cos\alpha_j\cos\psi_j, \cos\alpha_j\sin\psi_j, \sin\alpha_j)$
//! at the groove centre $(r_i\cos\psi_j, r_i\sin\psi_j, 0)$, summed with its moment. The force law is
//! conservative apart from the damping, so its stiffness matrix is symmetric.
//!
//! Checks: with zero clearance and a radial load the most loaded ball carries
//! $Q_{max} = F_r/(Z J_r(0.5))$, $1/J_r(0.5) = 4.37$ (Sjövall integral; Stribeck's 5 includes
//! clearance); the deflection grows as $F^{2/3}$ (ball) or $F^{0.9}$ (roller).

use super::ehd;
use super::law::{BodyLaw, RelState, wrap_pi};
use std::f64::consts::PI;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Rolling element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    /// point contact, $Q \propto \delta^{3/2}$
    Ball,
    /// line contact, $Q \propto \delta^{10/9}$
    Roller,
}

impl Element {
    /// Load–deflection exponent n of $Q = K\delta^n$.
    pub fn exponent(self) -> f64 {
        match self {
            Element::Ball => 1.5,
            Element::Roller => 10.0 / 9.0,
        }
    }
}

/// Effective (plane strain) modulus $E' = 2/((1-\nu_1^2)/E_1 + (1-\nu_2^2)/E_2)$ [Pa].
pub fn e_eff(e1: f64, nu1: f64, e2: f64, nu2: f64) -> f64 {
    2.0 / ((1.0 - nu1 * nu1) / e1 + (1.0 - nu2 * nu2) / e2)
}

/// Hertzian point contact with the principal radii of relative curvature `rx`, `ry`
/// (Hamrock–Brewe approximations).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointContact {
    /// ellipticity ratio a/b
    pub kappa: f64,
    /// elliptic integral of the second kind (approximation)
    pub ell_e: f64,
    /// elliptic integral of the first kind (approximation)
    pub ell_f: f64,
    /// effective radius $1/R = 1/R_x + 1/R_y$ [m]
    pub r: f64,
    /// effective modulus E' [Pa]
    pub e_eff: f64,
}

impl PointContact {
    pub fn new(rx: f64, ry: f64, e_eff: f64) -> PointContact {
        // the approximations hold for R_y >= R_x; the contact is symmetric in the two directions
        let (rx, ry) = if ry >= rx { (rx, ry) } else { (ry, rx) };
        let ar = ry / rx;
        let q = PI / 2.0 - 1.0;
        PointContact {
            kappa: ar.powf(2.0 / PI),
            ell_e: 1.0 + q / ar,
            ell_f: PI / 2.0 + q * ar.ln(),
            r: 1.0 / (1.0 / rx + 1.0 / ry),
            e_eff,
        }
    }

    /// Stiffness K of $W = K\delta^{3/2}$ [N/m^1.5].
    pub fn stiffness(&self) -> f64 {
        PI * self.kappa * self.e_eff * (2.0 * self.ell_e * self.r / (9.0 * self.ell_f.powi(3))).sqrt()
    }

    /// Approach of the two bodies under the load `w` [m].
    pub fn deflection(&self, w: f64) -> f64 {
        (w.max(0.0) / self.stiffness()).powf(2.0 / 3.0)
    }

    /// Semi-axes (a transverse, b rolling direction) of the contact ellipse [m].
    pub fn semi_axes(&self, w: f64) -> (f64, f64) {
        let w = w.max(0.0);
        let a = (6.0 * self.kappa * self.kappa * self.ell_e * w * self.r / (PI * self.e_eff)).cbrt();
        let b = (6.0 * self.ell_e * w * self.r / (PI * self.kappa * self.e_eff)).cbrt();
        (a, b)
    }

    /// Maximum Hertz pressure $3W/(2\pi a b)$ [Pa].
    pub fn max_pressure(&self, w: f64) -> f64 {
        let (a, b) = self.semi_axes(w);
        if a > 0.0 && b > 0.0 { 3.0 * w / (2.0 * PI * a * b) } else { 0.0 }
    }
}

/// Effective modulus of steel on steel used by Palmgren's line-contact formula (E = 207 GPa, ν = 0.3).
const E_EFF_PALMGREN: f64 = 207e9 / (1.0 - 0.09);

/// Palmgren stiffness of one roller–raceway line contact of effective length `l` [m]:
/// $Q = K \delta^{10/9}$ [N, m], scaled linearly with the effective modulus `e_eff`.
pub fn line_contact_stiffness(l: f64, e_eff: f64) -> f64 {
    8.06e10 * l.powf(8.0 / 9.0) * e_eff / E_EFF_PALMGREN
}

/// Series combination of the inner and outer contact stiffness for the exponent `n`.
pub fn series_stiffness(ki: f64, ko: f64, n: f64) -> f64 {
    (ki.powf(-1.0 / n) + ko.powf(-1.0 / n)).powf(-n)
}

/// Load of one rolling element.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElementLoad {
    /// angular position [rad]
    pub psi: f64,
    /// contact deflection (negative: gap) [m]
    pub delta: f64,
    /// operating contact angle [rad]
    pub alpha: f64,
    /// contact load including damping [N]
    pub q: f64,
}

/// Rolling-element bearing (see the module documentation).
#[derive(Clone, Debug)]
pub struct RollingBearing {
    pub element: Element,
    /// number of rolling elements
    pub z: usize,
    /// ball / roller diameter [m]
    pub d: f64,
    /// pitch diameter [m]
    pub dm: f64,
    /// nominal contact angle [rad]
    pub alpha0: f64,
    /// radial clearance r_L (half the diametral clearance) [m]
    pub clearance: f64,
    /// groove conformities r/D of the inner and outer raceway (balls)
    pub fi: f64,
    pub fo: f64,
    /// effective roller length [m]
    pub length: f64,
    /// effective modulus E' [Pa]
    pub e_eff: f64,
    /// contact stiffness K of $Q = K\delta^n$ (inner and outer contact in series)
    pub k: f64,
    /// contact on both groove shoulders (deep groove ball bearing)
    pub two_sided: bool,
    /// viscous damping of each loaded contact [N s/m]
    pub c_contact: f64,
    /// elements move with the cage (varying compliance); otherwise fixed at $2\pi j/Z$
    pub cage: bool,
    /// lubricant viscosity at ambient pressure for the film thickness / viscous drag [Pa s] (0: none)
    pub eta0: f64,
    /// pressure-viscosity coefficient [1/Pa]
    pub alpha_pv: f64,
    /// load-dependent rolling friction coefficient μ_f [-] (0: frictionless spin)
    pub mu_friction: f64,
    /// Arrhenius viscosity-temperature exponent β [K] in η(T) = η0·exp(β·(1/T − 1/t_ref)) (0 = constant)
    pub visc_beta: f64,
    /// reference temperature for lubricant viscosity [K]
    pub t_ref: f64,
    /// optional live thermal-node temperature [K] (f64 bits) pushed from ThermalNet
    pub temp_k: Option<Arc<AtomicU64>>,
    /// optional live radial wear clearance increment Δr_L ≥ 0 [m] (f64 bits) pushed from life/wear monitor
    pub wear_clearance: Option<Arc<AtomicU64>>,
    /// relative spin at the last committed step (raw rotation-vector component) and unwrapped [rad]
    spin_raw: f64,
    spin: f64,
}

impl RollingBearing {
    /// Ball bearing with the contact stiffness from Hertz theory. `clearance_d` is the diametral
    /// clearance P_d.
    pub fn ball(
        z: usize,
        d: f64,
        dm: f64,
        alpha0: f64,
        clearance_d: f64,
        fi: f64,
        fo: f64,
        e_eff: f64,
        two_sided: bool,
    ) -> RollingBearing {
        let mut b = RollingBearing {
            element: Element::Ball,
            z,
            d,
            dm,
            alpha0,
            clearance: 0.5 * clearance_d.max(0.0),
            fi,
            fo,
            length: 0.0,
            e_eff,
            k: 0.0,
            two_sided,
            c_contact: 0.0,
            cage: false,
            eta0: 0.0,
            alpha_pv: 0.0,
            mu_friction: 0.0,
            visc_beta: 0.0,
            t_ref: 313.15,
            temp_k: None,
            wear_clearance: None,
            spin_raw: 0.0,
            spin: 0.0,
        };
        b.k = b.ball_stiffness();
        b
    }

    /// Cylindrical (`alpha0` = 0) or tapered roller bearing with Palmgren's line-contact stiffness.
    pub fn roller(z: usize, d: f64, dm: f64, length: f64, alpha0: f64, clearance_d: f64, e_eff: f64) -> RollingBearing {
        let n = Element::Roller.exponent();
        let kc = line_contact_stiffness(length, e_eff);
        RollingBearing {
            element: Element::Roller,
            z,
            d,
            dm,
            alpha0,
            clearance: 0.5 * clearance_d.max(0.0),
            fi: 0.5,
            fo: 0.5,
            length,
            e_eff,
            k: series_stiffness(kc, kc, n),
            two_sided: false,
            c_contact: 0.0,
            cage: false,
            eta0: 0.0,
            alpha_pv: 0.0,
            mu_friction: 0.0,
            visc_beta: 0.0,
            t_ref: 313.15,
            temp_k: None,
            wear_clearance: None,
            spin_raw: 0.0,
            spin: 0.0,
        }
    }

    /// Effective radial clearance r_L + Δr_wear [m] including live wear growth.
    #[inline]
    pub fn clearance_eff(&self) -> f64 {
        let dc = self.wear_clearance.as_ref().map(|a| f64::from_bits(a.load(Ordering::Relaxed))).unwrap_or(0.0);
        self.clearance + if dc.is_finite() { dc.max(0.0) } else { 0.0 }
    }

    /// Effective lubricant dynamic viscosity η(T) [Pa·s] at the current coupled thermal temperature.
    #[inline]
    pub fn eta_eff(&self) -> f64 {
        if self.eta0 <= 0.0 || self.visc_beta == 0.0 {
            return self.eta0;
        }
        let Some(tk) = self.temp_k.as_ref() else { return self.eta0 };
        let t = f64::from_bits(tk.load(Ordering::Relaxed)).max(1.0);
        let fac = (self.visc_beta * (1.0 / t - 1.0 / self.t_ref.max(1.0))).exp().clamp(0.01, 100.0);
        self.eta0 * fac
    }

    /// Rolling-element bearing friction torque [N·m] (Palmgren load + lubricant viscous terms;
    /// Harris & Kotzalas, *Essential Concepts of Bearing Technology*, ch. 11).
    /// Returns 0 when `mu_friction == 0` and `eta0 == 0`.
    pub fn friction_torque(&self, fr: f64, fa: f64, omega: f64) -> f64 {
        if omega == 0.0 || (self.mu_friction <= 0.0 && self.eta0 <= 0.0) {
            return 0.0;
        }
        let m_load = self.mu_friction.max(0.0) * (fr + fa) * 0.5 * self.dm;
        let eta = self.eta_eff();
        let m_visc = if eta > 0.0 {
            // Kinematic viscosity ν [mm²/s] ≈ (η / ρ_oil) · 1e6 with ρ_oil ≈ 870 kg/m³, n [rpm] = |ω|·30/π.
            let nu_cst = (eta / 870.0) * 1e6;
            let n_rpm = omega.abs() * 30.0 / PI;
            let f0 = 2.0;
            let dm_mm = self.dm * 1e3;
            let nu_n = nu_cst * n_rpm;
            let m0_nmm = if nu_n >= 2000.0 {
                1e-7 * f0 * nu_n.powf(2.0 / 3.0) * dm_mm.powi(3)
            } else {
                160e-7 * f0 * dm_mm.powi(3) * (nu_n / 2000.0).clamp(0.0, 1.0)
            };
            m0_nmm * 1e-3
        } else {
            0.0
        };
        m_load + m_visc
    }

    /// $\gamma = D\cos\alpha_0/d_m$.
    pub fn gamma(&self) -> f64 {
        self.d * self.alpha0.cos() / self.dm
    }

    /// Distance of the groove curvature centres in the unloaded bearing, $A_0 = (f_i + f_o - 1)D$.
    pub fn a0(&self) -> f64 {
        (self.fi + self.fo - 1.0) * self.d
    }

    /// Radius of the inner groove curvature centres (moment arm of the contact forces) [m].
    pub fn r_inner(&self) -> f64 {
        match self.element {
            Element::Ball => 0.5 * self.dm + (self.fi - 0.5) * self.d * self.alpha0.cos(),
            Element::Roller => 0.5 * self.dm,
        }
    }

    /// Hertz contacts of a ball with the inner and the outer raceway.
    pub fn ball_contacts(&self) -> (PointContact, PointContact) {
        let g = self.gamma();
        let ri = PointContact::new(0.5 * self.d * (1.0 - g), self.fi * self.d / (2.0 * self.fi - 1.0), self.e_eff);
        let ro = PointContact::new(0.5 * self.d * (1.0 + g), self.fo * self.d / (2.0 * self.fo - 1.0), self.e_eff);
        (ri, ro)
    }

    /// Series stiffness of the two Hertz contacts of a ball [N/m^1.5].
    pub fn ball_stiffness(&self) -> f64 {
        let (ci, co) = self.ball_contacts();
        series_stiffness(ci.stiffness(), co.stiffness(), 1.5)
    }

    /// Cage angle for the inner-ring spin `theta` relative to the outer ring (outer ring fixed).
    pub fn cage_angle(&self, theta: f64) -> f64 {
        if self.cage { theta * 0.5 * (1.0 - self.gamma()) } else { 0.0 }
    }

    /// Unwrapped relative spin of the state `s` from the last committed spin.
    fn spin_of(&self, s: &RelState) -> f64 {
        self.spin + wrap_pi(s.rot[2] - self.spin_raw)
    }

    /// Load of the element at `psi` for the displacement `q` = (x, y, z, γx, γy) and its rate `qd`.
    pub fn element(&self, q: &[f64; 5], qd: &[f64; 5], psi: f64) -> ElementLoad {
        let (s, c) = psi.sin_cos();
        let ri = self.r_inner();
        let dr = q[0] * c + q[1] * s - self.clearance_eff();
        let dz = q[2] + ri * (q[3] * s - q[4] * c);
        let vr = qd[0] * c + qd[1] * s;
        let vz = qd[2] + ri * (qd[3] * s - qd[4] * c);
        let n = self.element.exponent();
        let (delta, alpha) = match self.element {
            Element::Ball => {
                let a0 = self.a0();
                let (sa, ca) = self.alpha0.sin_cos();
                let eval = |sa: f64| -> (f64, f64, f64) {
                    let sz = a0 * sa + dz;
                    let cz = a0 * ca + dr;
                    (sz.hypot(cz) - a0, sz.atan2(cz), sz)
                };
                let (d1, a1, sz1) = eval(sa);
                if self.two_sided {
                    let (d2, a2, _) = eval(-sa);
                    if d2 > d1 { (d2, a2) } else { (d1, a1) }
                } else if self.alpha0 > 0.0 && sz1 < 0.0 {
                    // angular contact bearing pushed off its loaded shoulder
                    (-1.0, a1)
                } else {
                    (d1, a1)
                }
            }
            Element::Roller => {
                let (sa, ca) = self.alpha0.sin_cos();
                (dr * ca + dz * sa, self.alpha0)
            }
        };
        let mut qn = 0.0;
        if delta > 0.0 {
            let (sa, ca) = alpha.sin_cos();
            let rate = vr * ca + vz * sa;
            qn = (self.k * delta.powf(n) + self.c_contact * rate).max(0.0);
        }
        ElementLoad { psi, delta, alpha, q: qn }
    }

    /// Element loads and the wrench on the inner ring [Fx, Fy, Fz, Mx, My, Mz] (bearing frame).
    pub fn loads(&self, q: &[f64; 5], qd: &[f64; 5], cage: f64) -> (Vec<ElementLoad>, [f64; 6]) {
        let ri = self.r_inner();
        let mut w = [0.0f64; 6];
        let mut els = Vec::with_capacity(self.z);
        for j in 0..self.z {
            let psi = cage + 2.0 * PI * j as f64 / self.z as f64;
            let e = self.element(q, qd, psi);
            if e.q > 0.0 {
                let (s, c) = psi.sin_cos();
                let (sa, ca) = e.alpha.sin_cos();
                let f = [-e.q * ca * c, -e.q * ca * s, -e.q * sa];
                w[0] += f[0];
                w[1] += f[1];
                w[2] += f[2];
                // moment of f applied at (ri cos psi, ri sin psi, 0)
                w[3] += ri * s * f[2];
                w[4] += -ri * c * f[2];
            }
            els.push(e);
        }
        (els, w)
    }

    /// Wrench on the inner ring for the 5-DOF displacement `q` (no damping), elements at `cage`.
    pub fn wrench5(&self, q: &[f64; 5], cage: f64) -> [f64; 6] {
        self.loads(q, &[0.0; 5], cage).1
    }

    /// 5 × 5 stiffness matrix $K_{ij} = -\partial W_i / \partial q_j$ (W = Fx, Fy, Fz, Mx, My) by
    /// central differences.
    pub fn stiffness(&self, q: &[f64; 5], cage: f64) -> [[f64; 5]; 5] {
        let ri = self.r_inner();
        let mut k = [[0.0f64; 5]; 5];
        for j in 0..5 {
            let h = if j < 3 { 1e-7 * self.d } else { 1e-7 * self.d / ri };
            let (mut qp, mut qm) = (*q, *q);
            qp[j] += h;
            qm[j] -= h;
            let (wp, wm) = (self.wrench5(&qp, cage), self.wrench5(&qm, cage));
            for i in 0..5 {
                k[i][j] = -(wp[i] - wm[i]) / (2.0 * h);
            }
        }
        k
    }

    /// Static displacement q = (x, y, z, γx, γy) of the inner ring under the external load
    /// `load` = (Fx, Fy, Fz, Mx, My) on the inner ring (bearing frame), elements at `cage`:
    /// Levenberg–Marquardt on the equilibrium W(q) + load = 0.
    pub fn solve(&self, load: &[f64; 5], cage: f64) -> Result<[f64; 5], String> {
        let ri = self.r_inner();
        let n = self.element.exponent();
        // scaled unknowns u = (x, y, z, ri γx, ri γy) and residual (F, M / ri)
        let to_q = |u: &[f64; 5]| -> [f64; 5] { [u[0], u[1], u[2], u[3] / ri, u[4] / ri] };
        let resid = |u: &[f64; 5]| -> [f64; 5] {
            let w = self.wrench5(&to_q(u), cage);
            [w[0] + load[0], w[1] + load[1], w[2] + load[2], (w[3] + load[3]) / ri, (w[4] + load[4]) / ri]
        };
        let fscale = load.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-9);
        // start from the load direction, scaled with a quarter of the elements carrying it
        let kz = 0.25 * self.z as f64 * self.k;
        let guess = |f: f64, extra: f64| -> f64 {
            if f == 0.0 { 0.0 } else { f.signum() * ((f.abs() / kz).powf(1.0 / n) + extra) }
        };
        let sa = self.alpha0.sin().abs().max(0.2);
        let cl = self.clearance_eff();
        let mut u = [
            guess(load[0], cl),
            guess(load[1], cl),
            guess(load[2] / sa, 0.0),
            guess(load[3] / ri, 0.0),
            guess(load[4] / ri, 0.0),
        ];
        let mut r = resid(&u);
        let norm = |r: &[f64; 5]| -> f64 { r.iter().map(|v| v * v).sum::<f64>().sqrt() };
        let mut lambda = 1e-3;
        for _ in 0..500 {
            if norm(&r) < 1e-10 * fscale {
                return Ok(to_q(&u));
            }
            // Jacobian of the residual by central differences
            let mut jac = [[0.0f64; 5]; 5];
            let h = 1e-8 * self.d;
            for j in 0..5 {
                let (mut up, mut um) = (u, u);
                up[j] += h;
                um[j] -= h;
                let (rp, rm) = (resid(&up), resid(&um));
                for i in 0..5 {
                    jac[i][j] = (rp[i] - rm[i]) / (2.0 * h);
                }
            }
            let mut jtj = [[0.0f64; 5]; 5];
            let mut jtr = [0.0f64; 5];
            for a in 0..5 {
                for b in 0..5 {
                    jtj[a][b] = (0..5).map(|i| jac[i][a] * jac[i][b]).sum();
                }
                jtr[a] = (0..5).map(|i| jac[i][a] * r[i]).sum();
            }
            let dmax = (0..5).map(|a| jtj[a][a]).fold(0.0f64, f64::max).max(1e-300);
            let mut accepted = false;
            for _ in 0..30 {
                let mut m = jtj;
                for a in 0..5 {
                    m[a][a] += lambda * (jtj[a][a] + 1e-12 * dmax);
                }
                let rhs = [-jtr[0], -jtr[1], -jtr[2], -jtr[3], -jtr[4]];
                if let Some(du) = solve5(m, rhs) {
                    let un = [u[0] + du[0], u[1] + du[1], u[2] + du[2], u[3] + du[3], u[4] + du[4]];
                    let rn = resid(&un);
                    if norm(&rn) < norm(&r) {
                        u = un;
                        r = rn;
                        lambda = (lambda / 3.0).max(1e-12);
                        accepted = true;
                        break;
                    }
                }
                lambda *= 4.0;
            }
            if !accepted {
                break;
            }
        }
        if norm(&r) < 1e-6 * fscale {
            Ok(to_q(&u))
        } else {
            Err(format!("rolling bearing: no static equilibrium found (residual {:.3e} N)", norm(&r)))
        }
    }

    fn state5(s: &RelState) -> ([f64; 5], [f64; 5]) {
        ([s.pos[0], s.pos[1], s.pos[2], s.rot[0], s.rot[1]], [s.vel[0], s.vel[1], s.vel[2], s.angvel[0], s.angvel[1]])
    }
}

/// Dense 5 × 5 solve with partial pivoting.
fn solve5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        let piv = (col..5)
            .max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap_or(std::cmp::Ordering::Equal))?;
        if a[piv][col].abs() < 1e-300 || !a[piv][col].is_finite() {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..5 {
            let f = a[row][col] / a[col][col];
            for k in col..5 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 5];
    for row in (0..5).rev() {
        let s: f64 = (row + 1..5).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    if x.iter().all(|v| v.is_finite()) { Some(x) } else { None }
}

/// Load-distribution integral $J_r(\varepsilon)$ of Sjövall for the load-zone parameter
/// $\varepsilon$ and the exponent `n` (Simpson rule): $Q_{max} = F_r / (Z J_r)$.
pub fn sjovall_jr(eps: f64, n: f64) -> f64 {
    let psi_l = if eps >= 1.0 { PI } else { (1.0 - 2.0 * eps).clamp(-1.0, 1.0).acos() };
    let m = 2000usize;
    let h = 2.0 * psi_l / m as f64;
    let f = |psi: f64| -> f64 {
        let v = 1.0 - (1.0 - psi.cos()) / (2.0 * eps);
        if v > 0.0 { v.powf(n) * psi.cos() } else { 0.0 }
    };
    let mut sum = f(-psi_l) + f(psi_l);
    for i in 1..m {
        let x = -psi_l + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    sum * h / 3.0 / (2.0 * PI)
}

/// Names and units of the diagnostic channels of [`RollingBearing`] as a [`BodyLaw`].
pub const CHANNELS: &[(&str, &str)] = &[
    ("radial force Fr", "N"),
    ("axial force Fa", "N"),
    ("force x (bearing frame)", "N"),
    ("force y (bearing frame)", "N"),
    ("force z (bearing frame)", "N"),
    ("moment x (bearing frame)", "N·m"),
    ("moment y (bearing frame)", "N·m"),
    ("max element load Qmax", "N"),
    ("loaded elements", "-"),
    ("radial displacement", "m"),
    ("axial displacement", "m"),
    ("max contact pressure", "Pa"),
    ("min film thickness", "m"),
    ("speed (rpm)", "rpm"),
    ("friction torque", "N·m"),
    ("power loss", "W"),
];

impl BodyLaw for RollingBearing {
    fn wrench(&self, s: &RelState) -> [f64; 6] {
        let (q, qd) = RollingBearing::state5(s);
        let mut w = self.loads(&q, &qd, self.cage_angle(self.spin_of(s))).1;
        let omega = s.angvel[2];
        if self.mu_friction > 0.0 && omega != 0.0 {
            let tf = self.friction_torque(w[0].hypot(w[1]), w[2].abs(), omega);
            w[5] = -omega.signum() * tf;
        }
        w
    }

    fn channels(&self) -> Vec<(&'static str, &'static str)> {
        CHANNELS.to_vec()
    }

    fn diagnostics(&self, s: &RelState, out: &mut [f64]) {
        let (q, qd) = RollingBearing::state5(s);
        let (els, w) = self.loads(&q, &qd, self.cage_angle(self.spin_of(s)));
        let qmax = els.iter().map(|e| e.q).fold(0.0f64, f64::max);
        let loaded = els.iter().filter(|e| e.q > 0.0).count() as f64;
        let omega = s.angvel[2];
        let g = self.gamma();
        let eta = self.eta_eff();
        // inner-race contact of the most loaded element: Hertz pressure and EHL film
        let (p0, film) = match self.element {
            Element::Ball => {
                let (ci, _) = self.ball_contacts();
                let u = 0.25 * self.dm * (1.0 - g * g) * omega.abs();
                let rx = 0.5 * self.d * (1.0 - g);
                let ry = self.fi * self.d / (2.0 * self.fi - 1.0);
                (ci.max_pressure(qmax), ehd::point_contact(eta, self.alpha_pv, u, rx, ry, qmax, self.e_eff).h_min)
            }
            Element::Roller => {
                let rx = 0.5 * self.d * (1.0 - g);
                let wl = if self.length > 0.0 { qmax / self.length } else { 0.0 };
                // line contact: half width b = sqrt(8 w' R / (π E')), p0 = 2 w' / (π b)
                let b = (8.0 * wl * rx / (PI * self.e_eff)).sqrt();
                let p0 = if b > 0.0 { 2.0 * wl / (PI * b) } else { 0.0 };
                let u = 0.25 * self.dm * (1.0 - g * g) * omega.abs();
                (p0, ehd::line_contact(eta, self.alpha_pv, u, rx, wl, self.e_eff).h_min)
            }
        };
        let fr = w[0].hypot(w[1]);
        let fa = w[2].abs();
        let tf = self.friction_torque(fr, fa, omega);
        let vals = [
            fr,
            fa,
            w[0],
            w[1],
            w[2],
            w[3],
            w[4],
            qmax,
            loaded,
            q[0].hypot(q[1]),
            q[2],
            p0,
            film,
            omega * 60.0 / (2.0 * PI),
            tf,
            tf * omega.abs(),
        ];
        for (o, v) in out.iter_mut().zip(vals.iter()) {
            *o = *v;
        }
    }

    fn commit(&mut self, s: &RelState) {
        self.spin = self.spin_of(s);
        self.spin_raw = s.rot[2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 6209-like deep groove ball bearing: 12.7 mm balls on a 65 mm pitch diameter, steel.
    fn ball(z: usize) -> RollingBearing {
        RollingBearing::ball(z, 0.0127, 0.065, 0.0, 0.0, 0.52, 0.53, e_eff(2.08e11, 0.3, 2.08e11, 0.3), true)
    }

    #[test]
    fn hertz_circular_contact_is_exact() {
        // sphere of radius r on a flat: W = (4/3) E* sqrt(r) δ^1.5, E' = 2 E*
        let (r, e_star) = (0.01f64, 1.15e11f64);
        let c = PointContact::new(r, r, 2.0 * e_star);
        let k_exact = 4.0 / 3.0 * e_star * r.sqrt();
        assert!((c.stiffness() / k_exact - 1.0).abs() < 1e-12, "{} vs {k_exact}", c.stiffness());
        // contact radius a = (3 W r / (4 E*))^(1/3) and p0 = 3 W / (2 π a²)
        let w = 500.0f64;
        let (a, b) = c.semi_axes(w);
        let a_exact = (3.0 * w * r / (4.0 * e_star)).cbrt();
        assert!((a / a_exact - 1.0).abs() < 1e-12 && (b / a_exact - 1.0).abs() < 1e-12);
        assert!((c.max_pressure(w) / (3.0 * w / (2.0 * PI * a_exact * a_exact)) - 1.0).abs() < 1e-12);
        // δ ∝ W^(2/3)
        assert!((c.deflection(8.0 * w) / c.deflection(w) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn radial_load_distribution_matches_stribeck_sjovall() {
        // zero clearance, a ball at ψ = 0: δ_j = x cos ψ_j, F_r = K x^1.5 Σ cos^2.5 ψ_j (cos ψ_j > 0),
        // so Q_max = F_r / Σ cos^2.5 ψ_j exactly; the Sjövall integral gives Z Q_max / F_r = 1/J_r(0.5) = 4.37
        let b = ball(12);
        let fr = 5000.0f64;
        let q = b.solve(&[fr, 0.0, 0.0, 0.0, 0.0], 0.0).unwrap();
        let (els, w) = b.loads(&q, &[0.0; 5], 0.0);
        let qmax = els.iter().map(|e| e.q).fold(0.0f64, f64::max);
        let sum: f64 =
            (0..12).map(|j| (2.0 * PI * j as f64 / 12.0).cos()).filter(|c| *c > 1e-12).map(|c| c.powf(2.5)).sum();
        assert!((qmax / (fr / sum) - 1.0).abs() < 1e-4, "Qmax {qmax} vs {}", fr / sum);
        assert!((w[0] + fr).abs() < 1e-6 * fr && w[1].abs() < 1e-6 * fr);
        let jr = sjovall_jr(0.5, 1.5);
        assert!((1.0 / jr - 4.370).abs() < 2e-3, "1/Jr(0.5) = {}", 1.0 / jr);
        assert!((12.0 * qmax / fr * jr - 1.0).abs() < 0.005, "Z Qmax / Fr = {} vs {}", 12.0 * qmax / fr, 1.0 / jr);
        // displacement along the load, x = (F_r / (K Σ cos^2.5))^(2/3)
        let x_exact = (fr / (b.k * sum)).powf(2.0 / 3.0);
        assert!((q[0] / x_exact - 1.0).abs() < 1e-4 && q[1].abs() < 1e-6 * x_exact, "{q:?} vs {x_exact}");
    }

    #[test]
    fn hertz_deflection_grows_as_two_thirds_power() {
        let b = ball(9);
        let x1 = b.solve(&[1000.0, 0.0, 0.0, 0.0, 0.0], 0.0).unwrap()[0];
        let x2 = b.solve(&[2000.0, 0.0, 0.0, 0.0, 0.0], 0.0).unwrap()[0];
        assert!((x2 / x1 - 2f64.powf(2.0 / 3.0)).abs() < 1e-4, "{}", x2 / x1);
        // line contact: F^0.9
        let r = RollingBearing::roller(14, 0.011, 0.065, 0.011, 0.0, 0.0, e_eff(2.08e11, 0.3, 2.08e11, 0.3));
        let y1 = r.solve(&[1000.0, 0.0, 0.0, 0.0, 0.0], 0.0).unwrap()[0];
        let y2 = r.solve(&[2000.0, 0.0, 0.0, 0.0, 0.0], 0.0).unwrap()[0];
        assert!((y2 / y1 - 2f64.powf(0.9)).abs() < 1e-4, "{}", y2 / y1);
    }

    #[test]
    fn angular_contact_axial_load_matches_jones() {
        // pure axial load: every ball carries Q = Fa / (Z sin α), with the operating angle from the
        // groove-centre geometry: A = sqrt((A0 sin α0 + z)² + (A0 cos α0)²), δ = A - A0, Q = K δ^1.5
        let mut b = RollingBearing::ball(
            12,
            0.0127,
            0.065,
            25f64.to_radians(),
            0.0,
            0.52,
            0.53,
            e_eff(2.08e11, 0.3, 2.08e11, 0.3),
            false,
        );
        b.k = b.ball_stiffness();
        let fa = 3000.0f64;
        let q = b.solve(&[0.0, 0.0, fa, 0.0, 0.0], 0.0).unwrap();
        let a0 = b.a0();
        let (sa, ca) = b.alpha0.sin_cos();
        let (sz, cz) = (a0 * sa + q[2], a0 * ca);
        let a = sz.hypot(cz);
        let fa_jones = 12.0 * b.k * (a - a0).powf(1.5) * sz / a;
        assert!((fa_jones / fa - 1.0).abs() < 1e-6, "{fa_jones} vs {fa}");
        assert!(q[0].abs() < 1e-12 && q[1].abs() < 1e-12);
        // the contact angle grows under axial load
        let (els, _) = b.loads(&q, &[0.0; 5], 0.0);
        assert!(els.iter().all(|e| e.alpha > b.alpha0));
        // pushed the other way the angular contact bearing separates
        let (_, w) = b.loads(&[0.0, 0.0, -1e-5, 0.0, 0.0], &[0.0; 5], 0.0);
        assert_eq!(w, [0.0; 6]);
    }

    #[test]
    fn clearance_free_play_and_symmetric_stiffness() {
        // deep groove bearing with diametral clearance P_d: no load until the radial play P_d/2 is taken up
        let pd = 20e-6;
        let b = RollingBearing::ball(9, 0.0127, 0.065, 0.0, pd, 0.52, 0.53, e_eff(2.08e11, 0.3, 2.08e11, 0.3), true);
        assert_eq!(b.wrench5(&[0.99 * pd / 2.0, 0.0, 0.0, 0.0, 0.0], 0.0), [0.0; 6]);
        // axial free play of a deep groove bearing: ± sqrt(2 A0 r_L - r_L²) (Harris: P_e = 2 A0 sin α0, cos α0 = 1 - P_d/(2 A0))
        let a0 = b.a0();
        let ze = (2.0 * a0 * b.clearance - b.clearance * b.clearance).sqrt();
        assert_eq!(b.wrench5(&[0.0, 0.0, 0.99 * ze, 0.0, 0.0], 0.0)[2], 0.0);
        assert!(b.wrench5(&[0.0, 0.0, 1.01 * ze, 0.0, 0.0], 0.0)[2] < 0.0);
        assert!(b.wrench5(&[0.0, 0.0, -1.01 * ze, 0.0, 0.0], 0.0)[2] > 0.0);
        // conservative contact forces: the 5 × 5 stiffness matrix is symmetric under combined load
        let q = b.solve(&[3000.0, 1000.0, 800.0, 5.0, -3.0], 0.0).unwrap();
        let k = b.stiffness(&q, 0.0);
        let kmax = (0..5).map(|i| k[i][i].abs()).fold(0.0f64, f64::max);
        for i in 0..5 {
            for j in 0..5 {
                assert!(
                    (k[i][j] - k[j][i]).abs() < 1e-4 * kmax,
                    "K[{i}][{j}] = {} vs K[{j}][{i}] = {}",
                    k[i][j],
                    k[j][i]
                );
            }
            assert!(k[i][i] > 0.0, "K[{i}][{i}] = {}", k[i][i]);
        }
    }

    #[test]
    fn law_follows_the_cage_and_restores_tilt() {
        let mut b = ball(8);
        b.cage = true;
        let s = RelState { pos: [2e-5, 0.0, 0.0], rot: [0.0, 0.0, 0.3], ..Default::default() };
        // cage angle (1 - γ)/2 · spin
        let w = b.wrench(&s);
        let expect = b.wrench5(&[2e-5, 0.0, 0.0, 0.0, 0.0], 0.3 * 0.5 * (1.0 - b.gamma()));
        assert!((w[0] - expect[0]).abs() < 1e-9 * expect[0].abs());
        // unwrapping across ±π: commit 3.0 rad, then the raw angle wraps to -3.0 (spin 2π - 3.0)
        b.commit(&RelState { rot: [0.0, 0.0, 3.0], ..Default::default() });
        let s2 = RelState { pos: [2e-5, 0.0, 0.0], rot: [0.0, 0.0, -3.0], ..Default::default() };
        let expect2 = b.wrench5(&[2e-5, 0.0, 0.0, 0.0, 0.0], (2.0 * PI - 3.0) * 0.5 * (1.0 - b.gamma()));
        assert!((b.wrench(&s2)[0] - expect2[0]).abs() < 1e-9 * expect2[0].abs());
        // a preloaded bearing resists a tilt with a restoring moment
        let b2 = RollingBearing::ball(
            12,
            0.0127,
            0.065,
            25f64.to_radians(),
            0.0,
            0.52,
            0.53,
            e_eff(2.08e11, 0.3, 2.08e11, 0.3),
            false,
        );
        let w = b2.wrench5(&[0.0, 0.0, 2e-5, 1e-4, 0.0], 0.0);
        assert!(w[3] < 0.0, "Mx = {}", w[3]);
        let mut d = vec![0.0f64; CHANNELS.len()];
        b2.diagnostics(&RelState { pos: [0.0, 0.0, 2e-5], angvel: [0.0, 0.0, 100.0], ..Default::default() }, &mut d);
        assert_eq!(d[8], 12.0);
        assert!(d[11] > 0.0 && (d[13] - 100.0 * 60.0 / (2.0 * PI)).abs() < 1e-9);
    }
}
