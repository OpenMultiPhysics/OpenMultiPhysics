//! Compact semiconductor models (EKV v2.6 MOSFET, Gummel-Poon / Ebers-Moll BJT,
//! temperature-coupled Shockley diode with series resistance) and circuit-native saturable
//! magnetics (`el_saturable_inductor`, `el_solenoid`) for the MNA circuit engine.
//!
//! All quantities are in SI units: voltages [V], currents [A], charges [C], capacitances [F],
//! conductances [S], resistances [Ω], inductances [H], flux linkages [Wb], magnetic flux density
//! [T], magnetic field strength [A/m], positions [m], forces [N], powers [W], energies [J], and
//! junction temperatures [°C] (converted internally to Kelvin via `T_K = T_C + 273.15`).
//!
//! Conventions for MNA stamping:
//! * Terminal currents `i_term[k]` flow **into** the device at terminal `k`.
//! * Linearized about operating point `V_op`: `I_k(V) ≈ I_k(V_op) + Σ_m Y_km (V_m - V_m,op)`.
//! * Matrix entry `(row(node[k]), col(node[m]))` receives `+Y_km`, and RHS `z[row(node[k])]`
//!   receives `Σ_m Y_km V_m,op - I_k(V_op)` (current injected into node `k`).

use num_complex::Complex64;

use super::engine::{Coef, GMIN, Node};
use super::machines::Mech;
use super::thermal::Heat;
use crate::model::FnSpec;

// --------------------------------------------------------------------------- physical constants

/// Boltzmann constant [J/K] (SI 2019 exact).
pub const K_B: f64 = 1.380_649e-23;
/// Elementary charge [C] (SI 2019 exact).
pub const Q_E: f64 = 1.602_176_634e-19;
/// Thermal voltage coefficient `k_B / q` [V/K].
pub const VT_PER_K: f64 = K_B / Q_E;
/// Vacuum permittivity `ε_0` [F/m].
pub const EPS0: f64 = 8.854_187_818_8e-12;
/// Silicon dioxide relative permittivity `3.9 * ε_0` [F/m].
pub const EPS_OX: f64 = 3.9 * EPS0;
/// Vacuum permeability `μ_0 = 4π × 10⁻⁷` [H/m].
pub const MU0: f64 = 4.0e-7 * std::f64::consts::PI;
/// Celsius-to-Kelvin offset [K].
pub const K0: f64 = 273.15;

const EXP_LIM: f64 = 80.0;
const SOFT_LIM: f64 = 40.0;
const R_MIN: f64 = 1e-9;

/// Thermal voltage `φ_t(T) = (k_B / q) · (T_j + 273.15)` [V].
#[inline]
pub fn thermal_voltage(tj_c: f64) -> f64 {
    VT_PER_K * (tj_c + K0).max(1.0)
}

/// Sink interface for stamping device linearizations into an MNA matrix and RHS without coupling
/// directly to private engine internals.
pub trait MnaSink {
    /// Adds `val` to matrix entry `(row(r_node), col(c_node))` (ignored if either node is ground `0`).
    fn add_mat(&mut self, r_node: Node, c_node: Node, val: f64);
    /// Adds `val` to RHS `z[row(node)]` (ignored if `node == 0`).
    fn add_rhs(&mut self, node: Node, val: f64);
    /// Stamps conductance `g` between nodes `a` and `b`.
    #[inline]
    fn add_cond(&mut self, a: Node, b: Node, g: f64) {
        self.add_mat(a, a, g);
        self.add_mat(b, b, g);
        self.add_mat(a, b, -g);
        self.add_mat(b, a, -g);
    }
    /// Stamps a branch equation row `br_row` (0-based matrix index) against a node column.
    fn add_br_mat(&mut self, br_row: usize, col_node: Node, val: f64);
    /// Stamps a node equation row against a branch column `br_col`.
    fn add_mat_br(&mut self, row_node: Node, br_col: usize, val: f64);
    /// Stamps branch-to-branch coupling `(br_row, br_col)`.
    fn add_br_br(&mut self, br_row: usize, br_col: usize, val: f64);
    /// Stamps branch RHS entry `z[br_row] += val`.
    fn add_br_rhs(&mut self, br_row: usize, val: f64);
}

// --------------------------------------------------------------------------- SPICE limiters

/// SPICE-standard pn-junction voltage limiter (`DEVpnjlim`, ngspice).
/// Compresses large forward jumps above `vcrit` logarithmically while returning `vnew` unchanged
/// at convergence (`vnew == vold`).
pub fn pnjlim(vnew: f64, vold: f64, vt: f64, vcrit: f64) -> f64 {
    if vnew > vcrit && (vnew - vold).abs() > 2.0 * vt {
        if vold > 0.0 {
            let arg = 1.0 + (vnew - vold) / vt;
            if arg > 0.0 { vold + vt * arg.ln() } else { vcrit }
        } else {
            vt * (vnew / vt).max(1e-12).ln()
        }
    } else {
        vnew
    }
}

/// SPICE3 / ngspice gate-source voltage limiter (`DEVfetlim` with Alan Gillespie `vtstlo`).
/// Limits gate overdrive excursions across threshold `vth` during Newton-Raphson iterations.
/// Preserves the fixed point `fetlim(v, v, vth) == v`.
pub fn fetlim(vnew: f64, vold: f64, vth: f64) -> f64 {
    let vtsthi = 2.0 * (vold - vth).abs() + 2.0;
    let vtstlo = (vold - vth).abs() + 1.0;
    let vtox = vth + 3.5;
    let mut v = vnew;
    if vold >= vth {
        if vold >= vtox {
            if vnew - vold > vtsthi {
                v = vold + vtsthi;
            } else if vold - vnew > vtstlo {
                v = vold - vtstlo;
            }
            if v < vth + 0.5 && vnew < vth {
                v = v.max(vth);
            }
        } else if vnew > vold {
            v = vnew.min(vold + vtsthi);
        } else {
            v = vnew.max(vth - 0.5);
        }
    } else if vnew > vold {
        if vnew > vth + 0.5 {
            v = vth + 0.5;
        } else if vnew - vold > vtstlo {
            v = vold + vtstlo;
        }
    } else if vold - vnew > vtsthi {
        v = vold - vtsthi;
    }
    v
}

/// SPICE3 / ngspice drain-source voltage limiter (`DEVlimvds`), extended symmetrically for
/// negative `vold` so reversed drain-source operation converges to the exact fixed point.
pub fn limvds(vnew: f64, vold: f64) -> f64 {
    #[inline]
    fn pos(vn: f64, vo: f64) -> f64 {
        if vo >= 3.5 {
            if vn > vo {
                vn.min(3.0 * vo + 2.0)
            } else if vn < 2.0 {
                2.0
            } else {
                vn
            }
        } else if vn > vo {
            vn.min(4.0)
        } else {
            vn.max(-0.5)
        }
    }
    if vold < 0.0 { -pos(-vnew, -vold) } else { pos(vnew, vold) }
}

// --------------------------------------------------------------------------- safe smooth math & AD

#[inline]
fn exp_safe(x: f64) -> (f64, f64) {
    if x > EXP_LIM {
        let e = EXP_LIM.exp();
        (e * (1.0 + x - EXP_LIM), e)
    } else if x < -EXP_LIM {
        let e = x.exp();
        (e, e)
    } else {
        let e = x.exp();
        (e, e)
    }
}

/// Smooth softplus `s · ln(1 + exp(x / s))` and its derivative `σ(x / s)`.
#[inline]
fn softplus_val_der(x: f64, scale: f64) -> (f64, f64) {
    let u = x / scale;
    if u > SOFT_LIM {
        (x, 1.0)
    } else if u < -SOFT_LIM {
        let e = u.exp();
        (scale * e, e)
    } else {
        let e = u.exp();
        (scale * e.ln_1p(), e / (1.0 + e))
    }
}

/// Three-variable forward-mode dual number `(v, ∂v/∂x_0, ∂v/∂x_1, ∂v/∂x_2)` for exact
/// machine-precision analytical derivatives of compact models with gauge invariance.
#[derive(Clone, Copy, Debug)]
struct Dual3 {
    v: f64,
    d: [f64; 3],
}

impl Dual3 {
    #[inline]
    fn c(v: f64) -> Self {
        Dual3 { v, d: [0.0; 3] }
    }
    #[inline]
    fn var(v: f64, idx: usize) -> Self {
        let mut d = [0.0; 3];
        d[idx] = 1.0;
        Dual3 { v, d }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Dual3 { v: self.v + o.v, d: [self.d[0] + o.d[0], self.d[1] + o.d[1], self.d[2] + o.d[2]] }
    }
    #[inline]
    fn add_c(self, c: f64) -> Self {
        Dual3 { v: self.v + c, d: self.d }
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Dual3 { v: self.v - o.v, d: [self.d[0] - o.d[0], self.d[1] - o.d[1], self.d[2] - o.d[2]] }
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Dual3 { v: self.v * s, d: [self.d[0] * s, self.d[1] * s, self.d[2] * s] }
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Dual3 {
            v: self.v * o.v,
            d: [
                self.d[0] * o.v + self.v * o.d[0],
                self.d[1] * o.v + self.v * o.d[1],
                self.d[2] * o.v + self.v * o.d[2],
            ],
        }
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        let inv2 = inv * inv;
        Dual3 {
            v: self.v * inv,
            d: [
                (self.d[0] * o.v - self.v * o.d[0]) * inv2,
                (self.d[1] * o.v - self.v * o.d[1]) * inv2,
                (self.d[2] * o.v - self.v * o.d[2]) * inv2,
            ],
        }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.max(0.0).sqrt();
        let f = if s > 0.0 { 0.5 / s } else { 0.0 };
        Dual3 { v: s, d: [f * self.d[0], f * self.d[1], f * self.d[2]] }
    }
    #[inline]
    fn softplus(self, scale: f64) -> Self {
        let (val, sig) = softplus_val_der(self.v, scale);
        Dual3 { v: val, d: [sig * self.d[0], sig * self.d[1], sig * self.d[2]] }
    }
    /// EKV interpolation function `F(u) = ln²(1 + exp(u))` with overflow/underflow-safe branches
    /// for `u > 40` and `u < -40` (Bucher, Lallement, Enz, Théodoloz 1997).
    #[inline]
    fn ekv_f(self) -> Self {
        let u = self.v;
        if u > SOFT_LIM {
            let f = 2.0 * u;
            Dual3 { v: u * u, d: [f * self.d[0], f * self.d[1], f * self.d[2]] }
        } else if u < -SOFT_LIM {
            let e2 = (2.0 * u).exp();
            let f = 2.0 * e2;
            Dual3 { v: e2, d: [f * self.d[0], f * self.d[1], f * self.d[2]] }
        } else {
            let e = u.exp();
            let lv = e.ln_1p();
            let sig = e / (1.0 + e);
            let f = 2.0 * lv * sig;
            Dual3 { v: lv * lv, d: [f * self.d[0], f * self.d[1], f * self.d[2]] }
        }
    }
    #[inline]
    fn smooth_abs(self, delta: f64) -> Self {
        self.mul(self).add_c(delta * delta).sqrt().add_c(-delta)
    }
    /// Expands bulk-referenced gradient `[∂/∂vdb, ∂/∂vgb, ∂/∂vsb]` into `[d, g, s, b]`.
    #[inline]
    fn grad4(self) -> [f64; 4] {
        [self.d[0], self.d[1], self.d[2], -(self.d[0] + self.d[1] + self.d[2])]
    }
}

// --------------------------------------------------------------------------- PN junction depletion + diode

/// Exact C²-continuous PN-junction depletion charge `Q_j(V_j)` [C] and C¹-continuous capacitance
/// `C_j(V_j) = dQ_j/dV_j` [F] with SPICE linear-extension threshold `fc · φ_j` (default `fc = 0.5`).
#[inline]
pub fn pn_depletion(vj: f64, cj0: f64, phi_j: f64, mj: f64, fc: f64) -> (f64, f64) {
    if cj0 <= 0.0 || phi_j <= 0.0 {
        return (0.0, 0.0);
    }
    let fc = fc.clamp(0.05, 0.95);
    let vfc = fc * phi_j;
    let one_m = 1.0 - mj;
    let q_at = |v: f64| -> f64 {
        let arg = (1.0 - v / phi_j).max(1e-6);
        if one_m.abs() > 1e-6 { cj0 * phi_j / one_m * (1.0 - arg.powf(one_m)) } else { -cj0 * phi_j * arg.ln() }
    };
    if vj <= vfc {
        let arg = (1.0 - vj / phi_j).max(1e-6);
        (q_at(vj), cj0 * arg.powf(-mj))
    } else {
        let f1 = q_at(vfc);
        let f2 = (1.0 - fc).powf(-(1.0 + mj));
        let f3 = 1.0 - fc * (1.0 + mj);
        let q = f1 + cj0 * f2 * (f3 * (vj - vfc) + 0.5 * mj / phi_j * (vj * vj - vfc * vfc));
        let c = cj0 * f2 * (f3 + mj * vj / phi_j);
        (q, c)
    }
}

/// Temperature-scaled Shockley saturation current `I_s(T)` [A]:
/// `I_s0 · (T/T_ref)^(XTI/N) · exp(-E_g/(N φ_t(T)) + E_g/(N φ_t(T_ref)))`.
#[inline]
pub fn shockley_is_temp(is0: f64, tj_c: f64, t_nom_c: f64, n: f64, eg: f64, xti: f64) -> f64 {
    let tk = (tj_c + K0).max(1.0);
    let tref = (t_nom_c + K0).max(1.0);
    let n = n.max(0.1);
    let vt = VT_PER_K * tk;
    let vt_ref = VT_PER_K * tref;
    let ratio = tk / tref;
    let expo = (-eg / (n * vt) + eg / (n * vt_ref)).clamp(-100.0, 100.0);
    is0 * ratio.powf(xti / n) * expo.exp()
}

// ===========================================================================
// 1. EKV v2.6 4-TERMINAL MOSFET
// ===========================================================================

/// Compact EKV v2.6 4-terminal MOSFET parameters (`el_nmos`, `el_pmos`).
/// Reference: Enz, Krummenacher & Vittoz, *Analog Integrated Circuits & Signal Processing* 8 (1995)
/// and Bucher, Lallement, Enz & Théodoloz, *EPFL-EKV v2.6 Technical Report* (1997).
#[derive(Clone, Debug, PartialEq)]
pub struct EkvmosParams {
    /// `false` for NMOS, `true` for PMOS.
    pub is_pmos: bool,
    /// Drawn channel width [m].
    pub w: f64,
    /// Drawn channel length [m].
    pub l: f64,
    /// Channel width reduction `ΔW` [m] (`W_eff = mult · (W - ΔW)`).
    pub dw: f64,
    /// Channel length reduction `ΔL` [m] (`L_eff = L - ΔL`).
    pub dl: f64,
    /// Parallel finger / device multiplier [-].
    pub mult: f64,
    /// Zero-bias threshold voltage at `t_nom` [V] (standard signed SPICE convention: `+0.45` NMOS, `-0.45` PMOS).
    pub vth0: f64,
    /// Gate oxide thickness [m] (`C_ox = ε_ox / t_ox`).
    pub tox: f64,
    /// Body-effect coefficient `γ` [V^0.5].
    pub gamma: f64,
    /// Surface inversion potential `2φ_F` [V] (default `0.7` V).
    pub phi_f: f64,
    /// Low-field carrier mobility at `t_nom` [m²/(V·s)].
    pub mu0: f64,
    /// Vertical-field mobility degradation factor `θ` [1/V].
    pub theta: f64,
    /// Carrier saturation velocity `v_sat` [m/s] (`<= 0` or `>= 1e11` disables velocity saturation).
    pub vsat: f64,
    /// Channel-length modulation parameter `λ` [1/V].
    pub lambda: f64,
    /// Drain-induced barrier lowering coefficient `η_DIBL` [-].
    pub dibl: f64,
    /// Nominal reference temperature [°C] (default `25.0`).
    pub t_nom: f64,
    /// Threshold temperature coefficient [V/K] (signed: `-1.5e-3` NMOS, `+1.5e-3` PMOS).
    pub alpha_vth: f64,
    /// Mobility temperature exponent `k_μ` [-] (`μ(T) = μ_0 (T/T_ref)^(-k_μ)`).
    pub k_mu: f64,
    /// Gate-source overlap capacitance per unit width [F/m].
    pub cgso: f64,
    /// Gate-drain overlap capacitance per unit width [F/m].
    pub cgdo: f64,
    /// Gate-bulk overlap capacitance per unit length [F/m].
    pub cgbo: f64,
    /// Zero-bias source/drain-to-bulk junction capacitance per unit area [F/m²].
    pub cj0: f64,
    /// Drain diffusion area per finger [m²].
    pub ad: f64,
    /// Source diffusion area per finger [m²].
    pub as_: f64,
    /// Bulk junction built-in potential `φ_j` [V].
    pub vj_b: f64,
    /// Bulk junction grading exponent `m_j` [-].
    pub mj_b: f64,
    /// Forward depletion linearization coefficient `f_c` [-].
    pub fc: f64,
    /// Bulk diode reverse saturation current per unit device [A].
    pub is_bulk: f64,
    /// Bulk diode ideality factor [-].
    pub n_bulk: f64,
    /// Bulk diode bandgap energy [eV].
    pub eg_bulk: f64,
    /// Bulk diode saturation temperature exponent [-].
    pub xti_bulk: f64,
}

impl EkvmosParams {
    /// Generic 180 nm planar NMOS (`V_DD = 1.8 V`, `V_th0 = 0.45 V`).
    pub fn nmos_180nm() -> Self {
        let w = 1e-6;
        let l = 180e-9;
        let area = 3.0 * w * l;
        Self {
            is_pmos: false,
            w,
            l,
            dw: 0.0,
            dl: 0.0,
            mult: 1.0,
            vth0: 0.45,
            tox: 4.0e-9,
            gamma: 0.4,
            phi_f: 0.7,
            mu0: 0.045,
            theta: 0.2,
            vsat: 1.0e5,
            lambda: 0.1,
            dibl: 0.05,
            t_nom: 25.0,
            alpha_vth: -1.5e-3,
            k_mu: 1.5,
            cgso: 2.0e-10,
            cgdo: 2.0e-10,
            cgbo: 0.0,
            cj0: 1.0e-3,
            ad: area,
            as_: area,
            vj_b: 0.7,
            mj_b: 0.5,
            fc: 0.5,
            is_bulk: 1e-14,
            n_bulk: 1.0,
            eg_bulk: 1.11,
            xti_bulk: 3.0,
        }
    }

    /// Generic 180 nm planar PMOS (`V_DD = 1.8 V`, `V_th0 = -0.45 V`, sized `W = 2 µm`).
    pub fn pmos_180nm() -> Self {
        let w = 2e-6;
        let l = 180e-9;
        let area = 3.0 * w * l;
        Self {
            is_pmos: true,
            w,
            l,
            vth0: -0.45,
            mu0: 0.015,
            alpha_vth: 1.5e-3,
            vsat: 8.0e4,
            ad: area,
            as_: area,
            ..Self::nmos_180nm()
        }
    }

    /// Generic 65 nm planar NMOS (`V_th0 = 0.35 V`).
    pub fn nmos_65nm() -> Self {
        let w = 0.5e-6;
        let l = 65e-9;
        let area = 3.0 * w * l;
        Self {
            w,
            l,
            vth0: 0.35,
            tox: 2.0e-9,
            gamma: 0.32,
            phi_f: 0.75,
            mu0: 0.038,
            theta: 0.35,
            vsat: 1.1e5,
            lambda: 0.25,
            dibl: 0.08,
            cgso: 1.5e-10,
            cgdo: 1.5e-10,
            ad: area,
            as_: area,
            ..Self::nmos_180nm()
        }
    }

    /// Generic 65 nm planar PMOS (`V_th0 = -0.35 V`).
    pub fn pmos_65nm() -> Self {
        let w = 1.0e-6;
        let l = 65e-9;
        let area = 3.0 * w * l;
        Self {
            is_pmos: true,
            w,
            l,
            vth0: -0.35,
            mu0: 0.013,
            alpha_vth: 1.5e-3,
            vsat: 9.0e4,
            ad: area,
            as_: area,
            ..Self::nmos_65nm()
        }
    }

    /// Generic 1 µm long-channel analog NMOS.
    pub fn nmos_1um_analog() -> Self {
        let w = 10e-6;
        let l = 1e-6;
        let area = 3.0 * w * l;
        Self {
            w,
            l,
            vth0: 0.65,
            tox: 15e-9,
            gamma: 0.5,
            phi_f: 0.7,
            mu0: 0.055,
            theta: 0.05,
            vsat: 1.0e5,
            lambda: 0.02,
            dibl: 0.005,
            ad: area,
            as_: area,
            ..Self::nmos_180nm()
        }
    }

    /// Generic 1 µm long-channel analog PMOS.
    pub fn pmos_1um_analog() -> Self {
        let w = 20e-6;
        let l = 1e-6;
        let area = 3.0 * w * l;
        Self {
            is_pmos: true,
            w,
            l,
            vth0: -0.65,
            mu0: 0.020,
            alpha_vth: 1.5e-3,
            ad: area,
            as_: area,
            ..Self::nmos_1um_analog()
        }
    }

    /// Built-in generic presets (order-of-magnitude textbook parameters, not datasheet values).
    pub fn preset(name: &str) -> Option<Self> {
        Some(match name {
            "Generic 180 nm NMOS" => Self::nmos_180nm(),
            "Generic 180 nm PMOS" => Self::pmos_180nm(),
            "Generic 65 nm NMOS" => Self::nmos_65nm(),
            "Generic 65 nm PMOS" => Self::pmos_65nm(),
            "Generic 1 µm Analog NMOS" | "Generic 1 um Analog NMOS" => Self::nmos_1um_analog(),
            "Generic 1 µm Analog PMOS" | "Generic 1 um Analog PMOS" => Self::pmos_1um_analog(),
            _ => return None,
        })
    }

    /// Constructs PMOS parameters allowing a positive threshold magnitude `|V_th0|` [V] by
    /// normalizing it to the internal signed SPICE convention (`vth0 = -|vth0|`).
    pub fn with_pmos_magnitude(mut self, vth_mag: f64) -> Self {
        self.is_pmos = true;
        self.vth0 = -vth_mag.abs();
        self
    }

    #[inline]
    fn eff_geom(&self) -> (f64, f64, f64) {
        let mult = self.mult.max(1e-9);
        let weff = (mult * (self.w - self.dw)).max(1e-12);
        let leff = (self.l - self.dl).max(1e-12);
        let cox = EPS_OX / self.tox.max(1e-11);
        (weff, leff, cox)
    }

    #[inline]
    fn polarity(&self) -> f64 {
        if self.is_pmos { -1.0 } else { 1.0 }
    }

    #[inline]
    fn vth_at_temp(&self, tj_c: f64) -> f64 {
        let p = self.polarity();
        let dt = tj_c - self.t_nom;
        p * (self.vth0 + self.alpha_vth * dt)
    }

    /// Characteristic total terminal capacitance scale [F] (used for charge LTE tolerance scaling).
    #[inline]
    pub fn char_cap(&self) -> f64 {
        let (weff, leff, cox) = self.eff_geom();
        let mult = self.mult.max(1e-9);
        cox * weff * leff
            + (self.cgso.max(0.0) + self.cgdo.max(0.0)) * weff
            + self.cgbo.max(0.0) * leff
            + self.cj0.max(0.0) * (self.as_.max(0.0) + self.ad.max(0.0)) * mult
    }

    /// Precomputes temperature- and geometry-dependent MOSFET constants at junction temperature `tj_c` [°C].
    fn temp_cache(&self, tj_c: f64) -> EkvmosTempCache {
        let p = self.polarity();
        let (weff, leff, cox) = self.eff_geom();
        let cox_tot = cox * weff * leff;
        let tk = (tj_c + K0).max(1.0);
        let tref = (self.t_nom + K0).max(1.0);
        let phi_t = VT_PER_K * tk;
        let phi_f = self.phi_f.max(0.05);
        let gamma = self.gamma.max(0.0);
        let v_fb_shift = phi_f + gamma * phi_f.sqrt();
        let vt0_base = self.vth_at_temp(tj_c);
        let mu_t = self.mu0.max(1e-6) * (tk / tref).powf(-self.k_mu);
        let i_spec_pref = 2.0 * cox * (weff / leff) * phi_t * phi_t;
        let inv_2vsat_l = if self.vsat > 0.0 && self.vsat < 1e11 { 1.0 / (2.0 * self.vsat * leff) } else { 0.0 };
        let mult = self.mult.max(1e-9);
        let is_b = if self.is_bulk > 0.0 {
            shockley_is_temp(self.is_bulk * mult, tj_c, self.t_nom, self.n_bulk, self.eg_bulk, self.xti_bulk)
        } else {
            0.0
        };
        let nvt_b = self.n_bulk.max(0.1) * phi_t;
        let is_b_lim = (self.is_bulk * self.mult).max(1e-18);
        let vcrit_b = nvt_b * (nvt_b / (std::f64::consts::SQRT_2 * is_b_lim)).ln();
        EkvmosTempCache {
            tj: tj_c,
            p,
            cox_tot,
            phi_t,
            inv_2phi_t: 0.5 / phi_t,
            phi_f,
            gamma,
            v_fb_shift,
            vt0_base,
            mu_t,
            i_spec_pref,
            inv_2vsat_l,
            is_b,
            nvt_b,
            vcrit_b,
            c_gso: self.cgso.max(0.0) * weff,
            c_gdo: self.cgdo.max(0.0) * weff,
            c_gbo: self.cgbo.max(0.0) * leff,
            c_jbs0: self.cj0.max(0.0) * self.as_.max(0.0) * mult,
            c_jbd0: self.cj0.max(0.0) * self.ad.max(0.0) * mult,
        }
    }
}

/// Cached temperature- and geometry-dependent EKV v2.6 MOSFET constants (recomputed only when `tj` changes).
#[derive(Clone, Copy, Debug)]
struct EkvmosTempCache {
    tj: f64,
    p: f64,
    cox_tot: f64,
    phi_t: f64,
    inv_2phi_t: f64,
    phi_f: f64,
    gamma: f64,
    v_fb_shift: f64,
    vt0_base: f64,
    mu_t: f64,
    i_spec_pref: f64,
    inv_2vsat_l: f64,
    is_b: f64,
    nvt_b: f64,
    vcrit_b: f64,
    c_gso: f64,
    c_gdo: f64,
    c_gbo: f64,
    c_jbs0: f64,
    c_jbd0: f64,
}

/// Instantaneous EKV v2.6 evaluation result at `[vd, vg, vs, vb]` and `Tj`.
#[derive(Clone, Copy, Debug)]
pub struct EkvmosEval {
    /// Drain-to-source channel current [A] (positive `d -> s` for NMOS, negative `d -> s` i.e. positive `s -> d` for PMOS).
    pub ids: f64,
    /// Bulk-to-source diode current [A] (signed along bulk junction polarity).
    pub i_bs: f64,
    /// Bulk-to-drain diode current [A] (signed along bulk junction polarity).
    pub i_bd: f64,
    /// Total DC terminal currents flowing INTO `[d, g, s, b]` [A] (sums identically to 0).
    pub i_dc: [f64; 4],
    /// 4×4 DC conductance matrix `G_km = ∂I_dc,k / ∂V_m` [S] for `[d, g, s, b]`.
    pub g_mat: [[f64; 4]; 4],
    /// Gate transconductance `|∂I_ds / ∂V_g|` [S].
    pub gm: f64,
    /// Output conductance `∂I_ds / ∂V_d` [S].
    pub gds: f64,
    /// Body transconductance `|∂I_ds / ∂V_b|` [S].
    pub gmb: f64,
    /// Intrinsic pinch-off voltage `V_P` [V] (internal polarity).
    pub vp: f64,
    /// Slope factor `n` [-].
    pub n_slope: f64,
    /// Specific current `I_S` [A].
    pub i_spec: f64,
    /// Normalized forward and reverse inversion currents `(i_f, i_r)`.
    pub i_f: f64,
    pub i_r: f64,
    /// Intrinsic inversion, drain, source, bulk, and gate charges [C].
    pub q_i: f64,
    pub q_d: f64,
    pub q_s: f64,
    pub q_b: f64,
    pub q_g: f64,
    /// Total terminal charges on `[d, g, s, b]` [C] including extrinsic overlap & junction depletion
    /// (`q[0] + q[1] + q[2] + q[3] == 0.0` identically).
    pub q: [f64; 4],
    /// Exact 4×4 capacitance matrix `C_km = ∂Q_k / ∂V_m` [F] for `[d, g, s, b]`.
    pub cap: [[f64; 4]; 4],
    /// Instantaneous DC resistive dissipation [W] (`>= 0`).
    pub p_diss: f64,
}

impl EkvmosParams {
    /// Evaluates the full EKV v2.6 DC current, exact analytical conductances (`Dual3`), Ward-Dutton
    /// intrinsic charges, extrinsic overlap charges, nonlinear junction capacitances, and body diodes
    /// at terminal voltages `v = [vd, vg, vs, vb]` [V] and junction temperature `tj_c` [°C].
    pub fn eval(&self, v: [f64; 4], tj_c: f64) -> EkvmosEval {
        let tc = self.temp_cache(tj_c);
        self.eval_with_cache(v, &tc)
    }

    /// Evaluates EKV v2.6 using precomputed temperature/geometry constants [`EkvmosTempCache`].
    fn eval_with_cache(&self, v: [f64; 4], tc: &EkvmosTempCache) -> EkvmosEval {
        let p = tc.p;
        let [vd, vg, vs, vb] = v;
        let cox_tot = tc.cox_tot;
        let phi_t = tc.phi_t;
        let phi_f = tc.phi_f;
        let gamma = tc.gamma;

        // Bulk-referenced internal voltages: indices [0=vdb, 1=vgb, 2=vsb].
        let vdb = Dual3::var(p * (vd - vb), 0);
        let vgb = Dual3::var(p * (vg - vb), 1);
        let vsb = Dual3::var(p * (vs - vb), 2);
        let vds = vdb.sub(vsb);

        // Smooth C∞ drain-source symmetry around V_DS = 0.
        let dv = 1e-4;
        let vabs = vds.smooth_abs(dv);
        let r_vds = vds.mul(vds).add_c(dv * dv).sqrt();
        let vs_min = vsb.add(vdb).sub(r_vds).scale(0.5);

        // Temperature- and DIBL-adjusted threshold voltage (internal signed V_T0).
        let vt0 = Dual3::c(tc.vt0_base).sub(vabs.scale(self.dibl));

        // Shifted gate overdrive V_G' = V_GB - V_T0 + φ_F + γ√φ_F (flatband reference).
        let vgp = vgb.sub(vt0).add_c(tc.v_fb_shift);
        let s_acc = 2.0 * phi_t;
        let vgp_pos = vgp.softplus(s_acc);
        let vgp_neg = vgp_pos.sub(vgp); // >= 0 in accumulation

        // Smooth pinch-off potential V_P >= -φ_F using r = sqrt(V_G'+ + (γ/2)^2) - γ/2.
        let r_pinch = vgp_pos.add_c(0.25 * gamma * gamma).sqrt().add_c(-0.5 * gamma);
        let vp = r_pinch.mul(r_pinch).add_c(-phi_f);

        // Slope factor n = 1 + γ / (2 √(φ_F + V_P + 4 φ_t²_reg)) = 1 + γ / (2 √(r² + 4 φ_t²)).
        let r_n = r_pinch.mul(r_pinch).add_c(4.0 * phi_t * phi_t).sqrt();
        let n_slope = Dual3::c(1.0).add(Dual3::c(0.5 * gamma).div(r_n));

        // Mobility temperature and vertical-field degradation.
        let vod = vp.sub(vs_min).softplus(2.0 * phi_t);
        let mu_eff = Dual3::c(tc.mu_t).div(Dual3::c(1.0).add(vod.scale(self.theta.max(0.0))));

        // Velocity saturation via smooth V_DS,sat ensuring g_ds > 0 everywhere.
        let (vs_eff, vd_eff, denom) = if tc.inv_2vsat_l > 0.0 {
            let vc = mu_eff.scale(tc.inv_2vsat_l); // 1 / V_C
            let vod_sat = Dual3::c(6.0 * phi_t).add(vp.sub(vs_min).add_c(-6.0 * phi_t).softplus(2.0 * phi_t));
            let rad = Dual3::c(1.0).add(vod_sat.mul(vc).scale(2.0)).sqrt();
            let vdsat = vod_sat.scale(2.0).div(Dual3::c(1.0).add(rad));
            let ds = 0.02;
            let p_sum = vds.add(vdsat);
            let p_dif = vds.sub(vdsat);
            let v_clamp = p_sum.mul(p_sum).add_c(ds * ds).sqrt().sub(p_dif.mul(p_dif).add_c(ds * ds).sqrt()).scale(0.5);
            let v_clamp_abs = v_clamp.smooth_abs(dv);
            let r_vc = v_clamp.mul(v_clamp).add_c(dv * dv).sqrt();
            let vs_e = vs_min.add(r_vc.sub(v_clamp).scale(0.5));
            let vd_e = vs_min.add(r_vc.add(v_clamp).scale(0.5));
            let den = Dual3::c(1.0).add(mu_eff.mul(v_clamp_abs).scale(tc.inv_2vsat_l));
            (vs_e, vd_e, den)
        } else {
            (vsb, vdb, Dual3::c(1.0))
        };

        // Normalized forward & reverse inversion currents i_f, i_r = ln²(1 + exp((V_P - V)/2φ_t)).
        let uf = vp.sub(vs_eff).scale(tc.inv_2phi_t);
        let ur = vp.sub(vd_eff).scale(tc.inv_2phi_t);
        let if_ = uf.ekv_f();
        let ir_ = ur.ekv_f();

        // Specific current I_S = 2 n μ_eff C_ox (W_eff / L_eff) φ_t².
        let i_spec = n_slope.mul(mu_eff).scale(tc.i_spec_pref);
        let clm = Dual3::c(1.0).add(vabs.scale(self.lambda.max(0.0)));
        let ids_int = i_spec.mul(if_.sub(ir_)).mul(clm).div(denom);

        // Ward-Dutton exact EKV channel charge densities q_f, q_r and normalized integrals.
        let qf = if_.add_c(0.25).sqrt().add_c(-0.5);
        let qr = ir_.add_c(0.25).sqrt().add_c(-0.5);
        let sq = qf.add(qr).add_c(1.0);
        let qf2 = qf.mul(qf);
        let qr2 = qr.mul(qr);
        let qfr = qf.mul(qr);
        let qi_bar = qf2.add(qfr).add(qr2).scale(2.0 / 3.0).add(qf.add(qr).scale(0.5)).div(sq);
        let deg3 = qf2
            .mul(qf)
            .scale(2.0)
            .add(qf2.mul(qr).scale(4.0))
            .add(qf.mul(qr2).scale(6.0))
            .add(qr2.mul(qr).scale(3.0))
            .scale(2.0 / 15.0);
        let deg2 = qf2.scale(5.0).add(qfr.scale(10.0)).add(qr2.scale(9.0)).scale(1.0 / 12.0);
        let deg1 = qf.add(qr.scale(2.0)).scale(1.0 / 6.0);
        let qd_bar = deg3.add(deg2).add(deg1).div(sq.mul(sq));
        let qs_bar = qi_bar.sub(qd_bar);

        let pref = n_slope.scale(-2.0 * cox_tot * phi_t);
        let q_i_int = pref.mul(qi_bar);
        let q_d_int = pref.mul(qd_bar);
        let q_s_int = pref.mul(qs_bar);
        let n_m1_over_n = Dual3::c(1.0).sub(Dual3::c(1.0).div(n_slope));
        let q_b_int =
            n_m1_over_n.mul(q_i_int).scale(-1.0).sub(r_pinch.scale(cox_tot * gamma)).add(vgp_neg.scale(cox_tot));
        let q_g_int = q_i_int.add(q_b_int).scale(-1.0);

        // Extrinsic overlap charges (conserved pairwise across G-S, G-D, G-B).
        let q_gso = vgb.sub(vsb).scale(tc.c_gso);
        let q_gdo = vgb.sub(vdb).scale(tc.c_gdo);
        let q_gbo = vgb.scale(tc.c_gbo);

        let qd_tot_int = q_d_int.sub(q_gdo);
        let qg_tot_int = q_g_int.add(q_gso).add(q_gdo).add(q_gbo);
        let qs_tot_int = q_s_int.sub(q_gso);
        let qb_tot_int = q_b_int.sub(q_gbo);

        // Body diodes (B->S and B->D in NMOS; S->B and D->B in PMOS) and junction depletion caps.
        let v_jbs = -vsb.v;
        let v_jbd = -vdb.v;
        let is_b = tc.is_b;
        let nvt_b = tc.nvt_b;
        let (i_bs_int, g_bs) = if is_b > 0.0 {
            let (e, de) = exp_safe(v_jbs / nvt_b);
            (is_b * (e - 1.0) + GMIN * v_jbs, is_b / nvt_b * de + GMIN)
        } else {
            (GMIN * v_jbs, GMIN)
        };
        let (i_bd_int, g_bd) = if is_b > 0.0 {
            let (e, de) = exp_safe(v_jbd / nvt_b);
            (is_b * (e - 1.0) + GMIN * v_jbd, is_b / nvt_b * de + GMIN)
        } else {
            (GMIN * v_jbd, GMIN)
        };

        let (q_jbs, c_jbs) = pn_depletion(v_jbs, tc.c_jbs0, self.vj_b, self.mj_b, self.fc);
        let (q_jbd, c_jbd) = pn_depletion(v_jbd, tc.c_jbd0, self.vj_b, self.mj_b, self.fc);

        // Assemble physical currents INTO [d, g, s, b] and DC Jacobian.
        // Note: I_phys = p * I_int, V_int = p * V_phys => ∂I_phys/∂V_phys = +∂I_int/∂V_int!
        let ids_phys = p * ids_int.v;
        let i_bs_phys = p * i_bs_int;
        let i_bd_phys = p * i_bd_int;

        let i_dc = [ids_phys - i_bd_phys, 0.0, -ids_phys - i_bs_phys, i_bs_phys + i_bd_phys];

        let g_chan_d = ids_int.grad4();
        let mut g_mat = [[0.0; 4]; 4];
        for m in 0..4 {
            g_mat[0][m] = g_chan_d[m];
            g_mat[2][m] = -g_chan_d[m];
        }
        // Body diode conductance stamps: i_bs flows B->S (int), i_bd flows B->D (int).
        g_mat[3][3] += g_bs + g_bd;
        g_mat[3][2] -= g_bs;
        g_mat[2][3] -= g_bs;
        g_mat[2][2] += g_bs;
        g_mat[3][0] -= g_bd;
        g_mat[0][3] -= g_bd;
        g_mat[0][0] += g_bd;

        // Assemble physical charges and 4x4 capacitance matrix for [d, g, s, b].
        // q_jbs sits on (B -> S): Q_B += p * q_jbs, Q_S -= p * q_jbs.
        let q_d_phys = p * (qd_tot_int.v - q_jbd);
        let q_g_phys = p * qg_tot_int.v;
        let q_s_phys = p * (qs_tot_int.v - q_jbs);
        let q_b_phys = p * (qb_tot_int.v + q_jbs + q_jbd);
        // Re-balance q_g_phys slightly? No: qg_tot + qd_tot + qs_tot + qb_tot == 0 identically!
        // Still guard exact sum to zero:
        let q = [q_d_phys, q_g_phys, q_s_phys, q_b_phys];

        let mut cap = [qd_tot_int.grad4(), qg_tot_int.grad4(), qs_tot_int.grad4(), qb_tot_int.grad4()];
        // Add junction depletion capacitances c_jbs (B-S) and c_jbd (B-D):
        cap[3][3] += c_jbs + c_jbd;
        cap[3][2] -= c_jbs;
        cap[2][3] -= c_jbs;
        cap[2][2] += c_jbs;
        cap[3][0] -= c_jbd;
        cap[0][3] -= c_jbd;
        cap[0][0] += c_jbd;

        let p_diss =
            ((vd - vs) * ids_phys).max(0.0) + ((vb - vs) * i_bs_phys).max(0.0) + ((vb - vd) * i_bd_phys).max(0.0);

        EkvmosEval {
            ids: ids_phys,
            i_bs: i_bs_phys,
            i_bd: i_bd_phys,
            i_dc,
            g_mat,
            gm: g_chan_d[1].abs(),
            gds: g_chan_d[0],
            gmb: g_chan_d[3].abs(),
            vp: vp.v,
            n_slope: n_slope.v,
            i_spec: i_spec.v,
            i_f: if_.v,
            i_r: ir_.v,
            q_i: p * q_i_int.v,
            q_d: p * q_d_int.v,
            q_s: p * q_s_int.v,
            q_b: p * q_b_int.v,
            q_g: p * q_g_int.v,
            q,
            cap,
            p_diss,
        }
    }
}

/// Runtime Newton and transient integration state of an EKV v2.6 MOSFET.
#[derive(Clone, Debug)]
pub struct EkvmosState {
    pub params: EkvmosParams,
    /// MNA node indices `[d, g, s, b]`.
    pub nodes: [Node; 4],
    /// Junction temperature [°C].
    pub tj: f64,
    /// Peak junction temperature [°C].
    pub tj_max: f64,
    /// Optional thermal node (self-heating or external thermal network).
    pub heat: Option<Heat>,
    /// Current Newton operating-point terminal voltages `[vd, vg, vs, vb]` [V].
    pub v_op: [f64; 4],
    /// Latest evaluation at `v_op`.
    pub eval: EkvmosEval,
    /// Cached temperature/geometry constants at `temp_cache.tj`.
    temp_cache: EkvmosTempCache,
    /// Terminal charges at the start of the current stage `t_0` [C].
    pub q0: [f64; 4],
    /// Terminal charges at the previous point `t_{-1}` (BDF2 history) [C].
    pub qm: [f64; 4],
    /// Capacitive terminal currents `dQ_k/dt` at `t_0` (trapezoidal history) [A].
    pub iq0: [f64; 4],
    /// Committed total terminal currents `[d, g, s, b]` [A].
    pub i_term: [f64; 4],
    /// Committed conduction energy [J].
    pub e_diss: f64,
}

impl EkvmosState {
    /// Initializes a MOSFET at zero bias and ambient temperature `t_amb` [°C].
    pub fn new(params: EkvmosParams, nodes: [Node; 4], t_amb: f64) -> Self {
        let temp_cache = params.temp_cache(t_amb);
        let eval = params.eval_with_cache([0.0; 4], &temp_cache);
        Self {
            params,
            nodes,
            tj: t_amb,
            tj_max: t_amb,
            heat: None,
            v_op: [0.0; 4],
            eval,
            temp_cache,
            q0: [0.0; 4],
            qm: [0.0; 4],
            iq0: [0.0; 4],
            i_term: [0.0; 4],
            e_diss: 0.0,
        }
    }

    #[inline]
    fn ensure_temp_cache(&mut self) -> bool {
        if self.temp_cache.tj != self.tj {
            self.temp_cache = self.params.temp_cache(self.tj);
            true
        } else {
            false
        }
    }

    /// Applies SPICE latent-device bypass and voltage limiting (`fetlim`, `limvds`, `pnjlim`) to
    /// trial node voltages `v_trial = [vd, vg, vs, vb]`, updating `eval` only when `v_trial` or
    /// `tj` moved beyond `(reltol, abstol)`. Returns `true` if voltage limiting clipped `v_trial`.
    pub fn update_newton_tol(&mut self, v_trial: [f64; 4], reltol: f64, abstol: f64) -> bool {
        let temp_changed = self.ensure_temp_cache();
        if !temp_changed {
            let mut unchanged = true;
            for k in 0..4 {
                let tol = abstol + reltol * v_trial[k].abs().max(self.v_op[k].abs());
                if (v_trial[k] - self.v_op[k]).abs() > tol {
                    unchanged = false;
                    break;
                }
            }
            if unchanged {
                return false;
            }
        }
        let tc = self.temp_cache;
        let p = tc.p;
        let vt0 = tc.vt0_base;
        let nvt = tc.nvt_b;
        let vcrit = tc.vcrit_b;

        // Work in internal polarity (p = +1 NMOS, -1 PMOS) anchored at bulk voltage vb_new.
        let vb = v_trial[3];
        let vdb_old = p * (self.v_op[0] - self.v_op[3]);
        let vgb_old = p * (self.v_op[1] - self.v_op[3]);
        let vsb_old = p * (self.v_op[2] - self.v_op[3]);

        let vdb_new = p * (v_trial[0] - vb);
        let vgb_new = p * (v_trial[1] - vb);
        let vsb_new = p * (v_trial[2] - vb);

        let vds_old = vdb_old - vsb_old;
        let (vdb_lim, vgb_lim, vsb_lim) = if vds_old >= 0.0 {
            let vgs = fetlim(vgb_new - vsb_new, vgb_old - vsb_old, vt0);
            let vds = limvds(vdb_new - vsb_new, vds_old);
            let vbs = pnjlim(-vsb_new, -vsb_old, nvt, vcrit);
            let vsb_l = -vbs;
            (vsb_l + vds, vsb_l + vgs, vsb_l)
        } else {
            let vgd = fetlim(vgb_new - vdb_new, vgb_old - vdb_old, vt0);
            let vsd = limvds(vsb_new - vdb_new, -vds_old);
            let vbd = pnjlim(-vdb_new, -vdb_old, nvt, vcrit);
            let vdb_l = -vbd;
            (vdb_l, vdb_l + vgd, vdb_l + vsd)
        };

        let v_next = [vb + p * vdb_lim, vb + p * vgb_lim, vb + p * vsb_lim, vb];
        let limited = (v_next[0] - v_trial[0]).abs() > 1e-12
            || (v_next[1] - v_trial[1]).abs() > 1e-12
            || (v_next[2] - v_trial[2]).abs() > 1e-12;
        self.v_op = v_next;
        self.eval = self.params.eval_with_cache(self.v_op, &tc);
        limited
    }

    /// Applies SPICE voltage limiting (`fetlim`, `limvds`, `pnjlim`) to trial node voltages
    /// `v_trial = [vd, vg, vs, vb]` and updates the Newton linearization point `eval`.
    pub fn update_newton(&mut self, v_trial: [f64; 4]) {
        let _ = self.update_newton_tol(v_trial, 1e-7, 1e-10);
    }

    /// Synchronizes `v_op` and `eval` with converged MNA node voltages `[vd, vg, vs, vb]`,
    /// skipping re-evaluation when already evaluated at the exact same `(v, tj)`.
    pub fn sync_voltages(&mut self, v: [f64; 4]) {
        let temp_changed = self.ensure_temp_cache();
        if !temp_changed && self.v_op == v {
            return;
        }
        self.v_op = v;
        self.eval = self.params.eval_with_cache(v, &self.temp_cache);
    }

    /// Synchronizes `v_op` and `eval` only when `(v, tj)` differs from the last evaluation beyond
    /// `(reltol, abstol)`.
    pub fn sync_voltages_tol(&mut self, v: [f64; 4], reltol: f64, abstol: f64) {
        let temp_changed = self.ensure_temp_cache();
        if !temp_changed {
            let mut unchanged = true;
            for k in 0..4 {
                let tol = abstol + reltol * v[k].abs().max(self.v_op[k].abs());
                if (v[k] - self.v_op[k]).abs() > tol {
                    unchanged = false;
                    break;
                }
            }
            if unchanged {
                return;
            }
        }
        self.v_op = v;
        self.eval = self.params.eval_with_cache(v, &self.temp_cache);
    }

    /// Computes `(Y_4x4, rhs_4)` MNA companion stamp for `[d, g, s, b]`.
    /// Pass `None` for DC operating point, `Some(cf)` for transient integration.
    pub fn companion_stamp(&self, cf: Option<Coef>) -> ([[f64; 4]; 4], [f64; 4]) {
        let ev = &self.eval;
        let mut y = ev.g_mat;
        let mut i_tot_op = ev.i_dc;
        if let Some(c) = cf {
            for k in 0..4 {
                let iq = c.a0 * ev.q[k] + c.a1 * self.q0[k] + c.a2 * self.qm[k] + c.b1 * self.iq0[k];
                i_tot_op[k] += iq;
                for m in 0..4 {
                    y[k][m] += c.a0 * ev.cap[k][m];
                }
            }
        }
        let mut rhs = [0.0; 4];
        for k in 0..4 {
            let mut lin = 0.0;
            for m in 0..4 {
                lin += y[k][m] * self.v_op[m];
            }
            rhs[k] = lin - i_tot_op[k];
        }
        (y, rhs)
    }

    /// Stamps the linearized MOSFET into an `MnaSink`.
    pub fn stamp<S: MnaSink>(&self, sink: &mut S, cf: Option<Coef>) {
        let (y, rhs) = self.companion_stamp(cf);
        for k in 0..4 {
            sink.add_rhs(self.nodes[k], rhs[k]);
            for m in 0..4 {
                sink.add_mat(self.nodes[k], self.nodes[m], y[k][m]);
            }
        }
    }

    /// Small-signal 4×4 AC admittance matrix `Y(jω) = G + jω C`.
    pub fn ac_admittance(&self, omega: f64) -> [[Complex64; 4]; 4] {
        let mut y = [[Complex64::new(0.0, 0.0); 4]; 4];
        for k in 0..4 {
            for m in 0..4 {
                y[k][m] = Complex64::new(self.eval.g_mat[k][m], omega * self.eval.cap[k][m]);
            }
        }
        y
    }

    /// Re-initializes capacitive current derivatives after a switching discontinuity.
    pub fn refresh_derivs(&mut self, v: [f64; 4], cf_be: Coef) {
        self.sync_voltages_tol(v, 1e-7, 1e-10);
        for k in 0..4 {
            self.iq0[k] = cf_be.a0 * (self.eval.q[k] - self.q0[k]);
        }
    }

    /// Commits a solved stage of length `h` at converged node voltages `v = [vd, vg, vs, vb]`.
    pub fn commit(&mut self, v: [f64; 4], h: f64, cf: Coef, t_amb: f64) {
        self.sync_voltages_tol(v, 1e-7, 1e-10);
        let q1 = self.eval.q;
        for k in 0..4 {
            let iq = cf.a0 * q1[k] + cf.a1 * self.q0[k] + cf.a2 * self.qm[k] + cf.b1 * self.iq0[k];
            self.i_term[k] = self.eval.i_dc[k] + iq;
            self.qm[k] = self.q0[k];
            self.q0[k] = q1[k];
            self.iq0[k] = iq;
        }
        let p = self.eval.p_diss;
        self.e_diss += p * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p, h, t_amb);
            self.tj = hh.t;
            self.tj_max = self.tj_max.max(self.tj);
        }
    }

    /// Independent charge LTE slots `(Q_k, dQ_k/dt)` for `[d, g, s]` (since `Q_b` is linearly dependent).
    pub fn lte_slots(&self) -> [(f64, f64); 3] {
        [(self.q0[0], self.iq0[0]), (self.q0[1], self.iq0[1]), (self.q0[2], self.iq0[2])]
    }
}

// ===========================================================================
// 2. TRANSPORT EBERS-MOLL / GUMMEL-POON BJT
// ===========================================================================

/// Transport Ebers-Moll / Gummel-Poon BJT parameters (`el_npn`, `el_pnp`).
#[derive(Clone, Debug, PartialEq)]
pub struct BjtParams {
    /// `false` for NPN, `true` for PNP.
    pub is_pnp: bool,
    /// Transport saturation current at `t_nom` [A].
    pub is0: f64,
    /// Ideal maximum forward current gain `β_F` [-].
    pub bf: f64,
    /// Ideal maximum reverse current gain `β_R` [-].
    pub br: f64,
    /// Forward emission coefficient `N_F` [-].
    pub nf: f64,
    /// Reverse emission coefficient `N_R` [-].
    pub nr: f64,
    /// Forward Early voltage `V_AF` [V] (`<= 0` means infinite).
    pub vaf: f64,
    /// Reverse Early voltage `V_AR` [V] (`<= 0` means infinite).
    pub var: f64,
    /// Forward knee current for high-level injection `I_KF` [A] (`<= 0` means infinite).
    pub ikf: f64,
    /// Reverse knee current for high-level injection `I_KR` [A] (`<= 0` means infinite).
    pub ikr: f64,
    /// Ohmic base resistance `R_B` [Ω].
    pub rb: f64,
    /// Ohmic collector resistance `R_C` [Ω].
    pub rc: f64,
    /// Ohmic emitter resistance `R_E` [Ω].
    pub re: f64,
    /// Zero-bias base-emitter depletion capacitance `C_je` [F].
    pub cje: f64,
    /// Base-emitter built-in potential `V_je` [V].
    pub vje: f64,
    /// Base-emitter grading exponent `M_je` [-].
    pub mje: f64,
    /// Zero-bias base-collector depletion capacitance `C_jc` [F].
    pub cjc: f64,
    /// Base-collector built-in potential `V_jc` [V].
    pub vjc: f64,
    /// Base-collector grading exponent `M_jc` [-].
    pub mjc: f64,
    /// Forward depletion linearization factor `f_c` [-].
    pub fc: f64,
    /// Forward transit time `τ_F` [s].
    pub tf: f64,
    /// Reverse transit time `τ_R` [s].
    pub tr: f64,
    /// Energy bandgap `E_g` [eV].
    pub eg: f64,
    /// Saturation current temperature exponent `XTI` [-].
    pub xti: f64,
    /// Forward beta temperature exponent `XTB` [-].
    pub xtb: f64,
    /// Nominal reference temperature [°C].
    pub t_nom: f64,
}

impl BjtParams {
    /// Generic small-signal NPN (2N3904 class).
    pub fn small_signal_npn() -> Self {
        Self {
            is_pnp: false,
            is0: 1.0e-14,
            bf: 150.0,
            br: 2.0,
            nf: 1.0,
            nr: 1.0,
            vaf: 100.0,
            var: 0.0,
            ikf: 0.1,
            ikr: 0.0,
            rb: 10.0,
            rc: 1.0,
            re: 0.5,
            cje: 4.0e-12,
            vje: 0.75,
            mje: 0.33,
            cjc: 2.0e-12,
            vjc: 0.75,
            mjc: 0.33,
            fc: 0.5,
            tf: 2.0e-10,
            tr: 5.0e-9,
            eg: 1.11,
            xti: 3.0,
            xtb: 1.5,
            t_nom: 25.0,
        }
    }

    /// Generic fast-switching NPN (2N2222 / high-speed class).
    pub fn fast_switch_npn() -> Self {
        Self {
            is0: 2.0e-14,
            bf: 200.0,
            br: 4.0,
            ikf: 0.5,
            rb: 5.0,
            rc: 0.4,
            re: 0.2,
            cje: 8.0e-12,
            cjc: 3.0e-12,
            tf: 1.0e-10,
            tr: 2.0e-9,
            ..Self::small_signal_npn()
        }
    }

    /// Generic small-signal PNP (2N3906 class).
    pub fn small_signal_pnp() -> Self {
        Self { is_pnp: true, bf: 120.0, vaf: 80.0, ..Self::small_signal_npn() }
    }

    pub fn preset(name: &str) -> Option<Self> {
        Some(match name {
            "Generic Small-Signal NPN" => Self::small_signal_npn(),
            "Generic Fast-Switch NPN" => Self::fast_switch_npn(),
            "Generic Small-Signal PNP" => Self::small_signal_pnp(),
            _ => return None,
        })
    }

    #[inline]
    fn polarity(&self) -> f64 {
        if self.is_pnp { -1.0 } else { 1.0 }
    }

    /// Evaluates the intrinsic Gummel-Poon core given signed junction voltages
    /// `v_bep = p·(V_B' - V_E')` and `v_bcp = p·(V_B' - V_C')` [V] at `tj_c` [°C].
    pub fn eval_intrinsic(&self, vc_p: f64, vb_p: f64, ve_p: f64, tj_c: f64) -> BjtEval {
        let p = self.polarity();
        let vbe = p * (vb_p - ve_p);
        let vbc = p * (vb_p - vc_p);

        let tk = (tj_c + K0).max(1.0);
        let tref = (self.t_nom + K0).max(1.0);
        let vt = VT_PER_K * tk;
        let vt_ref = VT_PER_K * tref;
        let tr = tk / tref;

        let expo = (-self.eg / vt + self.eg / vt_ref).clamp(-100.0, 100.0);
        let is_t = self.is0 * tr.powf(self.xti) * expo.exp();
        let bf_t = (self.bf * tr.powf(self.xtb)).max(1e-3);
        let br_t = self.br.max(1e-3);

        let nvtf = self.nf.max(0.1) * vt;
        let nvtr = self.nr.max(0.1) * vt;
        let (ef, def) = exp_safe(vbe / nvtf);
        let (er, der) = exp_safe(vbc / nvtr);

        let i_f = is_t * (ef - 1.0);
        let di_f = is_t * def / nvtf;
        let i_r = is_t * (er - 1.0);
        let di_r = is_t * der / nvtr;

        // Early factor q_1 = 1 / smooth_max(1 - vbc/V_AF - vbe/V_AR, 0.1).
        let inv_vaf = if self.vaf > 0.0 { 1.0 / self.vaf } else { 0.0 };
        let inv_var = if self.var > 0.0 { 1.0 / self.var } else { 0.0 };
        let uq = 1.0 - vbc * inv_vaf - vbe * inv_var;
        let (sp_uq, duq) = softplus_val_der(uq - 0.1, 0.02);
        let uq_pos = 0.1 + sp_uq;
        let q1 = 1.0 / uq_pos;
        let dq1_dvbe = q1 * q1 * duq * inv_var;
        let dq1_dvbc = q1 * q1 * duq * inv_vaf;

        // High-level injection q_2 = I_F / I_KF + I_R / I_KR.
        let inv_ikf = if self.ikf > 0.0 { 1.0 / self.ikf } else { 0.0 };
        let inv_ikr = if self.ikr > 0.0 { 1.0 / self.ikr } else { 0.0 };
        let q2 = i_f * inv_ikf + i_r * inv_ikr;
        let dq2_dvbe = di_f * inv_ikf;
        let dq2_dvbc = di_r * inv_ikr;

        let (rad_val, drad) = softplus_val_der(1.0 + 4.0 * q2 - 1e-6, 1e-4);
        let sq = (1e-6 + rad_val).sqrt();
        let dsq_dq2 = 2.0 * drad / sq;

        let qb = 0.5 * q1 * (1.0 + sq);
        let dqb_dvbe = 0.5 * dq1_dvbe * (1.0 + sq) + 0.5 * q1 * dsq_dq2 * dq2_dvbe;
        let dqb_dvbc = 0.5 * dq1_dvbc * (1.0 + sq) + 0.5 * q1 * dsq_dq2 * dq2_dvbc;

        // Transport currents in internal NPN coordinates:
        let inv_qb = 1.0 / qb;
        let inv_qb2 = inv_qb * inv_qb;
        let ic_int = (i_f - i_r) * inv_qb - i_r / br_t;
        let ib_int = i_f / bf_t + i_r / br_t;
        let ie_int = -(ic_int + ib_int);

        let dic_dvbe = (di_f * qb - (i_f - i_r) * dqb_dvbe) * inv_qb2 + GMIN;
        let dic_dvbc = (-di_r * qb - (i_f - i_r) * dqb_dvbc) * inv_qb2 - di_r / br_t - GMIN;
        let dib_dvbe = di_f / bf_t + GMIN;
        let dib_dvbc = di_r / br_t + GMIN;

        // Map internal (vbe, vbc) -> terminal [c', b', e'] derivatives.
        // Because I_phys = p * I_int and V_int = p * V_phys, p^2 = 1 preserves Jacobian signs.
        let mut g_mat = [
            [-dic_dvbc, dic_dvbe + dic_dvbc, -dic_dvbe],
            [-dib_dvbc, dib_dvbe + dib_dvbc, -dib_dvbe],
            [dic_dvbc + dib_dvbc, -(dic_dvbe + dic_dvbc + dib_dvbe + dib_dvbc), dic_dvbe + dib_dvbe],
        ];
        // Add tiny GMIN shunts to ensure non-singularity when completely cut off.
        g_mat[0][0] += GMIN;
        g_mat[0][2] -= GMIN;
        g_mat[2][0] -= GMIN;
        g_mat[2][2] += GMIN;

        // Junction depletion + transit charges:
        let (qje, cje_j) = pn_depletion(vbe, self.cje.max(0.0), self.vje.max(0.1), self.mje, self.fc);
        let (qjc, cjc_j) = pn_depletion(vbc, self.cjc.max(0.0), self.vjc.max(0.1), self.mjc, self.fc);
        let q_be_int = self.tf.max(0.0) * i_f + qje;
        let q_bc_int = self.tr.max(0.0) * i_r + qjc;
        let c_be = self.tf.max(0.0) * di_f + cje_j;
        let c_bc = self.tr.max(0.0) * di_r + cjc_j;

        // Physical charges on [c', b', e']:
        let q = [-p * q_bc_int, p * (q_be_int + q_bc_int), -p * q_be_int];
        let cap = [[c_bc, -c_bc, 0.0], [-c_bc, c_be + c_bc, -c_be], [0.0, -c_be, c_be]];

        let ic = p * ic_int;
        let ib = p * ib_int;
        let ie = p * ie_int;
        let p_diss = (vb_p - ve_p) * ib + (vc_p - ve_p) * ic;

        BjtEval {
            vbe,
            vbc,
            i_f,
            i_r,
            q1,
            q2,
            q_b: qb,
            ic,
            ib,
            ie,
            i_dc: [ic, ib, ie],
            g_mat,
            gm: dic_dvbe,
            gpi: dib_dvbe,
            gmu: dib_dvbc,
            go: -dic_dvbc,
            q_be: p * q_be_int,
            q_bc: p * q_bc_int,
            c_be,
            c_bc,
            q,
            cap,
            p_diss: p_diss.max(0.0),
            v_int: [vc_p, vb_p, ve_p],
        }
    }

    /// Solves external terminal KVL with ohmic `rc, rb, re` (`V_k' = V_k - I_k R_k`) in DC and
    /// computes the exact 3×3 Schur-complement external conductance matrix `G_ext = ∂I / ∂V_ext`.
    pub fn eval_with_ohmic(&self, vc: f64, vb: f64, ve: f64, tj_c: f64, v_int_guess: [f64; 3]) -> BjtEval {
        if self.rc <= 0.0 && self.rb <= 0.0 && self.re <= 0.0 {
            return self.eval_intrinsic(vc, vb, ve, tj_c);
        }
        let r = [self.rc.max(0.0), self.rb.max(0.0), self.re.max(0.0)];
        let v_ext = [vc, vb, ve];
        let mut vi = v_int_guess;
        let p = self.polarity();
        let vt = thermal_voltage(tj_c);
        for _ in 0..30 {
            let ev = self.eval_intrinsic(vi[0], vi[1], vi[2], tj_c);
            // Residual F_k = vi_k - v_ext_k + r_k * i_dc_k(vi) = 0
            let res = [
                vi[0] - v_ext[0] + r[0] * ev.i_dc[0],
                vi[1] - v_ext[1] + r[1] * ev.i_dc[1],
                vi[2] - v_ext[2] + r[2] * ev.i_dc[2],
            ];
            let max_r = res[0].abs().max(res[1].abs()).max(res[2].abs());
            if max_r < 1e-13 {
                break;
            }
            // M = I + diag(r) * G_int
            let mut m = [[0.0; 3]; 3];
            for k in 0..3 {
                for j in 0..3 {
                    m[k][j] = (if k == j { 1.0 } else { 0.0 }) + r[k] * ev.g_mat[k][j];
                }
            }
            if let Some(dv) = solve_3x3(m, [-res[0], -res[1], -res[2]]) {
                let next = [vi[0] + dv[0], vi[1] + dv[1], vi[2] + dv[2]];
                // Gentle junction step damping on B-E and B-C
                let vbe_o = p * (vi[1] - vi[2]);
                let vbc_o = p * (vi[1] - vi[0]);
                let vbe_n = p * (next[1] - next[2]);
                let vbc_n = p * (next[1] - next[0]);
                let max_dv = 5.0 * vt;
                let s = ((vbe_n - vbe_o).abs().max((vbc_n - vbc_o).abs()) / max_dv).max(1.0);
                vi = [vi[0] + dv[0] / s, vi[1] + dv[1] / s, vi[2] + dv[2] / s];
            } else {
                break;
            }
        }
        let mut ev = self.eval_intrinsic(vi[0], vi[1], vi[2], tj_c);
        // External Jacobian: dvi/dv_ext = (I + R * G_int)^{-1} => G_ext = G_int * dvi/dv_ext
        let mut m = [[0.0; 3]; 3];
        for k in 0..3 {
            for j in 0..3 {
                m[k][j] = (if k == j { 1.0 } else { 0.0 }) + r[k] * ev.g_mat[k][j];
            }
        }
        let mut g_ext = ev.g_mat;
        for col in 0..3 {
            let mut e = [0.0; 3];
            e[col] = 1.0;
            if let Some(dvi) = solve_3x3(m, e) {
                for row in 0..3 {
                    g_ext[row][col] = ev.g_mat[row][0] * dvi[0] + ev.g_mat[row][1] * dvi[1] + ev.g_mat[row][2] * dvi[2];
                }
            }
        }
        ev.g_mat = g_ext;
        ev.p_diss = ((vb - ve) * ev.ib + (vc - ve) * ev.ic).max(0.0);
        ev
    }
}

#[inline]
fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    let x0 = (b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]))
        * inv;
    let x1 = (a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2]) - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]))
        * inv;
    let x2 = (a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1]) - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        * inv;
    Some([x0, x1, x2])
}

/// Evaluation snapshot of a BJT in `[c, b, e]` order.
#[derive(Clone, Copy, Debug)]
pub struct BjtEval {
    /// Signed internal `vbe` (`V_B'-V_E'` for NPN, `V_E'-V_B'` for PNP) [V].
    pub vbe: f64,
    /// Signed internal `vbc` (`V_B'-V_C'` for NPN, `V_C'-V_B'` for PNP) [V].
    pub vbc: f64,
    pub i_f: f64,
    pub i_r: f64,
    pub q1: f64,
    pub q2: f64,
    pub q_b: f64,
    /// Terminal currents into `[c, b, e]` [A].
    pub ic: f64,
    pub ib: f64,
    pub ie: f64,
    pub i_dc: [f64; 3],
    /// 3×3 DC conductance matrix `∂I_k / ∂V_m` [S] for `[c, b, e]`.
    pub g_mat: [[f64; 3]; 3],
    pub gm: f64,
    pub gpi: f64,
    pub gmu: f64,
    pub go: f64,
    /// Junction + diffusion charges `Q_BE, Q_BC` [C] and capacitances `C_be, C_bc` [F].
    pub q_be: f64,
    pub q_bc: f64,
    pub c_be: f64,
    pub c_bc: f64,
    /// Terminal charges `[Q_c, Q_b, Q_e]` [C] (`Q_c + Q_b + Q_e == 0`).
    pub q: [f64; 3],
    /// 3×3 capacitance matrix `∂Q_k / ∂V_m` [F].
    pub cap: [[f64; 3]; 3],
    pub p_diss: f64,
    /// Solved internal voltages `[vc', vb', ve']` [V].
    pub v_int: [f64; 3],
}

/// Runtime Newton and transient integration state of a BJT.
#[derive(Clone, Debug)]
pub struct BjtState {
    pub params: BjtParams,
    /// External terminal nodes `[c, b, e]`.
    pub nodes: [Node; 3],
    /// Optional internal nodes `[c', b', e']` (falls back to `nodes` if ohmic resistances are 0).
    pub int_nodes: [Node; 3],
    pub tj: f64,
    pub tj_max: f64,
    pub heat: Option<Heat>,
    /// Intrinsic operating point voltages `[vc', vb', ve']`.
    pub v_op: [f64; 3],
    pub eval: BjtEval,
    eval_tj: f64,
    pub q0: [f64; 3],
    pub qm: [f64; 3],
    pub iq0: [f64; 3],
    pub i_term: [f64; 3],
    pub e_diss: f64,
}

impl BjtState {
    /// Creates a BJT state. Pass `int_nodes = nodes` when ohmic resistors are 0 or stamped externally.
    pub fn new(params: BjtParams, nodes: [Node; 3], int_nodes: [Node; 3], t_amb: f64) -> Self {
        let eval = params.eval_intrinsic(0.0, 0.0, 0.0, t_amb);
        Self {
            params,
            nodes,
            int_nodes,
            tj: t_amb,
            tj_max: t_amb,
            heat: None,
            v_op: [0.0; 3],
            eval,
            eval_tj: t_amb,
            q0: [0.0; 3],
            qm: [0.0; 3],
            iq0: [0.0; 3],
            i_term: [0.0; 3],
            e_diss: 0.0,
        }
    }

    /// Characteristic total junction capacitance scale [F] (used for charge LTE tolerance scaling).
    #[inline]
    pub fn char_cap(&self) -> f64 {
        self.params.cje.max(0.0) + self.params.cjc.max(0.0)
    }

    /// Synchronizes `v_op` and `eval` on intrinsic nodes `[c', b', e']`, skipping re-evaluation if unchanged.
    pub fn sync_voltages_intrinsic(&mut self, v_int: [f64; 3]) {
        if self.eval_tj == self.tj && self.v_op == v_int {
            return;
        }
        self.v_op = v_int;
        self.eval = self.params.eval_intrinsic(v_int[0], v_int[1], v_int[2], self.tj);
        self.eval_tj = self.tj;
    }

    /// Updates the Newton operating point on internal nodes `v_int = [vc', vb', ve']` using `pnjlim`
    /// on both B-E and B-C junctions.
    pub fn update_newton_intrinsic(&mut self, v_int_trial: [f64; 3]) {
        let p = self.params.polarity();
        let tk = (self.tj + K0).max(1.0);
        let tref = (self.params.t_nom + K0).max(1.0);
        let vt = VT_PER_K * tk;
        let vt_ref = VT_PER_K * tref;
        let is_t = (self.params.is0
            * (tk / tref).powf(self.params.xti)
            * (-self.params.eg / vt + self.params.eg / vt_ref).clamp(-100.0, 100.0).exp())
        .max(1e-24);

        let vbe_old = p * (self.v_op[1] - self.v_op[2]);
        let vbc_old = p * (self.v_op[1] - self.v_op[0]);
        let vbe_new = p * (v_int_trial[1] - v_int_trial[2]);
        let vbc_new = p * (v_int_trial[1] - v_int_trial[0]);

        let nvtf = self.params.nf.max(0.1) * vt;
        let nvtr = self.params.nr.max(0.1) * vt;
        let vcrit_f = nvtf * (nvtf / (std::f64::consts::SQRT_2 * is_t)).ln();
        let vcrit_r = nvtr * (nvtr / (std::f64::consts::SQRT_2 * is_t)).ln();

        let vbe_lim = pnjlim(vbe_new, vbe_old, nvtf, vcrit_f);
        let vbc_lim = pnjlim(vbc_new, vbc_old, nvtr, vcrit_r);

        let vb = v_int_trial[1];
        self.v_op = [vb - p * vbc_lim, vb, vb - p * vbe_lim];
        self.eval = self.params.eval_intrinsic(self.v_op[0], self.v_op[1], self.v_op[2], self.tj);
        self.eval_tj = self.tj;
    }

    /// Computes `(Y_3x3, rhs_3)` stamp on `int_nodes` (`[c', b', e']`).
    pub fn companion_stamp_intrinsic(&self, cf: Option<Coef>) -> ([[f64; 3]; 3], [f64; 3]) {
        let ev = &self.eval;
        let mut y = ev.g_mat;
        let mut i_tot_op = ev.i_dc;
        if let Some(c) = cf {
            for k in 0..3 {
                let iq = c.a0 * ev.q[k] + c.a1 * self.q0[k] + c.a2 * self.qm[k] + c.b1 * self.iq0[k];
                i_tot_op[k] += iq;
                for m in 0..3 {
                    y[k][m] += c.a0 * ev.cap[k][m];
                }
            }
        }
        let mut rhs = [0.0; 3];
        for k in 0..3 {
            let lin = y[k][0] * self.v_op[0] + y[k][1] * self.v_op[1] + y[k][2] * self.v_op[2];
            rhs[k] = lin - i_tot_op[k];
        }
        (y, rhs)
    }

    /// Stamps ohmic terminal resistors (if distinct from `int_nodes`) and intrinsic Gummel-Poon core.
    pub fn stamp<S: MnaSink>(&self, sink: &mut S, cf: Option<Coef>) {
        let ohms = [self.params.rc, self.params.rb, self.params.re];
        for k in 0..3 {
            if self.nodes[k] != self.int_nodes[k] && ohms[k] > 0.0 {
                sink.add_cond(self.nodes[k], self.int_nodes[k], 1.0 / ohms[k].max(R_MIN));
            }
        }
        let (y, rhs) = self.companion_stamp_intrinsic(cf);
        for k in 0..3 {
            sink.add_rhs(self.int_nodes[k], rhs[k]);
            for m in 0..3 {
                sink.add_mat(self.int_nodes[k], self.int_nodes[m], y[k][m]);
            }
        }
    }

    pub fn ac_admittance_intrinsic(&self, omega: f64) -> [[Complex64; 3]; 3] {
        let mut y = [[Complex64::new(0.0, 0.0); 3]; 3];
        for k in 0..3 {
            for m in 0..3 {
                y[k][m] = Complex64::new(self.eval.g_mat[k][m], omega * self.eval.cap[k][m]);
            }
        }
        y
    }

    pub fn refresh_derivs(&mut self, v_int: [f64; 3], cf_be: Coef) {
        self.sync_voltages_intrinsic(v_int);
        for k in 0..3 {
            self.iq0[k] = cf_be.a0 * (self.eval.q[k] - self.q0[k]);
        }
    }

    /// Total dissipated power [W]: intrinsic core dissipation plus ohmic terminal resistor I²R
    /// losses when internal nodes are distinct from external nodes.
    pub fn total_power(&self) -> f64 {
        let ohmic = if self.nodes != self.int_nodes {
            self.params.rc * self.i_term[0].powi(2)
                + self.params.rb * self.i_term[1].powi(2)
                + self.params.re * self.i_term[2].powi(2)
        } else {
            0.0
        };
        self.eval.p_diss + ohmic
    }

    pub fn commit(&mut self, v_int: [f64; 3], v_ext: [f64; 3], h: f64, cf: Coef, t_amb: f64) {
        self.sync_voltages_intrinsic(v_int);
        let q1 = self.eval.q;
        for k in 0..3 {
            let iq = cf.a0 * q1[k] + cf.a1 * self.q0[k] + cf.a2 * self.qm[k] + cf.b1 * self.iq0[k];
            self.i_term[k] = self.eval.i_dc[k] + iq;
            self.qm[k] = self.q0[k];
            self.q0[k] = q1[k];
            self.iq0[k] = iq;
        }
        let _ = v_ext;
        let p = self.total_power();
        self.e_diss += p * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p, h, t_amb);
            self.tj = hh.t;
            self.tj_max = self.tj_max.max(self.tj);
        }
    }

    /// Independent charge LTE slots `(Q_c, dQ_c/dt)` and `(Q_e, dQ_e/dt)`.
    pub fn lte_slots(&self) -> [(f64, f64); 2] {
        [(self.q0[0], self.iq0[0]), (self.q0[2], self.iq0[2])]
    }
}

// ===========================================================================
// 3. UPGRADED SHOCKLEY DIODE
// ===========================================================================

/// Upgraded Shockley diode parameters (`el_diode`) with dynamic `φ_t(T)`, `I_s(T)`, optional
/// series resistance `R_s`, junction depletion + transit capacitance, and conduction power.
#[derive(Clone, Debug, PartialEq)]
pub struct ShockleyParams {
    pub is0: f64,
    pub n: f64,
    pub rs: f64,
    pub cj0: f64,
    pub vj: f64,
    pub m: f64,
    pub fc: f64,
    pub tt: f64,
    pub eg: f64,
    pub xti: f64,
    pub t_nom: f64,
}

impl Default for ShockleyParams {
    fn default() -> Self {
        Self {
            is0: 1.0e-12,
            n: 1.0,
            rs: 0.0,
            cj0: 0.0,
            vj: 0.7,
            m: 0.5,
            fc: 0.5,
            tt: 0.0,
            eg: 1.11,
            xti: 3.0,
            t_nom: 25.0,
        }
    }
}

/// Shockley diode runtime state (2-terminal, internal junction solved via 1D Newton when `rs > 0`).
#[derive(Clone, Debug)]
pub struct ShockleyState {
    pub params: ShockleyParams,
    pub a: Node,
    pub k: Node,
    pub tj: f64,
    pub tj_max: f64,
    pub heat: Option<Heat>,
    /// Internal junction voltage `V_j` [V] across `(a', k)`.
    pub vj_op: f64,
    /// Terminal voltage `V_AK` [V] at `vj_op`.
    pub vak_op: f64,
    /// DC diode current `I_D(V_j)` [A].
    pub id_dc: f64,
    /// Total terminal current `I_D + dQ_D/dt` [A].
    pub i_tot: f64,
    /// Junction small-signal conductance `g_j = dI_D/dV_j` [S].
    pub g_j: f64,
    /// Total terminal small-signal conductance `dI_tot/dV_AK` [S].
    pub g_eq: f64,
    /// Dynamic charge `Q_D = τ_t I_D + Q_j(V_j)` [C] and capacitance `C_d = dQ_D/dV_j` [F].
    pub q_d: f64,
    pub c_d: f64,
    pub q0: f64,
    pub qm: f64,
    pub iq0: f64,
    /// Instantaneous conduction power `P = V_j I_D + I_tot² R_s` [W] and integrated energy [J].
    pub p_cond: f64,
    pub e_cond: f64,
}

impl ShockleyState {
    pub fn new(params: ShockleyParams, a: Node, k: Node, t_amb: f64) -> Self {
        Self {
            params,
            a,
            k,
            tj: t_amb,
            tj_max: t_amb,
            heat: None,
            vj_op: 0.0,
            vak_op: 0.0,
            id_dc: 0.0,
            i_tot: 0.0,
            g_j: GMIN,
            g_eq: GMIN,
            q_d: 0.0,
            c_d: 0.0,
            q0: 0.0,
            qm: 0.0,
            iq0: 0.0,
            p_cond: 0.0,
            e_cond: 0.0,
        }
    }

    #[inline]
    fn eval_junction(&self, vj: f64) -> (f64, f64, f64, f64) {
        let p = &self.params;
        let vt = thermal_voltage(self.tj);
        let nvt = p.n.max(0.1) * vt;
        let is_t = shockley_is_temp(p.is0, self.tj, p.t_nom, p.n, p.eg, p.xti);
        let (e, de) = exp_safe(vj / nvt);
        let id = is_t * (e - 1.0) + GMIN * vj;
        let gj = is_t / nvt * de + GMIN;
        let (qj, cj) = pn_depletion(vj, p.cj0.max(0.0), p.vj.max(0.1), p.m, p.fc);
        let qd = p.tt.max(0.0) * id + qj;
        let cd = p.tt.max(0.0) * gj + cj;
        (id, gj, qd, cd)
    }

    /// Updates junction operating point for terminal voltage `v_ak = V(a) - V(k)` under DC (`None`)
    /// or transient companion (`Some(cf)`).
    pub fn update_newton(&mut self, v_ak: f64, cf: Option<Coef>) {
        let p = &self.params;
        let vt = thermal_voltage(self.tj);
        let nvt = p.n.max(0.1) * vt;
        let is_t = shockley_is_temp(p.is0, self.tj, p.t_nom, p.n, p.eg, p.xti).max(1e-24);
        let vcrit = nvt * (nvt / (std::f64::consts::SQRT_2 * is_t)).ln();
        let a0 = cf.map(|c| c.a0).unwrap_or(0.0);
        let h_q = cf.map(|c| c.a1 * self.q0 + c.a2 * self.qm + c.b1 * self.iq0).unwrap_or(0.0);

        if p.rs <= 0.0 {
            self.vj_op = pnjlim(v_ak, self.vj_op, nvt, vcrit);
            self.vak_op = self.vj_op;
            let (id, gj, qd, cd) = self.eval_junction(self.vj_op);
            self.id_dc = id;
            self.g_j = gj;
            self.q_d = qd;
            self.c_d = cd;
            let iq = if cf.is_some() { a0 * qd + h_q } else { 0.0 };
            self.i_tot = id + iq;
            self.g_eq = gj + a0 * cd;
        } else {
            // Solve F(vj) = vj + rs * (id(vj) + a0*qd(vj) + h_q) - v_ak = 0 (strictly monotone!)
            let rs = p.rs;
            let mut vj = self.vj_op;
            for _ in 0..30 {
                let (id, gj, qd, cd) = self.eval_junction(vj);
                let iq = if cf.is_some() { a0 * qd + h_q } else { 0.0 };
                let itot = id + iq;
                let gtot = gj + a0 * cd;
                let res = vj + rs * itot - v_ak;
                let df = 1.0 + rs * gtot;
                let vj_cand = vj - res / df;
                let vj_next = pnjlim(vj_cand, vj, nvt, vcrit);
                let done = (vj_next - vj).abs() <= 1e-13 * (1.0 + vj.abs());
                vj = vj_next;
                if done && res.abs() <= 1e-13 * (1.0 + v_ak.abs()) {
                    break;
                }
            }
            let (id, gj, qd, cd) = self.eval_junction(vj);
            let iq = if cf.is_some() { a0 * qd + h_q } else { 0.0 };
            let itot = id + iq;
            let gtot = gj + a0 * cd;
            self.vj_op = vj;
            self.vak_op = vj + rs * itot;
            self.id_dc = id;
            self.g_j = gj;
            self.q_d = qd;
            self.c_d = cd;
            self.i_tot = itot;
            self.g_eq = gtot / (1.0 + rs * gtot);
        }
        self.p_cond = (self.vj_op * self.id_dc + self.i_tot * self.i_tot * p.rs.max(0.0)).max(0.0);
    }

    /// Returns Norton equivalent `(g_eq, i_eq)` for `I_tot(V_AK) ≈ g_eq V_AK + i_eq`.
    pub fn companion_stamp(&self) -> (f64, f64) {
        (self.g_eq, self.i_tot - self.g_eq * self.vak_op)
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S) {
        let (g, ieq) = self.companion_stamp();
        sink.add_cond(self.a, self.k, g);
        sink.add_rhs(self.a, -ieq);
        sink.add_rhs(self.k, ieq);
    }

    pub fn ac_admittance(&self, omega: f64) -> Complex64 {
        let y_j = Complex64::new(self.g_j, omega * self.c_d);
        if self.params.rs <= 0.0 { y_j } else { y_j / (Complex64::new(1.0, 0.0) + self.params.rs * y_j) }
    }

    pub fn refresh_derivs(&mut self, v_ak: f64, cf_be: Coef) {
        self.update_newton(v_ak, Some(cf_be));
        self.iq0 = cf_be.a0 * (self.q_d - self.q0);
    }

    pub fn commit(&mut self, v_ak: f64, h: f64, cf: Coef, t_amb: f64) {
        self.update_newton(v_ak, Some(cf));
        let iq = cf.a0 * self.q_d + cf.a1 * self.q0 + cf.a2 * self.qm + cf.b1 * self.iq0;
        self.qm = self.q0;
        self.q0 = self.q_d;
        self.iq0 = iq;
        let p = (self.vj_op * self.id_dc + self.i_tot * self.i_tot * self.params.rs.max(0.0)).max(0.0);
        self.p_cond = p;
        self.e_cond += p * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p, h, t_amb);
            self.tj = hh.t;
            self.tj_max = self.tj_max.max(self.tj);
        }
    }

    pub fn lte_slot(&self) -> (f64, f64) {
        (self.q0, self.iq0)
    }
}

// ===========================================================================
// 4. MONOTONE PCHIP & B-H CURVE UTILITIES
// ===========================================================================

/// Monotone Fritsch-Carlson / Brodlie piecewise cubic Hermite spline (PCHIP) with linear
/// asymptotic tail extension so `dy/dx > 0` holds globally.
#[derive(Clone, Debug, PartialEq)]
pub struct PchipSpline {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub d: Vec<f64>,
    pub tail_lo: f64,
    pub tail_hi: f64,
}

impl PchipSpline {
    /// Builds a PCHIP spline from sorted `(x, y)` pairs. `min_slope` enforces a strict lower bound
    /// on asymptotic linear slopes outside the table bounds (e.g. `μ_0` for `B(H)`).
    pub fn new(pts: &[[f64; 2]], min_slope: f64) -> Result<Self, String> {
        if pts.len() < 2 {
            return Err("PCHIP table needs at least 2 points".into());
        }
        let mut sorted = pts.to_vec();
        sorted.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        let x: Vec<f64> = sorted.iter().map(|p| p[0]).collect();
        let y: Vec<f64> = sorted.iter().map(|p| p[1]).collect();
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let hk = x[k + 1] - x[k];
            if hk <= 0.0 {
                return Err("PCHIP table x coordinates must be strictly increasing".into());
            }
            h.push(hk);
            delta.push((y[k + 1] - y[k]) / hk);
        }
        let mut d = vec![0.0; n];
        if n == 2 {
            d[0] = delta[0];
            d[1] = delta[0];
        } else {
            for k in 1..n - 1 {
                if delta[k - 1] * delta[k] > 0.0 {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
                }
            }
            let edge = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
                let v = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
                if v * d0 <= 0.0 {
                    0.0
                } else if d0 * d1 <= 0.0 && v.abs() > 3.0 * d0.abs() {
                    3.0 * d0
                } else {
                    v
                }
            };
            d[0] = edge(h[0], h[1], delta[0], delta[1]);
            d[n - 1] = edge(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }
        let tail_lo = d[0].max(min_slope);
        let tail_hi = d[n - 1].max(min_slope);
        Ok(Self { x, y, d, tail_lo, tail_hi })
    }

    /// Builds an odd-symmetric spline (`f(-x) = -f(x)`) from first-quadrant `(x >= 0, y >= 0)` data.
    pub fn new_odd(pts: &[[f64; 2]], min_slope: f64) -> Result<Self, String> {
        let mut pos: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[0] >= 0.0).collect();
        pos.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        if pos.is_empty() {
            return Err("Odd PCHIP table needs positive points".into());
        }
        if pos[0][0] > 0.0 {
            pos.insert(0, [0.0, 0.0]);
        } else {
            pos[0][1] = 0.0;
        }
        let mut full = Vec::with_capacity(2 * pos.len() - 1);
        for p in pos.iter().skip(1).rev() {
            full.push([-p[0], -p[1]]);
        }
        full.extend(pos);
        Self::new(&full, min_slope)
    }

    /// Evaluates `(y(xq), dy/dx(xq))` at any `xq` with linear asymptotic tails.
    pub fn eval_der(&self, xq: f64) -> (f64, f64) {
        let n = self.x.len();
        if xq <= self.x[0] {
            return (self.y[0] + self.tail_lo * (xq - self.x[0]), self.tail_lo);
        }
        if xq >= self.x[n - 1] {
            return (self.y[n - 1] + self.tail_hi * (xq - self.x[n - 1]), self.tail_hi);
        }
        let k = match self.x.binary_search_by(|v| v.partial_cmp(&xq).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i) => i.min(n - 2),
            Err(i) => i.saturating_sub(1).min(n - 2),
        };
        let h = self.x[k + 1] - self.x[k];
        let t = (xq - self.x[k]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let y = self.y[k] * h00 + h * self.d[k] * h10 + self.y[k + 1] * h01 + h * self.d[k + 1] * h11;
        let dh00 = 6.0 * (t2 - t);
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = 6.0 * (t - t2);
        let dh11 = 3.0 * t2 - 2.0 * t;
        let dy = (self.y[k] * dh00 + h * self.d[k] * dh10 + self.y[k + 1] * dh01 + h * self.d[k + 1] * dh11) / h;
        (y, dy)
    }

    /// Evaluates definite integral `∫_0^{xq} y(ξ) dξ` exactly (for co-energy / stored energy).
    pub fn integrate_from_zero(&self, xq: f64) -> f64 {
        let seg_int = |a: f64, b: f64| -> f64 {
            // Evaluate on segment [a, b] using Simpson (exact for degree-3 polynomials!).
            let m = 0.5 * (a + b);
            (b - a) / 6.0 * (self.eval_der(a).0 + 4.0 * self.eval_der(m).0 + self.eval_der(b).0)
        };
        if xq == 0.0 {
            return 0.0;
        }
        let sgn = if xq < 0.0 { -1.0 } else { 1.0 };
        let (lo, hi) = if xq > 0.0 { (0.0, xq) } else { (xq, 0.0) };
        // Partition at spline knots falling strictly inside (lo, hi)
        let mut pts = vec![lo];
        for &xk in &self.x {
            if xk > lo && xk < hi {
                pts.push(xk);
            }
        }
        pts.push(hi);
        let mut acc = 0.0;
        for w in pts.windows(2) {
            acc += seg_int(w[0], w[1]);
        }
        sgn * acc
    }
}

/// Magnetic core B-H constitutive curve `B(H)` / `H(B)` with strict monotonicity `dB/dH >= μ_0`.
#[derive(Clone, Debug, PartialEq)]
pub enum BhCurve {
    /// Fröhlich-Kennelly model: `B(H) = μ_0 H + J_s H / (|H| + H_0)`.
    FrohlichKennelly { js: f64, h0: f64 },
    /// Monotone PCHIP `H(B)` curve inverted cleanly from `(H_k, B_k)` samples with `μ_0` air tail.
    PchipBH(PchipSpline),
}

impl BhCurve {
    /// Representative non-oriented silicon steel Fröhlich-Kennelly curve (`B_sat ≈ 1.85 T`, maximum `μ_r ≈ 5000`, the order of the maximum permeability of the class; the material preset uses a low-field `μ_r` of 4000).
    pub fn silicon_steel() -> Self {
        BhCurve::FrohlichKennelly { js: 1.85, h0: 280.0 }
    }

    /// Representative MnZn power ferrite Fröhlich-Kennelly curve (`B_sat ≈ 0.49 T`, initial `μ_r = J_s/(H_0 μ0) ≈ 2230`, matching the `μ_r` = 2200 of the ferrite material preset and the `MnZn power ferrite` B-H curve).
    pub fn mnzn_ferrite() -> Self {
        BhCurve::FrohlichKennelly { js: 0.49, h0: 175.0 }
    }

    /// Constructs a `PchipBH` curve from `(H, B)` samples (sorted, odd-extended if first-quadrant).
    pub fn from_bh_table(bh_pts: &[[f64; 2]]) -> Result<Self, String> {
        let hb_pts: Vec<[f64; 2]> = bh_pts.iter().map(|p| [p[1], p[0]]).collect();
        let has_neg = hb_pts.iter().any(|p| p[0] < 0.0);
        let sp = if has_neg { PchipSpline::new(&hb_pts, 1e-9)? } else { PchipSpline::new_odd(&hb_pts, 1e-9)? };
        Ok(BhCurve::PchipBH(sp))
    }

    /// Evaluates `(H(B), dH/dB)` for magnetic flux density `b` [T].
    pub fn h_of_b(&self, b: f64) -> (f64, f64) {
        match self {
            BhCurve::FrohlichKennelly { js, h0 } => {
                let js = js.max(0.0);
                let h0 = h0.max(1e-6);
                let s = if b < 0.0 { -1.0 } else { 1.0 };
                let ba = b.abs();
                let t = ba - MU0 * h0 - js;
                let sq = (t * t + 4.0 * MU0 * h0 * ba).sqrt().max(1e-30);
                let h = s * (t + sq) / (2.0 * MU0);
                let dh = (1.0 + (t + 2.0 * MU0 * h0) / sq) / (2.0 * MU0);
                (h, dh.max(1.0 / (1e8 * MU0)))
            }
            BhCurve::PchipBH(sp) => {
                let n = sp.x.len();
                let b_max = sp.x[n - 1];
                let b_min = sp.x[0];
                if b > b_max {
                    let h_top = sp.y[n - 1];
                    let slope = (1.0 / MU0).max(sp.tail_hi);
                    (h_top + slope * (b - b_max), slope)
                } else if b < b_min {
                    let h_bot = sp.y[0];
                    let slope = (1.0 / MU0).max(sp.tail_lo);
                    (h_bot + slope * (b - b_min), slope)
                } else {
                    let (h, dh) = sp.eval_der(b);
                    (h, dh.max(1e-9))
                }
            }
        }
    }

    /// Evaluates `(B(H), dB/dH)` for field strength `h` [A/m].
    pub fn b_of_h(&self, h: f64) -> (f64, f64) {
        match self {
            BhCurve::FrohlichKennelly { js, h0 } => {
                let h0 = h0.max(1e-6);
                let ha = h.abs();
                let den = ha + h0;
                let b = MU0 * h + js.max(0.0) * h / den;
                let db = MU0 + js.max(0.0) * h0 / (den * den);
                (b, db)
            }
            BhCurve::PchipBH(_) => {
                let mut b = (MU0 * 1000.0 * h).clamp(-3.0, 3.0);
                for _ in 0..30 {
                    let (hq, dh) = self.h_of_b(b);
                    let db = (hq - h) / dh;
                    b -= db;
                    if db.abs() < 1e-13 {
                        break;
                    }
                }
                let (_, dh) = self.h_of_b(b);
                (b, 1.0 / dh)
            }
        }
    }
}

// ===========================================================================
// 5. CIRCUIT-NATIVE SATURABLE INDUCTOR (`el_saturable_inductor`)
// ===========================================================================

/// Flux-linkage constitutive law `ψ(i)` for `el_saturable_inductor`.
#[derive(Clone, Debug, PartialEq)]
pub enum SatIndModel {
    /// Core B-H curve + geometry: `H_core(B) l_c + (k_stack A_c g / (μ_0 A_g)) B = N i`, `ψ = N k_stack A_c B`.
    CoreBH { bh: BhCurve, n_turns: f64, a_c: f64, l_c: f64, gap: f64, k_stack: f64 },
    /// Monotone PCHIP `ψ(i)` curve with asymptotic linear inductance `L_∞`.
    PsiTable(PchipSpline),
    /// Smooth inductance curve `L_diff(i) = L_∞ + (L_0 - L_∞) / (1 + (i / i_sat)^(2n))`.
    SmoothL { l0: f64, l_inf: f64, i_sat: f64, n: f64 },
}

/// Core loss Steinmetz/eddy post-processing parameters (`p_fe = k_i V_c |dB/dt|^α (ΔB)^(β-α) + k_e V_c (dB/dt)²`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreLossParams {
    pub k_steinmetz: f64,
    pub alpha: f64,
    pub beta: f64,
    pub k_eddy: f64,
    /// Core volume `A_c · l_c` [m³].
    pub volume: f64,
    /// Peak-to-peak flux density swing estimate [T] (updated dynamically from waveform).
    pub delta_b_ref: f64,
}

impl Default for CoreLossParams {
    fn default() -> Self {
        Self { k_steinmetz: 0.0, alpha: 1.5, beta: 2.2, k_eddy: 0.0, volume: 0.0, delta_b_ref: 1.0 }
    }
}

/// Parameters for `el_saturable_inductor`.
#[derive(Clone, Debug, PartialEq)]
pub struct SatInductorParams {
    pub model: SatIndModel,
    /// Winding copper resistance at `t_ref` [Ω].
    pub r0: f64,
    /// Copper temperature coefficient [1/K] (default `0.00393` K⁻¹).
    pub tc_r: f64,
    pub t_ref: f64,
    pub core_loss: CoreLossParams,
}

impl SatInductorParams {
    /// Evaluates `(ψ(i), L_d(i) = dψ/di, B_est)` at current `i` [A].
    pub fn eval_psi_ld(&self, i: f64) -> (f64, f64, f64) {
        match &self.model {
            SatIndModel::CoreBH { bh, n_turns, a_c, l_c, gap, k_stack } => {
                let n = n_turns.max(1.0);
                let ac = a_c.max(1e-12);
                let lc = l_c.max(1e-9);
                let g = gap.max(0.0);
                let ks = k_stack.clamp(0.05, 1.0);
                let c_gap = ks * g / MU0;
                // Solve H_core(B) * lc + (ks * g / mu0) * B = N * i
                let target = n * i;
                let mut b = if c_gap > 0.0 { (target / (c_gap + lc / (1000.0 * MU0))).clamp(-3.0, 3.0) } else { 0.0 };
                for _ in 0..40 {
                    let (h, dh) = bh.h_of_b(b);
                    let f = h * lc + c_gap * b - target;
                    let df = dh * lc + c_gap;
                    let db = f / df;
                    b -= db;
                    if db.abs() <= 1e-13 * (1.0 + b.abs()) {
                        break;
                    }
                }
                let (_, dh) = bh.h_of_b(b);
                let db_di = n / (dh * lc + c_gap);
                let psi = n * ks * ac * b;
                let ld = n * ks * ac * db_di;
                (psi, ld, b)
            }
            SatIndModel::PsiTable(sp) => {
                let (psi, ld) = sp.eval_der(i);
                (psi, ld.max(1e-12), psi)
            }
            SatIndModel::SmoothL { l0, l_inf, i_sat, n } => {
                let l0 = l0.max(1e-12);
                let linf = l_inf.clamp(1e-12, l0);
                let isat = i_sat.max(1e-9);
                let exp_p = (2.0 * n).max(1.0);
                let u_abs = (i / isat).abs();
                let ld = linf + (l0 - linf) / (1.0 + u_abs.powf(exp_p));
                let psi = if (n - 1.0).abs() < 1e-12 {
                    linf * i + (l0 - linf) * isat * (i / isat).atan()
                } else {
                    // 16-point Gauss-Legendre on [0, atan(i / isat)] with ξ = isat · tan(θ):
                    const GL16_X: [f64; 16] = [
                        -0.9894009349916499,
                        -0.9445750230732326,
                        -0.8656312023878317,
                        -0.7554044083550030,
                        -0.6178762444026437,
                        -0.4580167776572274,
                        -0.2816035507792589,
                        -0.0950125098376374,
                        0.0950125098376374,
                        0.2816035507792589,
                        0.4580167776572274,
                        0.6178762444026437,
                        0.7554044083550030,
                        0.8656312023878317,
                        0.9445750230732326,
                        0.9894009349916499,
                    ];
                    const GL16_W: [f64; 16] = [
                        0.0271524594117541,
                        0.0622535239386479,
                        0.0951585116824928,
                        0.1246289712555339,
                        0.1495959888165767,
                        0.1691565193950025,
                        0.1826034150449236,
                        0.1894506104550685,
                        0.1894506104550685,
                        0.1826034150449236,
                        0.1691565193950025,
                        0.1495959888165767,
                        0.1246289712555339,
                        0.0951585116824928,
                        0.0622535239386479,
                        0.0271524594117541,
                    ];
                    let th_max = u_abs.atan();
                    let half = 0.5 * th_max;
                    let mut acc = 0.0;
                    for (&gx, &gw) in GL16_X.iter().zip(&GL16_W) {
                        let th = half * (gx + 1.0);
                        let u = th.tan();
                        acc += gw * (1.0 + u * u) / (1.0 + u.powf(exp_p));
                    }
                    let sgn = if i < 0.0 { -1.0 } else { 1.0 };
                    linf * i + sgn * (l0 - linf) * isat * half * acc
                };
                (psi, ld, psi)
            }
        }
    }

    /// Stored magnetic energy `W_mag(i) = i·ψ(i) - ∫_0^i ψ(ξ) dξ` [J].
    pub fn stored_energy(&self, i: f64) -> f64 {
        let (psi_i, _, _) = self.eval_psi_ld(i);
        const GL16_X: [f64; 16] = [
            -0.9894009349916499,
            -0.9445750230732326,
            -0.8656312023878317,
            -0.7554044083550030,
            -0.6178762444026437,
            -0.4580167776572274,
            -0.2816035507792589,
            -0.0950125098376374,
            0.0950125098376374,
            0.2816035507792589,
            0.4580167776572274,
            0.6178762444026437,
            0.7554044083550030,
            0.8656312023878317,
            0.9445750230732326,
            0.9894009349916499,
        ];
        const GL16_W: [f64; 16] = [
            0.0271524594117541,
            0.0622535239386479,
            0.0951585116824928,
            0.1246289712555339,
            0.1495959888165767,
            0.1691565193950025,
            0.1826034150449236,
            0.1894506104550685,
            0.1894506104550685,
            0.1826034150449236,
            0.1691565193950025,
            0.1495959888165767,
            0.1246289712555339,
            0.0951585116824928,
            0.0622535239386479,
            0.0271524594117541,
        ];
        let half = 0.5 * i;
        let mut w_co = 0.0;
        for (&gx, &gw) in GL16_X.iter().zip(&GL16_W) {
            let xi = half * (gx + 1.0);
            w_co += gw * self.eval_psi_ld(xi).0;
        }
        w_co *= half;
        (i * psi_i - w_co).max(0.0)
    }
}

/// Runtime state of `el_saturable_inductor` (`1` MNA branch current unknown `i`).
#[derive(Clone, Debug)]
pub struct SatInductorState {
    pub params: SatInductorParams,
    pub p: Node,
    pub n: Node,
    /// Temperature-adjusted winding resistance `R(T)` [Ω].
    pub r: f64,
    pub heat: Option<Heat>,
    /// Newton operating-point current `i_op` [A], flux linkage `ψ_op` [Wb], and `L_d` [H].
    pub i_op: f64,
    pub psi_op: f64,
    pub ld_op: f64,
    pub b_op: f64,
    /// Companion history: `ψ_0`, `ψ_{-1}`, `v_L0 = dψ/dt|_0`.
    pub psi0: f64,
    pub psim: f64,
    pub vl0: f64,
    pub i0: f64,
    pub b0: f64,
    pub p_cu: f64,
    pub p_core: f64,
    pub e_cu: f64,
    pub e_core: f64,
}

impl SatInductorState {
    pub fn new(params: SatInductorParams, p: Node, n: Node, i_init: f64, t_amb: f64) -> Self {
        let r = (params.r0 * (1.0 + params.tc_r * (t_amb - params.t_ref))).max(R_MIN);
        let (psi, ld, b) = params.eval_psi_ld(i_init);
        Self {
            params,
            p,
            n,
            r,
            heat: None,
            i_op: i_init,
            psi_op: psi,
            ld_op: ld,
            b_op: b,
            psi0: psi,
            psim: psi,
            vl0: 0.0,
            i0: i_init,
            b0: b,
            p_cu: 0.0,
            p_core: 0.0,
            e_cu: 0.0,
            e_core: 0.0,
        }
    }

    pub fn refresh_temp(&mut self, t_c: f64) {
        if let Some(hh) = &self.heat {
            self.r = (self.params.r0 * hh.factor()).max(R_MIN);
        } else {
            self.r = (self.params.r0 * (1.0 + self.params.tc_r * (t_c - self.params.t_ref))).max(R_MIN);
        }
    }

    /// Updates `(ψ_op, L_d_op)` at Newton iterate branch current `i_trial` [A].
    pub fn update_newton(&mut self, i_trial: f64) {
        let (psi, ld, b) = self.params.eval_psi_ld(i_trial);
        self.i_op = i_trial;
        self.psi_op = psi;
        self.ld_op = ld;
        self.b_op = b;
    }

    /// Returns `(r_eff, rhs_v)` for MNA branch row `(v_p - v_n) - r_eff · i_1 = rhs_v`.
    pub fn branch_stamp(&self, cf: Option<Coef>) -> (f64, f64) {
        match cf {
            None => (self.r.max(R_MIN), 0.0),
            Some(c) => {
                let r_eff = self.r.max(R_MIN) + c.a0 * self.ld_op;
                let rhs = c.a0 * (self.psi_op - self.ld_op * self.i_op)
                    + c.a1 * self.psi0
                    + c.a2 * self.psim
                    + c.b1 * self.vl0;
                (r_eff, rhs)
            }
        }
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, br_row: usize, cf: Option<Coef>) {
        sink.add_mat_br(self.p, br_row, 1.0);
        sink.add_mat_br(self.n, br_row, -1.0);
        sink.add_br_mat(br_row, self.p, 1.0);
        sink.add_br_mat(br_row, self.n, -1.0);
        let (r_eff, rhs) = self.branch_stamp(cf);
        sink.add_br_br(br_row, br_row, -r_eff);
        sink.add_br_rhs(br_row, rhs);
    }

    pub fn ac_impedance(&self, omega: f64) -> Complex64 {
        Complex64::new(self.r.max(R_MIN), omega * self.ld_op)
    }

    pub fn refresh_derivs(&mut self, i_cur: f64, v_pn: f64) {
        self.update_newton(i_cur);
        self.vl0 = v_pn - self.r.max(R_MIN) * i_cur;
    }

    pub fn commit(&mut self, i_cur: f64, v_pn: f64, h: f64, cf: Coef, t_amb: f64) {
        self.update_newton(i_cur);
        let vl = cf.a0 * self.psi_op + cf.a1 * self.psi0 + cf.a2 * self.psim + cf.b1 * self.vl0;
        self.psim = self.psi0;
        self.psi0 = self.psi_op;
        self.vl0 = vl;

        let p_cu = self.r.max(R_MIN) * i_cur * i_cur;
        let cl = &self.params.core_loss;
        let p_core = if cl.volume > 0.0 && h > 0.0 && (cl.k_steinmetz > 0.0 || cl.k_eddy > 0.0) {
            let db_dt = ((self.b_op - self.b0) / h).abs();
            let p_st = if cl.k_steinmetz > 0.0 {
                cl.k_steinmetz * db_dt.powf(cl.alpha) * cl.delta_b_ref.max(1e-6).powf(cl.beta - cl.alpha)
            } else {
                0.0
            };
            cl.volume * (p_st + cl.k_eddy * db_dt * db_dt)
        } else {
            0.0
        };
        self.p_cu = p_cu;
        self.p_core = p_core;
        self.e_cu += p_cu * h;
        self.e_core += p_core * h;
        self.i0 = i_cur;
        self.b0 = self.b_op;
        let _ = v_pn;
        if let Some(hh) = &mut self.heat {
            let f = hh.step(p_cu + p_core, h, t_amb);
            self.r = (self.params.r0 * f).max(R_MIN);
        }
    }

    pub fn lte_slot(&self) -> (f64, f64) {
        (self.psi0, self.vl0)
    }
}

// ===========================================================================
// 6. CIRCUIT-NATIVE ELECTRO-MECHANICAL SOLENOID (`el_solenoid`)
// ===========================================================================

/// 2D C¹ bicubic Fritsch-Carlson Hermite look-up table `f(i, x)` over rectilinear grid `(i_grid, x_grid)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut2d {
    pub i_grid: Vec<f64>,
    pub x_grid: Vec<f64>,
    /// Row-major `f[ix * nx + jx]` values (`len = i_grid.len() * x_grid.len()`).
    pub vals: Vec<f64>,
    /// Row-wise slopes `∂f/∂i` at knots.
    pub di: Vec<f64>,
    /// Column-wise slopes `∂f/∂x` at knots.
    pub dx: Vec<f64>,
    /// Mixed cross derivatives `∂²f/∂i∂x` at knots.
    pub dix: Vec<f64>,
    /// If true, `vals(-i, x) = -vals(i, x)` when `i < 0` and `i_grid[0] == 0.0`.
    pub odd_in_i: bool,
}

impl Lut2d {
    pub fn new(i_grid: Vec<f64>, x_grid: Vec<f64>, vals: Vec<f64>, odd_in_i: bool) -> Result<Self, String> {
        let ni = i_grid.len();
        let nx = x_grid.len();
        if ni < 2 || nx < 2 {
            return Err("2D LUT requires at least 2x2 grid points".into());
        }
        if vals.len() != ni * nx {
            return Err("2D LUT value count does not match i_grid x x_grid".into());
        }
        for w in i_grid.windows(2) {
            if w[1] <= w[0] {
                return Err("2D LUT i_grid must be strictly increasing".into());
            }
        }
        for w in x_grid.windows(2) {
            if w[1] <= w[0] {
                return Err("2D LUT x_grid must be strictly increasing".into());
            }
        }
        let mut di = vec![0.0; ni * nx];
        let mut dx = vec![0.0; ni * nx];
        let mut dix = vec![0.0; ni * nx];
        // PCHIP along each fixed x column (∂f/∂i):
        for j in 0..nx {
            let pts: Vec<[f64; 2]> = (0..ni).map(|k| [i_grid[k], vals[k * nx + j]]).collect();
            let sp = PchipSpline::new(&pts, 0.0)?;
            for k in 0..ni {
                di[k * nx + j] = sp.d[k];
            }
        }
        // PCHIP along each fixed i row (∂f/∂x):
        for k in 0..ni {
            let pts: Vec<[f64; 2]> = (0..nx).map(|j| [x_grid[j], vals[k * nx + j]]).collect();
            let sp = PchipSpline::new(&pts, 0.0)?;
            for j in 0..nx {
                dx[k * nx + j] = sp.d[j];
            }
        }
        // Mixed derivatives ∂/∂x(∂f/∂i) via PCHIP along x of di:
        for k in 0..ni {
            let pts: Vec<[f64; 2]> = (0..nx).map(|j| [x_grid[j], di[k * nx + j]]).collect();
            let sp = PchipSpline::new(&pts, 0.0)?;
            for j in 0..nx {
                dix[k * nx + j] = sp.d[j];
            }
        }
        Ok(Self { i_grid, x_grid, vals, di, dx, dix, odd_in_i })
    }

    #[inline]
    fn hermite_eval(t: f64, h: f64, f0: f64, f1: f64, d0: f64, d1: f64) -> (f64, f64) {
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let val = f0 * h00 + h * d0 * h10 + f1 * h01 + h * d1 * h11;
        let dh00 = 6.0 * (t2 - t);
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = 6.0 * (t - t2);
        let dh11 = 3.0 * t2 - 2.0 * t;
        let der = (f0 * dh00 + h * d0 * dh10 + f1 * dh01 + h * d1 * dh11) / h;
        (val, der)
    }

    /// Range `[x_grid[0], x_grid[last]]` covered by the table.
    pub fn x_range(&self) -> (f64, f64) {
        (self.x_grid[0], self.x_grid[self.x_grid.len() - 1])
    }

    /// Evaluates `(f(i, x), ∂f/∂i, ∂f/∂x)`.
    pub fn eval(&self, i_raw: f64, x: f64) -> (f64, f64, f64) {
        let (sgn, i) =
            if self.odd_in_i && i_raw < 0.0 && self.i_grid[0] >= 0.0 { (-1.0, -i_raw) } else { (1.0, i_raw) };
        let ni = self.i_grid.len();
        let nx = self.x_grid.len();

        let (kx, tx, hx, x_in) = if x < self.x_grid[0] {
            (0usize, 0.0, self.x_grid[1] - self.x_grid[0], false)
        } else if x > self.x_grid[nx - 1] {
            (nx - 2, 1.0, self.x_grid[nx - 1] - self.x_grid[nx - 2], false)
        } else {
            let k = match self.x_grid.binary_search_by(|v| v.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Less)) {
                Ok(i0) => i0.min(nx - 2),
                Err(i0) => i0.saturating_sub(1).min(nx - 2),
            };
            let h = self.x_grid[k + 1] - self.x_grid[k];
            (k, (x - self.x_grid[k]) / h, h, true)
        };

        let eval_row_at_x = |row: usize| -> (f64, f64, f64, f64) {
            let a = row * nx + kx;
            let b = a + 1;
            let (fx, dfx_dx) = Self::hermite_eval(tx, hx, self.vals[a], self.vals[b], self.dx[a], self.dx[b]);
            let (df_di, d2f_didx) = Self::hermite_eval(tx, hx, self.di[a], self.di[b], self.dix[a], self.dix[b]);
            if x_in {
                (fx, dfx_dx, df_di, d2f_didx)
            } else {
                let dx_ext = if x < self.x_grid[0] { x - self.x_grid[0] } else { x - self.x_grid[nx - 1] };
                (fx + dfx_dx * dx_ext, dfx_dx, df_di + d2f_didx * dx_ext, d2f_didx)
            }
        };

        if i <= self.i_grid[0] {
            let (f0, dfdx0, dfdi0, _) = eval_row_at_x(0);
            let f = f0 + dfdi0 * (i - self.i_grid[0]);
            return (sgn * f, dfdi0, sgn * dfdx0);
        }
        if i >= self.i_grid[ni - 1] {
            let (f1, dfdx1, dfdi1, _) = eval_row_at_x(ni - 1);
            let f = f1 + dfdi1 * (i - self.i_grid[ni - 1]);
            return (sgn * f, dfdi1, sgn * dfdx1);
        }
        let ki = match self.i_grid.binary_search_by(|v| v.partial_cmp(&i).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i0) => i0.min(ni - 2),
            Err(i0) => i0.saturating_sub(1).min(ni - 2),
        };
        let hi = self.i_grid[ki + 1] - self.i_grid[ki];
        let ti = (i - self.i_grid[ki]) / hi;
        let (f0, gx0, gi0, gix0) = eval_row_at_x(ki);
        let (f1, gx1, gi1, gix1) = eval_row_at_x(ki + 1);
        let (val, df_di) = Self::hermite_eval(ti, hi, f0, f1, gi0, gi1);
        let (df_dx, _) = Self::hermite_eval(ti, hi, gx0, gx1, gix0, gix1);
        (sgn * val, df_di, sgn * df_dx)
    }

    /// Exact co-energy x-derivative `F_em = ∂/∂x ∫_0^i ψ(ξ, x) dξ` via 16-pt Gauss-Legendre along `i`.
    pub fn coenergy_force(&self, i: f64, x: f64) -> f64 {
        const GL16_X: [f64; 16] = [
            -0.9894009349916499,
            -0.9445750230732326,
            -0.8656312023878317,
            -0.7554044083550030,
            -0.6178762444026437,
            -0.4580167776572274,
            -0.2816035507792589,
            -0.0950125098376374,
            0.0950125098376374,
            0.2816035507792589,
            0.4580167776572274,
            0.6178762444026437,
            0.7554044083550030,
            0.8656312023878317,
            0.9445750230732326,
            0.9894009349916499,
        ];
        const GL16_W: [f64; 16] = [
            0.0271524594117541,
            0.0622535239386479,
            0.0951585116824928,
            0.1246289712555339,
            0.1495959888165767,
            0.1691565193950025,
            0.1826034150449236,
            0.1894506104550685,
            0.1894506104550685,
            0.1826034150449236,
            0.1691565193950025,
            0.1495959888165767,
            0.1246289712555339,
            0.0951585116824928,
            0.0622535239386479,
            0.0271524594117541,
        ];
        let half = 0.5 * i;
        let mut f_em = 0.0;
        for (&gx, &gw) in GL16_X.iter().zip(&GL16_W) {
            let xi = half * (gx + 1.0);
            f_em += gw * self.eval(xi, x).2;
        }
        f_em * half
    }
}

/// Magnetic model of `el_solenoid`.
#[derive(Clone, Debug, PartialEq)]
pub enum SolenoidMag {
    /// Analytic nonlinear reluctance path: `R(x, Φ) = R_core(Φ) + (g_0 + sgn·x)/(μ_0 A_g) + R_leak`.
    Analytic {
        bh: BhCurve,
        n_turns: f64,
        a_c: f64,
        l_c: f64,
        k_stack: f64,
        a_g: f64,
        /// Residual non-magnetic gap `g_0` [m].
        g0: f64,
        /// Minimum total gap floor `g_min` [m] (prevents singularity at zero gap).
        g_min: f64,
        /// `+1.0`: gap opens with `+x` (`g = g_0 + x`, pull force `< 0`); `-1.0`: `g = g_0 - x`.
        gap_sign: f64,
        /// Series parasitic/sleeve reluctance `R_leak` [1/H].
        r_leak: f64,
        /// Winding leakage inductance `L_leak` [H].
        l_leak: f64,
    },
    /// 2D LUT `ψ(i, x)` and optional explicit `F(i, x)` (otherwise computed via exact co-energy `∂W'/∂x`).
    Lut { psi: Lut2d, force: Option<Lut2d> },
}

/// Parameters for `el_solenoid` (electrical + magnetic + internal plunger ODE).
#[derive(Clone, Debug, PartialEq)]
pub struct SolenoidParams {
    pub mag: SolenoidMag,
    /// Coil copper resistance at `t_ref` [Ω].
    pub r0: f64,
    pub tc_r: f64,
    pub t_ref: f64,
    /// Moving plunger mass [kg].
    pub mass: f64,
    /// Return spring stiffness `k_s` [N/m].
    pub k_spring: f64,
    /// Spring rest position `x_rest` [m].
    pub x_rest: f64,
    /// Viscous damping `c_s` [N·s/m].
    pub damping: f64,
    /// Travel limits `[x_min, x_max]` [m].
    pub x_min: f64,
    pub x_max: f64,
    /// End-stop penalty stiffness [N/m] and contact damping [N·s/m].
    pub k_stop: f64,
    pub c_stop: f64,
    /// Optional external mechanical load force `F_ext(t)` [N].
    pub f_ext: FnSpec,
}

impl Default for SolenoidParams {
    fn default() -> Self {
        Self {
            mag: SolenoidMag::Analytic {
                bh: BhCurve::silicon_steel(),
                n_turns: 300.0,
                a_c: 2.0e-4,
                l_c: 0.10,
                k_stack: 0.95,
                a_g: 2.0e-4,
                g0: 0.5e-3,
                g_min: 5.0e-5,
                gap_sign: 1.0,
                r_leak: 0.0,
                l_leak: 1.0e-3,
            },
            r0: 4.0,
            tc_r: 0.00393,
            t_ref: 25.0,
            mass: 0.05,
            k_spring: 400.0,
            x_rest: 5.0e-3,
            damping: 2.0,
            x_min: 0.0,
            x_max: 6.0e-3,
            k_stop: 1.0e6,
            c_stop: 50.0,
            f_ext: FnSpec::Const { v: 0.0 },
        }
    }
}

/// Evaluation snapshot of `el_solenoid` at `(i, x)`.
#[derive(Clone, Copy, Debug)]
pub struct SolenoidEval {
    pub psi: f64,
    pub ld: f64,
    pub dpsi_dx: f64,
    pub f_em: f64,
    pub b_core: f64,
}

impl SolenoidParams {
    /// Evaluates `(ψ, L_d = ∂ψ/∂i, ∂ψ/∂x, F_em = ∂W'/∂x, B_core)` at current `i` [A] and stroke `x` [m].
    pub fn eval(&self, i: f64, x: f64) -> SolenoidEval {
        match &self.mag {
            SolenoidMag::Analytic { bh, n_turns, a_c, l_c, k_stack, a_g, g0, g_min, gap_sign, r_leak, l_leak } => {
                let n = n_turns.max(1.0);
                let ac = a_c.max(1e-12);
                let ag = a_g.max(1e-12);
                let lc = l_c.max(1e-9);
                let ks = k_stack.clamp(0.05, 1.0);
                let gap = (g0 + gap_sign * x).max(g_min.max(1e-7));
                let r_ext = gap / (MU0 * ag) + r_leak.max(0.0);
                let drext_dx = if g0 + gap_sign * x > g_min.max(1e-7) { gap_sign / (MU0 * ag) } else { 0.0 };
                // Solve H_core(B) * lc + ks * ac * r_ext * B = N * i
                let target = n * i;
                let c_ext = ks * ac * r_ext;
                let mut b = (target / (c_ext + lc / (1000.0 * MU0))).clamp(-3.0, 3.0);
                for _ in 0..40 {
                    let (h, dh) = bh.h_of_b(b);
                    let f = h * lc + c_ext * b - target;
                    let df = dh * lc + c_ext;
                    let db = f / df;
                    b -= db;
                    if db.abs() <= 1e-13 * (1.0 + b.abs()) {
                        break;
                    }
                }
                let (_, dh) = bh.h_of_b(b);
                let phi = ks * ac * b;
                let r_core_diff = lc * dh / (ks * ac);
                let r_tot_diff = r_core_diff + r_ext;
                let psi = n * phi + l_leak.max(0.0) * i;
                let ld = n * n / r_tot_diff + l_leak.max(0.0);
                let dpsi_dx = -n * phi * drext_dx / r_tot_diff;
                let f_em = -0.5 * phi * phi * drext_dx;
                SolenoidEval { psi, ld, dpsi_dx, f_em, b_core: b }
            }
            SolenoidMag::Lut { psi: psi_lut, force } => {
                // Outside the stroke range of the table ψ(i, x) is continued linearly in x with the slope at the edge,
                // ψ = ψ(i, x_e) + g(i)·(x − x_e), g = ∂ψ/∂x(i, x_e). The coenergy W' = ∫ψ di is then linear in x and
                // F_em = ∂W'/∂x = ∫g di is held at its edge value, so that the flux linkage and the force stay energy
                // consistent and the force is continuous at the edge (no chatter at a stop placed at the table edge).
                let (x_lo, x_hi) = psi_lut.x_range();
                if x < x_lo || x > x_hi {
                    let xe = x.clamp(x_lo, x_hi);
                    let dx = x - xe;
                    let (psi_e, ld_e, g) = psi_lut.eval(i, xe);
                    // ∂g/∂i for the differential inductance: central difference of the edge slope
                    let di = 1.0e-6 * (1.0 + i.abs());
                    let dg_di = (psi_lut.eval(i + di, xe).2 - psi_lut.eval(i - di, xe).2) / (2.0 * di);
                    let psi = psi_e + g * dx;
                    let f_em = match force {
                        Some(f_lut) => {
                            let (f_lo, f_hi) = f_lut.x_range();
                            f_lut.eval(i, xe.clamp(f_lo, f_hi)).0
                        }
                        None => psi_lut.coenergy_force(i, xe),
                    };
                    let ld_floor = (0.1 * ld_e).max(1e-12);
                    return SolenoidEval {
                        psi,
                        ld: (ld_e + dg_di * dx).max(ld_floor),
                        dpsi_dx: g,
                        f_em,
                        b_core: psi,
                    };
                }
                let (psi, ld, dpsi_dx) = psi_lut.eval(i, x);
                let f_em = match force {
                    Some(f_lut) => {
                        let (f_lo, f_hi) = f_lut.x_range();
                        f_lut.eval(i, x.clamp(f_lo, f_hi)).0
                    }
                    None => psi_lut.coenergy_force(i, x),
                };
                SolenoidEval { psi, ld: ld.max(1e-12), dpsi_dx, f_em, b_core: psi }
            }
        }
    }

    /// Magnetic coenergy `W'(i, x) = ∫_0^i ψ(ξ, x) dξ` [J].
    pub fn coenergy(&self, i: f64, x: f64) -> f64 {
        const GL16_X: [f64; 16] = [
            -0.9894009349916499,
            -0.9445750230732326,
            -0.8656312023878317,
            -0.7554044083550030,
            -0.6178762444026437,
            -0.4580167776572274,
            -0.2816035507792589,
            -0.0950125098376374,
            0.0950125098376374,
            0.2816035507792589,
            0.4580167776572274,
            0.6178762444026437,
            0.7554044083550030,
            0.8656312023878317,
            0.9445750230732326,
            0.9894009349916499,
        ];
        const GL16_W: [f64; 16] = [
            0.0271524594117541,
            0.0622535239386479,
            0.0951585116824928,
            0.1246289712555339,
            0.1495959888165767,
            0.1691565193950025,
            0.1826034150449236,
            0.1894506104550685,
            0.1894506104550685,
            0.1826034150449236,
            0.1691565193950025,
            0.1495959888165767,
            0.1246289712555339,
            0.0951585116824928,
            0.0622535239386479,
            0.0271524594117541,
        ];
        let half = 0.5 * i;
        let mut w_co = 0.0;
        for (&gx, &gw) in GL16_X.iter().zip(&GL16_W) {
            w_co += gw * self.eval(half * (gx + 1.0), x).psi;
        }
        w_co * half
    }

    /// Stored magnetic energy `W_mag(i, x) = i·ψ(i, x) - ∫_0^i ψ(ξ, x) dξ` [J].
    pub fn stored_energy(&self, i: f64, x: f64) -> f64 {
        let psi_i = self.eval(i, x).psi;
        (i * psi_i - self.coenergy(i, x)).max(0.0)
    }

    /// Mechanical spring + stop force `F_spring + F_stop` [N].
    #[inline]
    pub fn spring_stop_force(&self, x: f64, v: f64) -> f64 {
        let mut f = -self.k_spring * (x - self.x_rest) - self.damping * v;
        if x < self.x_min {
            f += self.k_stop * (self.x_min - x) - self.c_stop * v;
        } else if x > self.x_max {
            f -= self.k_stop * (x - self.x_max) + self.c_stop * v;
        }
        f
    }
}

/// Runtime state of `el_solenoid` (`1` MNA branch current unknown `i` + plunger dynamics).
#[derive(Clone, Debug)]
pub struct SolenoidState {
    pub params: SolenoidParams,
    pub p: Node,
    pub n: Node,
    pub r: f64,
    pub heat: Option<Heat>,
    /// Mechanical state (`theta = position x [m]`, `omega = velocity v [m/s]`, `ext` for Chrono co-sim).
    pub mech: Mech,
    /// Previous-stage mechanical position `x_{n-1}` [m] and velocity `v_{n-1}` [m/s] for BDF2/TR-BDF2.
    pub xm: f64,
    pub vm: f64,
    /// Predicted position at end of current electrical stage [m].
    pub x_stage: f64,
    pub i_op: f64,
    pub eval: SolenoidEval,
    pub psi0: f64,
    pub psim: f64,
    pub vl0: f64,
    pub i0: f64,
    pub f_em0: f64,
    pub p_cu: f64,
    pub e_cu: f64,
    /// The plunger position left the range of the 2D LUT and the run warning was given.
    pub x_out_warned: bool,
}

impl SolenoidState {
    /// Stroke range of the 2D flux table (`None` for the analytic reluctance model).
    pub fn table_range(&self) -> Option<(f64, f64)> {
        match &self.params.mag {
            SolenoidMag::Lut { psi, .. } => Some(psi.x_range()),
            SolenoidMag::Analytic { .. } => None,
        }
    }

    pub fn new(params: SolenoidParams, p: Node, n: Node, x_init: f64, v_init: f64, t_amb: f64) -> Self {
        let r = (params.r0 * (1.0 + params.tc_r * (t_amb - params.t_ref))).max(R_MIN);
        let eval = params.eval(0.0, x_init);
        let mech = Mech::new(params.mass, params.damping, params.f_ext.clone(), 0.0, v_init, x_init);
        Self {
            params,
            p,
            n,
            r,
            heat: None,
            mech,
            xm: x_init,
            vm: v_init,
            x_stage: x_init,
            i_op: 0.0,
            eval,
            psi0: eval.psi,
            psim: eval.psi,
            vl0: 0.0,
            i0: 0.0,
            f_em0: eval.f_em,
            p_cu: 0.0,
            e_cu: 0.0,
            x_out_warned: false,
        }
    }

    /// Refreshes coil copper resistance `R(T)` [Ω] from `heat` or ambient temperature `t_c` [°C].
    pub fn refresh_temp(&mut self, t_c: f64) {
        if let Some(hh) = &self.heat {
            self.r = (self.params.r0 * hh.factor()).max(R_MIN);
        } else {
            self.r = (self.params.r0 * (1.0 + self.params.tc_r * (t_c - self.params.t_ref))).max(R_MIN);
        }
    }

    /// Solves one stage of the internal plunger ODE using the circuit stage's linear multistep
    /// coefficients `cf` (Trapezoidal, BDF2, or Backward Euler):
    ///   v(x) = a0·x + a1·x0 + a2·xm + b1·v0
    ///   a(x) = a0·v(x) + a1·v0 + a2·vm + b1·a0_prev
    ///   R(x) = m·a(x) − (F_em + F_spring_stop(x, v(x)) + F_ext(t1)) = 0
    /// Solved with safeguarded bracketed Newton. When `freeze_fem` is `Some(f)`, holds `F_em = f`
    /// (used for stage prediction in `prepare`); when `None`, evaluates `F_em(i_cur, x)` implicitly.
    fn solve_mech_step(&self, t0: f64, t1: f64, cf: Coef, i_cur: f64, freeze_fem: Option<f64>) -> (f64, f64, f64) {
        let (x0, v0) = (self.mech.theta, self.mech.omega);
        let f_em0 = self.f_em0;
        if !(cf.a0 > 0.0 && cf.a0.is_finite()) {
            let fe = freeze_fem.unwrap_or_else(|| self.params.eval(i_cur, x0).f_em);
            return (x0, v0, fe);
        }
        let m = self.params.mass.max(1e-9);
        let a0_prev = if cf.b1 != 0.0 {
            (f_em0 + self.params.spring_stop_force(x0, v0) + self.params.f_ext.eval(t0)) / m
        } else {
            0.0
        };
        let f_ext1 = self.params.f_ext.eval(t1);
        let f_scale = f_em0.abs() + f_ext1.abs() + m * cf.a0 * (v0.abs() + 1.0);
        let r_tol = 1e-13 * (1.0 + f_scale);
        let eval_res = |x: f64| -> (f64, f64, f64, f64) {
            let v = cf.a0 * x + cf.a1 * x0 + cf.a2 * self.xm + cf.b1 * v0;
            let a = cf.a0 * v + cf.a1 * v0 + cf.a2 * self.vm + cf.b1 * a0_prev;
            let fe = freeze_fem.unwrap_or_else(|| self.params.eval(i_cur, x).f_em);
            let fs = self.params.spring_stop_force(x, v);
            let r = m * a - (fe + fs + f_ext1);
            let in_stop = x < self.params.x_min || x > self.params.x_max;
            let k_eff = self.params.k_spring + if in_stop { self.params.k_stop } else { 0.0 };
            let c_eff = self.params.damping + if in_stop { self.params.c_stop } else { 0.0 };
            let j_lin = m * cf.a0 * cf.a0 + c_eff * cf.a0 + k_eff;
            let jac = if freeze_fem.is_some() {
                j_lin
            } else {
                let dx = 1e-7 * (1.0 + x.abs());
                let dfe_dx = (self.params.eval(i_cur, x + dx).f_em - fe) / dx;
                if dfe_dx.is_finite() { (j_lin - dfe_dx).max(0.25 * j_lin) } else { j_lin }
            };
            (r, jac, v, fe)
        };
        let mut x1 = if freeze_fem.is_some() { x0 } else { self.x_stage };
        let mut v1 = v0;
        let mut fe1 = freeze_fem.unwrap_or(f_em0);
        let mut lo: Option<f64> = None;
        let mut hi: Option<f64> = None;
        for _ in 0..40 {
            let (r, jac, v_cur, fe_cur) = eval_res(x1);
            v1 = v_cur;
            fe1 = fe_cur;
            if r.abs() <= r_tol {
                break;
            }
            if r < 0.0 {
                lo = Some(lo.map_or(x1, |l| l.max(x1)));
            } else {
                hi = Some(hi.map_or(x1, |u| u.min(x1)));
            }
            let mut x_new = x1 - r / jac;
            if let (Some(l), Some(u)) = (lo, hi) {
                if !(x_new > l && x_new < u) {
                    x_new = 0.5 * (l + u);
                }
                if (u - l).abs() <= 1e-13 * (1.0 + x1.abs()) {
                    x1 = 0.5 * (l + u);
                    let (_, _, v_f, fe_f) = eval_res(x1);
                    v1 = v_f;
                    fe1 = fe_f;
                    break;
                }
            }
            if !x_new.is_finite() {
                x1 = x0;
                v1 = v0;
                fe1 = freeze_fem.unwrap_or(f_em0);
                break;
            }
            let step_dx = (x_new - x1).abs();
            x1 = x_new;
            if step_dx <= 1e-13 * (1.0 + x1.abs()) {
                let (_, _, v_f, fe_f) = eval_res(x1);
                v1 = v_f;
                fe1 = fe_f;
                break;
            }
        }
        (x1, v1, fe1)
    }

    /// Prepares stage prediction `x_stage` at the end of a step `(t0, t0 + h)`.
    pub fn prepare(&mut self, t0: f64, h: f64, cf: Coef) {
        if self.mech.ext {
            let v_mid = self.mech.predict(t0, h);
            self.x_stage = self.mech.theta + h * v_mid;
        } else if h > 0.0 && cf.a0 > 0.0 {
            let (x_pred, _, _) = self.solve_mech_step(t0, t0 + h, cf, self.i_op, Some(self.f_em0));
            self.x_stage = x_pred;
        } else {
            self.x_stage = self.mech.theta;
        }
        self.eval = self.params.eval(self.i_op, self.x_stage);
    }

    /// Updates `(ψ_op, L_d, F_em)` at Newton iterate current `i_trial` [A].
    pub fn update_newton(&mut self, i_trial: f64, dc_mode: bool) {
        let x = if dc_mode { self.mech.theta } else { self.x_stage };
        self.i_op = i_trial;
        self.eval = self.params.eval(i_trial, x);
    }

    /// Returns `(r_eff, rhs_v)` for MNA branch row `(v_p - v_n) - r_eff · i_1 = rhs_v`.
    /// Note that `a0*ψ(i_1, x_1) + a1*ψ_0 + ...` implicitly incorporates both `L_d di/dt` and `(∂ψ/∂x) ẋ`.
    pub fn branch_stamp(&self, cf: Option<Coef>) -> (f64, f64) {
        match cf {
            None => (self.r.max(R_MIN), 0.0),
            Some(c) => {
                let r_eff = self.r.max(R_MIN) + c.a0 * self.eval.ld;
                let rhs = c.a0 * (self.eval.psi - self.eval.ld * self.i_op)
                    + c.a1 * self.psi0
                    + c.a2 * self.psim
                    + c.b1 * self.vl0;
                (r_eff, rhs)
            }
        }
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, br_row: usize, cf: Option<Coef>) {
        sink.add_mat_br(self.p, br_row, 1.0);
        sink.add_mat_br(self.n, br_row, -1.0);
        sink.add_br_mat(br_row, self.p, 1.0);
        sink.add_br_mat(br_row, self.n, -1.0);
        let (r_eff, rhs) = self.branch_stamp(cf);
        sink.add_br_br(br_row, br_row, -r_eff);
        sink.add_br_rhs(br_row, rhs);
    }

    /// Small-signal AC impedance `R + jω L_d(i_op, x)`.
    pub fn ac_impedance(&self, omega: f64) -> Complex64 {
        Complex64::new(self.r.max(R_MIN), omega * self.eval.ld)
    }

    pub fn refresh_derivs(&mut self, i_cur: f64, v_pn: f64) {
        self.x_stage = self.mech.theta;
        self.update_newton(i_cur, true);
        self.vl0 = v_pn - self.r.max(R_MIN) * i_cur;
    }

    /// Commits one electrical-mechanical sub-step `[t0, t0 + h]` and updates internal plunger ODE
    /// (with implicit trapezoidal integration when `!mech.ext`, or Chrono sync tracking when `mech.ext`).
    pub fn commit(&mut self, t1: f64, i_cur: f64, h: f64, cf: Coef, t_amb: f64) {
        // 1. Advance mechanics over [t1 - h, t1]
        let (x0, v0) = (self.mech.theta, self.mech.omega);
        let f_em0 = self.f_em0;
        let f_em1;
        if self.mech.ext {
            self.eval = self.params.eval(i_cur, self.x_stage);
            f_em1 = self.eval.f_em;
            let f_mean = 0.5 * (f_em0 + f_em1);
            self.xm = x0;
            self.vm = v0;
            self.mech.advance(t1, h, f_mean, None);
        } else {
            let (x1, v1, fe1) =
                if h > 0.0 { self.solve_mech_step(t1 - h, t1, cf, i_cur, None) } else { (x0, v0, f_em0) };
            f_em1 = fe1;
            self.xm = x0;
            self.vm = v0;
            self.mech.alpha = (v1 - v0) / h.max(1e-30);
            self.mech.theta = x1;
            self.mech.omega = v1;
            self.mech.te = f_em1;
            self.mech.t_int += 0.5 * (f_em0 + f_em1) * h;
        }

        // 2. Recompute ψ at committed (i_cur, x_end) for exact flux conservation
        self.x_stage = self.mech.theta;
        self.i_op = i_cur;
        self.eval = self.params.eval(i_cur, self.mech.theta);
        let vl = cf.a0 * self.eval.psi + cf.a1 * self.psi0 + cf.a2 * self.psim + cf.b1 * self.vl0;
        self.psim = self.psi0;
        self.psi0 = self.eval.psi;
        self.vl0 = vl;
        self.i0 = i_cur;
        self.f_em0 = f_em1;

        let p_cu = self.r.max(R_MIN) * i_cur * i_cur;
        self.p_cu = p_cu;
        self.e_cu += p_cu * h;
        if let Some(hh) = &mut self.heat {
            let f = hh.step(p_cu, h, t_amb);
            self.r = (self.params.r0 * f).max(R_MIN);
        }
    }

    pub fn lte_slot(&self) -> (f64, f64) {
        (self.psi0, self.vl0)
    }
}

// ===========================================================================
// 7. UNIT TESTS
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ekv_charge_conservation_and_ad_derivatives() {
        let cases = [
            (EkvmosParams::nmos_180nm(), [1.2, 1.0, 0.1, -0.2]),
            (EkvmosParams::nmos_180nm(), [0.1, 1.2, 1.1, 0.0]),
            (EkvmosParams::nmos_180nm(), [0.5, -0.8, 0.0, 0.0]),
            (EkvmosParams::pmos_180nm(), [0.2, 0.3, 1.8, 1.8]),
            (EkvmosParams::pmos_180nm(), [1.8, 0.4, 0.5, 1.8]),
        ];
        let h = 1e-6;
        for (p, v) in cases {
            let ev = p.eval(v, 25.0);
            let q_sum: f64 = ev.q.iter().sum();
            assert!(q_sum.abs() < 1e-20, "charge neutrality violated: {q_sum}");
            let i_sum: f64 = ev.i_dc.iter().sum();
            assert!(i_sum.abs() < 1e-18, "KCL violated: {i_sum}");
            for m in 0..4 {
                let mut vp = v;
                let mut vm = v;
                vp[m] += h;
                vm[m] -= h;
                let ep = p.eval(vp, 25.0);
                let em = p.eval(vm, 25.0);
                for k in 0..4 {
                    let g_fd = (ep.i_dc[k] - em.i_dc[k]) / (2.0 * h);
                    let c_fd = (ep.q[k] - em.q[k]) / (2.0 * h);
                    let g_err = (ev.g_mat[k][m] - g_fd).abs();
                    let c_err = (ev.cap[k][m] - c_fd).abs();
                    assert!(g_err <= 1e-8 * (1.0 + g_fd.abs()), "g[{k}][{m}] mismatch: {} vs {}", ev.g_mat[k][m], g_fd);
                    assert!(c_err <= 1e-8 * (1e-12 + c_fd.abs()), "C[{k}][{m}] mismatch: {} vs {}", ev.cap[k][m], c_fd);
                }
            }
        }
    }

    #[test]
    fn bjt_analytical_derivatives_match_fd() {
        for p in [BjtParams::small_signal_npn(), BjtParams::small_signal_pnp()] {
            let pts = if p.is_pnp { [0.0, 4.28, 5.0] } else { [5.0, 0.72, 0.0] };
            let ev = p.eval_intrinsic(pts[0], pts[1], pts[2], 50.0);
            assert!((ev.ic + ev.ib + ev.ie).abs() < 1e-15);
            let h = 1e-6;
            for m in 0..3 {
                let mut vp = pts;
                let mut vm = pts;
                vp[m] += h;
                vm[m] -= h;
                let ep = p.eval_intrinsic(vp[0], vp[1], vp[2], 50.0);
                let em = p.eval_intrinsic(vm[0], vm[1], vm[2], 50.0);
                for k in 0..3 {
                    let g_fd = (ep.i_dc[k] - em.i_dc[k]) / (2.0 * h);
                    let c_fd = (ep.q[k] - em.q[k]) / (2.0 * h);
                    assert!((ev.g_mat[k][m] - g_fd).abs() <= 1e-7 * (1.0 + g_fd.abs()));
                    assert!((ev.cap[k][m] - c_fd).abs() <= 1e-8 * (1e-12 + c_fd.abs()));
                }
            }
        }
    }

    #[test]
    fn shockley_rs_and_tempco() {
        let p = ShockleyParams { rs: 2.0, cj0: 10e-12, tt: 5e-9, ..Default::default() };
        let mut s = ShockleyState::new(p, 1, 0, 25.0);
        s.update_newton(0.9, None);
        // Verify V_j + rs * I_D == 0.9
        assert!((s.vj_op + 2.0 * s.id_dc - 0.9).abs() < 1e-12);
        // Verify tempco at fixed ~1 mA is near -2 mV/K
        let p2 = ShockleyParams { rs: 0.0, ..Default::default() };
        let mut s25 = ShockleyState::new(p2.clone(), 1, 0, 25.0);
        let mut s75 = ShockleyState::new(p2, 1, 0, 75.0);
        // Solve I_D(V) = 1e-3 at 25C and 75C
        let solve_v = |st: &mut ShockleyState| -> f64 {
            let mut v = 0.6;
            for _ in 0..20 {
                st.update_newton(v, None);
                v = st.vj_op - (st.id_dc - 1e-3) / st.g_eq;
            }
            v
        };
        let dv_dt = (solve_v(&mut s75) - solve_v(&mut s25)) / 50.0;
        assert!(dv_dt > -3.0e-3 && dv_dt < -1.0e-3, "dv/dT={dv_dt}");
    }

    #[test]
    fn fetlim_and_limvds_fixed_points() {
        for vth in [-0.45, 0.45] {
            for v in [-2.0, -0.3, vth - 0.1, vth, vth + 0.1, vth + 5.0] {
                assert!((fetlim(v, v, vth) - v).abs() < 1e-15);
                assert!((limvds(v, v) - v).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn solenoid_maxwell_reciprocity_and_energy() {
        let p = SolenoidParams::default();
        let (i, x) = (2.5, 2.0e-3);
        let ev = p.eval(i, x);
        let eps_x = 1e-7;
        let eps_i = 1e-6;
        let dpsi_dx_fd = (p.eval(i, x + eps_x).psi - p.eval(i, x - eps_x).psi) / (2.0 * eps_x);
        let dfem_di_fd = (p.eval(i + eps_i, x).f_em - p.eval(i - eps_i, x).f_em) / (2.0 * eps_i);
        // At constant current i, F_em = +∂W'/∂x|_i = i·∂ψ/∂x|_i - ∂W_mag/∂x|_i (Legendre transform).
        let dwp_dx_fd = (p.coenergy(i, x + eps_x) - p.coenergy(i, x - eps_x)) / (2.0 * eps_x);
        let dw_dx_const_i = (p.stored_energy(i, x + eps_x) - p.stored_energy(i, x - eps_x)) / (2.0 * eps_x);
        let f_from_legendre = i * dpsi_dx_fd - dw_dx_const_i;
        assert!((ev.dpsi_dx - dpsi_dx_fd).abs() < 1e-7);
        assert!((ev.dpsi_dx - dfem_di_fd).abs() < 1e-6);
        assert!((ev.f_em - dwp_dx_fd).abs() < 1e-5);
        assert!((ev.f_em - f_from_legendre).abs() < 1e-5);
    }
}
