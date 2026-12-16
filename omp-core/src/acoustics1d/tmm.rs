//! One-dimensional (plane-wave) transfer-matrix method (TMM, four-pole method) for duct and muffler acoustics.
//!
//! # Model
//!
//! Harmonic time dependence `e^{jωt}`, plane wave `e^{−jkx}`. Every element is a two-port that relates
//! the acoustic pressure `p` [Pa] and acoustic volume velocity `Q = S u` [m³/s] at its inlet to those at its
//! outlet, `[p; Q]_in = T [p; Q]_out`, `T = [[A, B], [C, D]]`; elements in a chain multiply from the inlet to
//! the outlet. All amplitudes are peak values.
//!
//! * **Straight duct** of area `S`, length `L`, uniform mean flow of Mach number `M` (positive along the chain):
//!   the convected waves `p± ∝ e^{−j k x /(1 ± M)}` give
//!   `T = e^{−j M k L/(1−M²)} [[cos kcL, j Zc sin kcL], [j sin kcL / Zc, cos kcL]]`, `kc = k/(1−M²)`,
//!   `Zc = ρc/S`. `k` is `ω/c` or the complex wavenumber of the thermoviscous models of [`super::lns`].
//!   Without flow and losses `det T = 1` (reciprocity).
//! * **Area change** `S1 → S2` with mean flow: continuity of the perturbation mass flux `S (ρ0 u + M p/c)` and of
//!   the stagnation enthalpy `p + ρ0 U u` (Bernoulli, the irreversible loss of an abrupt expansion is not
//!   modelled): `[[1, Z1M1],[M1/Z1, 1]] [p;Q]_1 = [[1, Z2M2],[M2/Z2, 1]] [p;Q]_2`. Without flow `p` and `Q`
//!   are continuous (identity). A tapered section is a staircase of short uniform ducts.
//! * **Expansion chamber** with optional extended inlet / outlet tubes (Munjal): the annulus between an
//!   extension and the chamber wall is a closed quarter-wave side branch of admittance
//!   `Y = tanh(jkL_e) S_a / Z_c` at the end of the extension. Extensions must not overlap (`L_e,in + L_e,out ≤ L`).
//! * **Helmholtz resonator** (side branch): `Y = 1/(R + jωρ l_eff/S_n + ρc²/(jωV))`, `l_eff = l + ε a`
//!   (`ε = 1.7` for a flanged neck at both ends), `R = sqrt(2ωρμ)/S_n (l/a + 2)` (Ingard). `f0 = c/(2π) sqrt(S_n/(V l_eff))`.
//! * **Side tube**: closed `Y = tanh(jkL)/Zc` (quarter-wave resonator, `f = c/(4L)`) or open `Zin = Zc
//!   (Z_L + Zc tanh jkL)/(Zc + Z_L tanh jkL)` with the flanged radiation impedance as `Z_L`.
//! * **Perforated tube** inside a closed concentric cavity (Sullivan & Crocker 1978): inner duct `(p1, Q1)`
//!   and annular cavity `(p2, Q2)` coupled through the wall impedance `Z_w = ρc ζ`,
//!   `ζ = (0.006 + jk(t_w + 0.75 d_h))/σ` (no flow):
//!   `p' = −jωρ Q/S`, `Q1' = −jωS1 p1/(ρc²) − P (p1−p2)/Z_w`, `Q2' = −jωS2 p2/(ρc²) + P (p1−p2)/Z_w`,
//!   integrated exactly with a matrix exponential; the cavity ends are closed (`Q2 = 0`). Mean flow is
//!   ignored inside the element.
//! * **End impedances**: anechoic `ρc/S`, closed, pressure release, user value, flanged
//!   `Z = ρc/S (R1(2ka) + jX1(2ka))` (Rayleigh piston, exact), unflanged (Levine–Schwinger, Norris & Sheng
//!   1989 fit of the reflection coefficient `R = −|R| e^{−2jkl}`, valid to `ka ≈ 3.8`).
//!
//! # Muffler figures of merit
//!
//! With anechoic terminations (`p−` of the outlet = 0), the transmission loss is the ratio of incident to
//! transmitted sound power, `W± = |p±|² S (1 ± M)² / (2ρc)`:
//! `TL = 20 log10 |½ (A + B/Z0o + Z0i C + Z0i D/Z0o)| + 10 log10 (S_i (1+M_i)² / (S_o (1+M_o)²))`.
//! For `S_i = S_o` and no flow this is the classical `TL = 20 log10|½(A + B/Z0 + C Z0 + D)|`; an expansion chamber
//! gives `TL = 10 log10(1 + ¼(m − 1/m)² sin²kL)`.
//! The insertion loss compares the volume velocity at the (real) termination `Z_L` of a source `p_s` with
//! impedance `Z_s` with and without the muffler (direct connection of inlet and outlet):
//! `IL = 20 log10 |((A + Z_s C) Z_L + B + Z_s D)/(Z_L + Z_s)|`. The noise reduction is the level difference
//! of inlet and outlet plane pressure, `NR = 20 log10 |A + B/Z_L|`.
//!
//! # References
//!
//! M. L. Munjal, *Acoustics of Ducts and Mufflers*, 2nd ed., Wiley, 2014.
//! H. Levine, J. Schwinger, Phys. Rev. 73, 383 (1948); A. N. Norris, I. C. Sheng, J. Sound Vib. 135, 85 (1989).
//! U. Ingard, J. Acoust. Soc. Am. 25, 1037 (1953). J. W. Sullivan, M. J. Crocker, J. Acoust. Soc. Am. 64, 207 (1978).

use super::lns;
use super::special::piston_impedance;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

const J: C = C::new(0.0, 1.0);
const ONE: C = C::new(1.0, 0.0);
const ZERO: C = C::new(0.0, 0.0);

/// Transfer matrix `[A, B, C, D]` with `[p; Q]_in = T [p; Q]_out`.
pub type Tm = [C; 4];

/// The identity two-port.
pub const IDENTITY: Tm = [ONE, ZERO, ZERO, ONE];

/// Product `a · b` of two-ports (`a` nearer to the inlet).
pub fn mul(a: Tm, b: Tm) -> Tm {
    [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]]
}

/// Determinant `AD − BC` (1 for a lossless reciprocal two-port without flow).
pub fn det(a: Tm) -> C {
    a[0] * a[3] - a[1] * a[2]
}

/// Inverse two-port.
pub fn inv(a: Tm) -> Tm {
    let d = det(a);
    [a[3] / d, -a[1] / d, -a[2] / d, a[0] / d]
}

/// Mean state of the gas in a duct.
#[derive(Clone, Copy, Debug)]
pub struct Gas {
    /// density [kg/m³]
    pub rho: f64,
    /// speed of sound [m/s]
    pub c: f64,
    /// dynamic viscosity [Pa s]
    pub mu: f64,
    /// ratio of specific heats [-]
    pub gamma: f64,
    /// Prandtl number [-]
    pub pr: f64,
    /// static pressure [Pa]
    pub p0: f64,
}

impl Gas {
    /// Dry air as an ideal gas at temperature `t` [K] and pressure `p0` [Pa] (Sutherland viscosity).
    pub fn air(t: f64, p0: f64) -> Gas {
        const R: f64 = 287.058;
        const GAMMA: f64 = 1.4;
        let mu = 1.458e-6 * t.powf(1.5) / (t + 110.4);
        Gas { rho: p0 / (R * t), c: (GAMMA * R * t).sqrt(), mu, gamma: GAMMA, pr: 0.707, p0 }
    }

    /// Kinematic viscosity [m²/s].
    pub fn nu(&self) -> f64 {
        self.mu / self.rho
    }
}

/// Cross-section of a duct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Section {
    /// circular, diameter `d` [m]
    Circle { d: f64 },
    /// rectangular `w × h` [m] (thermoviscous losses with the hydraulic radius)
    Rect { w: f64, h: f64 },
    /// parallel plates `h` apart (`h ≪ w`), width `w` [m] (exact slit model for the LNS losses)
    Slit { w: f64, h: f64 },
}

impl Section {
    pub fn area(&self) -> f64 {
        match *self {
            Section::Circle { d } => PI * d * d / 4.0,
            Section::Rect { w, h } | Section::Slit { w, h } => w * h,
        }
    }

    pub fn perimeter(&self) -> f64 {
        match *self {
            Section::Circle { d } => PI * d,
            Section::Rect { w, h } | Section::Slit { w, h } => 2.0 * (w + h),
        }
    }

    /// Hydraulic radius `2A/P` [m] (the radius of a circular tube).
    pub fn hydraulic_radius(&self) -> f64 {
        2.0 * self.area() / self.perimeter()
    }
}

/// Plane wave in a duct: complex wavenumber `k` [1/m] and characteristic specific impedance `zc` [Pa s/m]
/// (the acoustic impedance of a duct of area `S` is `zc/S`).
#[derive(Clone, Copy, Debug)]
pub struct Wave {
    pub k: C,
    pub zc: C,
}

/// How wall losses are modelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// lossless
    None,
    /// Kirchhoff wide-duct attenuation (viscous and thermal boundary layers)
    Kirchhoff,
    /// linearized Navier–Stokes, low reduced frequency (Zwikker–Kosten / Stinson): narrow ducts and slits
    Lns,
}

/// Plane wave in a duct of `sec` at angular frequency `w` [rad/s].
pub fn wave(g: &Gas, sec: &Section, loss: Loss, w: f64) -> Wave {
    match loss {
        Loss::None => Wave { k: C::new(w / g.c, 0.0), zc: C::new(g.rho * g.c, 0.0) },
        Loss::Kirchhoff => lns::wave_kirchhoff(g, sec, w),
        Loss::Lns => lns::wave(g, sec, w),
    }
}

/// Straight duct of area `s` [m²], length `len` [m] with Mach number `mach` of the mean flow (positive along the chain).
pub fn pipe(wv: &Wave, s: f64, len: f64, mach: f64) -> Tm {
    let b = 1.0 - mach * mach;
    let kl = wv.k * (len / b);
    let ph = (-J * wv.k * (mach * len / b)).exp();
    let z = wv.zc / s;
    let (cs, sn) = (kl.cos(), kl.sin());
    [ph * cs, ph * J * z * sn, ph * J * sn / z, ph * cs]
}

/// Admittance in parallel (side branch) at the junction: `Q_in = Q_out + Y p`.
pub fn shunt(y: C) -> Tm {
    [ONE, ZERO, y, ONE]
}

/// Impedance in series: `p_in = p_out + Z Q`.
pub fn series(z: C) -> Tm {
    [ONE, z, ZERO, ONE]
}

/// Abrupt area change `s1 → s2` with Mach numbers `m1`, `m2` (see the module documentation).
pub fn area_change(g: &Gas, s1: f64, s2: f64, m1: f64, m2: f64) -> Tm {
    if m1 == 0.0 && m2 == 0.0 {
        return IDENTITY;
    }
    let (z1, z2) = (g.rho * g.c / s1, g.rho * g.c / s2);
    let l = [ONE, C::new(z1 * m1, 0.0), C::new(m1 / z1, 0.0), ONE];
    let r = [ONE, C::new(z2 * m2, 0.0), C::new(m2 / z2, 0.0), ONE];
    mul(inv(l), r)
}

/// Kind of termination at the end of a duct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EndKind {
    /// matched, no reflection: `Z = ρc/S`
    Anechoic,
    /// open end in an infinite flange (exact piston radiation impedance)
    Flanged,
    /// open end of a thin-walled pipe (Levine–Schwinger, Norris & Sheng fit)
    Unflanged,
    /// rigid wall
    Closed,
    /// `p = 0`
    PressureRelease,
    /// user impedance, normalized `ζ = Z S/(ρ c)`
    Impedance(C),
}

/// Radiation impedance `Z` [Pa s/m³] (at the plane of the duct end) of a termination of area `s`.
pub fn end_impedance(kind: &EndKind, g: &Gas, s: f64, w: f64) -> C {
    let z0 = g.rho * g.c / s;
    let ka = w / g.c * (s / PI).sqrt();
    match *kind {
        EndKind::Anechoic => C::new(z0, 0.0),
        EndKind::Flanged => {
            let (r1, x1) = piston_impedance(2.0 * ka);
            z0 * C::new(r1, x1)
        }
        EndKind::Unflanged => {
            let kac = ka.min(3.8);
            let x = kac * kac;
            let r = ((1.0 + 0.2 * kac - 0.084 * x) / (1.0 + 0.2 * kac + 0.416 * x)).max(0.0);
            let l_over_a = (0.6133 + 0.027 * x) / (1.0 + 0.19 * x);
            let refl = -C::from_polar(r, -2.0 * ka * l_over_a);
            z0 * (ONE + refl) / (ONE - refl)
        }
        EndKind::Closed => C::new(1.0e12 * z0, 0.0),
        EndKind::PressureRelease => C::new(1.0e-9 * z0, 0.0),
        EndKind::Impedance(zeta) => z0 * zeta,
    }
}

/// Source of a muffler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// anechoic (matched) source `Z_s = ρc/S_in`
    Anechoic,
    /// constant pressure `Z_s = 0`
    ConstantPressure,
    /// constant volume velocity `Z_s → ∞`
    ConstantVelocity,
    /// `Z_s = ζ_s ρc/S_in`
    Impedance(C),
}

/// Annulus of outer diameter `dc` and inner diameter `di` as a slit of the same area and hydraulic radius.
fn annulus(dc: f64, di: f64) -> Section {
    Section::Slit { w: PI * (dc + di) / 2.0, h: (dc - di) / 2.0 }
}

/// `tanh(x)` of a complex `x` that stays finite where `cosh(x)` vanishes (the quarter-wave resonance of a lossless tube).
fn safe_tanh(x: C) -> C {
    if x.re.abs() > 20.0 {
        return C::new(x.re.signum(), 0.0);
    }
    let ch = x.cosh();
    let ch = if ch.norm() < 1.0e-12 { C::new(1.0e-12, 0.0) } else { ch };
    x.sinh() / ch
}

/// Admittance of a closed tube section of area `s`, length `l` seen from its open end.
fn closed_tube_admittance(wv: &Wave, s: f64, l: f64) -> C {
    safe_tanh(J * wv.k * l) * s / wv.zc
}

/// Resonance frequency [Hz] of a Helmholtz resonator: neck diameter `neck_d`, length `neck_len`, cavity volume
/// `volume`, end correction `end_corr` neck radii in total.
pub fn helmholtz_f0(g: &Gas, neck_d: f64, neck_len: f64, volume: f64, end_corr: f64) -> f64 {
    let sn = PI * neck_d * neck_d / 4.0;
    let leff = neck_len + end_corr * neck_d / 2.0;
    g.c / (2.0 * PI) * (sn / (volume * leff)).sqrt()
}

/// Admittance of a Helmholtz resonator (neck + cavity) at angular frequency `w`.
pub fn helmholtz_admittance(g: &Gas, neck_d: f64, neck_len: f64, volume: f64, end_corr: f64, visc: bool, w: f64) -> C {
    let a = neck_d / 2.0;
    let sn = PI * a * a;
    let leff = neck_len + end_corr * a;
    let r = if visc { (2.0 * w * g.rho * g.mu).sqrt() / sn * (neck_len / a + 2.0) } else { 0.0 };
    let z_neck = C::new(r, w * g.rho * leff / sn);
    let z_cav = C::new(0.0, -g.rho * g.c * g.c / (w * volume));
    let z = z_neck + z_cav;
    // at the resonance of a lossless branch the impedance vanishes: keep the admittance finite
    ONE / if z.norm() < 1.0e-6 { C::new(1.0e-6, 0.0) } else { z }
}

type M4 = [[C; 4]; 4];

fn m4_identity() -> M4 {
    let mut m = [[ZERO; 4]; 4];
    for (i, r) in m.iter_mut().enumerate() {
        r[i] = ONE;
    }
    m
}

fn m4_mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[ZERO; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            for j in 0..4 {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

/// Matrix exponential of a 4×4 complex matrix (scaling and squaring, Taylor series).
fn m4_expm(a: &M4) -> M4 {
    let nrm = a.iter().map(|r| r.iter().map(|x| x.norm()).sum::<f64>()).fold(0.0, f64::max);
    let s = if nrm > 0.5 { (nrm / 0.5).log2().ceil() as i32 } else { 0 };
    let sc = 0.5f64.powi(s);
    let mut b = *a;
    for r in b.iter_mut() {
        for x in r.iter_mut() {
            *x *= sc;
        }
    }
    let mut e = m4_identity();
    let mut term = m4_identity();
    for k in 1..=26 {
        term = m4_mul(&term, &b);
        for r in term.iter_mut() {
            for x in r.iter_mut() {
                *x /= k as f64;
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                e[i][j] += term[i][j];
            }
        }
    }
    for _ in 0..s {
        e = m4_mul(&e, &e);
    }
    e
}

/// Perforated inner duct (area `s1`, perimeter `perim`, length `len`) in a closed concentric cavity (area `s2`)
/// coupled through the wall impedance `zw` [Pa s/m] (specific, `Z_w = ρcζ`). Lossless gas, no mean flow.
pub fn perforated(g: &Gas, s1: f64, s2: f64, perim: f64, len: f64, zw: C, w: f64) -> Result<Tm, String> {
    for attempt in 0..3 {
        let w = w * (1.0 + 1.0e-9 * attempt as f64);
        let (rho, c2) = (g.rho, g.c * g.c);
        let y = perim / zw;
        let mut a = [[ZERO; 4]; 4];
        a[0][1] = -J * w * rho / s1;
        a[1][0] = -J * w * s1 / (rho * c2) - y;
        a[1][2] = y;
        a[2][3] = -J * w * rho / s2;
        a[3][2] = -J * w * s2 / (rho * c2) - y;
        a[3][0] = y;
        for r in a.iter_mut() {
            for x in r.iter_mut() {
                *x *= len;
            }
        }
        let m = m4_expm(&a);
        // closed cavity ends: Q2(0) = Q2(L) = 0 → p2(0) from Q2(L) = M30 p1 + M31 Q1 + M32 p2(0) = 0
        if m[3][2].norm() < 1.0e-9 * s2 / (g.rho * g.c) {
            continue;
        }
        let (e0, e1) = (-m[3][0] / m[3][2], -m[3][1] / m[3][2]);
        let n = [m[0][0] + m[0][2] * e0, m[0][1] + m[0][2] * e1, m[1][0] + m[1][2] * e0, m[1][1] + m[1][2] * e1];
        if det(n).norm() < 1.0e-300 {
            return Err("the perforated element is singular".into());
        }
        return Ok(inv(n));
    }
    Err("the perforated element is singular (cavity resonance of an uncoupled cavity)".into())
}

/// Wall impedance ratio `ζ = Z_w/(ρc)` of a perforated plate without flow (Sullivan & Crocker): hole diameter `dh`,
/// wall thickness `tw`, porosity `sigma`.
pub fn perforate_zeta(g: &Gas, dh: f64, tw: f64, sigma: f64, w: f64) -> C {
    let k = w / g.c;
    C::new(0.006, k * (tw + 0.75 * dh)) / sigma
}

/// A two-port element of a muffler chain.
#[derive(Clone, Debug)]
pub enum Element {
    /// straight duct
    Pipe { sec: Section, len: f64, loss: Loss },
    /// circular area change `d1 → d2`: abrupt (`len = 0`) or conical over `len` (staircase of 24 steps)
    Transition { d1: f64, d2: f64, len: f64, loss: Loss },
    /// expansion chamber with optional extended inlet / outlet tubes
    Chamber { d_in: f64, d_c: f64, d_out: f64, len: f64, ext_in: f64, ext_out: f64, loss: Loss },
    /// Helmholtz resonator side branch
    Helmholtz { neck_d: f64, neck_len: f64, volume: f64, end_corr: f64, visc: bool },
    /// side tube of diameter `d`, length `len` (+ end correction of `end_corr` radii), closed or open (flanged)
    Stub { d: f64, len: f64, end_corr: f64, open: bool, loss: Loss },
    /// perforated tube in a concentric cavity of diameter `d_out`; `zeta` overrides the plate impedance model
    Perforated { d_in: f64, d_out: f64, len: f64, hole_d: f64, wall_t: f64, porosity: f64, zeta: Option<C> },
}

/// Evaluation context of the elements: gas, angular frequency and mean volume flow `q_mean` [m³/s] (along the chain).
#[derive(Clone, Copy, Debug)]
pub struct Ctx {
    pub gas: Gas,
    pub w: f64,
    pub q_mean: f64,
}

impl Ctx {
    /// Mach number of the mean flow in a duct of area `s`.
    pub fn mach(&self, s: f64) -> f64 {
        self.q_mean / (s * self.gas.c)
    }
}

fn circ_area(d: f64) -> f64 {
    PI * d * d / 4.0
}

impl Element {
    /// Duct area at the inlet; `None` for side branches (they take the area of the duct they sit on).
    pub fn s_in(&self) -> Option<f64> {
        match self {
            Element::Pipe { sec, .. } => Some(sec.area()),
            Element::Transition { d1, .. } => Some(circ_area(*d1)),
            Element::Chamber { d_in, .. } => Some(circ_area(*d_in)),
            Element::Perforated { d_in, .. } => Some(circ_area(*d_in)),
            Element::Helmholtz { .. } | Element::Stub { .. } => None,
        }
    }

    /// Duct area at the outlet; `None` for side branches.
    pub fn s_out(&self) -> Option<f64> {
        match self {
            Element::Pipe { sec, .. } => Some(sec.area()),
            Element::Transition { d2, .. } => Some(circ_area(*d2)),
            Element::Chamber { d_out, .. } => Some(circ_area(*d_out)),
            Element::Perforated { d_in, .. } => Some(circ_area(*d_in)),
            Element::Helmholtz { .. } | Element::Stub { .. } => None,
        }
    }

    /// Checks the dimensions of the element.
    pub fn check(&self) -> Result<(), String> {
        let pos = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 { Ok(()) } else { Err(format!("{name} must be positive")) }
        };
        let nonneg = |name: &str, v: f64| {
            if v.is_finite() && v >= 0.0 { Ok(()) } else { Err(format!("{name} must not be negative")) }
        };
        match self {
            Element::Pipe { sec, len, .. } => {
                match *sec {
                    Section::Circle { d } => pos("the diameter", d)?,
                    Section::Rect { w, h } | Section::Slit { w, h } => {
                        pos("the width", w)?;
                        pos("the height", h)?;
                    }
                }
                nonneg("the length", *len)
            }
            Element::Transition { d1, d2, len, .. } => {
                pos("the diameter d1", *d1)?;
                pos("the diameter d2", *d2)?;
                nonneg("the length", *len)
            }
            Element::Chamber { d_in, d_c, d_out, len, ext_in, ext_out, .. } => {
                pos("the inlet diameter", *d_in)?;
                pos("the chamber diameter", *d_c)?;
                pos("the outlet diameter", *d_out)?;
                pos("the length", *len)?;
                nonneg("the inlet extension", *ext_in)?;
                nonneg("the outlet extension", *ext_out)?;
                if *ext_in > 0.0 && d_c <= d_in {
                    return Err("the chamber must be wider than the extended inlet tube".into());
                }
                if *ext_out > 0.0 && d_c <= d_out {
                    return Err("the chamber must be wider than the extended outlet tube".into());
                }
                if ext_in + ext_out > *len * (1.0 + 1e-12) {
                    return Err(
                        "the inlet and outlet extensions overlap (their sum exceeds the chamber length): not supported"
                            .into(),
                    );
                }
                Ok(())
            }
            Element::Helmholtz { neck_d, neck_len, volume, end_corr, .. } => {
                pos("the neck diameter", *neck_d)?;
                pos("the neck length", *neck_len)?;
                pos("the cavity volume", *volume)?;
                nonneg("the end correction", *end_corr)
            }
            Element::Stub { d, len, end_corr, .. } => {
                pos("the diameter", *d)?;
                pos("the length", *len)?;
                nonneg("the end correction", *end_corr)
            }
            Element::Perforated { d_in, d_out, len, hole_d, wall_t, porosity, .. } => {
                pos("the tube diameter", *d_in)?;
                pos("the length", *len)?;
                pos("the hole diameter", *hole_d)?;
                pos("the wall thickness", *wall_t)?;
                if !(*porosity > 0.0 && *porosity <= 1.0) {
                    return Err("the porosity must be in (0, 1]".into());
                }
                if d_out <= d_in {
                    return Err("the cavity must be wider than the perforated tube".into());
                }
                Ok(())
            }
        }
    }

    /// Transfer matrix of the element at the context's frequency.
    pub fn matrix(&self, cx: &Ctx) -> Result<Tm, String> {
        let g = &cx.gas;
        let w = cx.w;
        let duct = |sec: Section, len: f64, loss: Loss| -> Tm {
            let s = sec.area();
            pipe(&wave(g, &sec, loss, w), s, len, cx.mach(s))
        };
        let jump = |s1: f64, s2: f64| area_change(g, s1, s2, cx.mach(s1), cx.mach(s2));
        Ok(match self {
            Element::Pipe { sec, len, loss } => duct(*sec, *len, *loss),
            Element::Transition { d1, d2, len, loss } => {
                if *len <= 0.0 {
                    jump(circ_area(*d1), circ_area(*d2))
                } else {
                    const N: usize = 24;
                    let mut t = IDENTITY;
                    let mut s_prev = circ_area(*d1);
                    for i in 0..N {
                        let d = d1 + (d2 - d1) * (i as f64 + 0.5) / N as f64;
                        let s = circ_area(d);
                        t = mul(t, jump(s_prev, s));
                        t = mul(t, duct(Section::Circle { d }, len / N as f64, *loss));
                        s_prev = s;
                    }
                    mul(t, jump(s_prev, circ_area(*d2)))
                }
            }
            Element::Chamber { d_in, d_c, d_out, len, ext_in, ext_out, loss } => {
                let (si, sc, so) = (circ_area(*d_in), circ_area(*d_c), circ_area(*d_out));
                let mut t = IDENTITY;
                if *ext_in > 0.0 {
                    t = mul(t, duct(Section::Circle { d: *d_in }, *ext_in, *loss));
                    let ann = annulus(*d_c, *d_in);
                    t = mul(t, shunt(closed_tube_admittance(&wave(g, &ann, *loss, w), ann.area(), *ext_in)));
                }
                t = mul(t, jump(si, sc));
                let mid = (len - ext_in - ext_out).max(0.0);
                t = mul(t, duct(Section::Circle { d: *d_c }, mid, *loss));
                if *ext_out > 0.0 {
                    let ann = annulus(*d_c, *d_out);
                    t = mul(t, shunt(closed_tube_admittance(&wave(g, &ann, *loss, w), ann.area(), *ext_out)));
                }
                t = mul(t, jump(sc, so));
                if *ext_out > 0.0 {
                    t = mul(t, duct(Section::Circle { d: *d_out }, *ext_out, *loss));
                }
                t
            }
            Element::Helmholtz { neck_d, neck_len, volume, end_corr, visc } => {
                shunt(helmholtz_admittance(g, *neck_d, *neck_len, *volume, *end_corr, *visc, w))
            }
            Element::Stub { d, len, end_corr, open, loss } => {
                let sec = Section::Circle { d: *d };
                let s = sec.area();
                let wv = wave(g, &sec, *loss, w);
                let l = len + end_corr * d / 2.0;
                if *open {
                    let zl = end_impedance(&EndKind::Flanged, g, s, w) * s / wv.zc; // normalized to Zc
                    let th = safe_tanh(J * wv.k * l);
                    // Z_in = Zc (zl + th)/(1 + zl th); Y = 1/Z_in
                    shunt(s / wv.zc * (ONE + zl * th) / (zl + th))
                } else {
                    shunt(closed_tube_admittance(&wv, s, l))
                }
            }
            Element::Perforated { d_in, d_out, len, hole_d, wall_t, porosity, zeta } => {
                let s1 = circ_area(*d_in);
                let s2 = circ_area(*d_out) - s1;
                let z = zeta.unwrap_or_else(|| perforate_zeta(g, *hole_d, *wall_t, *porosity, w));
                perforated(g, s1, s2, PI * d_in, *len, z * (g.rho * g.c), w)?
            }
        })
    }
}

/// Figures of merit of a muffler at one frequency.
#[derive(Clone, Copy, Debug)]
pub struct Response {
    /// frequency [Hz]
    pub f: f64,
    /// transmission loss with anechoic terminations [dB]
    pub tl: f64,
    /// insertion loss with the actual source and termination relative to a direct connection [dB]
    pub il: f64,
    /// noise reduction `L_p(inlet plane) − L_p(outlet plane)` with the actual termination [dB]
    pub nr: f64,
    /// input impedance of the chain with the actual termination [Pa s/m³]
    pub z_in: C,
    /// total transfer matrix
    pub t: Tm,
}

/// A chain of elements from a source to a termination in a gas with mean flow.
#[derive(Clone, Debug)]
pub struct Muffler {
    pub gas: Gas,
    /// Mach number of the mean flow in the inlet duct (positive from the source to the termination; 0: no flow)
    pub mach_in: f64,
    pub elems: Vec<Element>,
    pub source: Source,
    pub end: EndKind,
}

fn db(a: f64) -> f64 {
    20.0 * a.max(1.0e-300).log10()
}

impl Muffler {
    /// Duct areas at the inlet and at the outlet of the chain.
    pub fn areas(&self) -> Result<(f64, f64), String> {
        let s_in = self
            .elems
            .iter()
            .find_map(|e| e.s_in())
            .ok_or("the chain needs at least one duct element (pipe, chamber, ...)")?;
        let s_out = self
            .elems
            .iter()
            .rev()
            .find_map(|e| e.s_out())
            .ok_or("the chain needs at least one duct element (pipe, chamber, ...)")?;
        Ok((s_in, s_out))
    }

    /// Mean volume flow [m³/s].
    pub fn q_mean(&self) -> Result<f64, String> {
        Ok(self.mach_in * self.gas.c * self.areas()?.0)
    }

    /// Total transfer matrix at frequency `f` [Hz]: the elements in order with an abrupt area change (identity
    /// without flow) wherever the outlet area of one differs from the inlet area of the next.
    pub fn matrix(&self, f: f64) -> Result<Tm, String> {
        if !(f.is_finite() && f > 0.0) {
            return Err("the frequency must be positive".into());
        }
        let cx = Ctx { gas: self.gas, w: 2.0 * PI * f, q_mean: self.q_mean()? };
        let (s_in, _) = self.areas()?;
        let s_min = self.elems.iter().flat_map(|e| [e.s_in(), e.s_out()]).flatten().fold(s_in, f64::min);
        if cx.mach(s_min).abs() >= 0.9 {
            return Err("the Mach number of the mean flow must stay below 0.9 in every duct (it is highest in the narrowest one)".into());
        }
        let mut t = IDENTITY;
        let mut s_cur = s_in;
        for e in &self.elems {
            e.check()?;
            if let Some(si) = e.s_in()
                && (si - s_cur).abs() > 1.0e-9 * s_cur
            {
                t = mul(t, area_change(&self.gas, s_cur, si, cx.mach(s_cur), cx.mach(si)));
                s_cur = si;
            }
            t = mul(t, e.matrix(&cx)?);
            if let Some(so) = e.s_out() {
                s_cur = so;
            }
        }
        Ok(t)
    }

    /// Transmission loss, insertion loss and noise reduction at frequency `f` [Hz].
    pub fn response(&self, f: f64) -> Result<Response, String> {
        let t = self.matrix(f)?;
        let w = 2.0 * PI * f;
        let g = &self.gas;
        let (s_i, s_o) = self.areas()?;
        let q = self.q_mean()?;
        let (m_i, m_o) = (q / (s_i * g.c), q / (s_o * g.c));
        let (z0i, z0o) = (g.rho * g.c / s_i, g.rho * g.c / s_o);
        // transmission loss: anechoic outlet, Q2 = p2/Z0o
        let a = (t[0] + t[1] / z0o + z0i * t[2] + z0i * t[3] / z0o) * 0.5;
        let tl = db(a.norm()) + 10.0 * (s_i * (1.0 + m_i).powi(2) / (s_o * (1.0 + m_o).powi(2))).log10();
        let zl = end_impedance(&self.end, g, s_o, w);
        let zs = match self.source {
            Source::Anechoic => C::new(z0i, 0.0),
            Source::ConstantPressure => ZERO,
            Source::ConstantVelocity => C::new(1.0e12 * z0i, 0.0),
            Source::Impedance(zeta) => zeta * z0i,
        };
        let il = db((((t[0] + zs * t[2]) * zl + t[1] + zs * t[3]) / (zl + zs)).norm());
        let nr = db((t[0] + t[1] / zl).norm());
        let z_in = (t[0] * zl + t[1]) / (t[2] * zl + t[3]);
        Ok(Response { f, tl, il, nr, z_in, t })
    }

    /// [`Muffler::response`] at every frequency of `freqs`.
    pub fn sweep(&self, freqs: &[f64]) -> Result<Vec<Response>, String> {
        freqs.iter().map(|f| self.response(*f)).collect()
    }
}
