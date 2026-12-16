//! Electrochemical and thermoelectric two-terminal devices of the circuit engine: the battery
//! equivalent circuit (`el_battery`) and the thermoelectric (Peltier / Seebeck) module (`el_peltier`).
//!
//! Both are Thevenin branches of the modified nodal analysis with one branch unknown, the current
//! `i` flowing into the p terminal, through the device and out of n:
//!     v_p − v_n − R_eff·i = E
//! * battery: E = OCV(SOC) − Σ a_k·v_k and R_eff = R0 + Σ R_k·(1 − a_k), a_k = exp(−h/τ_k): the RC
//!   polarization voltages are integrated exactly for a current held over the step (zero-order hold),
//!   so a constant-current discharge gives the exact step response; the state of charge is the exact
//!   integral of that current.
//! * thermoelectric module: E = α·(T_h − T_c) (Seebeck EMF at the node temperatures of the start of the
//!   step) and R_eff = R; the current pumps the Peltier heat α·i·T from the cold to the hot side, the
//!   Joule heat i²R goes half to each side, and the conductance K between the sides is a heat path of
//!   the thermal network.

use super::thermal::Heat;
use crate::model::FnSpec;

/// Kelvin offset of the circuit temperatures (°C).
const K0: f64 = 273.15;

/// One RC polarization pair of a battery (pack values).
#[derive(Clone, Debug)]
pub struct Rc {
    /// resistance at the present temperature and at the reference temperature
    pub r: f64,
    pub r_ref: f64,
    pub c: f64,
    /// voltage drop in the discharge direction [V]
    pub v: f64,
}

/// Battery cell or pack: OCV(SOC), series resistance, up to two RC pairs (pack values: ns in series, np in parallel).
#[derive(Clone, Debug)]
pub struct Batt {
    pub p: usize,
    pub n: usize,
    /// open-circuit voltage of one cell versus state of charge (0..1)
    pub ocv: FnSpec,
    pub ns: f64,
    /// pack capacity [C]
    pub q: f64,
    pub soc: f64,
    /// pack series resistance at the present temperature and at the reference temperature
    pub r0: f64,
    pub r0_ref: f64,
    pub rc: Vec<Rc>,
    /// entropic coefficient dU/dT of a cell [V/K]
    pub dudt: f64,
    /// discharge current (out of p) and terminal voltage of the last point
    pub i: f64,
    pub v: f64,
    /// heat generation of the last step [W] and its integral [J]
    pub p_heat: f64,
    pub e_heat: f64,
    /// charge delivered [C] and energy delivered at the terminals [J] (discharge positive)
    pub ah: f64,
    pub e_out: f64,
    pub heat: Option<Heat>,
}

impl Batt {
    /// Scales every resistance of the cell model (series resistance and the polarization resistances) to the present
    /// temperature: R = R_ref·`f`, with `f` the multiplier of the thermal node ([`Heat::factor`]). The capacitances
    /// stay, so the time constants of the polarization pairs follow the resistances.
    pub fn set_r_factor(&mut self, f: f64) {
        self.r0 = self.r0_ref * f;
        for k in self.rc.iter_mut() {
            k.r = k.r_ref * f;
        }
    }

    /// Open-circuit voltage of the pack at the present state of charge.
    pub fn ocv_pack(&self) -> f64 {
        self.ns * self.ocv.eval(self.soc.clamp(0.0, 1.0))
    }

    /// Thevenin parameters (R_eff, E) of a step of length `h` (None: DC operating point).
    pub fn thevenin(&self, h: Option<f64>) -> (f64, f64) {
        let mut r = self.r0;
        let mut e = self.ocv_pack();
        for k in &self.rc {
            match h {
                Some(h) => {
                    let a = (-h / (k.r * k.c).max(1e-30)).exp();
                    r += k.r * (1.0 - a);
                    e -= a * k.v;
                }
                None => r += k.r,
            }
        }
        (r, e)
    }

    /// Accepts the step of length `h` with the branch current `i_b` (into p) and terminal voltage `v`;
    /// returns the heat generated over the step [J].
    pub fn commit(&mut self, h: f64, i_b: f64, v: f64) -> f64 {
        let i = -i_b;
        let mut q = self.r0 * i * i * h;
        for k in self.rc.iter_mut() {
            let tau = (k.r * k.c).max(1e-30);
            let a = (-h / tau).exp();
            let vinf = k.r * i;
            let d = k.v - vinf;
            // ∫ v(t)²/R dt of v(t) = v∞ + (v0 − v∞)·e^(−t/τ)
            q += (vinf * vinf * h + 2.0 * vinf * d * tau * (1.0 - a) + d * d * 0.5 * tau * (1.0 - a * a))
                / k.r.max(1e-30);
            k.v = vinf + d * a;
        }
        // reversible (entropic) heat of the cells: −i·T·dU/dT per cell
        let t = self.heat.as_ref().map(|h| h.t).unwrap_or(25.0) + K0;
        q -= self.ns * i * t * self.dudt * h;
        // Coulomb counting clamped to physical [0, 1] state-of-charge bounds
        self.soc = (self.soc - i * h / self.q.max(1e-30)).clamp(0.0, 1.0);
        self.ah += i * h;
        self.e_out += 0.5 * (self.i * self.v + i * v) * h;
        self.i = i;
        self.v = v;
        self.p_heat = q / h.max(1e-300);
        self.e_heat += q;
        q
    }
}

/// Thermoelectric module (pack values of all couples): Seebeck coefficient, electrical resistance and
/// thermal conductance between the sides.
#[derive(Clone, Debug)]
pub struct Tec {
    pub p: usize,
    pub n: usize,
    pub alpha: f64,
    pub r: f64,
    pub k: f64,
    /// side temperatures [K] (from the thermal network, or the ambient)
    pub t_h: f64,
    pub t_c: f64,
    /// current into p (cooling direction) and voltage of the last point
    pub i: f64,
    pub v: f64,
    /// heat absorbed at the cold side and released at the hot side [W] (conduction K·ΔT included)
    pub q_c: f64,
    pub q_h: f64,
    /// heat released into the hot node and absorbed from the cold node since the last read [J]
    /// (Peltier and Joule heat; the conduction is a heat path of the network)
    pub e_h: f64,
    pub e_c: f64,
    /// sides wired to a thermal network
    pub ext_h: bool,
    pub ext_c: bool,
    pub e_el: f64,
}

impl Tec {
    pub fn emf(&self) -> f64 {
        self.alpha * (self.t_h - self.t_c)
    }

    pub fn commit(&mut self, h: f64, i: f64, v: f64) {
        let (pel_c, pel_h, joule) = (self.alpha * i * self.t_c, self.alpha * i * self.t_h, i * i * self.r);
        let cond = self.k * (self.t_h - self.t_c);
        self.q_c = pel_c - 0.5 * joule - cond;
        self.q_h = pel_h + 0.5 * joule - cond;
        self.e_c += (pel_c - 0.5 * joule) * h;
        self.e_h += (pel_h + 0.5 * joule) * h;
        self.e_el += 0.5 * (self.i * self.v + i * v) * h;
        self.i = i;
        self.v = v;
    }
}

/// Converts the maximum ratings of a thermoelectric cooler datasheet (hot side temperature T_h [K],
/// I_max [A], V_max [V], ΔT_max [K]) into the module parameters (α [V/K], R [Ω], K [W/K]):
/// α = V_max/T_h, R = V_max·(T_h − ΔT_max)/(I_max·T_h), K = I_max·V_max·(T_h − ΔT_max)/(2·T_h·ΔT_max).
pub fn tec_from_datasheet(t_h: f64, i_max: f64, v_max: f64, dt_max: f64) -> (f64, f64, f64) {
    let alpha = v_max / t_h;
    let r = v_max * (t_h - dt_max) / (i_max * t_h);
    let k = i_max * v_max * (t_h - dt_max) / (2.0 * t_h * dt_max);
    (alpha, r, k)
}

/// Photovoltaic cell / module, single-diode model (values of the ns cells in series):
///     I = I_ph − I_0·(exp((V + I·R_s)/a) − 1) − (V + I·R_s)/R_sh,  a = n·ns·k·T/q,
/// I the current out of the + terminal. I_ph ∝ irradiance; I_0 and I_ph follow from the datasheet I_sc, V_oc at the
/// cell temperature (temperature coefficients of I_sc and V_oc). Stamped as a Norton equivalent linearized at the
/// terminal voltage of each Newton iteration (the implicit equation in I is solved inside the device).
#[derive(Clone, Debug)]
pub struct Pv {
    pub p: usize,
    pub n: usize,
    pub isc: f64,
    pub voc: f64,
    pub n_id: f64,
    pub ns: f64,
    pub rs: f64,
    pub rsh: f64,
    /// relative temperature coefficients of I_sc and V_oc [1/K]
    pub a_isc: f64,
    pub b_voc: f64,
    /// irradiance [W/m²] versus time and its present value
    pub irr: FnSpec,
    pub g: f64,
    /// absorbing area [m²] and absorptance (heat into the heat interface: α·G·A − V·I)
    pub area: f64,
    pub absorb: f64,
    /// cell temperature [°C] when no heat interface is wired
    pub t_cell: f64,
    pub heat: Option<Heat>,
    // derived at the present temperature and irradiance
    pub iph: f64,
    pub i0: f64,
    pub a: f64,
    // Newton operating point: voltage, current, dI/dV
    pub v0: f64,
    pub i_op: f64,
    pub g_op: f64,
    // committed values
    pub v: f64,
    pub i: f64,
    pub e: f64,
}

impl Pv {
    /// Cell temperature [°C].
    pub fn temp(&self) -> f64 {
        self.heat.as_ref().filter(|h| h.ext).map(|h| h.t).unwrap_or(self.t_cell)
    }

    /// Refreshes I_ph, I_0 and a for the temperature and the irradiance at time `t`.
    /// Clamps T_K >= 1 K, I_sc > 0, and V_oc > 0 so linear datasheet temperature extrapolation
    /// remains well-posed and strictly positive at extreme cell temperatures.
    pub fn refresh(&mut self, t: f64) {
        self.g = self.irr.eval(t).max(0.0);
        let tc = self.temp();
        let dt = tc - 25.0;
        let t_k = (tc + K0).max(1.0);
        self.a = self.n_id * self.ns * 1.380_649e-23 * t_k / 1.602_176_634e-19;
        let isc = (self.isc * (1.0 + self.a_isc * dt)).max(1e-12);
        let voc = (self.voc * (1.0 + self.b_voc * dt)).max(0.05 * self.voc.max(1e-3));
        let a = self.a.max(1e-9);
        let rsh = self.rsh.max(1e-12);
        let denom = (voc / a).clamp(1e-6, 700.0).exp_m1();
        self.i0 = (isc - voc / rsh).max(1e-30) / denom;
        let iph_ref =
            isc * (1.0 + self.rs.max(0.0) / rsh) + self.i0 * (isc * self.rs.max(0.0) / a).clamp(-700.0, 700.0).exp_m1();
        self.iph = iph_ref * self.g / 1000.0;
    }

    /// Current out of + at the terminal voltage `v` and dI/dV (safeguarded Newton on the implicit equation).
    pub fn current(&self, v: f64, guess: f64) -> (f64, f64) {
        let a = self.a.max(1e-9);
        let rsh = self.rsh.max(1e-12);
        let rs = self.rs.max(0.0);
        let v = if v.is_finite() { v } else { 0.0 };
        let guess = if guess.is_finite() { guess } else { 0.0 };
        let f = |i: f64| {
            let x = (v + i * rs) / a;
            let e = if x > 80.0 {
                80f64.exp() * (1.0 + x - 80.0)
            } else if x < -700.0 {
                0.0
            } else {
                x.exp()
            };
            let de = if x > 80.0 { 80f64.exp() } else { e };
            let d = self.i0 / a * de + 1.0 / rsh;
            (self.iph - self.i0 * (e - 1.0) - (v + i * rs) / rsh - i, d)
        };
        if rs == 0.0 {
            let (fi, d) = f(0.0);
            return (fi, -d);
        }
        // bracket (f is strictly decreasing with i)
        let span = (1.0 + self.iph.abs() + guess.abs()).min(1e12);
        let (mut lo, mut hi) = (guess - span, guess + span);
        for _ in 0..80 {
            if f(lo).0 >= 0.0 {
                break;
            }
            let next = lo - 2.0 * (hi - lo);
            if !next.is_finite() {
                break;
            }
            lo = next;
        }
        for _ in 0..80 {
            if f(hi).0 <= 0.0 {
                break;
            }
            let next = hi + 2.0 * (hi - lo);
            if !next.is_finite() {
                break;
            }
            hi = next;
        }
        let mut i = guess.clamp(lo, hi);
        for _ in 0..200 {
            let (fi, d) = f(i);
            if fi > 0.0 {
                lo = i;
            } else {
                hi = i;
            }
            let denom = 1.0 + d * rs;
            let mut inew = if denom.is_finite() && denom > 0.0 { i + fi / denom } else { 0.5 * (lo + hi) };
            if !(inew > lo && inew < hi) {
                inew = 0.5 * (lo + hi);
            }
            let done = (inew - i).abs() <= 1e-14 * (1.0 + i.abs());
            i = inew;
            if done {
                break;
            }
        }
        let d = f(i).1;
        let g = if d.is_finite() && (1.0 + d * rs) > 0.0 { -d / (1.0 + d * rs) } else { -1.0 / rs.max(1e-12) };
        (i, g)
    }

    /// Accepts the step: energy delivered, heat of the cells (absorbed irradiance minus electrical output).
    pub fn commit(&mut self, h: f64, v: f64, t_amb: f64) {
        let (i, _) = self.current(v, self.i_op);
        self.e += 0.5 * (self.v * self.i + v * i) * h;
        self.v = v;
        self.i = i;
        let q = self.absorb * self.g * self.area - v * i;
        if let Some(hh) = &mut self.heat {
            hh.step(q, h, t_amb);
        }
    }
}
