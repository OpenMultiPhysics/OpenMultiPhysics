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
    /// pack capacity [C] (active, scaled by aging capacity factor)
    pub q: f64,
    /// nominal (BOL) pack capacity [C]
    pub q_nom: f64,
    pub soc: f64,
    /// pack series resistance at the present temperature and at the reference temperature
    pub r0: f64,
    pub r0_ref: f64,
    /// temperature resistance multiplier from thermal node
    pub temp_r_factor: f64,
    /// aging resistance growth multiplier (1.0 at BOL)
    pub aging_r_scale: f64,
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
    /// temperature: R = R_ref·`f`·`aging_r_scale`, with `f` the multiplier of the thermal node ([`Heat::factor`]). The capacitances
    /// stay, so the time constants of the polarization pairs follow the resistances.
    pub fn set_r_factor(&mut self, f: f64) {
        self.temp_r_factor = f;
        let tot = self.temp_r_factor * self.aging_r_scale;
        self.r0 = self.r0_ref * tot;
        for k in self.rc.iter_mut() {
            k.r = k.r_ref * tot;
        }
    }

    /// Applies live battery aging scales from a life/degradation monitor:
    /// `cap_scale` in `[0.1, 1.0]` scales usable pack capacity `Q = Q_nom * cap_scale`,
    /// `r_scale` in `[1.0, 20.0]` scales internal series and RC polarization resistances
    /// multiplicatively with the thermal resistance factor (`R = R_ref * temp_r_factor * aging_r_scale`).
    pub fn set_aging(&mut self, cap_scale: f64, r_scale: f64) {
        let cs = cap_scale.clamp(0.1, 1.0);
        let rs = r_scale.clamp(1.0, 20.0);
        self.q = (self.q_nom * cs).max(1e-6);
        self.aging_r_scale = rs;
        let tot = self.temp_r_factor * self.aging_r_scale;
        self.r0 = self.r0_ref * tot;
        for k in self.rc.iter_mut() {
            k.r = k.r_ref * tot;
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

/// Live Doyle–Fuller–Newman P2D / SPMe Li-ion cell (`echem_p2d_cell`) coupled as an MNA Thévenin
/// branch (`v_p − v_n − R_p2d · i_b = E_th`, discharge current `I = −i_b`) with two-way thermal
/// network exchange ($\dot{Q}_{\text{gen}} = I(V_{\text{ocv}} - V_{\text{cell}}) - I T \frac{\partial U}{\partial T}$).
#[derive(Clone, Debug)]
pub struct LiveP2dCell {
    pub comp_id: u32,
    pub p: usize,
    pub n: usize,
    pub core: crate::electrochem::p2d::P2dCore,
    pub area: f64,
    pub theta_n0: f64,
    /// Instantaneous linearized Thévenin impedance [Ω] and open-circuit equivalent EMF [V].
    pub r_eff: f64,
    pub e_th: f64,
    /// Spatial finite-volume voltage offset `V_pde - V_est(I)` [V] preserved across Newton updates.
    pub dv_pde: f64,
    /// Last accepted discharge current [A], circuit terminal voltage [V], and P2D voltage [V].
    pub i: f64,
    pub v: f64,
    pub v_cell: f64,
    pub ocv: f64,
    /// Usable anode state of charge in `[0, 1]`.
    pub soc: f64,
    pub temp_k: f64,
    /// Total, irreversible, and reversible heat generation rates [W].
    pub p_heat: f64,
    pub p_heat_irrev: f64,
    pub p_heat_rev: f64,
    /// Macro-step heat energy [J] and elapsed circuit substep time [s] drained into `thermal_net`.
    pub q_acc_j: f64,
    pub dt_acc: f64,
    /// Cumulative charge [Ah], electrical output energy [J], thermal energy [J], chemical enthalpy [J].
    pub ah: f64,
    pub e_elec_j: f64,
    pub e_heat_j: f64,
    pub e_chem_j: f64,
    pub ext_thermal: bool,
}

impl LiveP2dCell {
    pub fn new(
        comp_id: u32,
        p: usize,
        n: usize,
        params: crate::electrochem::p2d::LiIonCellParams,
        is_spme: bool,
    ) -> Self {
        let area = params.area_m2.max(1e-6);
        let theta_n0 = params.theta_n0;
        let ext_thermal = params.external_thermal;
        let temp_k = params.t_ambient_k;
        let core = crate::electrochem::p2d::P2dCore::new(params, is_spme);
        let (ocv, _) = core.ocv_and_dudt();
        let r_eff = core.instantaneous_impedance_ohm(0.0);
        Self {
            comp_id,
            p,
            n,
            core,
            area,
            theta_n0,
            r_eff,
            e_th: ocv,
            dv_pde: 0.0,
            i: 0.0,
            v: ocv,
            v_cell: ocv,
            ocv,
            soc: 1.0,
            temp_k,
            p_heat: 0.0,
            p_heat_irrev: 0.0,
            p_heat_rev: 0.0,
            q_acc_j: 0.0,
            dt_acc: 0.0,
            ah: 0.0,
            e_elec_j: 0.0,
            e_heat_j: 0.0,
            e_chem_j: 0.0,
            ext_thermal,
        }
    }

    #[inline]
    pub fn thevenin(&self) -> (f64, f64) {
        (self.r_eff, self.e_th)
    }

    #[inline]
    fn soc_of(&self, theta_n_mean: f64) -> f64 {
        let theta_min = 0.05;
        ((theta_n_mean - theta_min) / (self.theta_n0 - theta_min).max(1e-6)).clamp(0.0, 1.0)
    }

    /// Updates the exact Butler–Volmer + ohmic tangent `(r_eff, e_th)` at branch current `i_b`.
    /// Returns `true` when the linearization moved beyond Newton tolerance.
    pub fn update_newton(&mut self, i_b: f64) -> bool {
        let i_dis = (-i_b).clamp(-1e4 * self.area, 1e4 * self.area);
        let r_new = self.core.instantaneous_impedance_ohm(i_dis);
        let v_new = self.core.voltage_estimate(i_dis) + self.dv_pde;
        let e_new = v_new + r_new * i_dis;
        let moved = (r_new - self.r_eff).abs() > 1e-10 * (1.0 + self.r_eff)
            || (e_new - self.e_th).abs() > 1e-10 * (1.0 + self.e_th.abs());
        self.r_eff = r_new;
        self.e_th = e_new;
        moved
    }

    /// Updates DC operating point current/voltage without advancing electrochemical state.
    pub fn set_dc_op(&mut self, i_b: f64, v: f64) {
        let i_dis = -i_b;
        self.i = i_dis;
        self.v = v;
        self.dv_pde = 0.0;
        self.v_cell = self.core.voltage_estimate(i_dis);
        self.r_eff = self.core.instantaneous_impedance_ohm(i_dis);
        self.e_th = self.v_cell + self.r_eff * i_dis;
        let (ocv, dudt) = self.core.ocv_and_dudt();
        self.ocv = ocv;
        self.p_heat_irrev = (i_dis * (ocv - self.v_cell)).max(0.0);
        self.p_heat_rev = -i_dis * self.temp_k * dudt;
        self.p_heat = self.p_heat_irrev + self.p_heat_rev;
    }

    /// Advances the P2D/SPMe PDE by `h` [s] at accepted circuit branch current `i_b` [A] (into `p`)
    /// and circuit terminal voltage `v` [V].
    pub fn commit(&mut self, h: f64, i_b: f64, v: f64) {
        let i_dis = -i_b;
        let i_app = i_dis / self.area;
        match self.core.step(i_app, h) {
            Ok(out) => {
                let (ocv, _) = self.core.ocv_and_dudt();
                let q_irrev_w = out.heat_irrev_w_m2 * self.area;
                let q_rev_w = out.heat_rev_w_m2 * self.area;
                let q_tot_w = out.heat_total_w_m2 * self.area;
                self.i = i_dis;
                self.v = v;
                self.v_cell = out.voltage_v;
                self.ocv = ocv;
                self.soc = self.soc_of(out.theta_n_mean);
                self.temp_k = self.core.temp_k();
                self.p_heat = q_tot_w;
                self.p_heat_irrev = q_irrev_w;
                self.p_heat_rev = q_rev_w;
                self.q_acc_j += q_tot_w * h;
                self.dt_acc += h;
                self.ah += i_dis * h / 3600.0;
                self.e_elec_j += i_dis * v * h;
                self.e_heat_j += q_tot_w * h;
                self.e_chem_j += (i_dis * out.voltage_v + q_tot_w) * h;
                self.dv_pde = out.voltage_v - self.core.voltage_estimate(i_dis);
                self.r_eff = self.core.instantaneous_impedance_ohm(i_dis);
                self.e_th = out.voltage_v + self.r_eff * i_dis;
            }
            Err(_) => {
                // Fallback ohmic step if extreme current briefly exceeds Newton basin
                self.i = i_dis;
                self.v = v;
                let q_tot_w = (self.r_eff * i_dis * i_dis).max(0.0);
                self.p_heat = q_tot_w;
                self.p_heat_irrev = q_tot_w;
                self.p_heat_rev = 0.0;
                self.q_acc_j += q_tot_w * h;
                self.dt_acc += h;
                self.ah += i_dis * h / 3600.0;
                self.e_elec_j += i_dis * v * h;
                self.e_heat_j += q_tot_w * h;
                self.e_chem_j += (i_dis * v + q_tot_w) * h;
            }
        }
    }

    /// Updates live cell temperature [K] from a wired thermal node and immediately refreshes
    /// Arrhenius impedance $R_{\text{p2d}}(I, T)$ and entropic OCV shift.
    pub fn set_temp_k(&mut self, t_k: f64) {
        let tc = t_k.clamp(220.0, 500.0);
        if (tc - self.core.temp_k()).abs() < 1e-12 {
            return;
        }
        let v_old = self.core.voltage_estimate(self.i);
        self.core.set_temp_k(tc);
        self.temp_k = self.core.temp_k();
        let v_new = self.core.voltage_estimate(self.i);
        self.v_cell += v_new - v_old;
        self.r_eff = self.core.instantaneous_impedance_ohm(self.i);
        self.e_th = self.v_cell + self.r_eff * self.i;
        self.ocv = self.core.ocv_and_dudt().0;
    }

    /// Drains the exact time-averaged heat generation power [W] accumulated over the last macro step.
    pub fn take_macro_heat_w(&mut self) -> f64 {
        if self.dt_acc > 1e-15 {
            let p = self.q_acc_j / self.dt_acc;
            self.q_acc_j = 0.0;
            self.dt_acc = 0.0;
            p
        } else {
            self.p_heat
        }
    }
}

/// Live electrochemical fuel-cell / electrolyzer stack (`echem_fuel_cell`) coupled as a nonlinear
/// MNA Thévenin branch with two-way Faraday gas consumption/production and thermal node exchange.
///
/// * Polarization: $V_{\text{stack}}(I, p_{\text{H}_2}, p_{\text{O}_2}, T) = N_{\text{cell}} (E_{\text{rev}} \mp (\eta_{\text{act}} + \eta_{\text{ohm}} + \eta_{\text{conc}}))$.
/// * Faraday mass rates: $\dot{m}_{\text{H}_2} = N_{\text{cell}} I M_{\text{H}_2} / (2F)$, $\dot{m}_{\text{O}_2} = N_{\text{cell}} I M_{\text{O}_2} / (4F)$, $\dot{m}_{\text{H}_2\text{O}} = N_{\text{cell}} I M_{\text{H}_2\text{O}} / (2F)$.
/// * Waste heat (FC): $\dot{Q}_{\text{waste}} = I(N_{\text{cell}} E_{\text{th}} - V_{\text{stack}})$, closing $P_{\text{elec}} + \dot{Q}_{\text{waste}} = \dot{m}_{\text{H}_2} \cdot \text{HHV}$ (PEMFC) or $\text{LHV}$ (SOFC).
#[derive(Clone, Debug)]
pub struct LiveFuelCell {
    pub comp_id: u32,
    pub p: usize,
    pub n: usize,
    pub solver: crate::electrochem::fuel_cell::FuelCellSolver,
    pub r_tan: f64,
    pub e_th: f64,
    /// Current Newton linearization branch current `i_b` [A] (into `p`).
    pub i_op: f64,
    /// Last accepted stack current [A] (discharge positive for FC, load positive for PEMWE), voltage [V].
    pub i: f64,
    pub v: f64,
    pub v_cell: f64,
    pub e_nernst: f64,
    pub p_elec: f64,
    pub p_heat: f64,
    pub mdot_h2: f64,
    pub mdot_o2: f64,
    pub mdot_h2o: f64,
    pub eff_stack: f64,
    /// Macro-step exact accumulators for thermal and gas co-simulation.
    pub q_acc_j: f64,
    pub m_h2_acc_kg: f64,
    pub m_o2_acc_kg: f64,
    pub m_h2o_acc_kg: f64,
    pub dt_acc_th: f64,
    pub dt_acc_gas: f64,
    /// Cumulative energy and Faraday mass integrals.
    pub e_elec_j: f64,
    pub e_heat_j: f64,
    pub m_h2_tot_kg: f64,
    pub e_fuel_hhv_j: f64,
    pub e_fuel_lhv_j: f64,
    pub ext_thermal: bool,
    pub ext_gas: bool,
}

impl LiveFuelCell {
    pub fn new(
        comp_id: u32,
        p: usize,
        n: usize,
        cfg: crate::electrochem::fuel_cell::FuelCellConfig,
        ext_thermal: bool,
        ext_gas: bool,
    ) -> Self {
        let solver = crate::electrochem::fuel_cell::FuelCellSolver::new(cfg);
        let (r_tan, e_th, pt) = solver.thevenin_at(0.0);
        Self {
            comp_id,
            p,
            n,
            solver,
            r_tan,
            e_th,
            i_op: 0.0,
            i: 0.0,
            v: pt.stack_voltage_v,
            v_cell: pt.cell_voltage_v,
            e_nernst: pt.e_nernst_v,
            p_elec: 0.0,
            p_heat: 0.0,
            mdot_h2: 0.0,
            mdot_o2: 0.0,
            mdot_h2o: 0.0,
            eff_stack: 0.0,
            q_acc_j: 0.0,
            m_h2_acc_kg: 0.0,
            m_o2_acc_kg: 0.0,
            m_h2o_acc_kg: 0.0,
            dt_acc_th: 0.0,
            dt_acc_gas: 0.0,
            e_elec_j: 0.0,
            e_heat_j: 0.0,
            m_h2_tot_kg: 0.0,
            e_fuel_hhv_j: 0.0,
            e_fuel_lhv_j: 0.0,
            ext_thermal,
            ext_gas,
        }
    }

    #[inline]
    pub fn thevenin(&self) -> (f64, f64) {
        (self.r_tan, self.e_th)
    }

    /// Updates the exact Newton-Raphson polarization tangent `(r_tan, e_th)` at branch current `i_b`.
    /// Returns `true` when the linearization moved beyond Newton tolerance.
    pub fn update_newton(&mut self, i_b: f64) -> bool {
        let i_max = self.solver.cfg.active_area_m2 * (self.solver.cfg.j_lim_a_m2 * 0.99 - self.solver.cfg.j_leak_a_m2).max(1.0);
        let i_clamped = if self.solver.is_electrolyzer() {
            i_b.clamp(0.0, i_max)
        } else {
            i_b.clamp(-i_max, 0.0)
        };
        let (r_new, e_new, _) = self.solver.thevenin_at(i_clamped);
        let moved = (r_new - self.r_tan).abs() > 1e-10 * (1.0 + self.r_tan)
            || (e_new - self.e_th).abs() > 1e-10 * (1.0 + self.e_th.abs());
        self.r_tan = r_new;
        self.e_th = e_new;
        self.i_op = i_clamped;
        moved
    }

    /// Updates DC operating point outputs from the converged branch current `i_b` and terminal voltage `v`.
    pub fn set_dc_op(&mut self, i_b: f64, v: f64) {
        let (r_tan, e_th, pt) = self.solver.thevenin_at(i_b);
        self.r_tan = r_tan;
        self.e_th = e_th;
        self.i_op = i_b;
        self.i = if self.solver.is_electrolyzer() { i_b } else { -i_b };
        self.v = v;
        self.v_cell = pt.cell_voltage_v;
        self.e_nernst = pt.e_nernst_v;
        self.p_elec = pt.stack_power_w;
        self.p_heat = pt.heat_gen_w;
        self.mdot_h2 = pt.mdot_h2_kg_s;
        self.mdot_o2 = pt.mdot_o2_kg_s;
        self.mdot_h2o = pt.mdot_h2o_kg_s;
        self.eff_stack = pt.efficiency_stack;
    }

    /// Accepts a circuit time step `h` [s] at branch current `i_b` [A] and terminal voltage `v` [V],
    /// accumulating exact Faraday species masses and thermoneutral waste heat.
    pub fn commit(&mut self, h: f64, i_b: f64, v: f64) {
        let (r_tan, e_th, pt) = self.solver.thevenin_at(i_b);
        self.r_tan = r_tan;
        self.e_th = e_th;
        self.i_op = i_b;
        self.i = if self.solver.is_electrolyzer() { i_b } else { -i_b };
        self.v = v;
        self.v_cell = pt.cell_voltage_v;
        self.e_nernst = pt.e_nernst_v;
        self.p_elec = pt.stack_power_w;
        self.p_heat = pt.heat_gen_w;
        self.mdot_h2 = pt.mdot_h2_kg_s;
        self.mdot_o2 = pt.mdot_o2_kg_s;
        self.mdot_h2o = pt.mdot_h2o_kg_s;
        self.eff_stack = pt.efficiency_stack;

        self.q_acc_j += pt.heat_gen_w * h;
        self.dt_acc_th += h;
        self.m_h2_acc_kg += pt.mdot_h2_kg_s * h;
        self.m_o2_acc_kg += pt.mdot_o2_kg_s * h;
        self.m_h2o_acc_kg += pt.mdot_h2o_kg_s * h;
        self.dt_acc_gas += h;

        self.e_elec_j += pt.stack_power_w * h;
        self.e_heat_j += pt.heat_gen_w * h;
        self.m_h2_tot_kg += pt.mdot_h2_kg_s * h;
        self.e_fuel_hhv_j += pt.mdot_h2_kg_s * crate::electrochem::fuel_cell::HHV_H2_J_KG * h;
        self.e_fuel_lhv_j += pt.mdot_h2_kg_s * crate::electrochem::fuel_cell::LHV_H2_J_KG * h;
    }

    /// Updates live stack temperature [K] from a wired thermal node and refreshes polarization linearization.
    pub fn set_temp_k(&mut self, t_k: f64) {
        self.solver.set_temp_k(t_k);
        let (r_tan, e_th, pt) = self.solver.thevenin_at(self.i_op);
        self.r_tan = r_tan;
        self.e_th = e_th;
        self.e_nernst = pt.e_nernst_v;
    }

    /// Updates live anode `(p_pa, y_h2)` and/or cathode `(p_pa, y_o2)` gas states from the gas network.
    pub fn set_gas_state(&mut self, anode: Option<(f64, f64)>, cathode: Option<(f64, f64)>) {
        if self.solver.is_electrolyzer() {
            // An electrolyzer's 'gas' interface carries the H2 product, which is the cathode side
            // (`p_cathode`, `y_h2` in the Nernst potential); its 'cathode' interface carries the O2
            // product of the anode side (`p_anode`, `y_o2`).
            if let Some((p, yh2)) = anode {
                self.solver.cfg.p_cathode_pa = p.max(100.0);
                self.solver.cfg.y_h2 = yh2.clamp(1e-4, 1.0);
            }
            if let Some((p, yo2)) = cathode {
                self.solver.cfg.p_anode_pa = p.max(100.0);
                self.solver.cfg.y_o2 = yo2.clamp(1e-4, 1.0);
            }
        } else {
            if let Some((p, yh2)) = anode {
                self.solver.set_anode_gas(p, yh2);
            }
            if let Some((p, yo2)) = cathode {
                self.solver.set_cathode_gas(p, yo2);
            }
        }
        let (r_tan, e_th, pt) = self.solver.thevenin_at(self.i_op);
        self.r_tan = r_tan;
        self.e_th = e_th;
        self.e_nernst = pt.e_nernst_v;
    }

    /// Drains exact macro-step mean waste heat [W] for `thermal_net`.
    pub fn take_macro_heat_w(&mut self) -> f64 {
        if self.dt_acc_th > 1e-15 {
            let p = self.q_acc_j / self.dt_acc_th;
            self.q_acc_j = 0.0;
            self.dt_acc_th = 0.0;
            p
        } else {
            self.p_heat
        }
    }

    /// Drains exact macro-step mean Faraday reactant/product mass flows `(mdot_h2, mdot_o2, mdot_h2o, temp_k, is_electrolyzer)`.
    pub fn take_macro_gas_flows(&mut self) -> (f64, f64, f64, f64, bool) {
        let is_we = self.solver.is_electrolyzer();
        let t_k = self.solver.cfg.temp_k;
        if self.dt_acc_gas > 1e-15 {
            let inv = 1.0 / self.dt_acc_gas;
            let res = (self.m_h2_acc_kg * inv, self.m_o2_acc_kg * inv, self.m_h2o_acc_kg * inv, t_k, is_we);
            self.m_h2_acc_kg = 0.0;
            self.m_o2_acc_kg = 0.0;
            self.m_h2o_acc_kg = 0.0;
            self.dt_acc_gas = 0.0;
            res
        } else {
            (self.mdot_h2, self.mdot_o2, self.mdot_h2o, t_k, is_we)
        }
    }
}
