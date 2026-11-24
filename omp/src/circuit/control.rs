//! Converter control: PWM legs (carrier comparison with dead time), modulators (SPWM, SVPWM,
//! third-harmonic injection) and sampled controllers for drives: field-oriented control (FOC)
//! of a PMSM with speed and current PI loops, open-loop V/Hz control of an induction motor, and a
//! cascaded speed / current PI controller for a DC machine behind an H-bridge.

use super::waveform::Carrier;
use crate::model::FnSpec;

const SQ3: f64 = 1.732_050_807_568_877_2;
const TWO_PI: f64 = std::f64::consts::TAU;

/// Modulation method of a three-phase converter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulation {
    /// sinusoidal PWM: duty = ½ + v_k / V_dc (linear range up to V_dc/2 phase voltage)
    Spwm,
    /// space-vector PWM (min–max common-mode injection): linear range up to V_dc/√3
    Svpwm,
    /// discontinuous PWM: the leg with the largest reference is clamped to a DC rail
    Dpwm,
}

impl Modulation {
    pub const NAMES: &'static [&'static str] = &["SVPWM (min-max injection)", "SPWM (sinusoidal)", "DPWM (clamped, fewer switchings)"];
    pub fn from_name(s: &str) -> Modulation {
        match s {
            "SPWM (sinusoidal)" => Modulation::Spwm,
            "DPWM (clamped, fewer switchings)" => Modulation::Dpwm,
            _ => Modulation::Svpwm,
        }
    }
    /// Duty ratios (0..1, clipped) for phase voltage references `v` (relative to the load star point) at DC link voltage `vdc`.
    pub fn duties(self, v: [f64; 3], vdc: f64) -> [f64; 3] {
        let vdc = vdc.max(1e-6);
        let v0 = match self {
            Modulation::Spwm => 0.0,
            Modulation::Svpwm => {
                let mx = v[0].max(v[1]).max(v[2]);
                let mn = v[0].min(v[1]).min(v[2]);
                -0.5 * (mx + mn)
            }
            Modulation::Dpwm => {
                // clamp the leg with the largest magnitude to a DC rail (it does not switch)
                let mx = v[0].max(v[1]).max(v[2]);
                let mn = v[0].min(v[1]).min(v[2]);
                if mx.abs() >= mn.abs() { 0.5 * vdc - mx } else { -0.5 * vdc - mn }
            }
        };
        [0.5 + (v[0] + v0) / vdc, 0.5 + (v[1] + v0) / vdc, 0.5 + (v[2] + v0) / vdc].map(|d| d.clamp(0.0, 1.0))
    }
}

/// One converter leg: duty ratio and its PWM realization (gate commands with dead time).
#[derive(Clone, Debug)]
pub struct Leg {
    pub duty: f64,
    pub duty_fn: Option<FnSpec>,
    /// duty = 1 − duty of another leg (bipolar PWM of an H-bridge)
    pub mirror: Option<usize>,
    pub fsw: f64,
    pub carrier: Carrier,
    pub phase: f64,
    /// requested carrier phase: a change is taken over by the carrier at a safe instant (away from an edge) so that no glitch pulse appears (phase-shift modulation)
    pub phase_cmd: f64,
    /// fixed phase offset of the leg (fraction of a period) and a phase shift function [deg] subtracted from it (square-wave / phase-shift operation)
    pub phase_off: f64,
    pub phase_fn: Option<FnSpec>,
    pub dead: f64,
    // state
    pub gate_hi: bool,
    pub gate_lo: bool,
    cmd_prev: bool,
    t_change: f64,
    started: bool,
}

impl Leg {
    pub fn new(fsw: f64, carrier: Carrier, phase: f64, dead: f64, duty0: f64, duty_fn: Option<FnSpec>) -> Leg {
        Leg { duty: duty0, duty_fn, mirror: None, fsw, carrier, phase, phase_cmd: phase, phase_off: 0.0, phase_fn: None, dead, gate_hi: false, gate_lo: false, cmd_prev: false, t_change: f64::NEG_INFINITY, started: false }
    }

    /// Takes a requested carrier phase over at a safe instant (see `phase_cmd`).
    pub fn take_phase(&mut self, t: f64) {
        if self.phase_cmd != self.phase {
            // a leg of a square-wave bridge (sawtooth carrier, 50 % duty) switches at carrier phases 0 and ½: take the new phase over mid-way between two edges
            let x = t * self.fsw + self.phase;
            let tau = x - x.floor();
            let safe = self.carrier != Carrier::SawUp || (0.12..0.38).contains(&tau) || (0.62..0.88).contains(&tau);
            if safe || !self.started {
                self.phase = self.phase_cmd;
            }
        }
    }

    /// PWM command (carrier comparison) for a duty ratio at time `t`.
    pub fn cmd_at(&self, duty: f64, t: f64) -> bool {
        self.carrier.command(duty.clamp(0.0, 1.0), t, self.fsw, self.phase)
    }

    /// Updates the gate commands for time `t` (end of the step) from the present duty ratio. Returns true if a gate changed.
    pub fn update(&mut self, t: f64) -> bool {
        self.take_phase(t);
        let cmd = self.cmd_at(self.duty, t);
        self.apply(cmd, t)
    }

    /// Applies the PWM command `cmd` that holds from time `t` on: dead time bookkeeping and gate signals.
    /// Returns true if a gate changed.
    pub fn apply(&mut self, cmd: bool, t: f64) -> bool {
        if !self.started {
            self.started = true;
            self.cmd_prev = cmd;
            self.t_change = f64::NEG_INFINITY;
        } else if cmd != self.cmd_prev {
            self.cmd_prev = cmd;
            self.t_change = t;
        }
        let (hi0, lo0) = (self.gate_hi, self.gate_lo);
        let waited = t - self.t_change >= self.dead - 1e-12;
        self.gate_hi = cmd && waited;
        self.gate_lo = !cmd && waited;
        hi0 != self.gate_hi || lo0 != self.gate_lo
    }

    /// End of the dead time that is running at time `t` (the gate of the new state switches on then).
    pub fn dead_end(&self, t: f64) -> Option<f64> {
        let te = self.t_change + self.dead;
        (self.t_change.is_finite() && self.dead > 0.0 && te > t + 1e-12 * self.dead.max(1e-9)).then_some(te)
    }
}

// ----------------------------------------------------------------------------- controllers

/// Measurements a controller takes at its sampling instants.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meas {
    pub iabc: [f64; 3],
    /// electrical rotor angle (rad) and mechanical speed (rad/s)
    pub th_e: f64,
    pub omega_m: f64,
    /// DC link voltage
    pub vdc: f64,
    /// armature current of a DC machine
    pub i_dc: f64,
    /// sensed AC voltages (relative to the sense neutral) and the voltage of a second DC link
    pub vabc: [f64; 3],
    pub v1: f64,
}

/// Field-oriented control of a PMSM: speed PI → torque → (MTPA) current references →
/// PI current controllers with decoupling, voltage limitation, optional field weakening.
#[derive(Clone, Debug)]
pub struct Foc {
    pub pp: f64,
    pub rs: f64,
    pub ld: f64,
    pub lq: f64,
    pub psif: f64,
    pub j: f64,
    pub alpha_c: f64,
    pub alpha_s: f64,
    pub i_max: f64,
    pub mtpa: bool,
    pub fw: bool,
    pub k_u: f64,
    pub torque_mode: bool,
    pub speed_ref: FnSpec,
    pub id_ref: f64,
    pub vdc_nom: f64,
    /// factor from the reference function's unit to rad/s (rpm → rad/s) or 1 in torque mode
    pub ref_scale: f64,
    // state
    int_w: f64,
    int_d: f64,
    int_q: f64,
    id_fw: f64,
    // signals for output
    pub w_ref: f64,
    pub t_ref: f64,
    pub idq_ref: [f64; 2],
    pub idq: [f64; 2],
    pub vdq: [f64; 2],
}

impl Foc {
    #[allow(clippy::too_many_arguments)]
    pub fn new(pp: f64, rs: f64, ld: f64, lq: f64, psif: f64, j: f64, alpha_c: f64, alpha_s: f64, i_max: f64, mtpa: bool, fw: bool, k_u: f64, torque_mode: bool, speed_ref: FnSpec, id_ref: f64, vdc_nom: f64) -> Foc {
        Foc { pp, rs, ld, lq, psif, j, alpha_c, alpha_s, i_max, mtpa, fw, k_u, torque_mode, speed_ref, id_ref, vdc_nom, ref_scale: 1.0, int_w: 0.0, int_d: 0.0, int_q: 0.0, id_fw: 0.0, w_ref: 0.0, t_ref: 0.0, idq_ref: [0.0; 2], idq: [0.0; 2], vdq: [0.0; 2] }
    }

    /// Torque of a current vector.
    fn torque(&self, id: f64, iq: f64) -> f64 {
        1.5 * self.pp * (self.psif * iq + (self.ld - self.lq) * id * iq)
    }

    /// Current references for a torque reference (MTPA for salient machines).
    fn currents_for_torque(&self, t: f64) -> (f64, f64) {
        let dl = self.ld - self.lq;
        if !self.mtpa || dl.abs() < 1e-9 * self.ld {
            let kt = 1.5 * self.pp * self.psif;
            return (self.id_ref, if kt.abs() > 1e-12 { t / kt } else { 0.0 });
        }
        // MTPA: id(iq) = (ψf − √(ψf² + 4 D² iq²)) / (2 D) with D = L_q − L_d; solve T(iq) = t by Newton
        let dq = -dl;
        let id_of = |iq: f64| (self.psif - (self.psif * self.psif + 4.0 * dq * dq * iq * iq).sqrt()) / (2.0 * dq);
        let mut iq = t / (1.5 * self.pp * self.psif).max(1e-12);
        for _ in 0..30 {
            let f = self.torque(id_of(iq), iq) - t;
            let e = 1e-4 * (iq.abs() + 1.0);
            let df = (self.torque(id_of(iq + e), iq + e) - self.torque(id_of(iq - e), iq - e)) / (2.0 * e);
            if df.abs() < 1e-12 {
                break;
            }
            let step = f / df;
            iq -= step;
            if step.abs() < 1e-9 {
                break;
            }
        }
        (id_of(iq), iq)
    }

    /// One sampling instant: returns the phase voltage references (abc) for the next period.
    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> [f64; 3] {
        let (sn, cs) = m.th_e.sin_cos();
        let ia = m.iabc[0];
        let ib = (m.iabc[1] - m.iabc[2]) / SQ3;
        let id = ia * cs + ib * sn;
        let iq = -ia * sn + ib * cs;
        self.idq = [id, iq];
        let we = self.pp * m.omega_m;
        let vdc = if m.vdc > 1.0 { m.vdc } else { self.vdc_nom };
        let vmax = self.k_u * vdc / SQ3;
        // speed loop (torque reference); in torque mode the reference function is a torque
        self.w_ref = self.speed_ref.eval(t) * self.ref_scale;
        let t_max = 1.5 * self.pp * self.psif.max(1e-9) * self.i_max.max(1e-9) * 1.5;
        let t_ref = if self.torque_mode {
            self.w_ref
        } else {
            let (kp, ki) = (2.0 * self.alpha_s * self.j, self.alpha_s * self.alpha_s * self.j);
            let e = self.w_ref - m.omega_m;
            let unsat = kp * e + self.int_w;
            let sat = unsat.clamp(-t_max, t_max);
            if (unsat - sat).abs() < 1e-12 || (unsat - sat) * e < 0.0 {
                self.int_w += ki * e * ts;
            }
            sat
        };
        self.t_ref = t_ref;
        let (mut id_r, mut iq_r) = self.currents_for_torque(t_ref);
        id_r += self.id_fw;
        // current limit: keep |i| ≤ i_max, priority to the d axis
        let imax = self.i_max;
        id_r = id_r.clamp(-imax, imax);
        let iq_lim = (imax * imax - id_r * id_r).max(0.0).sqrt();
        iq_r = iq_r.clamp(-iq_lim, iq_lim);
        self.idq_ref = [id_r, iq_r];
        // current PI (internal-model gains) with cross-coupling decoupling
        let (ed, eq) = (id_r - id, iq_r - iq);
        let (kpd, kpq) = (self.alpha_c * self.ld, self.alpha_c * self.lq);
        let (kid, kiq) = (self.alpha_c * self.rs, self.alpha_c * self.rs);
        let vd = kpd * ed + self.int_d - we * self.lq * iq;
        let vq = kpq * eq + self.int_q + we * (self.ld * id + self.psif);
        let mag = vd.hypot(vq);
        let (vd_l, vq_l) = if mag > vmax && mag > 0.0 { (vd * vmax / mag, vq * vmax / mag) } else { (vd, vq) };
        // anti-windup: integrate the error only as far as the voltage is available
        self.int_d += ts * kid * ed + (vd_l - vd) * 0.5;
        self.int_q += ts * kiq * eq + (vq_l - vq) * 0.5;
        if self.fw {
            // field weakening: negative d current while the voltage limit is exceeded
            let over = mag - vmax;
            self.id_fw = (self.id_fw - ts * 800.0 * over / vmax.max(1.0) * imax).clamp(-0.8 * imax, 0.0);
            if over < 0.0 {
                self.id_fw = (self.id_fw + ts * 200.0 * imax * (-over / vmax.max(1.0))).min(0.0);
            }
        }
        self.vdq = [vd_l, vq_l];
        // voltage applied during the next period: rotate by the angle advance 1.5·ωe·Ts (delay compensation)
        let th = m.th_e + 1.5 * we * ts;
        let (s2, c2) = th.sin_cos();
        let va = c2 * vd_l - s2 * vq_l;
        let vb = s2 * vd_l + c2 * vq_l;
        [va, -0.5 * va + 0.5 * SQ3 * vb, -0.5 * va - 0.5 * SQ3 * vb]
    }
}

/// Open-loop V/Hz control with a frequency ramp and low-speed voltage boost.
#[derive(Clone, Debug)]
pub struct Vhz {
    /// rated line-to-line RMS voltage and frequency
    pub v_rated: f64,
    pub f_rated: f64,
    /// boost voltage (peak phase) at zero frequency
    pub v_boost: f64,
    /// stator frequency reference [Hz] as a function of time
    pub f_ref: FnSpec,
    /// maximum rate of change of the frequency [Hz/s]
    pub ramp: f64,
    pub vdc_nom: f64,
    pub f: f64,
    pub theta: f64,
    pub vpk: f64,
}

impl Vhz {
    pub fn new(v_rated: f64, f_rated: f64, v_boost: f64, f_ref: FnSpec, ramp: f64, vdc_nom: f64) -> Vhz {
        Vhz { v_rated, f_rated, v_boost, f_ref, ramp, vdc_nom, f: 0.0, theta: 0.0, vpk: 0.0 }
    }

    pub fn sample(&mut self, t: f64, ts: f64, _m: &Meas) -> [f64; 3] {
        let target = self.f_ref.eval(t);
        let df = (target - self.f).clamp(-self.ramp * ts, self.ramp * ts);
        self.f += df;
        let v_n = self.v_rated * (2.0f64 / 3.0).sqrt();
        let fa = self.f.abs();
        self.vpk = (self.v_boost + (v_n - self.v_boost) * fa / self.f_rated.max(1e-9)).min(v_n.max(self.v_boost));
        // angle at the middle of the next period
        let th = self.theta + TWO_PI * self.f * 1.5 * ts;
        self.theta += TWO_PI * self.f * ts;
        self.theta -= (self.theta / TWO_PI).floor() * TWO_PI;
        let v = self.vpk;
        [v * th.cos(), v * (th - TWO_PI / 3.0).cos(), v * (th + TWO_PI / 3.0).cos()]
    }
}

/// Cascaded speed / current PI control of a DC machine behind an H-bridge.
#[derive(Clone, Debug)]
pub struct DcDrive {
    pub ra: f64,
    pub la: f64,
    pub k: f64,
    pub j: f64,
    pub alpha_c: f64,
    pub alpha_s: f64,
    pub i_max: f64,
    pub speed_ref: FnSpec,
    pub vdc_nom: f64,
    pub ref_scale: f64,
    int_w: f64,
    int_i: f64,
    pub w_ref: f64,
    pub i_ref: f64,
    pub u: f64,
}

impl DcDrive {
    pub fn new(ra: f64, la: f64, k: f64, j: f64, alpha_c: f64, alpha_s: f64, i_max: f64, speed_ref: FnSpec, vdc_nom: f64) -> DcDrive {
        DcDrive { ra, la, k, j, alpha_c, alpha_s, i_max, speed_ref, vdc_nom, ref_scale: 1.0, int_w: 0.0, int_i: 0.0, w_ref: 0.0, i_ref: 0.0, u: 0.0 }
    }

    /// Returns the armature voltage reference.
    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> f64 {
        self.w_ref = self.speed_ref.eval(t) * self.ref_scale;
        let (kp, ki) = (2.0 * self.alpha_s * self.j / self.k.max(1e-9), self.alpha_s * self.alpha_s * self.j / self.k.max(1e-9));
        let e = self.w_ref - m.omega_m;
        let unsat = kp * e + self.int_w;
        let i_ref = unsat.clamp(-self.i_max, self.i_max);
        if (unsat - i_ref).abs() < 1e-12 || (unsat - i_ref) * e < 0.0 {
            self.int_w += ki * e * ts;
        }
        self.i_ref = i_ref;
        let vdc = if m.vdc > 1.0 { m.vdc } else { self.vdc_nom };
        let ei = i_ref - m.i_dc;
        let u_unsat = self.alpha_c * self.la * ei + self.int_i + self.k * m.omega_m;
        let u = u_unsat.clamp(-vdc, vdc);
        self.int_i += ts * self.alpha_c * self.ra * ei + (u - u_unsat) * 0.5;
        self.u = u;
        u
    }
}

#[derive(Clone, Debug)]
pub enum CtrlKind {
    Foc(Foc),
    Vhz(Vhz),
    Dc(DcDrive),
    Afe(Afe),
    Dab(Dab),
}

/// A sampled controller attached to converter legs and (optionally) a machine.
#[derive(Clone, Debug)]
pub struct Controller {
    pub comp: String,
    pub kind: CtrlKind,
    pub ts: f64,
    /// next sampling instant [s]: the time stepping lands on it exactly
    pub next_t: f64,
    /// leg indices (three for an inverter, two for an H-bridge)
    pub legs: Vec<usize>,
    /// element index of the measured machine
    pub machine: Option<usize>,
    /// DC link nodes (positive, negative)
    pub dc: (usize, usize),
    pub modulation: Modulation,
    /// voltage sense nodes (a, b, c, neutral) of a grid-connected controller
    pub sense: Option<[usize; 4]>,
    /// nodes of a second DC link read by the controller (DAB: the primary-side link)
    pub aux: (usize, usize),
    /// (high-side, low-side) element of every controlled leg for the leg-current measurement (low-side `usize::MAX` for averaged legs)
    pub leg_elems: Vec<[usize; 2]>,
}

/// Duty ratios of a two-leg H-bridge for a voltage reference `u`.
pub fn hbridge_duties(u: f64, vdc: f64) -> [f64; 2] {
    let vdc = vdc.max(1e-6);
    [(0.5 + 0.5 * u / vdc).clamp(0.0, 1.0), (0.5 - 0.5 * u / vdc).clamp(0.0, 1.0)]
}

// ----------------------------------------------------------------------------- grid converters

/// Voltage-oriented control of a grid-connected three-phase PWM rectifier (active front end):
/// a synchronous-reference-frame PLL on the sensed grid voltages, a DC link voltage PI loop
/// producing the d-axis current reference (linearised by the power balance), and dq current PI
/// loops with grid-voltage feed-forward and cross-coupling decoupling.
#[derive(Clone, Debug)]
pub struct Afe {
    /// filter inductance and resistance between grid and converter (decoupling term, gains)
    pub l: f64,
    pub r: f64,
    /// DC link capacitance estimate (gain of the voltage loop)
    pub c_dc: f64,
    /// current and voltage loop bandwidths [rad/s]
    pub alpha_c: f64,
    pub alpha_v: f64,
    /// current limit (amplitude)
    pub i_max: f64,
    pub vdc_ref: FnSpec,
    /// reactive current reference (q axis, positive: lagging current drawn from the grid)
    pub iq_set: f64,
    pub f_grid: f64,
    pub pll_bw: f64,
    pub k_u: f64,
    pub vdc_nom: f64,
    // state
    theta: f64,
    w_int: f64,
    int_v: f64,
    int_d: f64,
    int_q: f64,
    started: bool,
    // signals
    pub vdc_r: f64,
    pub idq_ref: [f64; 2],
    pub idq: [f64; 2],
    pub vdq: [f64; 2],
    pub edq: [f64; 2],
    pub f_pll: f64,
    pub p: f64,
    pub q: f64,
}

impl Afe {
    #[allow(clippy::too_many_arguments)]
    pub fn new(l: f64, r: f64, c_dc: f64, alpha_c: f64, alpha_v: f64, i_max: f64, vdc_ref: FnSpec, iq_set: f64, f_grid: f64, pll_bw: f64, k_u: f64, vdc_nom: f64) -> Afe {
        Afe { l, r, c_dc, alpha_c, alpha_v, i_max, vdc_ref, iq_set, f_grid, pll_bw, k_u, vdc_nom, theta: 0.0, w_int: 0.0, int_v: 0.0, int_d: 0.0, int_q: 0.0, started: false, vdc_r: 0.0, idq_ref: [0.0; 2], idq: [0.0; 2], vdq: [0.0; 2], edq: [0.0; 2], f_pll: 0.0, p: 0.0, q: 0.0 }
    }

    /// One sampling instant: phase voltage references (relative to the grid neutral) for the next period.
    /// `m.iabc` are the currents flowing from the grid into the converter.
    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> [f64; 3] {
        let (va, vb, vc) = (m.vabc[0], m.vabc[1], m.vabc[2]);
        let ea = (2.0 / 3.0) * (va - 0.5 * vb - 0.5 * vc);
        let eb = (vb - vc) / SQ3;
        if !self.started {
            // nothing measured yet (the first sampling instant precedes the first circuit solution): wait with zero output
            if ea.hypot(eb) < 1.0 {
                return [0.0; 3];
            }
            self.started = true;
            self.theta = eb.atan2(ea);
            self.w_int = 0.0;
        }
        // PLL: align the d axis with the grid voltage vector
        let (sn, cs) = self.theta.sin_cos();
        let (ed, eq) = (ea * cs + eb * sn, -ea * sn + eb * cs);
        let emag = ed.hypot(eq).max(1.0);
        let wn = TWO_PI * self.pll_bw;
        let w_ff = TWO_PI * self.f_grid;
        let x = eq / emag;
        self.w_int += ts * wn * wn * x;
        let w = w_ff + 2.0 * wn * x + self.w_int;
        self.f_pll = w / TWO_PI;
        // grid currents in the dq frame
        let ia = (2.0 / 3.0) * (m.iabc[0] - 0.5 * m.iabc[1] - 0.5 * m.iabc[2]);
        let ib = (m.iabc[1] - m.iabc[2]) / SQ3;
        let id = ia * cs + ib * sn;
        let iq = -ia * sn + ib * cs;
        self.idq = [id, iq];
        self.edq = [ed, eq];
        self.p = 1.5 * (ed * id + eq * iq);
        self.q = 1.5 * (eq * id - ed * iq);
        let vdc = if m.vdc > 1.0 { m.vdc } else { self.vdc_nom };
        // DC link voltage loop (current command at the DC side → d-axis current through the power balance)
        self.vdc_r = self.vdc_ref.eval(t);
        let (kp, ki) = (2.0 * self.alpha_v * self.c_dc, self.alpha_v * self.alpha_v * self.c_dc);
        let ev = self.vdc_r - vdc;
        let k_pwr = (1.5 * ed.max(0.2 * emag) / vdc.max(1.0)).max(1e-6);
        let i_lim = self.i_max;
        let unsat = (kp * ev + self.int_v) / k_pwr;
        let id_ref = unsat.clamp(-i_lim, i_lim);
        if (unsat - id_ref).abs() < 1e-9 || (unsat - id_ref) * ev < 0.0 {
            self.int_v += ki * ev * ts;
        }
        let iq_ref = self.iq_set.clamp(-i_lim, i_lim);
        let iq_ref = iq_ref.clamp(-(i_lim * i_lim - id_ref * id_ref).max(0.0).sqrt(), (i_lim * i_lim - id_ref * id_ref).max(0.0).sqrt());
        self.idq_ref = [id_ref, iq_ref];
        // current loops: L di/dt = e − R i ± ωL i − v
        let (kpc, kic) = (self.alpha_c * self.l, 0.25 * self.alpha_c * self.alpha_c * self.l);
        let (e_d, e_q) = (id_ref - id, iq_ref - iq);
        let ud = kpc * e_d + self.int_d;
        let uq = kpc * e_q + self.int_q;
        let vd = ed + w * self.l * iq - ud;
        let vq = eq - w * self.l * id - uq;
        let vmax = self.k_u * vdc / SQ3;
        let mag = vd.hypot(vq);
        let (vd_l, vq_l) = if mag > vmax && mag > 0.0 { (vd * vmax / mag, vq * vmax / mag) } else { (vd, vq) };
        self.int_d += ts * kic * e_d - (vd_l - vd) * 0.5;
        self.int_q += ts * kic * e_q - (vq_l - vq) * 0.5;
        self.vdq = [vd_l, vq_l];
        // the voltage is applied from this instant on: it is centred half a sampling period ahead
        let th = self.theta + 0.5 * w * ts;
        self.theta += w * ts;
        self.theta -= (self.theta / TWO_PI).floor() * TWO_PI;
        let (s2, c2) = th.sin_cos();
        let (xa, xb) = (c2 * vd_l - s2 * vq_l, s2 * vd_l + c2 * vq_l);
        [xa, -0.5 * xa + 0.5 * SQ3 * xb, -0.5 * xa - 0.5 * SQ3 * xb]
    }
}

/// Phase-shift controller of a dual active bridge (DAB): output voltage PI loop giving the output
/// current command, which the power-transfer law I₂ = n·V₁·D·(1 − D)/(2·f·L) turns into the phase
/// shift D (fraction of a half period) of the secondary bridge relative to the primary bridge.
#[derive(Clone, Debug)]
pub struct Dab {
    /// total series (leakage) inductance referred to the primary winding [H], turns ratio N1/N2, switching frequency [Hz]
    pub lk: f64,
    pub n: f64,
    pub fsw: f64,
    /// output capacitance estimate (gain of the voltage loop)
    pub c_out: f64,
    pub alpha_v: f64,
    pub i_max: f64,
    pub d_max: f64,
    pub vref: FnSpec,
    int_v: f64,
    d_prev: f64,
    pub v_r: f64,
    pub i_cmd: f64,
    pub d: f64,
    pub v1: f64,
    pub v2: f64,
}

impl Dab {
    #[allow(clippy::too_many_arguments)]
    pub fn new(lk: f64, n: f64, fsw: f64, c_out: f64, alpha_v: f64, i_max: f64, d_max: f64, vref: FnSpec) -> Dab {
        Dab { lk, n, fsw, c_out, alpha_v, i_max, d_max, vref, int_v: 0.0, d_prev: 0.0, v_r: 0.0, i_cmd: 0.0, d: 0.0, v1: 0.0, v2: 0.0 }
    }

    /// Phase shift D (fraction of a half period; positive: the secondary bridge lags, power flows to the output).
    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> f64 {
        self.v_r = self.vref.eval(t);
        self.v2 = m.vdc;
        self.v1 = m.v1;
        if m.v1 < 1.0 {
            // the primary link is not energised yet (first sampling instant): no phase shift
            return 0.0;
        }
        let (kp, ki) = (2.0 * self.alpha_v * self.c_out, self.alpha_v * self.alpha_v * self.c_out);
        let e = self.v_r - m.vdc;
        let unsat = kp * e + self.int_v;
        let i_cmd = unsat.clamp(-self.i_max, self.i_max);
        if (unsat - i_cmd).abs() < 1e-9 || (unsat - i_cmd) * e < 0.0 {
            self.int_v += ki * e * ts;
        }
        self.i_cmd = i_cmd;
        let v1 = m.v1.abs().max(10.0);
        let x = (2.0 * self.fsw * self.lk * i_cmd.abs() / (self.n * v1)).min(0.25);
        let mut d = i_cmd.signum() * 0.5 * (1.0 - (1.0 - 4.0 * x).sqrt());
        d = d.clamp(-self.d_max, self.d_max);
        // slew limit: the carrier phase must not jump across an edge
        d = d.clamp(self.d_prev - 0.16, self.d_prev + 0.16);
        self.d_prev = d;
        self.d = d;
        d
    }
}
