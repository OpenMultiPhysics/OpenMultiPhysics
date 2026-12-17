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
    pub const NAMES: &'static [&'static str] =
        &["SVPWM (min-max injection)", "SPWM (sinusoidal)", "DPWM (clamped, fewer switchings)"];
    pub fn from_name(s: &str) -> Modulation {
        match s {
            "SPWM (sinusoidal)" => Modulation::Spwm,
            "DPWM (clamped, fewer switchings)" => Modulation::Dpwm,
            _ => Modulation::Svpwm,
        }
    }
    /// Largest phase voltage amplitude per volt of DC link in the linear range (V_dc/√3 with common-mode
    /// injection, V_dc/2 for sinusoidal PWM).
    pub fn v_lim(self) -> f64 {
        match self {
            Modulation::Spwm => 0.5,
            _ => 1.0 / SQ3,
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
    /// Optional three-phase open-loop modulation strategy `(modulation, phase_idx)` applied to a
    /// sinusoidal `duty_fn = FnSpec::Sine { amp: 0.5 * m, freq, .. }`, enabling SVPWM / DPWM in
    /// open-loop `el_inverter3`.
    pub inv3_mod: Option<(Modulation, u8)>,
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
        Leg {
            duty: duty0,
            duty_fn,
            inv3_mod: None,
            mirror: None,
            fsw,
            carrier,
            phase,
            phase_cmd: phase,
            phase_off: 0.0,
            phase_fn: None,
            dead,
            gate_hi: false,
            gate_lo: false,
            cmd_prev: false,
            t_change: f64::NEG_INFINITY,
            started: false,
        }
    }

    /// Evaluates the open-loop duty ratio at time `t` if driven by `duty_fn`, applying three-phase
    /// zero-sequence injection (`SVPWM` or `DPWM`) when `inv3_mod` is set.
    #[inline]
    pub fn eval_open_duty(&self, t: f64) -> Option<f64> {
        let f = self.duty_fn.as_ref()?;
        if let (Some((mode, phase_idx)), FnSpec::Sine { amp, freq, .. }) = (self.inv3_mod, f) {
            let th = TWO_PI * freq * t;
            let v = [
                amp * th.sin(),
                amp * (th - TWO_PI / 3.0).sin(),
                amp * (th - 2.0 * TWO_PI / 3.0).sin(),
            ];
            Some(mode.duties(v, 1.0)[phase_idx as usize])
        } else {
            Some(f.eval(t))
        }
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

    /// End of a dead-time interval that would begin at `t0` if the PWM command switches to `cmd_now`.
    /// Used by `Circuit::next_break` (which runs before `pre_step`) so a step starting right at a
    /// PWM edge never overshoots dead time when the nominal step exceeds `self.dead`.
    #[inline]
    pub fn pending_dead_end(&self, cmd_now: bool, t0: f64) -> Option<f64> {
        (self.started && self.dead > 0.0 && cmd_now != self.cmd_prev).then_some(t0 + self.dead)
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

/// (1 − e^(−T_s·R/L))/T_s [1/s]: the integral-to-proportional gain ratio of an internal-model current PI that cancels
/// the pole of the plant 1/(R + s·L) sampled with a zero-order hold (R/L for T_s·R/L → 0).
fn zoh_pole_gain(ts: f64, r: f64, l: f64) -> f64 {
    let x = ts * r / l.max(1e-15);
    if x < 1e-8 { r / l.max(1e-15) } else { -(-x).exp_m1() / ts }
}

/// Limitation record of a sampled controller: what the last sample was limited by, the maximum over the
/// present output interval (max-hold) and the time shares over the run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// last sample: modulation index |v|/(V_dc/√3) (DC drives: |u|/V_dc), unlimited voltage per voltage limit, current limit hit
    pub m_idx: f64,
    pub v_ratio: f64,
    pub i_lim: bool,
    /// max-hold since the last reset of the output interval: largest voltage demand per limit, voltage-limited flag
    /// (1 if a sample had a demand ≥ the limit), current-limited flag
    pub hold_v: f64,
    pub hold_vf: f64,
    pub hold_i: f64,
    /// running time, time limited by the voltage and by the current, largest voltage ratio of the run
    pub t_run: f64,
    pub t_v: f64,
    pub t_i: f64,
    pub peak_v: f64,
}

impl Limits {
    /// Records one sample (period `ts`): `v_ratio` ≥ 1 means the voltage was limited.
    pub fn record(&mut self, ts: f64, m_idx: f64, v_ratio: f64, i_lim: bool) {
        self.m_idx = m_idx;
        self.v_ratio = v_ratio;
        self.i_lim = i_lim;
        self.hold_v = self.hold_v.max(v_ratio);
        if v_ratio >= 1.0 {
            self.hold_vf = 1.0;
        }
        if i_lim {
            self.hold_i = 1.0;
        }
        self.t_run += ts;
        if v_ratio >= 1.0 {
            self.t_v += ts;
        }
        if i_lim {
            self.t_i += ts;
        }
        self.peak_v = self.peak_v.max(v_ratio);
    }

    /// Starts a new output interval of the max-hold channels.
    pub fn reset_hold(&mut self) {
        self.hold_v = 0.0;
        self.hold_vf = 0.0;
        self.hold_i = 0.0;
    }
}

/// Voltage headroom of field weakening: the weakening holds the stator voltage at (1 − h) of the voltage limit, so
/// that the current controllers keep a margin for transients and the steady state stays out of the limitation.
pub const FW_HEADROOM: f64 = 0.05;
/// Bandwidth of the integral trim of field weakening relative to the current-loop bandwidth (a decade below it:
/// the trim sees the closed current loop as unity gain, phase margin ≈ 84°).
pub const FW_TRIM_BW: f64 = 0.1;

/// Field-oriented control of a PMSM: speed PI → torque → (MTPA) current references →
/// PI current controllers with decoupling, voltage limitation, optional field weakening.
///
/// Machine model of the controller (amplitude-invariant dq quantities, peak values, electrical speed ω_e = p·ω_m):
/// v_d = R·i_d + L_d·di_d/dt − ω_e·L_q·i_q, v_q = R·i_q + L_q·di_q/dt + ω_e·(L_d·i_d + ψ_f),
/// T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q) [N·m].
///
/// * Current loops (internal-model design, bandwidth α_c [rad/s]): k_p = α_c·L [V/A], k_i = k_p·(1 − e^(−T_s·R/L))/T_s
///   [V/(A·s)] (= α_c·R for T_s ≪ L/R; the exact form cancels the pole of the sampled plant), with the cross-coupling
///   and back-EMF fed forward from the measured currents. The voltage vector is limited to v_max = k_u·V_dc·v_lim
///   (linear modulation range) by scaling. Anti-windup by back-calculation to the realizable reference:
///   I += T_s·k_i·(e + (v_lim − v)/k_p), i.e. I_{k+1} − R·i_{k+1} = e^(−T_s·R/L)·(I_k − R·i_k) whether the voltage is
///   limited or not: the integrator stays I = R·i (the plant mode cancelled by the PI zero is never excited), so a
///   limited step has no L/R tail.
/// * Speed loop (bandwidth α_s, inertia estimate J): k_p = 2·α_s·J [N·m·s/rad], k_i = α_s²·J [N·m/rad] (double
///   closed-loop pole at −α_s). The torque reference is limited to the torque of the current limit on the
///   reference curve (MTPA or the fixed i_d). Conditional integration: the integrator stops while the torque the
///   limited current and voltage realize falls short of the demand in the direction of the speed error, so it
///   neither winds up at a limit nor latches when the limit lets go.
/// * Field weakening (optional): the steady-state voltage magnitude |v(i_d, i_q, ω_e)| of the requested torque is
///   held at v_fw = (1 − h)·v_max by the largest (least negative) i_d that satisfies it, found by bisection on the
///   exact steady-state voltage equation, with i_q recomputed for the torque at that i_d (so the torque is kept) and
///   the current limit applied. i_d is bounded below by −i_max and by the maximum-torque-per-voltage (MTPV) point of
///   the available flux v_fw/|ω_e|; if the voltage is still too high there, i_q is reduced until it fits (MTPV
///   operation). A slow integral trim on the commanded voltage, k = α_fw/(∂|v|/∂i_d) with α_fw = 0.1·α_c and
///   ∂|v|/∂i_d = (R·v_d + ω_e·L_d·v_q)/|v| [V/A], removes the residual of what the steady-state model leaves out
///   (dynamics, resistance change with temperature, sampling).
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
    /// drive enable as a function of time (< 0.5: torque off — the current loops hold zero current, the speed and
    /// field-weakening integrators are reset); None: always on
    pub enable: Option<FnSpec>,
    /// factor from the reference function's unit to rad/s (rpm → rad/s) or 1 in torque mode
    pub ref_scale: f64,
    /// largest phase voltage amplitude per volt of DC link in the linear range of the modulator (1/√3 SVPWM, ½ SPWM)
    pub v_lim: f64,
    // state
    int_w: f64,
    int_d: f64,
    int_q: f64,
    /// integral trim of field weakening [A] (≤ 0)
    id_trim: f64,
    // signals for output
    pub w_ref: f64,
    pub t_ref: f64,
    pub idq_ref: [f64; 2],
    pub idq: [f64; 2],
    pub vdq: [f64; 2],
    /// torque the limited current and voltage realize [N·m] and the field-weakening share of the d current [A]
    pub t_real: f64,
    pub id_fw: f64,
    pub lim: Limits,
}

impl Foc {
    pub fn new(
        pp: f64,
        rs: f64,
        ld: f64,
        lq: f64,
        psif: f64,
        j: f64,
        alpha_c: f64,
        alpha_s: f64,
        i_max: f64,
        mtpa: bool,
        fw: bool,
        k_u: f64,
        torque_mode: bool,
        speed_ref: FnSpec,
        id_ref: f64,
        vdc_nom: f64,
    ) -> Foc {
        Foc {
            pp,
            rs,
            ld,
            lq,
            psif,
            j,
            alpha_c,
            alpha_s,
            i_max,
            mtpa,
            fw,
            k_u,
            torque_mode,
            speed_ref,
            id_ref,
            vdc_nom,
            enable: None,
            ref_scale: 1.0,
            v_lim: 1.0 / SQ3,
            int_w: 0.0,
            int_d: 0.0,
            int_q: 0.0,
            id_trim: 0.0,
            w_ref: 0.0,
            t_ref: 0.0,
            idq_ref: [0.0; 2],
            idq: [0.0; 2],
            vdq: [0.0; 2],
            t_real: 0.0,
            id_fw: 0.0,
            lim: Limits::default(),
        }
    }

    /// Torque of a current vector.
    fn torque(&self, id: f64, iq: f64) -> f64 {
        1.5 * self.pp * (self.psif * iq + (self.ld - self.lq) * id * iq)
    }

    fn mtpa_on(&self) -> bool {
        self.mtpa && (self.ld - self.lq).abs() >= 1e-9 * self.ld
    }

    /// d current of the reference curve (MTPA, or the fixed d current) at the current magnitude `imag`.
    /// MTPA: i_d = (−ψ_f + √(ψ_f² + 8·(L_d − L_q)²·I²)) / (4·(L_d − L_q)), written without cancellation.
    fn id_curve(&self, imag: f64) -> f64 {
        if self.mtpa_on() {
            let dl = self.ld - self.lq;
            let den = self.psif + (self.psif * self.psif + 8.0 * dl * dl * imag * imag).sqrt();
            if den > 0.0 { 2.0 * dl * imag * imag / den } else { 0.0 }
        } else {
            self.id_ref.clamp(-imag, imag)
        }
    }

    /// Largest torque within the current limit on the reference curve [N·m].
    pub fn torque_limit(&self) -> f64 {
        let imax = self.i_max.max(0.0);
        let id = self.id_curve(imax);
        self.torque(id, (imax * imax - id * id).max(0.0).sqrt()).abs()
    }

    /// q current that gives the torque `t` together with the d current `id` (no current limit).
    fn iq_for(&self, t: f64, id: f64) -> f64 {
        let k = 1.5 * self.pp * (self.psif + (self.ld - self.lq) * id);
        if k.abs() > 1e-12 { t / k } else { 0.0 }
    }

    /// Steady-state stator voltage magnitude of the current vector (id, iq) at the electrical speed `we`.
    fn v_ss(&self, id: f64, iq: f64, we: f64) -> f64 {
        (self.rs * id - we * self.lq * iq).hypot(self.rs * iq + we * (self.ld * id + self.psif))
    }

    /// d current of the maximum-torque-per-voltage (MTPV) point at the stator flux magnitude `psi` (resistance
    /// neglected): with ψ_d = L_d·i_d + ψ_f, T ∝ √(ψ² − ψ_d²)·(a·ψ_d + b), a = 1/L_q − 1/L_d, b = ψ_f/L_d, the maximum is at
    /// ψ_d = 2·a·ψ² / (b + √(b² + 8·a²·ψ²)) (ψ_d = 0 for a non-salient machine).
    fn id_mtpv(&self, psi: f64) -> f64 {
        let a = 1.0 / self.lq - 1.0 / self.ld;
        let b = self.psif / self.ld;
        let den = b + (b * b + 8.0 * a * a * psi * psi).sqrt();
        let psi_d = if den > 0.0 { 2.0 * a * psi * psi / den } else { 0.0 };
        (psi_d - self.psif) / self.ld
    }

    /// Current references for a torque reference (MTPA for salient machines).
    fn currents_for_torque(&self, t: f64) -> (f64, f64) {
        if !self.mtpa_on() {
            // fixed d current: the q current carries the torque together with the reluctance torque of that d current
            return (self.id_ref, self.iq_for(t, self.id_ref));
        }
        // MTPA: id(iq) = (ψf − √(ψf² + 4 D² iq²)) / (2 D) with D = L_q − L_d; solve T(iq) = t by Newton
        let dq = self.lq - self.ld;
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

    /// q current for the torque `t` at the d current `id`, within the current limit `imax`.
    fn iq_in_limit(&self, t: f64, id: f64, imax: f64) -> f64 {
        let l = (imax * imax - id * id).max(0.0).sqrt();
        self.iq_for(t, id).clamp(-l, l)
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
        // linear range of the modulator: V_dc/√3 (space vector), V_dc/2 (sinusoidal PWM)
        let vmax = self.k_u * vdc * self.v_lim;
        self.w_ref = self.speed_ref.eval(t) * self.ref_scale;
        let on = self.enable.as_ref().map(|f| f.eval(t) >= 0.5).unwrap_or(true);
        // torque demand: the unlimited speed PI output, or in torque mode the reference function
        let mut speed_e = None;
        let t_dem = if !on {
            0.0
        } else if self.torque_mode {
            self.w_ref
        } else {
            let e = self.w_ref - m.omega_m;
            speed_e = Some(e);
            2.0 * self.alpha_s * self.j * e + self.int_w
        };
        if !on {
            // drive disabled: zero torque (the current loops hold zero current), no speed-loop or field-weakening wind-up
            self.int_w = 0.0;
            self.id_trim = 0.0;
        }
        // torque command within the current limit (the torque of i_max on the MTPA / fixed-i_d curve)
        let imax = self.i_max.max(0.0);
        let tol_i = 1e-9 * (1.0 + imax);
        let t_cmd = t_dem.clamp(-self.torque_limit(), self.torque_limit());
        let mut i_lim = on && (t_dem - t_cmd).abs() > 1e-9 * (1.0 + t_dem.abs());
        let (id_b, iq_b) = if on { self.currents_for_torque(t_cmd) } else { (0.0, 0.0) };
        // field weakening: the d current that holds the steady-state voltage of the torque command at v_fw
        let v_fw = (1.0 - FW_HEADROOM) * vmax;
        let (mut id_r, mut iq_r) = (id_b, iq_b);
        let mut id_ff = id_b;
        let mut v_cap = false;
        let fw = self.fw && on;
        if fw {
            let id_floor = (-imax).max(self.id_mtpv(v_fw / we.abs().max(1e-9)));
            if self.v_ss(id_b, self.iq_in_limit(t_cmd, id_b, imax), we) > v_fw {
                let id_lo = id_floor.min(id_b);
                if self.v_ss(id_lo, self.iq_in_limit(t_cmd, id_lo, imax), we) > v_fw {
                    // not reachable by weakening alone (MTPV / current limit): i_q is reduced below
                    id_ff = id_lo;
                    v_cap = true;
                } else {
                    // |v| decreases monotonically from the MTPA point along the constant-torque (or current-limit)
                    // curve down to the MTPV point: bisection for the largest admissible d current
                    let (mut lo, mut hi) = (id_lo, id_b);
                    for _ in 0..48 {
                        let mid = 0.5 * (lo + hi);
                        if self.v_ss(mid, self.iq_in_limit(t_cmd, mid, imax), we) > v_fw {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    id_ff = lo;
                }
            }
            id_r = (id_ff + self.id_trim).max(id_floor.min(id_ff));
            // the q current keeps the torque at the weakened d current (reluctance torque included)
            iq_r = self.iq_for(t_cmd, id_r);
        }
        // current limit: keep |i| ≤ i_max, priority to the d axis
        let id_c = id_r.clamp(-imax, imax);
        let l = (imax * imax - id_c * id_c).max(0.0).sqrt();
        let mut iq_c = iq_r.clamp(-l, l);
        if on && ((id_c - id_r).abs() > tol_i || (iq_c - iq_r).abs() > tol_i) {
            i_lim = true;
        }
        if v_cap {
            // voltage-limited torque (MTPV operation): the largest share of i_q whose steady-state voltage fits
            let q0 = iq_c;
            if self.v_ss(id_c, 0.0, we) >= v_fw {
                iq_c = 0.0;
            } else {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if self.v_ss(id_c, mid * q0, we) > v_fw {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                iq_c = lo * q0;
            }
        }
        self.idq_ref = [id_c, iq_c];
        self.id_fw = id_c - id_b;
        self.t_ref = if self.torque_mode { t_dem } else { self.torque(id_c, iq_c) };
        // current PI (internal-model gains) with cross-coupling decoupling; the integral gain k_p·(1 − e^(−T_s·R/L))/T_s
        // (→ α_c·R for T_s·R/L → 0) puts the PI zero exactly on the sampled plant pole e^(−T_s·R/L), so the closed
        // loop is first order, i_ref − i ∝ (1 − (1 − e^(−T_s·R/L))·α_c·L/R)^k, without a slow residual
        let (ed, eq) = (id_c - id, iq_c - iq);
        let (kpd, kpq) = (self.alpha_c * self.ld, self.alpha_c * self.lq);
        let (kid, kiq) = (kpd * zoh_pole_gain(ts, self.rs, self.ld), kpq * zoh_pole_gain(ts, self.rs, self.lq));
        let vd = kpd * ed + self.int_d - we * self.lq * iq;
        let vq = kpq * eq + self.int_q + we * (self.ld * id + self.psif);
        let mag = vd.hypot(vq);
        let (vd_l, vq_l) = if mag > vmax && mag > 0.0 { (vd * vmax / mag, vq * vmax / mag) } else { (vd, vq) };
        // anti-windup (back-calculation to the realizable reference): integrate the error the limited voltage
        // can correct, e + (v_lim − v)/k_p. With the internal-model gains this leaves I − R·i (the plant mode
        // cancelled by the PI zero) unchanged while the voltage is limited, so no slow L/R tail follows a large
        // reference step. (Adding a share of the voltage excess to the integrator instead drives it far off
        // within a few samples, and the offset then decays only at the plant rate R/L.)
        let (dvd, dvq) = (vd_l - vd, vq_l - vq);
        self.int_d += ts * kid * (ed + dvd / kpd);
        self.int_q += ts * kiq * (eq + dvq / kpq);
        // torque the limited voltage can realize: that of the realizable references i_ref + (v_lim − v)/k_p (in
        // steady voltage limitation they equal the measured currents)
        self.t_real = if on { self.torque(id_c + dvd / kpd, iq_c + dvq / kpq) } else { 0.0 };
        // speed integrator (conditional integration): it stops while the realizable torque falls short of the demand
        // in the direction of the speed error (current limit, voltage limit), so it neither winds up nor latches
        if let Some(e) = speed_e {
            let ki = self.alpha_s * self.alpha_s * self.j;
            let short = t_dem - self.t_real;
            if short.abs() <= 1e-6 * (1.0 + t_dem.abs()) || short * e < 0.0 {
                self.int_w += ki * e * ts;
            }
        }
        // integral trim of field weakening on the commanded voltage: gain α_fw/(∂|v|/∂i_d) [A/(V·s)], with the
        // sensitivity bounded below by L_d·ω_e at the no-load base speed (low speed: no trim from current steps)
        if fw && (id_ff < id_b - tol_i || self.id_trim < 0.0) {
            let ml = mag.min(vmax);
            let w_b = v_fw / self.psif.max(1e-12);
            let kv = ((self.rs * vd_l + we * self.ld * vq_l) / ml.max(1e-9))
                .max(0.25 * self.ld * we.abs())
                .max(self.ld * w_b);
            self.id_trim = (self.id_trim + ts * FW_TRIM_BW * self.alpha_c / kv * (v_fw - ml)).clamp(-imax, 0.0);
        }
        // limitation record: modulation index, unlimited voltage per limit (MTPV operation counts as limited), current limit
        let v_ratio = if vmax > 0.0 { mag / vmax } else { 0.0 };
        self.lim.record(ts, mag.min(vmax) * SQ3 / vdc, if v_cap { v_ratio.max(1.0) } else { v_ratio }, i_lim);
        self.vdq = [vd_l, vq_l];
        // the voltage is applied from the sampling instant over the next period (no computation delay):
        // rotate with the rotor angle in the middle of that period, θ + ½·ωe·Ts
        let th = m.th_e + 0.5 * we * ts;
        let (s2, c2) = th.sin_cos();
        let va = c2 * vd_l - s2 * vq_l;
        let vb = s2 * vd_l + c2 * vq_l;
        [va, -0.5 * va + 0.5 * SQ3 * vb, -0.5 * va - 0.5 * SQ3 * vb]
    }
}

/// Open-loop V/Hz control with a frequency ramp and low-speed voltage boost.
///
/// f follows the reference with |df/dt| ≤ ramp [Hz/s] (no limit for ramp ≤ 0); the phase voltage amplitude is
/// V = V_boost + (V_n − V_boost)·|f|/f_rated up to the rated value V_n = V_rated·√(2/3) (constant above f_rated).
/// The voltage is not limited by the controller: a reference above the linear range of the modulator
/// (V_dc·v_lim) is overmodulated (the duty ratios clip); the 'voltage limited' channel shows it.
#[derive(Clone, Debug)]
pub struct Vhz {
    /// rated line-to-line RMS voltage and frequency
    pub v_rated: f64,
    pub f_rated: f64,
    /// boost voltage (peak phase) at zero frequency
    pub v_boost: f64,
    /// stator frequency reference [Hz] as a function of time
    pub f_ref: FnSpec,
    /// maximum rate of change of the frequency [Hz/s] (≤ 0: none)
    pub ramp: f64,
    pub vdc_nom: f64,
    /// largest phase voltage amplitude per volt of DC link in the linear range of the modulator (1/√3 SVPWM, ½ SPWM)
    pub v_lim: f64,
    /// drive enable as a function of time (< 0.5: output off — zero voltage and frequency); None: always on
    pub enable: Option<FnSpec>,
    pub f: f64,
    pub theta: f64,
    pub vpk: f64,
    pub lim: Limits,
}

impl Vhz {
    pub fn new(v_rated: f64, f_rated: f64, v_boost: f64, f_ref: FnSpec, ramp: f64, vdc_nom: f64) -> Vhz {
        Vhz {
            v_rated,
            f_rated,
            v_boost,
            f_ref,
            ramp,
            vdc_nom,
            v_lim: 1.0 / SQ3,
            enable: None,
            f: 0.0,
            theta: 0.0,
            vpk: 0.0,
            lim: Limits::default(),
        }
    }

    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> [f64; 3] {
        let vdc = if m.vdc > 1.0 { m.vdc } else { self.vdc_nom };
        if !self.enable.as_ref().map(|f| f.eval(t) >= 0.5).unwrap_or(true) {
            // drive disabled: no voltage, the frequency ramp starts from zero again when it is enabled
            self.f = 0.0;
            self.vpk = 0.0;
            self.lim.record(ts, 0.0, 0.0, false);
            return [0.0; 3];
        }
        let target = self.f_ref.eval(t);
        let df =
            if self.ramp > 0.0 { (target - self.f).clamp(-self.ramp * ts, self.ramp * ts) } else { target - self.f };
        self.f += df;
        let v_n = self.v_rated * (2.0f64 / 3.0).sqrt();
        let fa = self.f.abs();
        self.vpk = (self.v_boost + (v_n - self.v_boost) * fa / self.f_rated.max(1e-9)).min(v_n.max(self.v_boost));
        self.lim.record(ts, self.vpk * SQ3 / vdc, self.vpk / (vdc * self.v_lim), false);
        // angle at the middle of the period the voltage is applied over (from this sampling instant on)
        let th = self.theta + TWO_PI * self.f * 0.5 * ts;
        self.theta += TWO_PI * self.f * ts;
        self.theta -= (self.theta / TWO_PI).floor() * TWO_PI;
        let v = self.vpk;
        [v * th.cos(), v * (th - TWO_PI / 3.0).cos(), v * (th + TWO_PI / 3.0).cos()]
    }
}

/// Cascaded speed / current PI control of a DC machine behind an H-bridge.
///
/// Plant: L_a·di/dt = u − R_a·i − k·ω, J·dω/dt = k·i − T_load. Current PI (internal-model, bandwidth α_c):
/// k_p = α_c·L_a [V/A], k_i = k_p·(1 − e^(−T_s·R_a/L_a))/T_s [V/(A·s)] (→ α_c·R_a), back-EMF k·ω fed forward, armature
/// voltage limited to ±V_dc, anti-windup by back-calculation to the realizable reference (the integrator stays R_a·i,
/// no tail after a limited step). Speed PI: k_p = 2·α_s·J/k [A·s/rad], k_i = α_s²·J/k [A/rad] (double pole at −α_s), output
/// limited to ±i_max, conditional integration against the current the limited voltage realizes.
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
    /// drive enable as a function of time (< 0.5: torque off — zero current, speed integrator reset); None: always on
    pub enable: Option<FnSpec>,
    pub ref_scale: f64,
    int_w: f64,
    int_i: f64,
    pub w_ref: f64,
    pub i_ref: f64,
    pub u: f64,
    pub lim: Limits,
}

impl DcDrive {
    pub fn new(
        ra: f64,
        la: f64,
        k: f64,
        j: f64,
        alpha_c: f64,
        alpha_s: f64,
        i_max: f64,
        speed_ref: FnSpec,
        vdc_nom: f64,
    ) -> DcDrive {
        DcDrive {
            ra,
            la,
            k,
            j,
            alpha_c,
            alpha_s,
            i_max,
            speed_ref,
            vdc_nom,
            enable: None,
            ref_scale: 1.0,
            int_w: 0.0,
            int_i: 0.0,
            w_ref: 0.0,
            i_ref: 0.0,
            u: 0.0,
            lim: Limits::default(),
        }
    }

    /// Returns the armature voltage reference.
    pub fn sample(&mut self, t: f64, ts: f64, m: &Meas) -> f64 {
        self.w_ref = self.speed_ref.eval(t) * self.ref_scale;
        let (kp, ki) =
            (2.0 * self.alpha_s * self.j / self.k.max(1e-9), self.alpha_s * self.alpha_s * self.j / self.k.max(1e-9));
        let e = self.w_ref - m.omega_m;
        let on = self.enable.as_ref().map(|f| f.eval(t) >= 0.5).unwrap_or(true);
        let unsat = if on { kp * e + self.int_w } else { 0.0 };
        let i_ref = unsat.clamp(-self.i_max, self.i_max);
        let i_lim = on && (unsat - i_ref).abs() > 1e-9 * (1.0 + unsat.abs());
        if !on {
            // drive disabled: zero current (the current loop holds it), no speed-loop wind-up
            self.int_w = 0.0;
        }
        self.i_ref = i_ref;
        let vdc = if m.vdc > 1.0 { m.vdc } else { self.vdc_nom };
        let ei = i_ref - m.i_dc;
        let kpc = self.alpha_c * self.la.max(1e-12);
        let kic = kpc * zoh_pole_gain(ts, self.ra, self.la);
        let u_unsat = kpc * ei + self.int_i + self.k * m.omega_m;
        let u = u_unsat.clamp(-vdc, vdc);
        // anti-windup: back-calculation to the realizable reference, e + (u_lim − u)/k_p (see the field-oriented drive)
        self.int_i += ts * kic * (ei + (u - u_unsat) / kpc);
        // speed integrator: conditional integration against the current the limited voltage realizes
        if on {
            let short = unsat - (i_ref + (u - u_unsat) / kpc);
            if short.abs() <= 1e-6 * (1.0 + unsat.abs()) || short * e < 0.0 {
                self.int_w += ki * e * ts;
            }
        }
        self.u = u;
        self.lim.record(ts, u.abs() / vdc, u_unsat.abs() / vdc, i_lim);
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

impl CtrlKind {
    /// Limitation record of the controller.
    pub fn limits(&self) -> &Limits {
        match self {
            CtrlKind::Foc(c) => &c.lim,
            CtrlKind::Vhz(c) => &c.lim,
            CtrlKind::Dc(c) => &c.lim,
            CtrlKind::Afe(c) => &c.lim,
            CtrlKind::Dab(c) => &c.lim,
        }
    }

    pub fn limits_mut(&mut self) -> &mut Limits {
        match self {
            CtrlKind::Foc(c) => &mut c.lim,
            CtrlKind::Vhz(c) => &mut c.lim,
            CtrlKind::Dc(c) => &mut c.lim,
            CtrlKind::Afe(c) => &mut c.lim,
            CtrlKind::Dab(c) => &mut c.lim,
        }
    }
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
///
/// Plant (grid-voltage oriented dq frame at the PLL frequency ω, currents from the grid into the converter):
/// L·di_d/dt = e_d − R·i_d + ω·L·i_q − v_d, L·di_q/dt = e_q − R·i_q − ω·L·i_d − v_q. The converter voltage
/// v = e ± ω·L·i − u leaves L·di/dt + R·i = u for the PI output u = k_p·e + I with k_p = α_c·L [V/A] and
/// k_i = α_c²·L/4 [V/(A·s)] (closed loop with R neglected: double pole at −α_c/2, a zero at −α_c/4, so a reference
/// step overshoots by e⁻² ≈ 13.5 %; the reference from the DC voltage loop is smooth). Voltage limited to
/// v_max = k_u·V_dc/√3 by scaling; anti-windup by back-calculation to the realizable reference: the limited output
/// is u_lim = u + (v − v_lim), so I += T_s·k_i·(e − (v_lim − v)/k_p), which makes I track u_lim with the time
/// constant k_p/k_i = 4/α_c while the voltage is limited (no slow mode: both closed-loop poles are at ≈ −α_c/2).
/// DC voltage PI (C·dV/dt = i_dc − i_load, i_dc ≈ 1.5·e_d·i_d/V_dc): k_p = 2·α_v·C, k_i = α_v²·C (double pole
/// at −α_v), its output divided by 1.5·e_d/V_dc; conditional integration against the d current the limited
/// voltage realizes.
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
    /// reactive current reference (q axis with d on the grid voltage; Q = 1.5·(e_q·i_d − e_d·i_q) = −1.5·e_d·i_q, so positive:
    /// leading (capacitive) current drawn from the grid, reactive power delivered to it)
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
    pub lim: Limits,
}

impl Afe {
    pub fn new(
        l: f64,
        r: f64,
        c_dc: f64,
        alpha_c: f64,
        alpha_v: f64,
        i_max: f64,
        vdc_ref: FnSpec,
        iq_set: f64,
        f_grid: f64,
        pll_bw: f64,
        k_u: f64,
        vdc_nom: f64,
    ) -> Afe {
        Afe {
            l,
            r,
            c_dc,
            alpha_c,
            alpha_v,
            i_max,
            vdc_ref,
            iq_set,
            f_grid,
            pll_bw,
            k_u,
            vdc_nom,
            theta: 0.0,
            w_int: 0.0,
            int_v: 0.0,
            int_d: 0.0,
            int_q: 0.0,
            started: false,
            vdc_r: 0.0,
            idq_ref: [0.0; 2],
            idq: [0.0; 2],
            vdq: [0.0; 2],
            edq: [0.0; 2],
            f_pll: 0.0,
            p: 0.0,
            q: 0.0,
            lim: Limits::default(),
        }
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
        let iq_lim = (i_lim * i_lim - id_ref * id_ref).max(0.0).sqrt();
        let iq_ref = self.iq_set.clamp(-i_lim, i_lim).clamp(-iq_lim, iq_lim);
        let c_lim = (unsat - id_ref).abs() > 1e-9 * (1.0 + unsat.abs())
            || (iq_ref - self.iq_set).abs() > 1e-9 * (1.0 + self.iq_set.abs());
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
        // anti-windup: back-calculation to the realizable reference (the converter voltage is v = e ± ω·L·i − u,
        // so the limited controller output is u + (v − v_lim))
        self.int_d += ts * kic * (e_d - (vd_l - vd) / kpc);
        self.int_q += ts * kic * (e_q - (vq_l - vq) / kpc);
        // DC voltage integrator: conditional integration against the d current the limited converter voltage realizes
        // (i_d,ref − (v_d,lim − v_d)/k_p): no wind-up at the current limit or at the voltage limit
        let short = unsat - (id_ref - (vd_l - vd) / kpc);
        if short.abs() <= 1e-6 * (1.0 + unsat.abs()) || short * ev < 0.0 {
            self.int_v += ki * ev * ts;
        }
        self.lim.record(ts, mag.min(vmax) * SQ3 / vdc, if vmax > 0.0 { mag / vmax } else { 0.0 }, c_lim);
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
    /// current limit hit / phase shift limited (d_max, slew limit or the power-transfer maximum at D = ½)
    pub lim: Limits,
}

impl Dab {
    pub fn new(lk: f64, n: f64, fsw: f64, c_out: f64, alpha_v: f64, i_max: f64, d_max: f64, vref: FnSpec) -> Dab {
        Dab {
            lk,
            n,
            fsw,
            c_out,
            alpha_v,
            i_max,
            d_max,
            vref,
            int_v: 0.0,
            d_prev: 0.0,
            v_r: 0.0,
            i_cmd: 0.0,
            d: 0.0,
            v1: 0.0,
            v2: 0.0,
            lim: Limits::default(),
        }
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
        let i_lim = (unsat - i_cmd).abs() > 1e-9 * (1.0 + unsat.abs());
        self.i_cmd = i_cmd;
        let v1 = m.v1.abs().max(10.0);
        let x_req = 2.0 * self.fsw * self.lk * i_cmd.abs() / (self.n * v1);
        let x = x_req.min(0.25);
        let d_req = i_cmd.signum() * 0.5 * (1.0 - (1.0 - 4.0 * x).sqrt());
        let mut d = d_req.clamp(-self.d_max, self.d_max);
        // slew limit: the carrier phase must not jump across an edge
        d = d.clamp(self.d_prev - 0.16, self.d_prev + 0.16);
        // output current the phase shift realizes, I₂ = n·V₁·|D|·(1 − |D|)/(2·f·L): conditional integration against it,
        // so the integrator winds up neither at the current limit nor at the phase-shift limits
        let i_real = d.signum() * self.n * v1 * d.abs() * (1.0 - d.abs()) / (2.0 * self.fsw * self.lk);
        let short = unsat - i_real;
        if short.abs() <= 1e-6 * (1.0 + unsat.abs()) || short * e < 0.0 {
            self.int_v += ki * e * ts;
        }
        let d_lim = x_req > 0.25 || (d - d_req).abs() > 1e-12;
        self.lim.record(ts, d.abs() / 0.5, if d_lim { 1.0 } else { x_req / 0.25 }, i_lim);
        self.d_prev = d;
        self.d = d;
        d
    }
}
