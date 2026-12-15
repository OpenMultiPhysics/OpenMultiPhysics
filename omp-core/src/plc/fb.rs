//! IEC 61131-3 standard function blocks, ISO 13849-1 Cat. 3/4 two-channel safety relay
//! with External Device Monitoring (EDM), and discrete industrial control blocks (`PID`, `Ramp`).
//!
//! # Governing Equations & Semantics (SI units: `s`, dimensionless)
//!
//! All time presets and elapsed times are in seconds (`s`). Each block is stepped once per PLC
//! scan cycle with scan duration $\Delta t \ge 0$ (`s`):
//!
//! - **On-delay timer (`TON`)**:
//!   $$\text{ET}_k = \begin{cases} \min(\text{ET}_{k-1} + \Delta t, \text{PT}) & \text{IN}_k = \text{true} \\ 0 & \text{IN}_k = \text{false} \end{cases}, \qquad Q_k = \text{IN}_k \land (\text{ET}_k \ge \text{PT}).$$
//! - **Off-delay timer (`TOF`)**:
//!   When $\text{IN}_k = \text{true}$, $Q_k = \text{true}$ and $\text{ET}_k = 0$. When $\text{IN}_k = \text{false}$
//!   after having been true, $\text{ET}_k = \min(\text{ET}_{k-1} + \Delta t, \text{PT})$ and $Q_k = (\text{ET}_k < \text{PT})$.
//! - **Pulse timer (`TP`)**:
//!   A rising edge of $\text{IN}$ while inactive latches a pulse of duration $\text{PT}$ (`s`),
//!   insensitive to subsequent $\text{IN}$ changes until $\text{ET} \ge \text{PT}$.
//! - **Edge detectors (`R_TRIG`, `F_TRIG`)**:
//!   $Q_{\text{rise},k} = \text{CLK}_k \land \neg \text{CLK}_{k-1}$,
//!   $Q_{\text{fall},k} = \neg \text{CLK}_k \land \text{CLK}_{k-1}$.
//! - **Bistables (`SR` set-dominant, `RS` reset-dominant)**:
//!   $Q_{\text{SR},k} = S_1 \lor (\neg R \land Q_{k-1})$,
//!   $Q_{\text{RS},k} = \neg R_1 \land (S \lor Q_{k-1})$.
//! - **Counters (`CTU`, `CTD`, `CTUD`)**:
//!   Edge-triggered integer counters with saturating arithmetic (`i64`) and reset/load dominance.
//! - **Two-channel Safety Relay (`SafetyRelay`, ISO 13849-1 / IEC 62061)**:
//!   Immediate fail-safe drop (`SAFE_OK := false` in the same scan) whenever either redundant
//!   channel `CH1` or `CH2` opens (`false`). A channel discrepancy (`CH1 != CH2`) lasting longer
//!   than `DISCREPANCY_S` (default `0.5 s`) latches `FAULT = true`. Re-energizing requires both
//!   channels healthy (`CH1 && CH2`), clean EDM feedback (`EDM = true`, proving external contactor
//!   NC auxiliary contacts are closed / not welded), and a monitored rising edge on `RESET`.
//! - **Discrete PID (`DiscretePid`)**:
//!   Positional discrete PID with conditional-integration anti-windup and derivative-on-measurement:
//!   $$e_k = \text{SP}_k - \text{PV}_k, \qquad I_k = I_{k-1} + K_i e_k \Delta t, \qquad
//!     u_k = \operatorname{clamp}\!\left(K_p e_k + I_k - K_d \frac{\text{PV}_k - \text{PV}_{k-1}}{\Delta t},\; u_{\min},\; u_{\max}\right).$$
//! - **Setpoint Ramp (`Ramp`)**:
//!   Asymmetric slew-rate limiter constraining $\Delta y / \Delta t \in [-r_{\text{down}}, +r_{\text{up}}]$.

use crate::plc::ir::PlcValue;
use serde::{Deserialize, Serialize};

/// Time-comparison tolerance to prevent floating-point rounding drift across fixed-ms scans.
const TIME_EPS: f64 = 1e-12;

/// IEC 61131-3 On-Delay Timer (`TON`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ton {
    pub input: bool,
    /// Preset time [s].
    pub pt: f64,
    /// Output coil.
    pub q: bool,
    /// Elapsed time [s].
    pub et: f64,
}

impl Ton {
    pub fn step(&mut self, dt_s: f64) {
        let pt = self.pt.max(0.0);
        if self.input {
            self.et = (self.et + dt_s.max(0.0)).min(pt);
            self.q = self.et + TIME_EPS >= pt;
        } else {
            self.et = 0.0;
            self.q = false;
        }
    }

    pub fn reset(&mut self) {
        self.input = false;
        self.q = false;
        self.et = 0.0;
    }
}

/// IEC 61131-3 Off-Delay Timer (`TOF`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Tof {
    pub input: bool,
    /// Preset time [s].
    pub pt: f64,
    /// Output coil.
    pub q: bool,
    /// Elapsed time since falling edge [s].
    pub et: f64,
    /// Latched true once `input` has been true at least once (avoids spurious initial Q=true).
    seen_high: bool,
}

impl Tof {
    pub fn step(&mut self, dt_s: f64) {
        let pt = self.pt.max(0.0);
        if self.input {
            self.seen_high = true;
            self.et = 0.0;
            self.q = true;
        } else if self.seen_high {
            self.et = (self.et + dt_s.max(0.0)).min(pt);
            self.q = self.et + TIME_EPS < pt;
        } else {
            self.et = 0.0;
            self.q = false;
        }
    }

    pub fn reset(&mut self) {
        self.input = false;
        self.q = false;
        self.et = 0.0;
        self.seen_high = false;
    }
}

/// IEC 61131-3 Pulse Timer (`TP`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Tp {
    pub input: bool,
    /// Pulse duration [s].
    pub pt: f64,
    /// Output coil.
    pub q: bool,
    /// Elapsed pulse time [s].
    pub et: f64,
    running: bool,
    prev_in: bool,
}

impl Tp {
    pub fn step(&mut self, dt_s: f64) {
        let pt = self.pt.max(0.0);
        let rising = self.input && !self.prev_in;
        self.prev_in = self.input;
        if !self.running && rising && pt > 0.0 {
            self.running = true;
            self.et = 0.0;
            self.q = true;
        }
        if self.running {
            self.et = (self.et + dt_s.max(0.0)).min(pt);
            if self.et + TIME_EPS >= pt {
                self.q = false;
                if !self.input {
                    self.running = false;
                    self.et = 0.0;
                }
            } else {
                self.q = true;
            }
        } else {
            self.q = false;
            self.et = 0.0;
        }
    }

    pub fn reset(&mut self) {
        self.input = false;
        self.q = false;
        self.et = 0.0;
        self.running = false;
        self.prev_in = false;
    }
}

/// IEC 61131-3 Count-Up Counter (`CTU`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ctu {
    pub cu: bool,
    pub r: bool,
    pub pv: i64,
    pub q: bool,
    pub cv: i64,
    prev_cu: bool,
}

impl Ctu {
    pub fn step(&mut self) {
        let rising = self.cu && !self.prev_cu;
        self.prev_cu = self.cu;
        if self.r {
            self.cv = 0;
        } else if rising {
            self.cv = self.cv.saturating_add(1);
        }
        self.q = self.cv >= self.pv;
    }

    pub fn reset(&mut self) {
        self.cu = false;
        self.r = false;
        self.q = false;
        self.cv = 0;
        self.prev_cu = false;
    }
}

/// IEC 61131-3 Count-Down Counter (`CTD`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ctd {
    pub cd: bool,
    pub ld: bool,
    pub pv: i64,
    pub q: bool,
    pub cv: i64,
    prev_cd: bool,
}

impl Ctd {
    pub fn step(&mut self) {
        let rising = self.cd && !self.prev_cd;
        self.prev_cd = self.cd;
        if self.ld {
            self.cv = self.pv;
        } else if rising {
            self.cv = self.cv.saturating_sub(1);
        }
        self.q = self.cv <= 0;
    }

    pub fn reset(&mut self) {
        self.cd = false;
        self.ld = false;
        self.q = false;
        self.cv = 0;
        self.prev_cd = false;
    }
}

/// IEC 61131-3 Count Up/Down Counter (`CTUD`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ctud {
    pub cu: bool,
    pub cd: bool,
    pub r: bool,
    pub ld: bool,
    pub pv: i64,
    pub qu: bool,
    pub qd: bool,
    pub cv: i64,
    prev_cu: bool,
    prev_cd: bool,
}

impl Ctud {
    pub fn step(&mut self) {
        let rise_cu = self.cu && !self.prev_cu;
        let rise_cd = self.cd && !self.prev_cd;
        self.prev_cu = self.cu;
        self.prev_cd = self.cd;
        if self.r {
            self.cv = 0;
        } else if self.ld {
            self.cv = self.pv;
        } else {
            if rise_cu {
                self.cv = self.cv.saturating_add(1);
            }
            if rise_cd {
                self.cv = self.cv.saturating_sub(1);
            }
        }
        self.qu = self.cv >= self.pv;
        self.qd = self.cv <= 0;
    }

    pub fn reset(&mut self) {
        self.cu = false;
        self.cd = false;
        self.r = false;
        self.ld = false;
        self.qu = false;
        self.qd = false;
        self.cv = 0;
        self.prev_cu = false;
        self.prev_cd = false;
    }
}

/// IEC 61131-3 Rising Edge Detector (`R_TRIG`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RTrig {
    pub clk: bool,
    pub q: bool,
    prev_clk: bool,
}

impl RTrig {
    pub fn step(&mut self) {
        self.q = self.clk && !self.prev_clk;
        self.prev_clk = self.clk;
    }

    pub fn reset(&mut self) {
        self.clk = false;
        self.q = false;
        self.prev_clk = false;
    }
}

/// IEC 61131-3 Falling Edge Detector (`F_TRIG`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FTrig {
    pub clk: bool,
    pub q: bool,
    prev_clk: bool,
}

impl FTrig {
    pub fn step(&mut self) {
        self.q = !self.clk && self.prev_clk;
        self.prev_clk = self.clk;
    }

    pub fn reset(&mut self) {
        self.clk = false;
        self.q = false;
        self.prev_clk = false;
    }
}

/// IEC 61131-3 Set-Dominant Bistable (`SR`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sr {
    pub s1: bool,
    pub r: bool,
    pub q1: bool,
}

impl Sr {
    pub fn step(&mut self) {
        self.q1 = self.s1 || (!self.r && self.q1);
    }

    pub fn reset(&mut self) {
        self.s1 = false;
        self.r = false;
        self.q1 = false;
    }
}

/// IEC 61131-3 Reset-Dominant Bistable (`RS`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rs {
    pub s: bool,
    pub r1: bool,
    pub q1: bool,
}

impl Rs {
    pub fn step(&mut self) {
        self.q1 = !self.r1 && (self.s || self.q1);
    }

    pub fn reset(&mut self) {
        self.s = false;
        self.r1 = false;
        self.q1 = false;
    }
}

/// Two-channel E-stop + External Device Monitoring (EDM) safety relay block (ISO 13849-1 Cat. 3/4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SafetyRelay {
    /// Redundant NC safety channel 1 (`true` = closed/healthy).
    pub ch1: bool,
    /// Redundant NC safety channel 2 (`true` = closed/healthy).
    pub ch2: bool,
    /// External Device Monitoring NC auxiliary feedback (`true` = external contactor de-energized).
    pub edm: bool,
    /// Manual monitored reset pushbutton (rising-edge triggered).
    pub reset_in: bool,
    /// Maximum allowed channel-to-channel discrepancy time [s].
    pub discrepancy_s: f64,
    /// Output: safety circuit energized and healthy.
    pub safe_ok: bool,
    /// Output: latched discrepancy or EDM fault.
    pub fault: bool,
    /// Output: latched EDM (welded contactor) fault.
    pub edm_fault: bool,
    /// Output: both channels healthy and awaiting rising edge on `reset_in`.
    pub reset_required: bool,
    /// Output: current channel discrepancy elapsed time [s].
    pub discrepancy_et: f64,
    prev_reset: bool,
    /// Latched true after a channel discrepancy fault until both channels have opened (`!ch1 && !ch2`).
    need_both_open: bool,
}

impl Default for SafetyRelay {
    fn default() -> Self {
        Self {
            ch1: false,
            ch2: false,
            edm: true,
            reset_in: false,
            discrepancy_s: 0.5,
            safe_ok: false,
            fault: false,
            edm_fault: false,
            reset_required: false,
            discrepancy_et: 0.0,
            prev_reset: false,
            need_both_open: false,
        }
    }
}

impl SafetyRelay {
    pub fn step(&mut self, dt_s: f64) {
        let rise_reset = self.reset_in && !self.prev_reset;
        self.prev_reset = self.reset_in;
        let max_disc = self.discrepancy_s.max(0.0);

        // Immediate fail-safe drop if either redundant channel opens.
        if !self.ch1 || !self.ch2 {
            self.safe_ok = false;
        }

        // Track two-channel discrepancy when CH1 != CH2.
        if self.ch1 != self.ch2 {
            self.discrepancy_et += dt_s.max(0.0);
            if self.discrepancy_et + TIME_EPS >= max_disc {
                self.fault = true;
                self.need_both_open = true;
            }
        } else {
            self.discrepancy_et = 0.0;
            if !self.ch1 && !self.ch2 {
                // Both channels opened cleanly: clears channel-open requirement.
                self.need_both_open = false;
            }
        }

        // Re-energization requires both channels healthy, no pending both-open cycle,
        // verified de-energized EDM contactor feedback, and a monitored rising edge on RESET.
        if !self.safe_ok && self.ch1 && self.ch2 && !self.need_both_open {
            self.reset_required = true;
            if rise_reset {
                if self.edm {
                    self.safe_ok = true;
                    self.fault = false;
                    self.edm_fault = false;
                    self.reset_required = false;
                } else {
                    // External contactor failed to drop out (welded contact).
                    self.edm_fault = true;
                    self.fault = true;
                    self.safe_ok = false;
                }
            }
        } else {
            self.reset_required = false;
        }
    }

    pub fn reset(&mut self) {
        let disc = self.discrepancy_s;
        *self = Self {
            discrepancy_s: disc,
            ..Self::default()
        };
    }
}

/// Discrete positional PID function block with derivative-on-measurement and conditional anti-windup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscretePid {
    pub en: bool,
    pub sp: f64,
    pub pv: f64,
    pub kp: f64,
    pub ki: f64,
    pub kd: f64,
    pub out_min: f64,
    pub out_max: f64,
    pub manual: bool,
    pub man_val: f64,
    pub out: f64,
    pub err: f64,
    pub int_term: f64,
    prev_pv: Option<f64>,
}

impl Default for DiscretePid {
    fn default() -> Self {
        Self {
            en: true,
            sp: 0.0,
            pv: 0.0,
            kp: 1.0,
            ki: 0.0,
            kd: 0.0,
            out_min: 0.0,
            out_max: 100.0,
            manual: false,
            man_val: 0.0,
            out: 0.0,
            err: 0.0,
            int_term: 0.0,
            prev_pv: None,
        }
    }
}

impl DiscretePid {
    pub fn step(&mut self, dt_s: f64) {
        let lo = self.out_min.min(self.out_max);
        let hi = self.out_min.max(self.out_max);
        self.err = self.sp - self.pv;
        if !self.en {
            self.out = lo;
            self.prev_pv = Some(self.pv);
            return;
        }
        if self.manual {
            let clamped = self.man_val.clamp(lo, hi);
            self.out = clamped;
            self.int_term = clamped;
            self.prev_pv = Some(self.pv);
            return;
        }
        let d_pv = match self.prev_pv {
            Some(prev) if dt_s > 1e-12 => (self.pv - prev) / dt_s,
            _ => 0.0,
        };
        self.prev_pv = Some(self.pv);

        let p_term = self.kp * self.err;
        let d_term = -self.kd * d_pv;
        let candidate_i = self.int_term + self.ki * self.err * dt_s.max(0.0);
        let raw_unsat = p_term + candidate_i + d_term;
        let sat_hi = raw_unsat > hi && self.err > 0.0;
        let sat_lo = raw_unsat < lo && self.err < 0.0;
        if !(sat_hi || sat_lo) {
            self.int_term = candidate_i;
        }
        self.out = (p_term + self.int_term + d_term).clamp(lo, hi);
    }

    pub fn reset(&mut self) {
        self.out = 0.0;
        self.err = 0.0;
        self.int_term = 0.0;
        self.prev_pv = None;
    }
}

/// Asymmetric slew-rate setpoint ramp generator (`Ramp`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ramp {
    pub en: bool,
    pub input: f64,
    /// Rising rate limit [unit/s] (>= 0; 0 disables rising limit).
    pub rate_up: f64,
    /// Falling rate limit [unit/s] (>= 0; 0 disables falling limit).
    pub rate_down: f64,
    pub reset_in: bool,
    pub init_val: f64,
    pub out: f64,
    pub at_target: bool,
    initialized: bool,
}

impl Default for Ramp {
    fn default() -> Self {
        Self {
            en: true,
            input: 0.0,
            rate_up: 1.0,
            rate_down: 1.0,
            reset_in: false,
            init_val: 0.0,
            out: 0.0,
            at_target: true,
            initialized: false,
        }
    }
}

impl Ramp {
    pub fn step(&mut self, dt_s: f64) {
        if self.reset_in || !self.initialized {
            self.out = self.init_val;
            self.initialized = true;
        }
        if !self.en {
            self.at_target = (self.out - self.input).abs() <= TIME_EPS;
            return;
        }
        let dt = dt_s.max(0.0);
        let delta = self.input - self.out;
        if delta > 0.0 {
            let max_step = if self.rate_up > 0.0 { self.rate_up * dt } else { delta };
            self.out += delta.min(max_step);
        } else if delta < 0.0 {
            let max_step = if self.rate_down > 0.0 { self.rate_down * dt } else { -delta };
            self.out -= (-delta).min(max_step);
        }
        self.at_target = (self.out - self.input).abs() <= 1e-9;
    }

    pub fn reset(&mut self) {
        self.out = self.init_val;
        self.at_target = true;
        self.initialized = false;
    }
}

/// Polymorphic IEC 61131-3 function block instance stored inside [`crate::plc::ir::PlcRuntime`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FunctionBlock {
    Ton(Ton),
    Tof(Tof),
    Tp(Tp),
    Ctu(Ctu),
    Ctd(Ctd),
    Ctud(Ctud),
    RTrig(RTrig),
    FTrig(FTrig),
    Sr(Sr),
    Rs(Rs),
    SafetyRelay(SafetyRelay),
    DiscretePid(DiscretePid),
    Ramp(Ramp),
}

impl FunctionBlock {
    /// Construct a function block from its IEC 61131-3 type name (case-insensitive).
    pub fn from_kind(kind: &str) -> Result<Self, String> {
        match kind.trim().to_ascii_uppercase().as_str() {
            "TON" => Ok(Self::Ton(Ton::default())),
            "TOF" => Ok(Self::Tof(Tof::default())),
            "TP" => Ok(Self::Tp(Tp::default())),
            "CTU" => Ok(Self::Ctu(Ctu::default())),
            "CTD" => Ok(Self::Ctd(Ctd::default())),
            "CTUD" => Ok(Self::Ctud(Ctud::default())),
            "R_TRIG" => Ok(Self::RTrig(RTrig::default())),
            "F_TRIG" => Ok(Self::FTrig(FTrig::default())),
            "SR" => Ok(Self::Sr(Sr::default())),
            "RS" => Ok(Self::Rs(Rs::default())),
            "SAFETYRELAY" | "SAFETY_RELAY" | "SF_ESTOP" => {
                Ok(Self::SafetyRelay(SafetyRelay::default()))
            }
            "PID" | "DISCRETEPID" | "DISCRETE_PID" => Ok(Self::DiscretePid(DiscretePid::default())),
            "RAMP" => Ok(Self::Ramp(Ramp::default())),
            other => Err(format!("unknown IEC 61131-3 function block type '{other}'")),
        }
    }

    /// Canonical type name of this function block.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Ton(_) => "TON",
            Self::Tof(_) => "TOF",
            Self::Tp(_) => "TP",
            Self::Ctu(_) => "CTU",
            Self::Ctd(_) => "CTD",
            Self::Ctud(_) => "CTUD",
            Self::RTrig(_) => "R_TRIG",
            Self::FTrig(_) => "F_TRIG",
            Self::Sr(_) => "SR",
            Self::Rs(_) => "RS",
            Self::SafetyRelay(_) => "SafetyRelay",
            Self::DiscretePid(_) => "PID",
            Self::Ramp(_) => "Ramp",
        }
    }

    /// Primary boolean/power input pin name used when embedded inline in a Ladder rung.
    pub fn ladder_in_pin(&self) -> &'static str {
        match self {
            Self::Ton(_) | Self::Tof(_) | Self::Tp(_) => "IN",
            Self::Ctu(_) | Self::Ctud(_) => "CU",
            Self::Ctd(_) => "CD",
            Self::RTrig(_) | Self::FTrig(_) => "CLK",
            Self::Sr(_) => "S1",
            Self::Rs(_) => "S",
            Self::SafetyRelay(_) => "CH1",
            Self::DiscretePid(_) | Self::Ramp(_) => "EN",
        }
    }

    /// Primary boolean/power output pin name used when embedded inline in a Ladder rung.
    pub fn ladder_out_pin(&self) -> &'static str {
        match self {
            Self::Ton(_) | Self::Tof(_) | Self::Tp(_) | Self::Ctu(_) | Self::Ctd(_)
            | Self::RTrig(_) | Self::FTrig(_) => "Q",
            Self::Ctud(_) => "QU",
            Self::Sr(_) | Self::Rs(_) => "Q1",
            Self::SafetyRelay(_) => "SAFE_OK",
            Self::DiscretePid(_) => "EN",
            Self::Ramp(_) => "AT_TARGET",
        }
    }

    /// Set a named input parameter (case-insensitive).
    pub fn set_input(&mut self, field: &str, val: PlcValue) -> Result<(), String> {
        let f = field.trim().to_ascii_uppercase();
        match self {
            Self::Ton(t) => match f.as_str() {
                "IN" => t.input = val.as_bool(),
                "PT" => t.pt = val.as_real(),
                _ => return Err(format!("TON has no input '{field}'")),
            },
            Self::Tof(t) => match f.as_str() {
                "IN" => t.input = val.as_bool(),
                "PT" => t.pt = val.as_real(),
                _ => return Err(format!("TOF has no input '{field}'")),
            },
            Self::Tp(t) => match f.as_str() {
                "IN" => t.input = val.as_bool(),
                "PT" => t.pt = val.as_real(),
                _ => return Err(format!("TP has no input '{field}'")),
            },
            Self::Ctu(c) => match f.as_str() {
                "CU" | "IN" => c.cu = val.as_bool(),
                "R" | "RESET" => c.r = val.as_bool(),
                "PV" => c.pv = val.as_int(),
                _ => return Err(format!("CTU has no input '{field}'")),
            },
            Self::Ctd(c) => match f.as_str() {
                "CD" | "IN" => c.cd = val.as_bool(),
                "LD" | "LOAD" => c.ld = val.as_bool(),
                "PV" => c.pv = val.as_int(),
                _ => return Err(format!("CTD has no input '{field}'")),
            },
            Self::Ctud(c) => match f.as_str() {
                "CU" => c.cu = val.as_bool(),
                "CD" => c.cd = val.as_bool(),
                "R" | "RESET" => c.r = val.as_bool(),
                "LD" | "LOAD" => c.ld = val.as_bool(),
                "PV" => c.pv = val.as_int(),
                _ => return Err(format!("CTUD has no input '{field}'")),
            },
            Self::RTrig(r) => match f.as_str() {
                "CLK" | "IN" => r.clk = val.as_bool(),
                _ => return Err(format!("R_TRIG has no input '{field}'")),
            },
            Self::FTrig(ft) => match f.as_str() {
                "CLK" | "IN" => ft.clk = val.as_bool(),
                _ => return Err(format!("F_TRIG has no input '{field}'")),
            },
            Self::Sr(s) => match f.as_str() {
                "S1" | "S" | "SET" => s.s1 = val.as_bool(),
                "R" | "RESET" => s.r = val.as_bool(),
                _ => return Err(format!("SR has no input '{field}'")),
            },
            Self::Rs(s) => match f.as_str() {
                "S" | "SET" => s.s = val.as_bool(),
                "R1" | "R" | "RESET" => s.r1 = val.as_bool(),
                _ => return Err(format!("RS has no input '{field}'")),
            },
            Self::SafetyRelay(sr) => match f.as_str() {
                "CH1" => sr.ch1 = val.as_bool(),
                "CH2" => sr.ch2 = val.as_bool(),
                "EDM" => sr.edm = val.as_bool(),
                "RESET" => sr.reset_in = val.as_bool(),
                "DISCREPANCY_S" | "DISCREPANCY" | "PT" => sr.discrepancy_s = val.as_real(),
                _ => return Err(format!("SafetyRelay has no input '{field}'")),
            },
            Self::DiscretePid(p) => match f.as_str() {
                "EN" => p.en = val.as_bool(),
                "SP" => p.sp = val.as_real(),
                "PV" => p.pv = val.as_real(),
                "KP" => p.kp = val.as_real(),
                "KI" => p.ki = val.as_real(),
                "KD" => p.kd = val.as_real(),
                "OUT_MIN" | "MIN" => p.out_min = val.as_real(),
                "OUT_MAX" | "MAX" => p.out_max = val.as_real(),
                "MANUAL" => p.manual = val.as_bool(),
                "MAN_VAL" => p.man_val = val.as_real(),
                _ => return Err(format!("PID has no input '{field}'")),
            },
            Self::Ramp(r) => match f.as_str() {
                "EN" => r.en = val.as_bool(),
                "IN" => r.input = val.as_real(),
                "RATE_UP" => r.rate_up = val.as_real(),
                "RATE_DOWN" => r.rate_down = val.as_real(),
                "RESET" => r.reset_in = val.as_bool(),
                "INIT" => r.init_val = val.as_real(),
                _ => return Err(format!("Ramp has no input '{field}'")),
            },
        }
        Ok(())
    }

    /// Execute one PLC scan step of duration `dt_s` [s].
    pub fn step(&mut self, dt_s: f64) {
        match self {
            Self::Ton(t) => t.step(dt_s),
            Self::Tof(t) => t.step(dt_s),
            Self::Tp(t) => t.step(dt_s),
            Self::Ctu(c) => c.step(),
            Self::Ctd(c) => c.step(),
            Self::Ctud(c) => c.step(),
            Self::RTrig(r) => r.step(),
            Self::FTrig(f) => f.step(),
            Self::Sr(s) => s.step(),
            Self::Rs(s) => s.step(),
            Self::SafetyRelay(sr) => sr.step(dt_s),
            Self::DiscretePid(p) => p.step(dt_s),
            Self::Ramp(r) => r.step(dt_s),
        }
    }

    /// Read a named output (or readable state) field (case-insensitive).
    pub fn get_field(&self, field: &str) -> Option<PlcValue> {
        let f = field.trim().to_ascii_uppercase();
        match self {
            Self::Ton(t) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(t.q)),
                "ET" => Some(PlcValue::Real(t.et)),
                "PT" => Some(PlcValue::Real(t.pt)),
                "IN" => Some(PlcValue::Bool(t.input)),
                _ => None,
            },
            Self::Tof(t) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(t.q)),
                "ET" => Some(PlcValue::Real(t.et)),
                "PT" => Some(PlcValue::Real(t.pt)),
                "IN" => Some(PlcValue::Bool(t.input)),
                _ => None,
            },
            Self::Tp(t) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(t.q)),
                "ET" => Some(PlcValue::Real(t.et)),
                "PT" => Some(PlcValue::Real(t.pt)),
                "IN" => Some(PlcValue::Bool(t.input)),
                _ => None,
            },
            Self::Ctu(c) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(c.q)),
                "CV" => Some(PlcValue::Int(c.cv)),
                "PV" => Some(PlcValue::Int(c.pv)),
                _ => None,
            },
            Self::Ctd(c) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(c.q)),
                "CV" => Some(PlcValue::Int(c.cv)),
                "PV" => Some(PlcValue::Int(c.pv)),
                _ => None,
            },
            Self::Ctud(c) => match f.as_str() {
                "QU" | "Q" => Some(PlcValue::Bool(c.qu)),
                "QD" => Some(PlcValue::Bool(c.qd)),
                "CV" => Some(PlcValue::Int(c.cv)),
                "PV" => Some(PlcValue::Int(c.pv)),
                _ => None,
            },
            Self::RTrig(r) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(r.q)),
                "CLK" => Some(PlcValue::Bool(r.clk)),
                _ => None,
            },
            Self::FTrig(ft) => match f.as_str() {
                "Q" => Some(PlcValue::Bool(ft.q)),
                "CLK" => Some(PlcValue::Bool(ft.clk)),
                _ => None,
            },
            Self::Sr(s) => match f.as_str() {
                "Q1" | "Q" => Some(PlcValue::Bool(s.q1)),
                _ => None,
            },
            Self::Rs(s) => match f.as_str() {
                "Q1" | "Q" => Some(PlcValue::Bool(s.q1)),
                _ => None,
            },
            Self::SafetyRelay(sr) => match f.as_str() {
                "SAFE_OK" | "Q" => Some(PlcValue::Bool(sr.safe_ok)),
                "FAULT" => Some(PlcValue::Bool(sr.fault)),
                "EDM_FAULT" => Some(PlcValue::Bool(sr.edm_fault)),
                "RESET_REQUIRED" => Some(PlcValue::Bool(sr.reset_required)),
                "DISCREPANCY_ET" | "ET" => Some(PlcValue::Real(sr.discrepancy_et)),
                _ => None,
            },
            Self::DiscretePid(p) => match f.as_str() {
                "OUT" => Some(PlcValue::Real(p.out)),
                "ERR" => Some(PlcValue::Real(p.err)),
                "INT_TERM" => Some(PlcValue::Real(p.int_term)),
                "EN" => Some(PlcValue::Bool(p.en)),
                _ => None,
            },
            Self::Ramp(r) => match f.as_str() {
                "OUT" => Some(PlcValue::Real(r.out)),
                "AT_TARGET" => Some(PlcValue::Bool(r.at_target)),
                _ => None,
            },
        }
    }

    /// Reset internal memory to initial power-up state.
    pub fn reset(&mut self) {
        match self {
            Self::Ton(t) => t.reset(),
            Self::Tof(t) => t.reset(),
            Self::Tp(t) => t.reset(),
            Self::Ctu(c) => c.reset(),
            Self::Ctd(c) => c.reset(),
            Self::Ctud(c) => c.reset(),
            Self::RTrig(r) => r.reset(),
            Self::FTrig(f) => f.reset(),
            Self::Sr(s) => s.reset(),
            Self::Rs(s) => s.reset(),
            Self::SafetyRelay(sr) => sr.reset(),
            Self::DiscretePid(p) => p.reset(),
            Self::Ramp(r) => r.reset(),
        }
    }

    /// Returns `(elapsed_time_s, preset_time_s)` if this block is a timer.
    pub fn timer_status(&self) -> Option<(f64, f64)> {
        match self {
            Self::Ton(t) => Some((t.et, t.pt)),
            Self::Tof(t) => Some((t.et, t.pt)),
            Self::Tp(t) => Some((t.et, t.pt)),
            _ => None,
        }
    }

    /// Returns `(current_value, preset_value)` if this block is a counter.
    pub fn counter_status(&self) -> Option<(i64, i64)> {
        match self {
            Self::Ctu(c) => Some((c.cv, c.pv)),
            Self::Ctd(c) => Some((c.cv, c.pv)),
            Self::Ctud(c) => Some((c.cv, c.pv)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ton_accumulates_and_resets_on_drop() {
        let mut ton = Ton { pt: 0.05, ..Default::default() };
        ton.input = true;
        for i in 1..=4 {
            ton.step(0.01);
            assert!(!ton.q, "should not fire at step {i}");
        }
        ton.step(0.01);
        assert!(ton.q);
        assert!((ton.et - 0.05).abs() < 1e-9);
        ton.input = false;
        ton.step(0.01);
        assert!(!ton.q);
        assert_eq!(ton.et, 0.0);
    }

    #[test]
    fn tof_holds_after_falling_edge_and_stays_low_at_boot() {
        let mut tof = Tof { pt: 0.03, ..Default::default() };
        tof.input = false;
        tof.step(0.01);
        assert!(!tof.q, "TOF must not energize before first high input");
        tof.input = true;
        tof.step(0.01);
        assert!(tof.q);
        tof.input = false;
        tof.step(0.01);
        assert!(tof.q);
        tof.step(0.01);
        assert!(tof.q);
        tof.step(0.01);
        assert!(!tof.q);
        assert!((tof.et - 0.03).abs() < 1e-9);
    }

    #[test]
    fn tp_pulse_ignores_input_drop_mid_pulse() {
        let mut tp = Tp { pt: 0.03, ..Default::default() };
        tp.input = true;
        tp.step(0.01);
        assert!(tp.q);
        tp.input = false;
        tp.step(0.01);
        assert!(tp.q);
        tp.step(0.01);
        assert!(!tp.q);
        assert_eq!(tp.et, 0.0);
    }

    #[test]
    fn ctu_and_rtrig_edge_semantics() {
        let mut ctu = Ctu { pv: 2, ..Default::default() };
        let mut rt = RTrig::default();
        // Hold high for 3 scans -> counts only once.
        for s in 0..3 {
            ctu.cu = true;
            ctu.step();
            rt.clk = true;
            rt.step();
            assert_eq!(rt.q, s == 0);
        }
        assert_eq!(ctu.cv, 1);
        assert!(!ctu.q);
        ctu.cu = false;
        ctu.step();
        ctu.cu = true;
        ctu.step();
        assert_eq!(ctu.cv, 2);
        assert!(ctu.q);
        ctu.r = true;
        ctu.step();
        assert_eq!(ctu.cv, 0);
        assert!(!ctu.q);
    }

    #[test]
    fn sr_vs_rs_dominance() {
        let mut sr = Sr { s1: true, r: true, q1: false };
        sr.step();
        assert!(sr.q1, "SR must be set-dominant");
        let mut rs = Rs { s: true, r1: true, q1: true };
        rs.step();
        assert!(!rs.q1, "RS must be reset-dominant");
    }

    #[test]
    fn safety_relay_estop_discrepancy_and_edm_interlock() {
        let mut sr = SafetyRelay { discrepancy_s: 0.2, ..Default::default() };
        // Both channels healthy, EDM closed (contactor de-energized), press reset.
        sr.ch1 = true;
        sr.ch2 = true;
        sr.edm = true;
        sr.reset_in = true;
        sr.step(0.01);
        assert!(sr.safe_ok);
        assert!(!sr.fault);

        // Contactor energizes -> EDM NC contact opens (false); normal operation continues.
        sr.reset_in = false;
        sr.edm = false;
        sr.step(0.01);
        assert!(sr.safe_ok);

        // Single-channel fault (CH1 drops, CH2 stuck high) -> immediate fail-safe drop.
        sr.ch1 = false;
        sr.step(0.01);
        assert!(!sr.safe_ok, "must drop SAFE_OK immediately on single channel open");

        // Hold discrepancy beyond 0.2 s -> latches FAULT.
        for _ in 0..25 {
            sr.step(0.01);
        }
        assert!(sr.fault);

        // CH1 recovers without CH2 ever opening -> cannot reset yet (need_both_open).
        sr.ch1 = true;
        sr.edm = true;
        sr.reset_in = true;
        sr.step(0.01);
        assert!(!sr.safe_ok);

        // Both channels open cleanly, then close, but simulate welded contactor (EDM = false).
        sr.reset_in = false;
        sr.ch1 = false;
        sr.ch2 = false;
        sr.step(0.01);
        sr.ch1 = true;
        sr.ch2 = true;
        sr.edm = false;
        sr.reset_in = true;
        sr.step(0.01);
        assert!(!sr.safe_ok);
        assert!(sr.edm_fault);

        // Contactor clears (EDM = true), release reset, press reset again -> SAFE_OK recovers.
        sr.reset_in = false;
        sr.edm = true;
        sr.step(0.01);
        sr.reset_in = true;
        sr.step(0.01);
        assert!(sr.safe_ok);
        assert!(!sr.fault);
        assert!(!sr.edm_fault);
    }

    #[test]
    fn discrete_pid_and_ramp_behavior() {
        let mut pid = DiscretePid {
            sp: 10.0,
            pv: 0.0,
            kp: 2.0,
            ki: 1.0,
            kd: 0.0,
            out_min: 0.0,
            out_max: 25.0,
            ..Default::default()
        };
        pid.step(0.1);
        assert!((pid.out - 21.0).abs() < 1e-9);
        let mut ramp = Ramp { input: 5.0, rate_up: 2.0, rate_down: 4.0, init_val: 0.0, ..Default::default() };
        ramp.step(0.5);
        assert!((ramp.out - 1.0).abs() < 1e-9);
        assert!(!ramp.at_target);
        ramp.step(2.0);
        assert!((ramp.out - 5.0).abs() < 1e-9);
        assert!(ramp.at_target);
    }
}
