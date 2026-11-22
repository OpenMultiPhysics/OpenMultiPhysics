//! Source waveforms: DC, sine, pulse, PWM (carrier comparison with a duty function) and
//! arbitrary time functions ([`FnSpec`]).

use crate::model::FnSpec;

/// Carrier of a PWM modulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carrier {
    /// symmetric triangle: pulses centred on the start of the period (centre-aligned PWM)
    Triangle,
    /// trailing-edge sawtooth: pulse starts at the beginning of the period
    SawUp,
    /// leading-edge sawtooth: pulse ends at the end of the period
    SawDown,
}

impl Carrier {
    pub const NAMES: &'static [&'static str] = &["Triangle (centre aligned)", "Sawtooth (trailing edge)", "Sawtooth (leading edge)"];
    pub fn from_name(s: &str) -> Carrier {
        match s {
            "Sawtooth (trailing edge)" => Carrier::SawUp,
            "Sawtooth (leading edge)" => Carrier::SawDown,
            _ => Carrier::Triangle,
        }
    }
    /// Carrier value in [0, 1] at time `t` for switching frequency `f` and phase shift (fraction of a period).
    pub fn value(self, t: f64, f: f64, phase: f64) -> f64 {
        let x = t * f + phase;
        let tau = x - x.floor();
        match self {
            Carrier::Triangle => 1.0 - (2.0 * tau - 1.0).abs(),
            Carrier::SawUp => tau,
            Carrier::SawDown => 1.0 - tau,
        }
    }
    /// Command (switch on) for a duty ratio in [0, 1].
    pub fn command(self, duty: f64, t: f64, f: f64, phase: f64) -> bool {
        let c = self.value(t, f, phase);
        match self {
            Carrier::Triangle => duty > c,
            Carrier::SawUp => duty > c,
            Carrier::SawDown => duty > c,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Waveform {
    Dc(f64),
    Sine { amp: f64, freq: f64, phase_deg: f64, offset: f64, delay: f64, damping: f64 },
    /// SPICE style pulse: `v1` → `v2` after `delay`, rise, width at `v2`, fall, repeating with `period` (0: single pulse)
    Pulse { v1: f64, v2: f64, delay: f64, rise: f64, fall: f64, width: f64, period: f64 },
    /// Carrier PWM between `lo` and `hi` with duty ratio `duty(t)` (0..1)
    Pwm { lo: f64, hi: f64, fsw: f64, duty: FnSpec, carrier: Carrier, phase: f64 },
    /// any time function
    Func(FnSpec),
}

impl Waveform {
    pub fn eval(&self, t: f64) -> f64 {
        match self {
            Waveform::Dc(v) => *v,
            Waveform::Sine { amp, freq, phase_deg, offset, delay, damping } => {
                if t < *delay {
                    offset + amp * phase_deg.to_radians().sin()
                } else {
                    let td = t - delay;
                    offset + amp * (-damping * td).exp() * (2.0 * std::f64::consts::PI * freq * td + phase_deg.to_radians()).sin()
                }
            }
            Waveform::Pulse { v1, v2, delay, rise, fall, width, period } => {
                if t < *delay {
                    return *v1;
                }
                let mut tt = t - delay;
                if *period > 0.0 {
                    tt -= (tt / period).floor() * period;
                }
                let (tr, tf) = (rise.max(0.0), fall.max(0.0));
                if tt < tr {
                    v1 + (v2 - v1) * tt / tr
                } else if tt < tr + width {
                    *v2
                } else if tt < tr + width + tf {
                    v2 + (v1 - v2) * (tt - tr - width) / tf
                } else {
                    *v1
                }
            }
            Waveform::Pwm { lo, hi, fsw, duty, carrier, phase } => {
                if carrier.command(duty.eval(t).clamp(0.0, 1.0), t, *fsw, *phase) { *hi } else { *lo }
            }
            Waveform::Func(f) => f.eval(t),
        }
    }

    /// Value used in DC analyses: the DC / offset / average level.
    pub fn dc_value(&self) -> f64 {
        match self {
            Waveform::Dc(v) => *v,
            Waveform::Sine { offset, .. } => *offset,
            Waveform::Pulse { v1, .. } => *v1,
            Waveform::Pwm { lo, hi, duty, .. } => lo + (hi - lo) * duty.eval(0.0).clamp(0.0, 1.0),
            Waveform::Func(f) => f.eval(0.0),
        }
    }

    /// Characteristic frequency of the waveform (Hz) for time step selection, 0 if none.
    pub fn freq_hint(&self) -> f64 {
        match self {
            Waveform::Sine { freq, .. } => *freq,
            Waveform::Pulse { period, rise, fall, width, .. } => {
                let mut f: f64 = if *period > 0.0 { 1.0 / period } else { 0.0 };
                // resolve the edges
                let edge = [*rise, *fall].into_iter().filter(|x| *x > 0.0).fold(f64::INFINITY, f64::min);
                if edge.is_finite() {
                    f = f.max(0.1 / edge);
                }
                let _ = width;
                f
            }
            Waveform::Pwm { fsw, .. } => *fsw,
            _ => 0.0,
        }
    }
}
