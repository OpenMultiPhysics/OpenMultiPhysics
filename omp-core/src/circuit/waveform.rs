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
    pub const NAMES: &'static [&'static str] =
        &["Triangle (centre aligned)", "Sawtooth (trailing edge)", "Sawtooth (leading edge)"];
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
        if duty <= 1e-12 {
            return false;
        }
        if duty >= 1.0 - 1e-12 {
            return true;
        }
        let c = self.value(t, f, phase);
        match self {
            Carrier::Triangle => duty > c,
            Carrier::SawUp => duty > c,
            Carrier::SawDown => duty > c,
        }
    }
}

/// First instant in (t0, t1] at which the carrier-PWM command changes (a comparator edge or the jump of a
/// sawtooth carrier), for a duty ratio function of time. The command is evaluated on the linear segments
/// of the carrier and the crossing is bisected, so any slowly varying duty or phase function works.
/// The returned instant is the first one at which the new command value holds.
pub fn pwm_next_edge(
    carrier: Carrier,
    fsw: f64,
    phase: f64,
    duty: &dyn Fn(f64) -> f64,
    t0: f64,
    t1: f64,
) -> Option<f64> {
    if fsw <= 0.0 || t1 <= t0 {
        return None;
    }
    let per = 1.0 / fsw;
    let tiny = 1e-9 * per;
    let cmd = |t: f64| carrier.command(duty(t).clamp(0.0, 1.0), t, fsw, phase);
    let seg = match carrier {
        Carrier::Triangle => 0.5,
        _ => 1.0,
    };
    let cur = cmd(t0 + tiny);
    let mut k = ((t0 * fsw + phase) / seg).floor();
    for _ in 0..4096 {
        let seg_start = (k * seg - phase) / fsw;
        let seg_end = ((k + 1.0) * seg - phase) / fsw;
        if seg_start >= t1 {
            return None;
        }
        if seg_start > t0 + tiny {
            // jump of the carrier between two segments (sawtooth wrap)
            if cmd(seg_start + tiny) != cur {
                return Some(seg_start);
            }
        }
        let lo0 = seg_start.max(t0) + tiny;
        let tb = seg_end.min(t1);
        let hi0 = tb - tiny;
        if hi0 > lo0 {
            let c_end = cmd(hi0);
            if c_end != cur {
                let (mut lo, mut hi) = (lo0, hi0);
                for _ in 0..90 {
                    let mid = 0.5 * (lo + hi);
                    if cmd(mid) == cur {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                    if hi - lo <= 4e-16 * hi.abs().max(per) {
                        break;
                    }
                }
                return Some(hi.min(t1));
            }
        }
        if tb >= t1 {
            return None;
        }
        k += 1.0;
    }
    None
}

/// Earliest breakpoint (kink or jump) of a time function in (t0, t1].
pub fn fn_next_break(f: &FnSpec, t0: f64, t1: f64) -> Option<f64> {
    let tol = 1e-13 + 1e-12 * t0.abs();
    let mut best: Option<f64> = None;
    let mut take = |c: f64| {
        if c > t0 + tol && c <= t1 && best.is_none_or(|b| c < b) {
            best = Some(c);
        }
    };
    match f {
        FnSpec::Pulse { t_on, t_off, .. } => {
            take(*t_on);
            take(*t_off);
        }
        FnSpec::Step { t0: a, t1: b, .. } => {
            take(*a);
            take(*b);
        }
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
            for p in pts {
                take(p[0]);
            }
        }
        _ => {}
    }
    best
}

#[derive(Clone, Debug, PartialEq)]
pub enum Waveform {
    Dc(f64),
    Sine {
        amp: f64,
        freq: f64,
        phase_deg: f64,
        offset: f64,
        delay: f64,
        damping: f64,
    },
    /// SPICE style pulse: `v1` → `v2` after `delay`, rise, width at `v2`, fall, repeating with `period` (0: single pulse)
    Pulse {
        v1: f64,
        v2: f64,
        delay: f64,
        rise: f64,
        fall: f64,
        width: f64,
        period: f64,
    },
    /// Carrier PWM between `lo` and `hi` with duty ratio `duty(t)` (0..1)
    Pwm {
        lo: f64,
        hi: f64,
        fsw: f64,
        duty: FnSpec,
        carrier: Carrier,
        phase: f64,
    },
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
                    offset
                        + amp
                            * (-damping * td).exp()
                            * (2.0 * std::f64::consts::PI * freq * td + phase_deg.to_radians()).sin()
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

    /// Whether the waveform has jumps (edges) that the time stepping has to land on.
    pub fn has_edges(&self) -> bool {
        match self {
            Waveform::Pulse { .. } | Waveform::Pwm { .. } => true,
            Waveform::Func(f) => matches!(f, FnSpec::Pulse { .. }),
            _ => false,
        }
    }

    /// Earliest instant in (t0, t1] at which the waveform has a kink or a jump (edges of pulses and PWM,
    /// the start of a delayed sine, points of tables): time steps end there so that they never straddle one.
    pub fn next_break(&self, t0: f64, t1: f64) -> Option<f64> {
        let tol = 1e-13 + 1e-12 * t0.abs();
        match self {
            Waveform::Dc(_) => None,
            Waveform::Sine { delay, .. } => (*delay > t0 + tol && *delay <= t1).then_some(*delay),
            Waveform::Pulse { delay, rise, fall, width, period, .. } => {
                let (tr, tf) = (rise.max(0.0), fall.max(0.0));
                let offs = [0.0, tr, tr + width, tr + width + tf];
                let k0 = if *period > 0.0 { ((t0 - delay) / period).floor().max(0.0) } else { 0.0 };
                let kmax = if *period > 0.0 { k0 + 1.0 } else { 0.0 };
                let mut best: Option<f64> = None;
                let mut k = k0;
                while k <= kmax {
                    for o in offs {
                        let c = delay + k * period.max(0.0) + o;
                        if c > t0 + tol && c <= t1 && best.is_none_or(|b| c < b) {
                            best = Some(c);
                        }
                    }
                    k += 1.0;
                }
                best
            }
            Waveform::Pwm { fsw, duty, carrier, phase, .. } => {
                let e = pwm_next_edge(*carrier, *fsw, *phase, &|t| duty.eval(t), t0, t1);
                let d = fn_next_break(duty, t0, t1);
                match (e, d) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
            }
            Waveform::Func(f) => fn_next_break(f, t0, t1),
        }
    }

    /// Local step cap [s] while stepping inside an active rise or fall ramp of a one-shot pulse
    /// (`period <= 0`). Outside the active ramp windows (before `delay`, on the flat plateau, and
    /// after `delay + rise + width + fall`), returns `None` so one-shot pulse edges do not cap the
    /// time step globally. [`Self::next_break`] lands steps on each ramp boundary.
    pub fn local_step_hint(&self, t0: f64) -> Option<f64> {
        match self {
            Waveform::Pulse { delay, rise, fall, width, period, .. } if *period <= 0.0 => {
                let tr = rise.max(0.0);
                let tf = fall.max(0.0);
                let base_tol = 1e-13 + 1e-12 * t0.abs();
                let t_rise_end = *delay + tr;
                if tr > 0.0 {
                    let tol = base_tol.min(0.1 * tr);
                    if t0 >= *delay - tol && t0 < t_rise_end - tol {
                        return Some(0.25 * tr);
                    }
                }
                let t_fall_start = t_rise_end + width.max(0.0);
                let t_fall_end = t_fall_start + tf;
                if tf > 0.0 {
                    let tol = base_tol.min(0.1 * tf);
                    if t0 >= t_fall_start - tol && t0 < t_fall_end - tol {
                        return Some(0.25 * tf);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Characteristic frequency of the waveform (Hz) for time step selection, 0 if none.
    ///
    /// Periodic pulses (`period > 0`) include their rise/fall edge rates. One-shot pulses
    /// (`period <= 0`) return `0.0` so a brief startup pulse does not permanently cap the step size
    /// across the whole simulation; their active ramps are refined locally via
    /// [`Self::local_step_hint`] together with [`Self::next_break`].
    pub fn freq_hint(&self) -> f64 {
        match self {
            Waveform::Sine { freq, .. } => *freq,
            Waveform::Pulse { period, rise, fall, width, .. } => {
                if *period <= 0.0 {
                    return 0.0;
                }
                let mut f: f64 = 1.0 / period;
                // resolve the edges of a repeating pulse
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
