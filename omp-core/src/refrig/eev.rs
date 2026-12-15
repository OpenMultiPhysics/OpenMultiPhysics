//! Electronic expansion valve (EEV): a stepper motor positions the needle, the position sets the flow area.
//!
//! * Flow: ṁ = C_d·A(x)·√(2·ρ_in·Δp) with C_d·A(x) = C_d·A_max · f(x) [m²] (the orifice relation of the
//!   other valves of the loop), x ∈ [0, 1] the stroke fraction (position / steps).
//! * Characteristic f(x): linear `f = x`, or modified equal percentage `f = (R^x − 1)/(R − 1)` with the
//!   rangeability R (f(0) = 0, f(1) = 1, slope growing with x so the flow changes by a constant percentage
//!   per step at large openings).
//! * Stepper: the position moves at most `rate` steps per second toward the command and is held on whole
//!   steps (the flow area follows the quantized position).
//!
//! The superheat control law is that of the thermostatic valve of the dynamic loop (PI on the measured
//! superheat, error = SH − setpoint); the EEV adds the setpoint as a function of time, the stroke and the
//! stepper limits. A control block may command the stroke fraction directly.

use crate::model::FnSpec;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Charact {
    Linear,
    /// modified equal percentage with the rangeability R > 1
    EqualPct(f64),
}

#[derive(Clone, Debug)]
pub struct Eev {
    /// C_d·A fully open [m²]
    pub cda_max: f64,
    /// stroke from closed to fully open [steps]
    pub steps: f64,
    /// largest stepper speed [steps/s]
    pub rate: f64,
    pub charact: Charact,
    /// smallest stroke fraction the controller holds while the compressor runs
    pub pos_min: f64,
    /// superheat setpoint over time [K]
    pub sh_set: FnSpec,
}

impl Eev {
    /// Flow-area fraction f(x) of the stroke fraction `x`.
    pub fn frac(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self.charact {
            Charact::Linear => x,
            Charact::EqualPct(r) => (r.powf(x) - 1.0) / (r - 1.0),
        }
    }

    /// Stroke fraction at which the flow-area fraction is `f` (inverse of [`Self::frac`]).
    pub fn stroke(&self, f: f64) -> f64 {
        let f = f.clamp(0.0, 1.0);
        match self.charact {
            Charact::Linear => f,
            Charact::EqualPct(r) => (1.0 + f * (r - 1.0)).ln() / r.ln(),
        }
    }

    /// Flow coefficient C_d·A [m²] at the stroke fraction `x`.
    pub fn area(&self, x: f64) -> f64 {
        self.cda_max * self.frac(x)
    }

    /// Stroke fraction held on whole steps.
    pub fn quantize(&self, x: f64) -> f64 {
        if self.steps >= 1.0 {
            ((x.clamp(0.0, 1.0)) * self.steps).round() / self.steps
        } else {
            x.clamp(0.0, 1.0)
        }
    }

    /// Continuous position after `h` seconds of the motor driving toward `target` (stroke fractions).
    pub fn advance(&self, x: f64, target: f64, h: f64) -> f64 {
        let step = (self.rate / self.steps.max(1.0) * h).max(0.0);
        (x + (target - x).clamp(-step, step)).clamp(0.0, 1.0)
    }

    /// Stroke fraction that gives the flow coefficient `cda` [m²], or None if the valve cannot pass it.
    pub fn position_for(&self, cda: f64) -> Option<f64> {
        (cda <= self.cda_max * (1.0 + 1e-9)).then(|| self.stroke(cda / self.cda_max))
    }
}
