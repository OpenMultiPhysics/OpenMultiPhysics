#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// A damped oscillator driven by a sinusoidal force, run with explicit Euler II until the response is periodic.
pub fn build() -> Project {
    let mut b = B::new(
        "Driven oscillator - steady-state amplitude with automatic stop",
        "A 1 kg point mass on a spring (k = 400 N/m, c = 4 N s/m, ground at one end) is driven by F = 10 N sin(2 pi 2 t) and integrated with the explicit Euler II rule (dt = 0.1 ms, no gravity). The run stops by itself when the response repeats from one drive period (0.5 s) to the next within 0.1 % over 3 cycles ('Stop when periodic'), although t_end is 30 s. Check: after the transient (decay rate c / 2m = 2 1/s) the steady-state amplitude is X = F0 / sqrt((k - m w^2)^2 + (c w)^2) with w = 4 pi: X = 10 / sqrt(242.1^2 + 50.3^2) = 0.04044 m, and the phase lag is atan2(c w, k - m w^2) = 11.7 deg. Run: the stop comes at t = 4.5 s, amplitude 0.04045 m (max - min over the last period, divided by 2). Explicit Euler is stable here because w dt = 1.3e-3 is small; the model check notes the rule for spring systems.",
    );
    let m = b.add("body", "Mass", 420.0, 120.0, &[("mass_mode", ch("Point mass")), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let sp = b.add("tsda", "Spring", 260.0, 160.0, &[("pa", v3(-1.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(400.0)), ("c", n(4.0)), ("l0", n(1.0))]);
    b.con(sp, "B", m, "frame");
    let drive = b.add(
        "force",
        "Drive",
        600.0,
        160.0,
        &[("type", ch("Force")), ("dir", v3(10.0, 0.0, 0.0)), ("point", v3(0.0, 0.0, 0.0)), ("fn", f(FnSpec::Sine { amp: 1.0, freq: 2.0, phase: 0.0, offset: 0.0 }))],
    );
    b.con(drive, "to", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 30.0;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    s.gravity = [0.0; 3];
    s.integrator = Integrator::EulerExplicitII;
    s.auto_stop_periodic = true;
    s.periodic_period = 0.5;
    s.periodic_tol = 1e-3;
    s.periodic_min_cycles = 3;
    b.p
}
