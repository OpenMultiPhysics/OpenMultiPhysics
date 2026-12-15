#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Undamped 1-DOF harmonic oscillator integrated with Chrono's explicit 2nd-order symplectic
/// Leapfrog timestepper (`Integrator::Leapfrog`).
///
/// Parameters: point mass $m = 1.0\text{ kg}$ at $x_0 = 0.1\text{ m}$ ($g = 0$), linear spring
/// $k = 100\text{ N/m}$, $c = 0$, $l_0 = 0$ anchored at the origin, $\Delta t = 10^{-3}\text{ s}$,
/// $t_{\text{end}} = 2.0\text{ s}$ ($> 3$ full cycles).
///
/// Analytic reference:
/// - Natural angular frequency: $\omega_0 = \sqrt{k/m} = 10.0\text{ rad/s}$
/// - Period: $T = 2\pi\sqrt{m/k} = 0.628319\text{ s}$
/// - Conserved mechanical energy: $E_0 = \frac{1}{2} k x_0^2 = 0.500\text{ J}$
/// - Symplectic bounded energy oscillation $\sim (\omega_0 \Delta t)^2 / 4 \approx 2.5\times 10^{-5}$
///   with zero secular amplitude drift (contrast with `Euler explicit II`, which amplifies energy
///   exponentially, or compare against `Euler semi-implicit` in Run Setup).
pub fn build() -> Project {
    let mut b = B::new(
        "Leapfrog explicit oscillator - symplectic energy conservation",
        "An undamped 1-DOF mass-spring oscillator (m = 1.0 kg point mass released from rest at x0 = 0.1 m, \
k = 100 N/m, c = 0, l0 = 0, zero gravity) integrated with Chrono's explicit 2nd-order symplectic Leapfrog \
timestepper (dt = 1 ms, t_end = 2.0 s, > 3 full cycles). Analytic checks: angular frequency \
omega_0 = sqrt(k/m) = 10.0 rad/s, period T = 2*pi*sqrt(m/k) = 0.628319 s, and conserved total mechanical \
energy E0 = 0.5*k*x0^2 = 0.500 J with zero secular amplitude drift (theoretical symplectic energy bound \
~ (omega_0*dt)^2/4 = 2.5e-5). Read Mass | position x and Energy | total mechanical energy; switch Run Setup \
-> Integrator to Euler semi-implicit or Euler explicit II to compare symplectic preservation against \
non-symplectic energy growth.",
    );

    let gnd = b.add("ground", "Ground", 120.0, 200.0, &[]);
    let sp = b.add(
        "tsda",
        "Spring",
        300.0,
        200.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.1, 0.0, 0.0)),
            ("k", n(100.0)),
            ("c", n(0.0)),
            ("l0", n(0.0)),
        ],
    );
    let mass = b.add(
        "body",
        "Mass",
        480.0,
        200.0,
        &[
            ("mass_mode", ch("Point mass")),
            ("mass", n(1.0)),
            ("pos", v3(0.1, 0.0, 0.0)),
        ],
    );
    b.add("energy_probe", "Energy", 480.0, 340.0, &[]);

    b.con(gnd, "frame", sp, "A");
    b.con(sp, "B", mass, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Leapfrog;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
