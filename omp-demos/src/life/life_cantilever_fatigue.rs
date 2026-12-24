use crate::prelude::*;

/// Displacement-controlled bending fatigue test of a steel cantilever strip (E6 life monitor).
///
/// The tip of a 150 mm × 20 mm × 4 mm steel strip (E = 210 GPa) is driven sinusoidally by a
/// position-controlled linear actuator, the strip is its tip stiffness k = 3 E I / L³ (a
/// spring-damper), so the spring force is F = k·x and the root bending stress amplitude is
/// σa = F·L·c/I = (3 E c / L²)·x = 5.6·10¹⁰ Pa/m · x. For a tip amplitude of 5 mm: σa = 280 MPa.
pub fn build() -> Project {
    let mut b = B::new(
        "Cantilever bending fatigue - rainflow, S-N and Miner monitor",
        "Displacement-controlled bending fatigue test of a steel strip (150 x 20 x 4 mm, E = 210 GPa). The strip is a lumped stand-in, not an FE beam: its tip stiffness k = 3 E I / L^3 (Spring-Damper 'Cantilever') and the stress scale sigma = F L c / I (Fatigue Monitor 'scale') are computed by hand from the strip dimensions and are not read from a beam model, so they must be recomputed together if the width, thickness, length or modulus change (a flexible FE line part with a beam stress monitor would give the root stress directly, with the beam's own mass and bending modes). A position-controlled Linear Actuator moves the tip of the cantilever +-5 mm at 10 Hz for 2 s (20 cycles); the strip is its tip stiffness k = 3EI/L^3 = 19911 N/m (a Spring-Damper), so the spring force is F = k x. The Fatigue Monitor turns the force into the root bending stress sigma = F L c / I (2.8125e6 Pa/N, i.e. 280 MPa amplitude at 5 mm) and counts the cycles by ASTM E1049 rainflow. S-N curve (Basquin): sigma_a = 900 MPa (2N)^-0.09, no endurance limit, so N = 0.5 (280/900)^(-1/0.09) = 2.154e5 cycles to failure. Checks: the sampled sine has 40 reversals between its first and last extreme = 19.5 full cycles of range 560 MPa plus two half cycles of 280 MPa, so the Palmgren-Miner damage is D = 19.5 / N = 9.05e-5 (D = n / N with n = 19.5 effective cycles, the half cycles at the two ends of the history), the stress amplitude is 280 MPa, and the life is 2 s / D = 6.1 h if the 20-cycle history repeats. Metrics: damage, life [h], cycles counted (20.5), maximum stress range 560 MPa.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 220.0, &[]);
    // inertia of a 0.5 kg cube of 40 mm; the grip with its strip slot and actuator lug is an imported part
    let j = 0.5 * 2.0 * 0.04 * 0.04 / 12.0;
    let tip = b.add(
        "body",
        "Tip",
        440.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.5)),
            ("inertia", v3(j, j, j)),
            ("pos", v3(0.0, 1.0, 0.0)),
        ],
    );
    import_step(&mut b, tip, "fatigue_grip");
    let shaker = b.add(
        "motor_lin",
        "TipActuator",
        260.0,
        320.0,
        &[
            ("mode", ch("Position")),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Sine { amp: 0.005, freq: 10.0, phase: 0.0, offset: 0.0 })),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 1.0, 0.0)),
        ],
    );
    // E I = 210e9 * 0.02 * 0.004^3 / 12 = 22.4 N m^2: k = 3 E I / L^3 = 19911 N/m
    let strip = b.add(
        "tsda",
        "Cantilever",
        260.0,
        120.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.0, 1.0, 0.0)),
            ("pb", v3(-0.5, 1.0, 0.0)),
            ("k", n(19911.111111)),
            ("c", n(0.0)),
            ("l0", n(0.5)),
        ],
    );
    b.con(strip, "A", tip, "frame");
    b.con(strip, "B", gnd, "frame");
    b.con(shaker, "slider", tip, "frame");
    b.con(shaker, "guide", gnd, "frame");
    b.add(
        "ctl_life_fatigue",
        "FatigueMonitor",
        640.0,
        120.0,
        &[
            ("meas", txt("Cantilever | force")),
            ("scale", n(2.8125e6)),
            ("method", ch("Rainflow + S-N (time history)")),
            ("sn_source", ch("Basquin (σf', b)")),
            ("sf", n(900e6)),
            ("b", n(-0.09)),
            ("se", n(0.0)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    // implicit Euler (Newton) satisfies the prescribed position at the end of each step; the linearized default takes
    // the rheonomic term at the start of the step, so its position overshoots by (ω dt)²/2 (0.2 % at 1 ms), and the
    // damage goes with the 11th power of the amplitude (1/0.09)
    s.integrator = Integrator::EulerImplicit;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.gravity = [0.0; 3];
    b.p
}
