#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Closed-loop solenoid plunger position control using the `el_solenoid.sense` signal interface.
///
/// Architecture:
/// - `Solenoid` (`el_solenoid`, N = 400, A_g = 2 cm^2, g(x) = 5.5 mm - x, R = 4 Ohm, m = 0.05 kg,
///   k_spring = 1000 N/m, b = 10 N*s/m, x_rest = 0) exposes its plunger stroke `x` [m] on `sense`.
/// - `Solenoid.sense` feeds `PID.meas` (`ctl_pid_gs`), compared against `Setpoint` (`ctl_gain`, bias = 2.0 mm).
/// - `PID.out` drives `DriveAct` (`ctl_actuator`, target = `"Supply | dc"`), commanding coil voltage `Supply`
///   within [0, 24] V.
///
/// Analytic check at steady state (x* = 2.0 mm, gap g = 3.5 mm):
/// - Return spring force: F_spring = k_spring * x* = 1000 * 0.002 = 2.00 N.
/// - Linear air-gap equilibrium current: I_eq = sqrt(2 * F_spring * g^2 / (mu_0 * N^2 * A_g)) ~ 1.104 A
///   (slightly higher with M19 core reluctance, ~1.11 A), coil voltage V_eq = R * I_eq ~ 4.45 V.
pub fn build() -> Project {
    let mut b = B::new(
        "Closed-loop solenoid position regulation via sense control signal",
        "Proportional-integral-derivative regulation of a nonlinear solenoid plunger stroke using its \
`sense` control-signal interface: `Solenoid.sense` (plunger position x [m]) wires directly into a \
gain-scheduled PID block (`PID`, K_p = 8000 V/m, K_i = 150000 V/(m·s), K_d = 40 V·s/m) against a \
2.0 mm target (`Setpoint`), whose output commands the coil voltage source `Supply` (0..24 V) through \
`DriveAct`.\n\n\
Analytic check: at x* = 2.0 mm (working gap g = 5.5 − 2.0 = 3.5 mm), the electromagnetic pull balances \
the 1000 N/m return spring (F_em = 2.00 N), requiring I ≈ 1.11 A and coil voltage V ≈ 4.45 V.",
    );

    b.note(40.0, -40.0, "Closed-loop solenoid stroke control: Solenoid.sense -> PID -> DriveAct -> Supply | dc");

    let sup = b.add("el_vsource", "Supply", 60.0, 240.0, &[("dc", n(0.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 380.0, &[]);
    let sol = b.add(
        "el_solenoid",
        "Solenoid",
        300.0,
        240.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("M19 Silicon Steel")),
            ("n_turns", n(400.0)),
            ("a_c", n(2.0e-4)),
            ("l_c", n(0.10)),
            ("k_stack", n(0.95)),
            ("a_g", n(2.0e-4)),
            ("g0", n(5.5e-3)),
            ("g_min", n(5.0e-5)),
            ("gap_sign", n(-1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(1.0e-3)),
            ("r", n(4.0)),
            ("mass", n(0.05)),
            ("k_spring", n(1000.0)),
            ("x_rest", n(0.0)),
            ("b", n(10.0)),
            ("x_min", n(-1.0e-3)),
            ("x_max", n(5.0e-3)),
            ("x0", n(0.0)),
            ("w0", n(0.0)),
        ],
    );
    let sp = b.add("ctl_gain", "Setpoint", 60.0, 60.0, &[("gain", n(0.0)), ("bias", n(2.0e-3))]);
    let pid = b.add(
        "ctl_pid_gs",
        "PID",
        280.0,
        80.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("8000, 8000")),
            ("ki_pts", txt("150000, 150000")),
            ("kd_pts", txt("40, 40")),
            ("kd_tau", n(1.0e-3)),
            ("u_min", n(0.0)),
            ("u_max", n(24.0)),
        ],
    );
    let act = b.add(
        "ctl_actuator",
        "DriveAct",
        520.0,
        80.0,
        &[("target", txt("Supply | dc")), ("u_min", n(0.0)), ("u_max", n(24.0))],
    );

    b.con(sup, "p", sol, "p");
    b.con(sol, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(sp, "out", pid, "sp");
    b.con(sol, "sense", pid, "meas");
    b.con(pid, "out", act, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.20;
    s.dt = 1.0e-4;
    s.out_dt = 5.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
