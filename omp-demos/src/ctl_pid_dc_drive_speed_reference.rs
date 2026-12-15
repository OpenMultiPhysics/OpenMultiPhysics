#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Outer speed loop on the reference of a DC drive (PID Controller -> DC Drive Controller | ref).
///
/// The drive's own cascaded speed / current PI has no steady-state speed error, so the shaft speed equals its reference (rpm). An outer
/// proportional controller sets that reference from the shaft speed in rad/s, ref [rpm] = K_p·(r - w): K_p = 20 rpm per rad/s,
/// r = 200 rad/s. Steady state: w·60/(2π) = K_p·(r - w), so
///   w = K_p·r/(K_p + 60/(2π)) = 135.4 rad/s (1293 rpm),  reference = 1293 rpm.
/// Applying the reference in rad/s instead of rpm would give K_p·r/(K_p + 1) = 190.5 rad/s.
pub fn build() -> Project {
    let mut b = B::new(
        "DC drive with an outer speed P controller on the drive reference",
        "A 24 V permanent-magnet DC motor behind an H-bridge under the cascaded speed / current PI of the DC Drive Controller (flywheel 1 g·m², current limit 8 A) is given its speed reference [rpm] by a PID Controller that measures the flywheel speed in rad/s (K_p = 20 rpm per rad/s, no integral action, set-point r = 200 rad/s). The drive's inner speed loop has an integrator, so its shaft speed equals its reference in the steady state, and the outer loop closes with the unit conversion 60/(2π) between rad/s and rpm. Analytic check: w·60/(2π) = K_p·(r - w) gives w = K_p·r/(K_p + 60/(2π)) = 135.4 rad/s (1293 rpm); the drive's 'speed reference' channel settles at the same speed, in rad/s.",
    );
    let vdc = b.add("el_vsource", "Vsupply", 60.0, 140.0, &[("dc", n(24.0))]);
    let hb = b.add("el_hbridge", "HBridge", 280.0, 140.0, &[("fsw", n(20e3))]);
    let g = b.add("el_ground", "GND", 60.0, 300.0, &[]);
    let m = b.add("el_dc_motor", "Motor", 480.0, 140.0, &[]);
    let ctl = b.add("el_dc_ctrl", "DriveCtrl", 380.0, 20.0, &[("ref", fc(0.0)), ("j_est", n(1.0e-3)), ("i_max", n(8.0)), ("alpha_s", n(10.0))]);
    let sh = b.add("shaft", "Flywheel", 660.0, 140.0, &[("inertia", n(1e-3))]);
    b.add(
        "ctl_pid",
        "SpeedP",
        60.0,
        20.0,
        &[
            ("meas", txt("Flywheel | speed")),
            ("sp", fc(200.0)),
            ("target", txt("DriveCtrl | ref")),
            ("kp", n(20.0)),
            ("ki", n(0.0)),
            ("u_min", n(-5000.0)),
            ("u_max", n(5000.0)),
        ],
    );
    b.con(vdc, "p", hb, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(hb, "dcn", g, "p");
    b.con(hb, "a", m, "p");
    b.con(hb, "b", m, "n");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", hb, "cmd");
    b.con(m, "shaft", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
