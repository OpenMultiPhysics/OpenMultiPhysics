#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// DC drive reversing a flywheel: four-quadrant H-bridge operation with regenerative braking.
pub fn build() -> Project {
    let mut b = B::new(
        "DC drive reversing with regenerative braking",
        "Drive control study: a 24 V permanent-magnet DC motor behind an H-bridge under cascaded speed / current PI control drives a Chrono flywheel (1 g·m² shaft). The speed reference ramps to +3000 rpm in 1 s, reverses to −3000 rpm in 2 s and returns to 0 (ramps of 314 rad/s²: ≈ 0.31 N·m, 5.2 A with k = 0.06 N·m/A). While the drive decelerates, the motor works as a generator: the armature current reverses and, as long as the recovered power k·i·ω exceeds the copper loss i²·R_a (above ≈ 45 rad/s here), the ammeter in the supply line shows negative current and power — energy returned to the source (the supply energy channel decreases). The speed loop tracks the ramps within the 8 A current limit. Ammeter channels: current, RMS / mean, power and energy.",
    );
    let vdc = b.add("el_vsource", "Vsupply", 60.0, 120.0, &[("dc", n(24.0))]);
    let am = b.add("el_ammeter", "SupplyMeter", 160.0, 40.0, &[]);
    let hb = b.add("el_hbridge", "HBridge", 280.0, 120.0, &[("fsw", n(20e3))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_dc_motor", "Motor", 460.0, 120.0, &[]);
    let speed = FnSpec::Table { pts: vec![[0.0, 0.0], [0.05, 0.0], [1.05, 3000.0], [1.4, 3000.0], [3.4, -3000.0], [3.8, -3000.0], [4.8, 0.0], [5.0, 0.0]] };
    let ctl = b.add("el_dc_ctrl", "DriveCtrl", 360.0, 20.0, &[("ref", f(speed)), ("j_est", n(1.0e-3)), ("i_max", n(8.0)), ("alpha_s", n(10.0))]);
    let sh = b.add("shaft", "Flywheel", 620.0, 120.0, &[("inertia", n(1e-3))]);
    b.con(vdc, "p", am, "p");
    b.con(am, "n", hb, "dcp");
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
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
