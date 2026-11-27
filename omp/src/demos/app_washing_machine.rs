//! Washing machine spin cycle: direct-drive PMSM spins an unbalanced drum in a tub suspended on
//! springs and dampers.
#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

// Sizing (front loader, 7 kg class):
//  * suspended mass M = tub 20 kg + drum 5 kg + unbalanced laundry 0.5 kg at e = 0.2 m (wet clothes
//    bunched against the drum wall) = 25.5 kg;
//  * two springs at ±45° above and two dampers at ±45° below the tub (in the drum plane): stiffness
//    k = 16.1 kN/m each gives K = k in both x and z, so f_n = √(K/M)/2π = 4.0 Hz (240 rpm); dampers
//    c = 128 N·s/m each → ζ = c/(2·M·ω_n) = 0.10; rest lengths preloaded for the tub weight;
//  * the drum (on a hinge in the tub) is driven directly by a 2.2 kW PMSM under FOC speed control,
//    ramped to 1200 rpm in 8 s;
//  * above resonance the tub moves on a circle of radius X = (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²),
//    r = ω/ω_n: 3.92 mm·25/24.02 = 4.08 mm at 1200 rpm (the mass-eccentricity limit m_u·e/M = 3.92 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Washing machine spin cycle: unbalanced drum on a suspended tub",
        "Appliance dynamics: a direct-drive PMSM (FOC speed control) ramps a front-loader drum with 0.5 kg of unbalanced laundry at 0.2 m to 1200 rpm in 8 s. The 25.5 kg tub hangs on two 45° springs and two 45° dampers (f_n = 4 Hz, ζ = 0.1) and moves in the drum plane without rocking. Look at the tub displacement: it peaks at 18.3 mm while the drum passes 310 rpm (just after the 240 rpm resonance, as the drum speeds up) and settles to a 4.08 mm circle at 1200 rpm: the forced response (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²) = 4.09 mm, just above the mass-eccentricity limit m_u·e/M = 3.92 mm. The motor current peaks at 2.1 A while accelerating through resonance and drops to 0.23 A at constant speed; the cabinet carries 353–540 N through the suspension at full spin (weight 250 N).",
    );
    // electrical row
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 180.0, &[]);
    let inv = b.add("el_inverter3", "Inverter", 210.0, 60.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [8.2, 1200.0], [10.0, 1200.0]] };
    let foc = b.add("el_foc", "SpeedControl", 210.0, 180.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(10.0)), ("j_est", n(0.18)), ("i_max", n(12.0))]);
    let m = b.add("el_pmsm", "Motor", 360.0, 60.0, &[]);
    // shaft row
    let rotor = b.add("shaft", "MotorShaft", 510.0, 60.0, &[("inertia", n(5e-3))]);
    let sb = b.add("shaft_body", "DirectDrive", 660.0, 60.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    // 3D mechanical row
    let cab = b.add("ground", "Cabinet", 510.0, 420.0, &[]);
    let tub = b.add("body", "Tub", 660.0, 300.0, &[("shape", ch("Cylinder")), ("radius", n(0.3)), ("length", n(0.35)), ("cyl_axis", ch("Y")), ("mass", n(20.0))]);
    let drum = b.add("body", "Drum", 810.0, 180.0, &[("shape", ch("Cylinder")), ("radius", n(0.25)), ("length", n(0.3)), ("cyl_axis", ch("Y")), ("mass", n(5.0))]);
    let lump = b.add("body", "Laundry", 960.0, 180.0, &[("shape", ch("Sphere")), ("radius", n(0.05)), ("mass", n(0.5)), ("pos", v3(0.2, 0.0, 0.0))]);
    let weld = b.add("fixed_joint", "LaundryOnDrum", 960.0, 300.0, &[("loc_mode", ch("Relative to A"))]);
    let hinge = b.add("revolute", "DrumBearing", 810.0, 300.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    // the tub translates in the drum plane without rocking: with the springs and dampers pointing at the
    // tub center they give no rocking stiffness, and a free rocking tub would add a spurious third DOF
    // (+5 % orbit amplitude at full spin); real suspensions restrain it with off-center mounts
    let plane = b.add(
        "generic_joint",
        "DrumPlane",
        660.0,
        420.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0)), ("cx", Value::Bool(false)), ("cy", Value::Bool(false)), ("cz", Value::Bool(true)), ("crx", Value::Bool(true)), ("cry", Value::Bool(true)), ("crz", Value::Bool(true))],
    );
    let (k, c, mg) = (16_100.0, 128.0, 25.5 * 9.81);
    let l = 0.25 * std::f64::consts::SQRT_2;
    let l0 = l - mg / (2.0 * std::f64::consts::FRAC_1_SQRT_2) / k;
    let mut susp = vec![];
    for (name, sx, sz, kk, cc, l0) in [("SpringL", -1.0, 1.0, k, 0.0, l0), ("SpringR", 1.0, 1.0, k, 0.0, l0), ("DamperL", -1.0, -1.0, 0.0, c, -1.0), ("DamperR", 1.0, -1.0, 0.0, c, -1.0)] {
        let x = 810.0 + if sx < 0.0 { 0.0 } else { 150.0 } + if sz < 0.0 { 300.0 } else { 0.0 };
        let id = b.add(
            "tsda",
            name,
            x as f32,
            420.0,
            &[("pt_mode", ch("Absolute")), ("pa", v3(0.15 * sx, 0.0, 0.15 * sz)), ("pb", v3(0.4 * sx, 0.0, 0.4 * sz)), ("k", n(kk)), ("c", n(cc)), ("l0", n(l0))],
        );
        susp.push(id);
    }
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", rotor, "shaft");
    b.con(sb, "shaft", rotor, "shaft");
    b.con(sb, "body", drum, "frame");
    b.con(hinge, "A", drum, "frame");
    b.con(hinge, "B", tub, "frame");
    b.con(weld, "A", lump, "frame");
    b.con(weld, "B", drum, "frame");
    b.con(plane, "A", tub, "frame");
    b.con(plane, "B", cab, "frame");
    for id in susp {
        b.con(id, "A", tub, "frame");
        b.con(id, "B", cab, "frame");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    // 0.2 ms: the motor ↔ shaft exchange must resolve the 60 Hz electrical frequency at 1200 rpm
    // (at 0.5 ms the FOC loses the rotor angle above ~1100 rpm)
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}
