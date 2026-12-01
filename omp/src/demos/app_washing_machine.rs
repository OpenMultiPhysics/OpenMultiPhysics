//! Washing machine spin cycle: direct-drive PMSM spins an unbalanced drum in a tub suspended on
//! springs and dampers.
#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

// Sizing (front loader, 7 kg load, 1200 rpm spin; the whole machine weighs about 65 kg with its cabinet,
// the suspended assembly is the part modelled here):
//  * suspended mass M = tub with concrete counterweights 28 kg + drum 8 kg (stainless, Ø 0.5 m) + 5.5 kg of
//    wet laundry spread evenly on the drum wall + a 1.5 kg bunch of laundry (about 1.5 L, r = 0.07 m)
//    stuck at e = 0.18 m from the axis = 43 kg; the unbalance m_u·e = 0.27 kg·m is what the machine's
//    balance detection still allows at spin speed;
//  * drum + evenly spread laundry: J = 8·0.25² + 5.5·0.21² = 0.74 kg·m² about the axle (a ring-like drum,
//    not a solid cylinder), plus the bunch (0.05) and the rotor (0.005): J_total = 0.80 kg·m²;
//  * two springs at ±45° above and two dampers at ±45° below the tub (in the drum plane): the spring
//    stiffness k = 14.4 kN/m each plus the tension stiffness T/L = 0.84 kN/m (T = M·g/√2 = 298 N,
//    L = 0.354 m) give K = 15.2 kN/m in both x and z, so f_n = √(K/M)/2π = 3.0 Hz (180 rpm, typical
//    2.5–3.5 Hz for a front loader); dampers c = 195 N·s/m each → ζ = c/(2·M·ω_n) = 0.12 (friction
//    dampers 0.1–0.2); rest lengths preloaded for the tub weight;
//  * the drum (on a hinge in the tub) is driven directly by a 2.2 kW PMSM (generic interior-magnet
//    data, oversized for the ≈ 1 kW this duty needs) under FOC speed control, ramped to 1200 rpm in 12 s
//    (a real cycle takes 30–60 s; the shorter ramp keeps the run short): J·α = 0.80·10.5 = 8.4 N·m,
//    peak mechanical power ≈ 1.05 kW;
//  * above resonance the tub moves on a circle of radius X = (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²),
//    r = ω/ω_n: 6.28 mm·44.5/43.6 = 6.42 mm at 1200 rpm (the mass-eccentricity limit m_u·e/M = 6.28 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Washing machine spin cycle: unbalanced drum on a suspended tub",
        "Appliance dynamics: a direct-drive PMSM (FOC speed control) ramps a front-loader drum (Ø 0.5 m) holding 7 kg of wet laundry, 1.5 kg of it bunched against the wall at 0.18 m (unbalance 0.27 kg·m), to 1200 rpm in 12 s. The 43 kg suspended assembly (tub with counterweights 28 kg, drum 8 kg, laundry 7 kg; 65 kg machine with its cabinet) hangs on two 45° springs and two 45° dampers (f_n = 3.0 Hz = 180 rpm, ζ = 0.12) and moves in the drum plane without rocking. Look at the tub displacement: it swells to a maximum of about 25 mm at about 2.5 s, just after the drum passes the 180 rpm resonance (the response lags the crossing) (the 1.5 kg bunch is about what a balance-detecting machine still lets through) and settles to a 6.42 mm circle at 1200 rpm: the forced response (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²) = 6.4 mm, just above the mass-eccentricity limit m_u·e/M = 6.28 mm. The motor needs about 11 N·m (J·α = 8.4 N·m plus the 2.6 N·m gravity torque of the bunch, i_q ≈ 4.5 A) during the ramp and about ±2.6 N·m (±1.1 A) at constant speed while the bunch is lifted and lowered; the cabinet carries the 422 N weight of the suspended parts plus ≈ 190 N amplitude of dynamic force at full spin. (The peak values are predictions that the first run has to confirm; the 1200 rpm orbit is checked by the test.)",
    );
    // electrical row
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 180.0, &[]);
    let inv = b.add("el_inverter3", "Inverter", 210.0, 60.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [12.2, 1200.0], [15.5, 1200.0]] };
    let foc = b.add("el_foc", "SpeedControl", 210.0, 180.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(10.0)), ("j_est", n(0.8)), ("i_max", n(12.0))]);
    let m = b.add("el_pmsm", "Motor", 360.0, 60.0, &[]);
    // shaft row
    let rotor = b.add("shaft", "MotorShaft", 510.0, 60.0, &[("inertia", n(5e-3))]);
    let sb = b.add("shaft_body", "DirectDrive", 660.0, 60.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    // 3D mechanical row
    let cab = b.add("ground", "Cabinet", 510.0, 420.0, &[]);
    let tub = b.add("body", "Tub", 660.0, 300.0, &[("shape", ch("Cylinder")), ("radius", n(0.3)), ("length", n(0.35)), ("cyl_axis", ch("Y")), ("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(28.0))]);
    // drum body = 8 kg drum + 5.5 kg of evenly spread laundry; inertia of a ring-like drum (see the sizing above)
    let drum = b.add("body", "Drum", 810.0, 180.0, &[("shape", ch("Cylinder")), ("radius", n(0.25)), ("length", n(0.3)), ("cyl_axis", ch("Y")), ("mass_mode", ch("Given mass and inertia")), ("mass", n(13.5)), ("inertia", v3(0.35, 0.74, 0.35))]);
    let lump = b.add("body", "Laundry", 960.0, 180.0, &[("shape", ch("Sphere")), ("radius", n(0.07)), ("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.5)), ("pos", v3(0.18, 0.0, 0.0))]);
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
    let (k, c, mg) = (14_400.0, 195.0, 43.0 * 9.81);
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
    s.t_end = 15.5;
    // 0.2 ms: the motor ↔ shaft exchange must resolve the 60 Hz electrical frequency at 1200 rpm
    // (at 0.5 ms the FOC loses the rotor angle above ~1100 rpm)
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}
