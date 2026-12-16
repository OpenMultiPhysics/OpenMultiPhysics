//! A DC motor on a 7 V source spins an actuator-disk propeller (3D lattice, 48³ cells) through a Chrono shaft: at the
//! steady speed the motor torque balances the aerodynamic torque, k·i = Q(ω) with i = (V − k·ω)/R, and the electric
//! power splits into shaft power and copper loss, V·i = Q·ω + R·i² (circuit ↔ Chrono ↔ CFD coupling and its signs).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const V: f64 = 7.0;
const K: f64 = 0.01;
const R: f64 = 0.1;

#[test]
fn motor_drives_rotor_to_torque_balance() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut b = B::new("Motor drives rotor", "");
    let d = b.add(
        "cfd_domain",
        "Air",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    b.set_geom(d, box_asset("Air", [0.0; 3], [0.6, 0.6, 0.6], [0.0; 3]));
    let rot = b.add(
        "cfd_rotor",
        "Prop",
        100.0,
        0.0,
        &[("diameter", n(0.254)), ("pitch", n(0.114)), ("axis", v3(0.0, 0.0, 1.0)), ("rpm_max", n(7000.0))],
    );
    let sh = b.add("shaft", "Rotor", 200.0, 0.0, &[("inertia", n(2e-4))]);
    let v = b.add("el_vsource", "Battery", 0.0, 100.0, &[("dc", n(V))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        100.0,
        100.0,
        &[("preset", ch("Custom")), ("ra", n(R)), ("la", n(1e-4)), ("k", n(K))],
    );
    let am = b.add("el_ammeter", "Current", 200.0, 100.0, &[]);
    b.con(v, "p", am, "p");
    b.con(am, "n", m, "p");
    b.con(m, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    b.con(rot, "shaft", sh, "shaft");
    b.con(rot, "domain", d, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let (w, q, i) = (last(&r, "Rotor", "speed"), last(&r, "Prop", "torque"), last(&r, "Current", "current"));
    assert!(w > 300.0, "the rotor did not spin up: {w} rad/s");
    assert!(rel(K * i, q) < 0.03, "motor torque k·i = {} vs rotor torque {q}", K * i);
    assert!(rel(i, (V - K * w) / R) < 0.03, "current {i} vs (V − k·ω)/R = {}", (V - K * w) / R);
    assert!(rel(V * i, q * w + R * i * i) < 0.03, "V·i = {} vs Q·ω + R·i² = {}", V * i, q * w + R * i * i);
}
