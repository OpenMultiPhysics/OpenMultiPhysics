//! Yaw reaction of a propeller on its mount (3D lattice, actuator disk at a prescribed 3000 rpm, no shaft): the drive
//! is taken to sit on the mount, so the body takes the aerodynamic torque Q about the axis and spins up the other way,
//! I_zz·dω_z/dt = −Q (a frame on a yaw bearing, no gravity). Before the housing / mount reaction the spin moment was
//! dropped and the frame did not turn. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const I: f64 = 0.01;

#[test]
fn rotor_torque_yaws_its_mount() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut b = B::new("Rotor yaw reaction", "");
    let g = b.add("ground", "Ground", 0.0, 0.0, &[]);
    let fr = b.add(
        "body",
        "Frame",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(0.5)), ("inertia", v3(I, I, I))],
    );
    b.set_geom(fr, box_asset("Frame", [0.0; 3], [0.06, 0.06, 0.02], [0.0; 3]));
    let j = b.add("revolute", "Yaw bearing", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(j, "A", fr, "frame");
    b.con(j, "B", g, "frame");
    let d = b.add(
        "cfd_domain",
        "Air",
        0.0,
        100.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    b.set_geom(d, box_asset("Air", [0.0; 3], [0.6, 0.6, 0.6], [0.0; 3]));
    let r = b.add(
        "cfd_rotor",
        "Prop",
        100.0,
        100.0,
        &[
            ("diameter", n(0.254)),
            ("pitch", n(0.114)),
            ("pos", v3(0.0, 0.0, 0.03)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
            ("rpm_max", n(3000.0)),
        ],
    );
    b.con(r, "mount", fr, "frame");
    b.con(r, "domain", d, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.1;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let q = channel(&r, "Prop", "torque");
    let w = last(&r, "Frame", "angular velocity z");
    assert!(*q.last().unwrap() > 1e-3, "no rotor torque: {} N·m", q.last().unwrap());
    // the torque of every step acts on the frame during the next one
    let expect = -q[1..].iter().sum::<f64>() * p.study.dt / I;
    assert!(rel(w, expect) < 0.05, "frame yaw rate {w} rad/s vs −∫Q dt / I_zz = {expect} rad/s");
}
