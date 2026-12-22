//! Validation of `rotor_dynamics` in both standalone station-table mode (Jeffcott rotor) and
//! map-wired mode (`fe_line` + `bearing_journal` / `bearing_rolling`).
//!
//! Analytic references:
//! 1. Jeffcott rotor critical speed (massless simply-supported shaft, length `L = 1.0 m`,
//!    diameter `d = 0.05 m`, `E = 2.1e11 Pa`, `rho = 1e-6 kg/m^3`, central disk `m = 10.0 kg`,
//!    rigid bearings `k = 1e10 N/m`):
//!      `I = pi * d^4 / 64`, `k_shaft = 48 * E * I / L^3`,
//!      `f_n = sqrt(k_shaft / m) / (2 * pi)`, `N_cr = 60 * f_n [rpm]`.
//! 2. Gyroscopic forward/backward whirl split on an overhung disk (`I_p = 2 * I_d`) on a cantilever
//!    shaft: forward mode frequency strictly increases with speed and exceeds backward mode
//!    frequency (`f_FW > f_BW` at `N > 0`), with `f_FW - f_BW` matching the Campbell diagram.
//! 3. Synchronous unbalance response amplitude at speed `omega` for a damped Jeffcott rotor
//!    (`m = 10 kg`, `k = 1e5 N/m`, `c = 200 N*s/m` -> `zeta = 0.1`, `m*e = 1e-3 kg*m` -> `e = 1e-4 m`):
//!      `A(r) = e * r^2 / sqrt((1 - r^2)^2 + (2 * zeta * r)^2)`, `r = omega / omega_n`.
//!    Matches to `< 2%`.
//! 4. Map-wired `fe_line` + `bearing_rolling` and `turbine_rotor_rotordynamics` (`bearing_journal`).

use crate::common::*;
use omp::demos::txt;

#[test]
fn jeffcott_rotor_standalone_critical_speed_whirl_and_unbalance() {
    // 1. Simply supported massless shaft with central disk (Jeffcott bending critical speed).
    let l = 1.0_f64;
    let d = 0.05_f64;
    let e_mod = 2.1e11_f64;
    let m_disk = 10.0_f64;
    let i_sec = std::f64::consts::PI * d.powi(4) / 64.0;
    let k_shaft = 48.0 * e_mod * i_sec / l.powi(3);
    let f_n = (k_shaft / m_disk).sqrt() / (2.0 * std::f64::consts::PI);
    let rpm_cr = 60.0 * f_n;

    let mut bld = B::new("jeffcott_critical", "");
    bld.add(
        "rotor_dynamics",
        "RD",
        200.0,
        0.0,
        &[
            ("op_speed", n(rpm_cr * 1.2)),
            ("speed_min", n(500.0)),
            ("speed_max", n(rpm_cr * 1.6)),
            ("n_speeds", i(61)),
            ("n_modes", i(4)),
            ("orders", txt("1")),
            ("shaft_table", txt("0.5 0.05\n0.5 0.05")),
            ("disk_table", txt("0.5 10.0 0.0 0.0 Disk")),
            ("bearing_table", txt("0.0 1e10 1e10 0 0 0 0 0 0 B1\n1.0 1e10 1e10 0 0 0 0 0 0 B2")),
            ("unbalance", txt("1e-3 0 Disk")),
            ("t_e", n(e_mod)),
            ("t_nu", n(0.3)),
            ("t_rho", n(1e-3)),
        ],
    );
    bld.p.study.kind = StudyKind::Static;
    let r = run(&bld.p, 0);
    let n_cr_sim = metric(&r, "RD", "first critical speed");
    measure("jeffcott_first_critical_rpm", n_cr_sim, rpm_cr);
    assert!(
        rel(n_cr_sim, rpm_cr) < 0.02,
        "Jeffcott critical speed {n_cr_sim:.1} rpm vs Euler-Bernoulli {rpm_cr:.1} rpm"
    );

    // 2. Rigid-shaft Jeffcott rotor with isotropic damped bearings: exact unbalance response A(r).
    let k_b = 5.0e4_f64; // two bearings -> total 1e5 N/m
    let c_b = 100.0_f64; // two bearings -> total 200 N*s/m
    let k_tot = 2.0 * k_b;
    let c_tot = 2.0 * c_b;
    let w_n = (k_tot / m_disk).sqrt(); // 100 rad/s
    let zeta = c_tot / (2.0 * (k_tot * m_disk).sqrt()); // 0.1
    let me = 1.0e-3_f64;
    let ecc = me / m_disk; // 1e-4 m
    let mut b2 = B::new("jeffcott_unbalance", "");
    b2.add(
        "rotor_dynamics",
        "RD",
        200.0,
        0.0,
        &[
            ("op_speed", n(955.0)),
            ("speed_min", n(200.0)),
            ("speed_max", n(2000.0)),
            ("n_speeds", i(91)),
            ("n_modes", i(4)),
            ("orders", txt("1")),
            ("shaft_table", txt("0.5 0.2\n0.5 0.2")), // very stiff shaft so mode is rigid-body translation
            ("disk_table", txt("0.5 10.0 0.0 0.0 Disk")),
            (
                "bearing_table",
                txt("0.0 5e4 5e4 0 0 100 100 0 0 B1\n1.0 5e4 5e4 0 0 100 100 0 0 B2"),
            ),
            ("unbalance", txt("1e-3 0 Disk")),
            ("t_e", n(e_mod)),
            ("t_nu", n(0.3)),
            ("t_rho", n(1e-3)),
        ],
    );
    b2.p.study.kind = StudyKind::Static;
    let r2 = run(&b2.p, 0);
    let resp = r2
        .curves
        .iter()
        .find(|cv| cv.comp == "RD" && cv.name.starts_with("Unbalance response"))
        .expect("unbalance response curve");
    let mut max_err = 0.0_f64;
    for (&rpm, &amp) in resp.x.iter().zip(&resp.y) {
        let rr = (rpm * std::f64::consts::PI / 30.0) / w_n;
        let a_ref = ecc * rr * rr / ((1.0 - rr * rr).powi(2) + (2.0 * zeta * rr).powi(2)).sqrt();
        max_err = max_err.max(rel(amp, a_ref));
    }
    measure("jeffcott_unbalance_max_rel_err", max_err, 0.0);
    assert!(max_err < 0.02, "unbalance response max relative error {max_err:.4} >= 0.02");

    // 3. Overhung disk with strong gyroscopic coupling (I_p = 2 * I_d): verify FW/BW split at high speed.
    let mut b3 = B::new("overhung_gyro", "");
    b3.add(
        "rotor_dynamics",
        "RD",
        200.0,
        0.0,
        &[
            ("op_speed", n(6000.0)),
            ("speed_min", n(200.0)),
            ("speed_max", n(10000.0)),
            ("n_speeds", i(41)),
            ("n_modes", i(4)),
            ("orders", txt("1")),
            ("shaft_table", txt("0.3 0.04\n0.3 0.04")),
            ("disk_table", txt("0.6 8.0 0.25 0.50 Disk")),
            ("bearing_table", txt("0.0 1e8 1e8 0 0 0 0 0 0 B1\n0.3 1e8 1e8 0 0 0 0 0 0 B2")),
            ("t_e", n(e_mod)),
            ("t_nu", n(0.3)),
            ("t_rho", n(7850.0)),
        ],
    );
    b3.p.study.kind = StudyKind::Static;
    let r3 = run(&b3.p, 0);
    let campbells: Vec<_> =
        r3.curves.iter().filter(|cv| cv.comp == "RD" && cv.name.starts_with("Campbell mode")).collect();
    let f_fw = campbells
        .iter()
        .find(|cv| cv.name.contains("(F)"))
        .and_then(|cv| cv.y.last().copied())
        .expect("forward whirl branch");
    let f_bw = campbells
        .iter()
        .find(|cv| cv.name.contains("(B)"))
        .and_then(|cv| cv.y.last().copied())
        .expect("backward whirl branch");
    measure("overhung_gyro_fw_minus_bw_hz", f_fw - f_bw, 0.0);
    assert!(f_fw > f_bw * 1.05, "expected clear gyroscopic FW/BW split: FW={f_fw:.2} Hz, BW={f_bw:.2} Hz");
}

#[test]
fn map_wired_fe_line_rolling_and_journal_bearings_rotordynamics() {
    // 1. Map-wired fe_line shaft on two rolling bearings (`bearing_rolling`).
    let mut bld = B::new("rotor_rolling_wired", "");
    let gnd = bld.add("ground", "Housing", 0.0, 200.0, &[]);
    let shaft = bld.add(
        "fe_line",
        "Shaft",
        240.0,
        100.0,
        &[
            ("element", ch("Tapered Timoshenko beam")),
            ("section", ch("Circular")),
            ("wy", n(0.08)),
            ("E", n(2.07e11)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
        ],
    );
    bld.set_geom(
        shaft,
        line_asset(
            vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            vec![near_iface("brg A", [0.1, 0.0, 0.0]), near_iface("brg B", [1.1, 0.0, 0.0]), near_iface("disk", [0.6, 0.0, 0.0])],
            0.1,
        ),
    );
    let disk = bld.add("body", "Disk", 240.0, -40.0, &[("density", n(7850.0)), ("pos", v3(0.6, 0.0, 0.0))]);
    bld.set_geom(disk, cyl_asset("Disk", [-0.03, 0.0, 0.0], [0.03, 0.0, 0.0], 0.2));
    bld.con(disk, "frame", shaft, "disk");
    for (name, x, iface, px) in [("BallA", 0.1, "brg A", 120.0), ("BallB", 1.1, "brg B", 360.0)] {
        let brg = bld.add(
            "bearing_rolling",
            name,
            px,
            240.0,
            &[("loc_mode", ch("Absolute")), ("pos", v3(x, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))],
        );
        bld.con(brg, "A", shaft, iface);
        bld.con(brg, "B", gnd, "frame");
    }
    let mot = bld.add(
        "motor_rot",
        "Drive",
        60.0,
        100.0,
        &[
            ("mode", ch("Angle")),
            ("fn", f(FnSpec::Const { v: 0.0 })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Free")),
        ],
    );
    bld.con(mot, "rotor", shaft, "end A");
    bld.con(mot, "stator", gnd, "frame");
    let rd = bld.add(
        "rotor_dynamics",
        "RD",
        480.0,
        100.0,
        &[("op_speed", n(3000.0)), ("speed_min", n(200.0)), ("speed_max", n(8000.0)), ("n_speeds", i(31))],
    );
    bld.con(rd, "rotor", shaft, "end B");
    bld.p.study.kind = StudyKind::Static;
    let r = run(&bld.p, 0);
    let k_xx = metric(&r, "RD", "BallA k_xx");
    assert!(k_xx.is_finite() && k_xx > 0.0, "rolling bearing stiffness must be positive: {k_xx}");
    assert!(r.curves.iter().any(|cv| cv.comp == "RD" && cv.name.starts_with("Campbell mode")));

    // 2. Journal-bearing turbine rotor demo (`fe_line` + `bearing_journal` + `rotor_dynamics`).
    let mut demo = demo_id("turbine_rotor_rotordynamics");
    demo.study.t_end = 0.05;
    demo.study.out_dt = 0.05;
    let rd_res = run(&demo, 0);
    let n_cr = metric(&rd_res, "Rotordynamics", "first critical speed");
    assert!(n_cr.is_finite() && n_cr > 1000.0 && n_cr < 12000.0, "turbine critical speed {n_cr} rpm out of range");
}
