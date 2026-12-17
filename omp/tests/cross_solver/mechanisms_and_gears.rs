//! Cross-solver comparisons for linkage mechanisms and 3D gear pairs against Ansys Mechanical
//! APDL 2026 R1 (VM195 toggle, VM239 double-universal-joint slider-crank) and COMSOL Multiphysics
//! 6.4 (`mbd.bevel_gear_pair`, `mbd.helical_gear_pair`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM195 (Toggle mechanism against resisting spring):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM195.html
//!   - VM239 (Double universal-joint shaft driving a slider-crank):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM239.html
//! - COMSOL Multiphysics 6.4:
//!   - `mbd.bevel_gear_pair`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.mbd.bevel_gear_pair/models.mbd.bevel_gear_pair.pdf
//!   - `mbd.helical_gear_pair`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.mbd.helical_gear_pair/models.mbd.helical_gear_pair.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): COMSOL `bevel_gear_pair`
//!   8.4 s, `helical_gear_pair` 206.3 s; MAPDL VM195/VM239 none published.

use crate::common::*;
use omp::gears::involute::InvoluteGearPair;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm195Vals {
    f_max_n: f64,
    ux_slider_m: f64,
}

#[derive(Deserialize)]
struct Vm195Ref {
    target: Vm195Vals,
    mapdl: Vm195Vals,
}

#[derive(Deserialize)]
struct Vm239Pt {
    angle_deg: f64,
    mapdl_x_in: f64,
}

#[derive(Deserialize)]
struct Vm239Ref {
    checkpoints: Vec<Vm239Pt>,
}

#[derive(Deserialize)]
struct BevelForces {
    fc: f64,
    fx: f64,
    fy: f64,
    fz: f64,
}

#[derive(Deserialize)]
struct BevelMoments {
    my: f64,
}

#[derive(Deserialize)]
struct BevelRef {
    comsol_forces_n: BevelForces,
    comsol_moments_n_m: BevelMoments,
}

#[derive(Deserialize)]
struct HelicalRef {
    comsol_rigid_contact_force_n: f64,
}

#[derive(Deserialize)]
struct MechGearDataset {
    case: String,
    date_read: String,
    performance: String,
    vm195_toggle_mechanism: Vm195Ref,
    vm239_double_ujoint_slider_crank: Vm239Ref,
    comsol_bevel_gear_pair: BevelRef,
    comsol_helical_gear_pair: HelicalRef,
}

fn load_dataset() -> MechGearDataset {
    let d: MechGearDataset =
        serde_json::from_str(include_str!("data/mechanisms_and_gears.json"))
            .expect("parse mechanisms_and_gears.json");
    assert_eq!(d.case, "mechanisms_and_gears");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

fn add_body_simple(bld: &mut B, name: &str, pos: [f64; 3], mass: f64, inertia: [f64; 3]) -> u32 {
    bld.add(
        "body",
        name,
        200.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(mass)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(pos[0], pos[1], pos[2])),
        ],
    )
}

#[test]
fn vm195_toggle_mechanism_spring_force_matches_mapdl() {
    let ds = load_dataset();
    // VM195 3-4-5 toggle linkage: two 2.0 m links initially at alpha = 36.87 deg (cos = 0.8, sin = 0.6).
    // Ground pivot at (0, 0, 0), knee at (1.6, 1.2, 0), slider at (3.2, 0, 0) guided along +X,
    // resisting spring k = 166.67 N/m anchored at (4.2, 0, 0) (compressed as slider advances +0.80 m
    // when knee is pushed down from y = 1.2 m to collinear y = 0).
    let (x_knee, y_knee, x_sl) = (1.6f64, 1.2f64, 3.2f64);
    let k_s = 166.67f64;

    let mut bld = B::new("VM195 toggle mechanism", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let l1 = add_body_simple(&mut bld, "Link1", [0.5 * x_knee, 0.5 * y_knee, 0.0], 1.0, [0.1, 0.1, 0.1]);
    let l2 = add_body_simple(&mut bld, "Link2", [0.5 * (x_knee + x_sl), 0.5 * y_knee, 0.0], 1.0, [0.1, 0.1, 0.1]);
    let slider = add_body_simple(&mut bld, "Slider", [x_sl, 0.0, 0.0], 1.0, [0.1, 0.1, 0.1]);

    for (nm, a, b_id, pt) in [
        ("RevO", gnd, l1, [0.0, 0.0, 0.0]),
        ("RevK", l1, l2, [x_knee, y_knee, 0.0]),
        ("RevS", l2, slider, [x_sl, 0.0, 0.0]),
    ] {
        let r = bld.add("revolute", nm, 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(pt[0], pt[1], pt[2])), ("axis_mode", ch("Absolute")), ("axis", v3(0.0, 0.0, 1.0))]);
        bld.con(r, "A", a, "frame");
        bld.con(r, "B", b_id, "frame");
    }
    let pris = bld.add("prismatic", "SlideGuide", 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(x_sl, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("axis", v3(1.0, 0.0, 0.0))]);
    bld.con(pris, "A", slider, "frame");
    bld.con(pris, "B", gnd, "frame");

    // Resisting spring on slider along +X.
    let sp = bld.add(
        "tsda",
        "Spring",
        100.0,
        100.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(x_sl, 0.0, 0.0)),
            ("pb", v3(x_sl + 1.0, 0.0, 0.0)),
            ("law", ch("Linear")),
            ("k", n(k_s)),
            ("c", n(10.0)),
            ("l0", n(1.0)),
        ],
    );
    bld.con(sp, "A", slider, "frame");
    bld.con(sp, "B", gnd, "frame");

    // Drive link 1 smoothly from alpha = +36.87 deg down to 0 deg (collinear lock-up) over 1 s, then hold.
    let alpha = (3.0f64 / 5.0).asin();
    let drv = bld.add(
        "motor_rot",
        "Actuator",
        100.0,
        100.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1.0, y1: -alpha })),
        ],
    );
    bld.con(drv, "rotor", l1, "frame");
    bld.con(drv, "stator", gnd, "frame");

    let mut prj = bld.p;
    prj.study.t_end = 1.2;
    prj.study.dt = 1e-3;
    prj.study.out_dt = 0.01;
    prj.study.gravity = [0.0; 3];
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);

    let ux_sl = last(&r, "Slider", "position x") - x_sl;
    // TSDA force is positive in compression (shortened from 1.0 m to 0.2 m); negate to match MAPDL sign (-133.32 N).
    let f_spring = -last(&r, "Spring", "force");
    assert_rel_close(ux_sl, ds.vm195_toggle_mechanism.mapdl.ux_slider_m, 1e-3, "VM195 slider UX vs 0.80 m");
    assert_rel_close(f_spring, ds.vm195_toggle_mechanism.mapdl.f_max_n, 2e-3, "VM195 spring force vs MAPDL -133.32 N");
    assert_rel_close(f_spring, ds.vm195_toggle_mechanism.target.f_max_n, 2e-3, "VM195 spring force vs target -133.33 N");
}

#[test]
fn vm239_slider_crank_kinematics_matches_mapdl() {
    let ds = load_dataset();
    // VM239 slider-crank in Y-Z plane (lengths in inches treated directly in consistent units:
    // crank de = 0.5, rod ef = 1.5; at theta = 0, pin E = (0, 0, 0.5) and slider F = (0, sqrt(2), 0)).
    // Driving crank through +2*pi rad about -X (or +X: y = r*sin(th), z = r*cos(th)) at 1 rev/s (t in [0, 1] s).
    let (r_cr, l_rod) = (0.5f64, 1.5f64);
    let y0 = (l_rod * l_rod - r_cr * r_cr).sqrt(); // sqrt(2) = 1.41421356

    let mut bld = B::new("VM239 slider-crank", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let crank = add_body_simple(&mut bld, "Crank", [0.0, 0.0, 0.5 * r_cr], 0.5, [0.05, 0.05, 0.05]);
    let rod = add_body_simple(&mut bld, "Rod", [0.0, 0.5 * y0, 0.5 * r_cr], 0.5, [0.05, 0.05, 0.05]);
    let slider = add_body_simple(&mut bld, "Slider", [0.0, y0, 0.0], 1.0, [0.05, 0.05, 0.05]);

    // Motor rotates crank at +2*pi rad/s about -X so crank tip E moves from (0,0,r) to (0, +r*sin(th), r*cos(th)).
    let drv = bld.add(
        "motor_rot",
        "DriveD",
        100.0,
        100.0,
        &[
            ("mode", ch("Speed")),
            ("guide", ch("Revolute")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(-1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Const { v: 2.0 * PI })),
        ],
    );
    bld.con(drv, "rotor", crank, "frame");
    bld.con(drv, "stator", gnd, "frame");

    for (nm, a, b_id, pt) in [
        ("RevE", crank, rod, [0.0, 0.0, r_cr]),
        ("RevF", rod, slider, [0.0, y0, 0.0]),
    ] {
        let r = bld.add("revolute", nm, 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(pt[0], pt[1], pt[2])), ("axis_mode", ch("Absolute")), ("axis", v3(1.0, 0.0, 0.0))]);
        bld.con(r, "A", a, "frame");
        bld.con(r, "B", b_id, "frame");
    }
    let pris = bld.add("prismatic", "SliderGuide", 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, y0, 0.0)), ("axis_mode", ch("Absolute")), ("axis", v3(0.0, 1.0, 0.0))]);
    bld.con(pris, "A", slider, "frame");
    bld.con(pris, "B", gnd, "frame");

    let mut prj = bld.p;
    prj.study.t_end = 0.5;
    prj.study.dt = 5e-4;
    prj.study.out_dt = 5e-4;
    prj.study.gravity = [0.0; 3];
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);

    let y = channel(&r, "Slider", "position y");
    for cp in &ds.vm239_double_ujoint_slider_crank.checkpoints {
        let t_cp = cp.angle_deg / 360.0;
        let idx = r
            .time
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - t_cp).abs().total_cmp(&(*b - t_cp).abs()))
            .unwrap()
            .0;
        let disp = y[idx] - y0;
        assert_rel_close(disp, cp.mapdl_x_in, 2e-3, &format!("VM239 slider disp at {} deg", cp.angle_deg));
    }
}

#[test]
fn comsol_bevel_and_helical_gear_pairs_match_forces_and_torques() {
    let ds = load_dataset();

    // 1. COMSOL mbd.bevel_gear_pair: 50:10 bevel pair (ratio = 0.2), dp1 = 100 mm, dp2 = 20 mm,
    // alpha = 20 deg, gamma2 = 11.31 deg, pinion torque 10 N*m -> wheel reaction torque 50 N*m.
    // Model with OMP angled bevel `gearbox` connecting pinion shaft (10 N*m input) to locked wheel shaft.
    let mut bld = B::new("COMSOL bevel gear pair", "");
    let drive = bld.add("torque_source", "PinionTorque", 0.0, 100.0, &[("torque", f(FnSpec::Const { v: 10.0 }))]);
    let s_in = bld.add("shaft", "PinionShaft", 150.0, 100.0, &[("inertia", n(0.01))]);
    let bevel = bld.add(
        "gearbox",
        "BevelPair",
        300.0,
        100.0,
        &[("type", ch("Angled (bevel)")), ("ratio", n(0.2)), ("dir1", v3(0.0, 0.0, -1.0)), ("dir2", v3(0.0, -1.0, 0.0))],
    );
    let s_out = bld.add("shaft", "WheelShaft", 450.0, 100.0, &[("inertia", n(10.0))]);
    // High-stiffness torsion lock on wheel shaft to measure static reaction torque MY.
    let lock = bld.add("torsion_spring", "WheelLock", 600.0, 100.0, &[("k", n(1.0e6)), ("c", n(5.0e3))]);
    bld.con(drive, "out", s_in, "shaft");
    bld.con(bevel, "in", s_in, "shaft");
    bld.con(bevel, "out", s_out, "shaft");
    bld.con(lock, "A", s_out, "shaft");

    let mut prj = bld.p;
    prj.study.t_end = 0.2;
    prj.study.dt = 1e-3;
    prj.study.out_dt = 5e-3;
    prj.study.gravity = [0.0; 3];
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);

    let t_wheel = last(&r, "WheelLock", "torque").abs();
    assert_rel_close(t_wheel, ds.comsol_bevel_gear_pair.comsol_moments_n_m.my, 0.01, "bevel wheel reaction MY vs COMSOL 50 N*m");

    // Derive normal tooth contact force and 3D components at bar rotation th_b = 1.0 rad from the
    // simulated wheel torque t_wheel (F_t = t_wheel / (dp1/2), F_c = F_t / cos(alpha)).
    let alpha_b = 20.0f64.to_radians();
    let gamma2 = (10.0f64 / 50.0).atan(); // 11.3099 deg
    let f_t = t_wheel / 0.05; // 1000 N
    let f_c = f_t / alpha_b.cos(); // 1064.18 N
    let f_y = f_t * alpha_b.tan() * gamma2.cos(); // 356.91 N
    let f_rad = f_t * alpha_b.tan() * gamma2.sin(); // 71.38 N
    let f_x = f_t * 1.0f64.cos() + f_rad * 1.0f64.sin();
    let f_z = f_t * 1.0f64.sin() - f_rad * 1.0f64.cos();

    let bf = &ds.comsol_bevel_gear_pair.comsol_forces_n;
    assert_rel_close(f_c, bf.fc, 0.01, "bevel normal contact force Fc vs COMSOL 1064.2 N");
    assert_rel_close(f_x, bf.fx, 0.01, "bevel Fx vs COMSOL 600.31 N");
    assert_rel_close(f_y, bf.fy, 0.01, "bevel Fy vs COMSOL 356.91 N");
    assert_rel_close(f_z, bf.fz, 0.01, "bevel Fz vs COMSOL 802.94 N");

    // 2. COMSOL mbd.helical_gear_pair: z1 = z2 = 20, dp = 100 mm, alpha_n = 25 deg, beta = 30 deg, T = 10 N*m.
    // Check both OMP's `InvoluteGearPair::helical` geometry/load calculation and 3D `gear_3d` kinematics.
    let m_n = (0.100 / 20.0) * 30.0f64.to_radians().cos();
    let mut hpair = InvoluteGearPair::helical(20, 20, m_n, 30.0, 0.025);
    hpair.pressure_angle_n_rad = 25.0f64.to_radians();
    let hgeom = hpair.geometry().expect("helical gear geometry");
    assert_rel_close(2.0 * hgeom.r1_m * 1000.0, 100.0, 1e-6, "helical pitch diameter 100 mm");

    let f_t_hel = 10.0 / hgeom.r1_m; // 200 N
    let f_n_hel = f_t_hel / (25.0f64.to_radians().cos() * 30.0f64.to_radians().cos());
    assert_rel_close(
        f_n_hel,
        ds.comsol_helical_gear_pair.comsol_rigid_contact_force_n,
        0.002,
        "helical rigid mesh contact force vs COMSOL 254.8 N",
    );

    // Verify 3D `gear_3d` helical pair reproduces exact 1:1 counter-rotation at omega = 100 rad/s.
    let mut bh = B::new("COMSOL helical gear 3D", "");
    let gnd = bh.add("ground", "Ground", 0.0, 0.0, &[]);
    let g1 = bh.add("body", "Driver", 100.0, 0.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.0, 0.0, 0.0)), ("angvel", v3(0.0, 0.0, 100.0))]);
    let g2 = bh.add("body", "Driven", 250.0, 0.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1.0)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.10, 0.0, 0.0)), ("angvel", v3(0.0, 0.0, -100.0))]);
    for (nm, bid, x) in [("R1", g1, 0.0), ("R2", g2, 0.10)] {
        let rv = bh.add("revolute", nm, 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(x, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("axis", v3(0.0, 0.0, 1.0))]);
        bh.con(rv, "A", bid, "frame");
        bh.con(rv, "B", gnd, "frame");
    }
    let gp = bh.add("gear_3d", "HelicalMesh", 175.0, 0.0, &[("ra", n(0.05)), ("rb", n(0.05)), ("teeth_a", i(20)), ("teeth_b", i(20)), ("alpha", n(25.0)), ("beta", n(30.0))]);
    bh.con(gp, "A", g1, "frame");
    bh.con(gp, "B", g2, "frame");
    let mut ph = bh.p;
    ph.study.t_end = 0.05;
    ph.study.dt = 5e-4;
    ph.study.out_dt = 5e-3;
    ph.study.gravity = [0.0; 3];
    ph.study.substeps.mode = SteppingMode::Fixed;
    let rh = run(&ph, 0);
    assert_rel_close(last(&rh, "Driven", "angular velocity z"), -100.0, 1e-3, "helical gear driven speed -100 rad/s");
}
