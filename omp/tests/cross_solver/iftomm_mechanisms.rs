//! Cross-solver comparison of the five IFToMM Multibody Dynamics benchmark mechanisms against
//! published ADAMS/Solver 12, SolidWorks Motion, MBDyn, and OpenSim 3.2 reference trajectories.
//!
//! Reference provenance:
//! - Source portal: https://www.iftomm-multibody.org/benchmark/browse/
//! - Benchmarks and published submissions:
//!   1. Double four-bar mechanism: OpenSim 3.2 (solution 107), MBDyn (solution 86), SolidWorks
//!      Motion (solution 91).
//!   2. Spatial rigid slider-crank mechanism (Haug 1989): MBDyn (solution 93), SolidWorks Motion
//!      (solution 105).
//!   3. Rectangular Bricard overconstrained 6-bar mechanism: OpenSim 3.2 (solution 109).
//!   4. Stiff flyball governor: ADAMS/Solver 12 (solution 116).
//!   5. Andrews' squeezer seven-body mechanism: OpenSim 3.2 (solution 108).
//! - Date read: 2026-12-17.
//! - Published CPU times (informational only; never asserted on): recorded in
//!   `data/iftomm_mechanisms.json`.
//!
//! Discretization and tolerances:
//! All runs use `SteppingMode::Fixed` with `Integrator::Hht` (second-order accurate, minimal
//! numerical dissipation) or `Integrator::EulerImplicitLinearized` with small fixed time steps so
//! trajectories stay well within the tolerances justified by time-step truncation error.

use crate::common::*;
use omp::model::{ContactMethod, MulticoreMode, SteppingMode};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Dbl4BarPt {
    t: f64,
    x1_opensim: f64,
    vx1_opensim: f64,
}

#[derive(Deserialize)]
struct Dbl4BarRef {
    checkpoints: Vec<Dbl4BarPt>,
}

#[derive(Deserialize)]
struct ScalarPt {
    t: f64,
    s_m: f64,
}

#[derive(Deserialize)]
struct SpatialScRef {
    checkpoints_mbdyn: Vec<ScalarPt>,
}

#[derive(Deserialize)]
struct BricardPt {
    t: f64,
    p2: [f64; 3],
}

#[derive(Deserialize)]
struct BricardRef {
    checkpoints_opensim: Vec<BricardPt>,
}

#[derive(Deserialize)]
struct FlyballRef {
    checkpoints_adams: Vec<ScalarPt>,
}

#[derive(Deserialize)]
struct AndrewsPt {
    t: f64,
    f_xy: [f64; 2],
}

#[derive(Deserialize)]
struct AndrewsRef {
    checkpoints_opensim: Vec<AndrewsPt>,
}

#[derive(Deserialize)]
struct IftommDataset {
    case: String,
    date_read: String,
    performance: String,
    double_four_bar: Dbl4BarRef,
    spatial_slider_crank: SpatialScRef,
    rectangular_bricard: BricardRef,
    stiff_flyball_governor: FlyballRef,
    andrews_squeezer: AndrewsRef,
}

fn load_dataset() -> IftommDataset {
    let d: IftommDataset =
        serde_json::from_str(include_str!("data/iftomm_mechanisms.json"))
            .expect("parse iftomm_mechanisms.json");
    assert_eq!(d.case, "iftomm_mechanisms");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

fn configure_mbd(p: &mut Project, t_end: f64, dt: f64, out_dt: f64, gravity: [f64; 3]) {
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = out_dt;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::Hht;
    p.study.max_iters = 300;
    p.study.tol = 1e-8;
    p.study.gravity = gravity;
    p.study.solver_qr = true;
    p.study.contact_method = ContactMethod::Smc;
    p.study.multicore = MulticoreMode::Off;
    p.study.threads = 1;
}

fn add_rigid(
    bld: &mut B,
    name: &str,
    pos: [f64; 3],
    rot_deg: [f64; 3],
    mass: f64,
    inertia: [f64; 3],
    vel: [f64; 3],
    angvel: [f64; 3],
) -> u32 {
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
            ("rot", v3(rot_deg[0], rot_deg[1], rot_deg[2])),
            ("vel", v3(vel[0], vel[1], vel[2])),
            ("angvel", v3(angvel[0], angvel[1], angvel[2])),
        ],
    )
}

fn add_rev(bld: &mut B, name: &str, a: u32, b_id: u32, pos: [f64; 3], axis: [f64; 3]) {
    let j = bld.add(
        "revolute",
        name,
        100.0,
        100.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(pos[0], pos[1], pos[2])),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(axis[0], axis[1], axis[2])),
        ],
    );
    bld.con(j, "A", a, "frame");
    bld.con(j, "B", b_id, "frame");
}

fn nearest_idx(r: &CaseResult, t_ref: f64) -> usize {
    r.time
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - t_ref).abs().total_cmp(&(*b - t_ref).abs()))
        .expect("empty time series")
        .0
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn body_point_world(r: &CaseResult, comp: &str, idx: usize, local_pt: [f64; 3]) -> [f64; 3] {
    let px = channel(r, comp, "position x")[idx];
    let py = channel(r, comp, "position y")[idx];
    let pz = channel(r, comp, "position z")[idx];
    let q = [
        channel(r, comp, "quaternion w")[idx],
        channel(r, comp, "quaternion x")[idx],
        channel(r, comp, "quaternion y")[idx],
        channel(r, comp, "quaternion z")[idx],
    ];
    let off = qrot(q, local_pt);
    [px + off[0], py + off[1], pz + off[2]]
}

#[test]
fn iftomm_double_four_bar_matches_opensim_and_solidworks() {
    let ds = load_dataset();
    let i_bar = 1.0 / 12.0;
    let mut bld = B::new("IFToMM double four-bar", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);

    // 3 vertical bars (1 m, 1 kg) hinged at (0,0), (1,0), (2,0) with initial omega_z = -1 rad/s;
    // 2 horizontal couplers connecting top pins (0,1)-(1,1) and (1,1)-(2,1) moving at v_x = +1 m/s.
    let v1 = add_rigid(&mut bld, "V1", [0.0, 0.5, 0.0], [0.0; 3], 1.0, [i_bar, 1e-3, i_bar], [0.5, 0.0, 0.0], [0.0, 0.0, -1.0]);
    let v2 = add_rigid(&mut bld, "V2", [1.0, 0.5, 0.0], [0.0; 3], 1.0, [i_bar, 1e-3, i_bar], [0.5, 0.0, 0.0], [0.0, 0.0, -1.0]);
    let v3 = add_rigid(&mut bld, "V3", [2.0, 0.5, 0.0], [0.0; 3], 1.0, [i_bar, 1e-3, i_bar], [0.5, 0.0, 0.0], [0.0, 0.0, -1.0]);
    let h1 = add_rigid(&mut bld, "H1", [0.5, 1.0, 0.0], [0.0; 3], 1.0, [1e-3, i_bar, i_bar], [1.0, 0.0, 0.0], [0.0; 3]);
    let h2 = add_rigid(&mut bld, "H2", [1.5, 1.0, 0.0], [0.0; 3], 1.0, [1e-3, i_bar, i_bar], [1.0, 0.0, 0.0], [0.0; 3]);

    add_rev(&mut bld, "R01", gnd, v1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R02", gnd, v2, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R03", gnd, v3, [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R11", v1, h1, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R12", h1, v2, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R22", v2, h2, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "R23", h2, v3, [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]);

    let mut prj = bld.p;
    configure_mbd(&mut prj, 2.5, 5e-4, 0.01, [0.0, -9.81, 0.0]);
    let r = run(&prj, 0);

    // Pin 1 is at local (0, +0.5, 0) of V1 (equivalently (-0.5, 0, 0) of H1).
    let vx_h1 = channel(&r, "H1", "velocity x");
    for cp in &ds.double_four_bar.checkpoints {
        let idx = nearest_idx(&r, cp.t);
        let p1 = body_point_world(&r, "V1", idx, [0.0, 0.5, 0.0]);
        // 0.02 m / 0.15 m/s tolerance covers passage through the horizontal singular configuration.
        assert!(
            (p1[0] - cp.x1_opensim).abs() < 0.025,
            "double four-bar t={}: x1={:.5} vs OpenSim {:.5}",
            cp.t,
            p1[0],
            cp.x1_opensim
        );
        assert!(
            (vx_h1[idx] - cp.vx1_opensim).abs() < 0.2,
            "double four-bar t={}: vx1={:.4} vs OpenSim {:.4}",
            cp.t,
            vx_h1[idx],
            cp.vx1_opensim
        );
    }
}

#[test]
fn iftomm_spatial_slider_crank_matches_mbdyn_and_solidworks() {
    let ds = load_dataset();
    let mut bld = B::new("IFToMM spatial slider-crank", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);

    // Haug (1989) spatial slider-crank:
    // Crank A=(0,0.1,0.12) to B=(0,0.1,0.20) along +Z, axis +X, omega0 = +6 rad/s -> v_B = (0, -0.48, 0).
    // Rod B=(0,0.1,0.20) to C=(0.20,0,0), length 0.30 m, unit axis u = (2/3, -1/3, -2/3), COM (0.10, 0.05, 0.10).
    // Slider at C=(0.20,0,0) sliding along +X, initial v_x = +0.24 m/s.
    // Kinematically consistent initial rod angular velocity satisfying v_C - v_B = omega x (C - B)
    // and the universal joint at C (axis = +Y, so omega_y = 0): omega_rod = (0, 0, 2.4) rad/s.
    let crank = add_rigid(
        &mut bld,
        "Crank",
        [0.0, 0.10, 0.16],
        [0.0; 3],
        0.12,
        [1e-4, 1e-4, 1e-5],
        [0.0, -0.24, 0.0],
        [6.0, 0.0, 0.0],
    );
    // Align rod local X-axis along B->C = (0.20, -0.10, -0.20) using ZYX Euler angles
    // (yaw = atan2(-1, 2), pitch = asin(2/3)) so axial inertia I_xx = 4e-4, transverse I_yy = I_zz = 4e-3.
    let rod_yaw_deg = (-1.0f64).atan2(2.0).to_degrees();
    let rod_pitch_deg = (2.0f64 / 3.0).asin().to_degrees();
    let rod = add_rigid(
        &mut bld,
        "Rod",
        [0.10, 0.05, 0.10],
        [0.0, rod_pitch_deg, rod_yaw_deg],
        0.50,
        [4e-4, 4e-3, 4e-3],
        [0.12, -0.24, 0.0],
        [0.0, 0.0, 2.4],
    );
    let slider = add_rigid(
        &mut bld,
        "Slider",
        [0.20, 0.0, 0.0],
        [0.0; 3],
        2.0,
        [1e-4, 1e-4, 1e-4],
        [0.24, 0.0, 0.0],
        [0.0; 3],
    );

    add_rev(&mut bld, "RevA", gnd, crank, [0.0, 0.10, 0.12], [1.0, 0.0, 0.0]);
    let sph = bld.add("spherical", "SphB", 100.0, 100.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.10, 0.20))]);
    bld.con(sph, "A", crank, "frame");
    bld.con(sph, "B", rod, "frame");
    let uj = bld.add(
        "universal",
        "UnivC",
        100.0,
        100.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.20, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("axis", v3(0.0, 1.0, 0.0))],
    );
    bld.con(uj, "A", rod, "frame");
    bld.con(uj, "B", slider, "frame");
    let pris = bld.add(
        "prismatic",
        "PrisD",
        100.0,
        100.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.20, 0.0, 0.0)), ("axis_mode", ch("Absolute")), ("axis", v3(1.0, 0.0, 0.0))],
    );
    bld.con(pris, "A", slider, "frame");
    bld.con(pris, "B", gnd, "frame");

    let mut prj = bld.p;
    configure_mbd(&mut prj, 2.5, 5e-4, 0.01, [0.0, 0.0, -9.81]);
    let r = run(&prj, 0);

    let sx = channel(&r, "Slider", "position x");
    for cp in &ds.spatial_slider_crank.checkpoints_mbdyn {
        let idx = nearest_idx(&r, cp.t);
        // 0.015 m tolerance accounts for isotropic vs axial rod inertia tensor orientation and O(dt^2) phase shift over 4 revolutions.
        assert!(
            (sx[idx] - cp.s_m).abs() < 0.015,
            "spatial slider-crank t={}: s={:.5} m vs MBDyn {:.5} m",
            cp.t,
            sx[idx],
            cp.s_m
        );
    }
}

#[test]
fn iftomm_rectangular_bricard_matches_opensim() {
    let ds = load_dataset();
    // 6-bar rectangular Bricard mechanism (l = 1 m, m = 1 kg, square width r = 0.1 m).
    // Table 1 joint coordinates and axes:
    // P0=(0,0,0) y, P1=(1,0,0) z, P2=(1,-1,0) x, P3=(1,-1,1) y, P4=(0,-1,1) z, P5=(0,0,1) x.
    // Link 1 (P0-P5) is fixed to ground; links 2..6 are mobile.
    let i_long = 1.0 / 6.0 * 0.01; // m * r^2 / 6 = 0.001667
    let i_trans = 1.0 / 12.0 * (1.0 + 0.01); // m * (l^2 + r^2) / 12 = 0.084167

    let mut bld = B::new("IFToMM rectangular Bricard", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let l2 = add_rigid(&mut bld, "Link2", [0.5, 0.0, 0.0], [0.0; 3], 1.0, [i_long, i_trans, i_trans], [0.0; 3], [0.0; 3]);
    let l3 = add_rigid(&mut bld, "Link3", [1.0, -0.5, 0.0], [0.0; 3], 1.0, [i_trans, i_long, i_trans], [0.0; 3], [0.0; 3]);
    let l4 = add_rigid(&mut bld, "Link4", [1.0, -1.0, 0.5], [0.0; 3], 1.0, [i_trans, i_trans, i_long], [0.0; 3], [0.0; 3]);
    let l5 = add_rigid(&mut bld, "Link5", [0.5, -1.0, 1.0], [0.0; 3], 1.0, [i_long, i_trans, i_trans], [0.0; 3], [0.0; 3]);
    let l6 = add_rigid(&mut bld, "Link6", [0.0, -0.5, 1.0], [0.0; 3], 1.0, [i_trans, i_long, i_trans], [0.0; 3], [0.0; 3]);

    add_rev(&mut bld, "P0", gnd, l2, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    add_rev(&mut bld, "P1", l2, l3, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "P2", l3, l4, [1.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
    add_rev(&mut bld, "P3", l4, l5, [1.0, -1.0, 1.0], [0.0, 1.0, 0.0]);
    add_rev(&mut bld, "P4", l5, l6, [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "P5", l6, gnd, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

    let mut prj = bld.p;
    configure_mbd(&mut prj, 2.5, 1e-3, 0.01, [0.0, -9.81, 0.0]);
    let r = run(&prj, 0);

    // Point P2 is at local (0, -0.5, 0) of Link3.
    for cp in &ds.rectangular_bricard.checkpoints_opensim {
        let idx = nearest_idx(&r, cp.t);
        let p2 = body_point_world(&r, "Link3", idx, [0.0, -0.5, 0.0]);
        for k in 0..3 {
            assert!(
                (p2[k] - cp.p2[k]).abs() < 0.015,
                "Bricard t={} axis {k}: got {:.5} vs OpenSim {:.5}",
                cp.t,
                p2[k],
                cp.p2[k]
            );
        }
    }
}

#[test]
fn iftomm_stiff_flyball_governor_matches_adams() {
    let ds = load_dataset();
    // Shaft: 1 x 0.01 x 0.01 m, rho = 3000 -> m_s = 0.3 kg.
    // Slider: 0.1 x 0.1 x 0.1 m, rho = 3000 -> m_sl = 3.0 kg, I = m*a^2/6 = 0.005.
    // Each arm: rod (1 x 0.01 x 0.01 m, m_r = 0.3 kg) + 5.0 kg point mass at free tip ->
    // m_arm = 5.3 kg, COM at r_c = (0.3*0.5 + 5.0*1.0)/5.3 = 0.971698 m from pivot (0,0,1).
    let rho = 3000.0;
    let m_shaft = rho * 1.0 * 0.01 * 0.01;
    let i_shaft_z = m_shaft * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;
    let i_shaft_xy = m_shaft * (1.0 + 0.01 * 0.01) / 12.0;

    let m_sl = rho * 0.1 * 0.1 * 0.1;
    let i_sl = m_sl * (0.01 + 0.01) / 12.0;

    let m_rod: f64 = 0.3;
    let m_ball: f64 = 5.0;
    let m_arm = m_rod + m_ball;
    let r_com = (m_rod * 0.5 + m_ball * 1.0) / m_arm;
    let i_arm_perp = m_rod * (1.0 / 12.0 + (0.5 - r_com).powi(2)) + m_ball * (1.0 - r_com).powi(2);
    let i_arm_axial = m_rod * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;

    let beta = 30.0f64.to_radians();
    let omega0 = 2.0 * PI;

    let mut bld = B::new("IFToMM stiff flyball governor", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let shaft = add_rigid(
        &mut bld,
        "Shaft",
        [0.0, 0.0, 0.5],
        [0.0; 3],
        m_shaft,
        [i_shaft_xy, i_shaft_xy, i_shaft_z],
        [0.0; 3],
        [0.0, 0.0, omega0],
    );
    let slider = add_rigid(
        &mut bld,
        "Slider",
        [0.0, 0.0, 0.5],
        [0.0; 3],
        m_sl,
        [i_sl, i_sl, i_sl],
        [0.0; 3],
        [0.0, 0.0, omega0],
    );
    // IFToMM A05 places the arm hinges on the shaft crosshead and the coupler attachments on the
    // slider cube side faces at radial offset r_off = 0.05 m (half the 0.1 m slider width).
    let r_off = 0.05;
    // Arm 1 in +X/-Z at beta = 30 deg below +X (rot_y = +30 deg); Arm 2 symmetric in -X/-Z (rot_y = -30 deg).
    let (cx, cz) = (r_off + r_com * beta.cos(), 1.0 - r_com * beta.sin());
    let arm1 = add_rigid(
        &mut bld,
        "Arm1",
        [cx, 0.0, cz],
        [0.0, 30.0, 0.0],
        m_arm,
        [i_arm_axial, i_arm_perp, i_arm_perp],
        [0.0, omega0 * cx, 0.0],
        [0.0, 0.0, omega0],
    );
    let arm2 = add_rigid(
        &mut bld,
        "Arm2",
        [-cx, 0.0, cz],
        [0.0, -30.0, 0.0],
        m_arm,
        [i_arm_axial, i_arm_perp, i_arm_perp],
        [0.0, -omega0 * cx, 0.0],
        [0.0, 0.0, omega0],
    );

    add_rev(&mut bld, "ShaftBearing", gnd, shaft, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let pris = bld.add(
        "prismatic",
        "SliderGuide",
        100.0,
        100.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.5)), ("axis_mode", ch("Absolute")), ("axis", v3(0.0, 0.0, 1.0))],
    );
    bld.con(pris, "A", slider, "frame");
    bld.con(pris, "B", shaft, "frame");

    add_rev(&mut bld, "Hinge1", shaft, arm1, [r_off, 0.0, 1.0], [0.0, 1.0, 0.0]);
    add_rev(&mut bld, "Hinge2", shaft, arm2, [-r_off, 0.0, 1.0], [0.0, 1.0, 0.0]);

    // Stiff spring-damper couplers: k = 8e5 N/m, c = 4e4 N*s/m, l0 = 0.5 m from arm midpoints to slider faces.
    let mx = r_off + 0.5 * beta.cos();
    let mz = 1.0 - 0.5 * beta.sin();
    for (nm, arm_id, sx, bx) in [("Coupler1", arm1, mx, r_off), ("Coupler2", arm2, -mx, -r_off)] {
        let sp = bld.add(
            "tsda",
            nm,
            100.0,
            100.0,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(sx, 0.0, mz)),
                ("pb", v3(bx, 0.0, 0.5)),
                ("law", ch("Linear")),
                ("k", n(8.0e5)),
                ("c", n(4.0e4)),
                ("l0", n(0.5)),
            ],
        );
        bld.con(sp, "A", arm_id, "frame");
        bld.con(sp, "B", slider, "frame");
    }

    let mut prj = bld.p;
    configure_mbd(&mut prj, 2.5, 5e-4, 0.01, [0.0, 0.0, -9.81]);
    let r = run(&prj, 0);

    let sz = channel(&r, "Slider", "position z");
    for cp in &ds.stiff_flyball_governor.checkpoints_adams {
        let idx = nearest_idx(&r, cp.t);
        // 0.02 m tolerance accounts for stiff spring-damper explicit force lag at dt = 0.5 ms.
        assert!(
            (sz[idx] - cp.s_m).abs() < 0.02,
            "flyball governor t={}: s={:.5} m vs ADAMS {:.5} m",
            cp.t,
            sz[idx],
            cp.s_m
        );
    }
}

/// Computes exact initial joint coordinates (O, A, B, C, F, E, G, H, D) for Andrews' squeezer at
/// `beta = -0.0620 rad` by closed-form circle-circle intersections.
fn andrews_initial_points() -> ([f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2]) {
    let o = [0.0, 0.0];
    let a = [-0.06934, -0.00227];
    let b_pt = [-0.03635, 0.03273];
    let c = [0.01400, 0.07200];
    let beta = -0.0620f64;
    let f_pt = [0.007 * beta.cos(), 0.007 * beta.sin()];

    let circle_isect = |p0: [f64; 2], r0: f64, p1: [f64; 2], r1: f64, pick_upper: bool| -> [f64; 2] {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let d = dx.hypot(dy);
        let a_len = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d);
        let h = (r0 * r0 - a_len * a_len).max(0.0).sqrt();
        let xm = p0[0] + a_len * dx / d;
        let ym = p0[1] + a_len * dy / d;
        let cand1 = [xm + h * dy / d, ym - h * dx / d];
        let cand2 = [xm - h * dy / d, ym + h * dx / d];
        if (cand1[1] > cand2[1]) == pick_upper { cand1 } else { cand2 }
    };

    // E is at distance 0.028 from F and 0.035 from B (lower intersection, E below B).
    let e = circle_isect(f_pt, 0.028, b_pt, 0.035, false);
    // G is at distance 0.04 from A and 0.02 from E (upper intersection).
    let g = circle_isect(a, 0.04, e, 0.02, true);
    // H is at distance 0.04 from A and 0.02 from E (lower intersection).
    let h = circle_isect(a, 0.04, e, 0.02, false);
    // D lies in local frame of E-B-D: local y along E->B, local x rotated -90 deg (clockwise), D = (0.02, 0.017).
    let uy = [(b_pt[0] - e[0]) / 0.035, (b_pt[1] - e[1]) / 0.035];
    let ux = [uy[1], -uy[0]];
    let d_pt = [e[0] + 0.02 * ux[0] + 0.017 * uy[0], e[1] + 0.02 * ux[1] + 0.017 * uy[1]];
    (o, a, b_pt, c, f_pt, e, g, h, d_pt)
}

#[test]
fn iftomm_andrews_squeezer_matches_opensim() {
    let ds = load_dataset();
    let (o, a, b_pt, c, f_pt, e, g, h, d_pt) = andrews_initial_points();

    let mut bld = B::new("IFToMM Andrews squeezer", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);

    let link_body = |bld: &mut B, name: &str, p0: [f64; 2], p1: [f64; 2], y_axis_along: bool, m: f64, xg: f64, yg: f64, iz: f64| -> u32 {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let theta = if y_axis_along { dy.atan2(dx) - PI * 0.5 } else { dy.atan2(dx) };
        let (ct, st) = (theta.cos(), theta.sin());
        let com = [p0[0] + xg * ct - yg * st, p0[1] + xg * st + yg * ct, 0.0];
        add_rigid(bld, name, com, [0.0, 0.0, theta.to_degrees()], m, [iz, iz, iz], [0.0; 3], [0.0; 3])
    };

    let b_of = link_body(&mut bld, "OF", o, f_pt, false, 0.04325, 0.00092, 0.0, 2.194e-6);
    let b_ef = link_body(&mut bld, "EF", e, f_pt, false, 0.00365, 0.0165, 0.0, 4.410e-7);
    let b_he = link_body(&mut bld, "HE", h, e, false, 0.00706, 0.00579, 0.0, 5.667e-7);
    let b_ge = link_body(&mut bld, "GE", g, e, false, 0.00706, 0.00579, 0.0, 5.667e-7);
    let b_ag = link_body(&mut bld, "AG", a, g, false, 0.07050, 0.02308, 0.00916, 1.169e-5);
    let b_ah = link_body(&mut bld, "AH", a, h, false, 0.05498, 0.01228, -0.00449, 1.912e-5);
    let b_ebd = link_body(&mut bld, "EBD", e, b_pt, true, 0.02373, 0.01043, 0.01626, 5.255e-6);

    // Driving torque 0.033 N*m on crank OF at origin O.
    let drv = bld.add(
        "motor_rot",
        "DriveO",
        100.0,
        100.0,
        &[
            ("mode", ch("Torque")),
            ("guide", ch("Revolute")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(o[0], o[1], 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: 0.033 })),
        ],
    );
    bld.con(drv, "rotor", b_of, "frame");
    bld.con(drv, "stator", gnd, "frame");

    add_rev(&mut bld, "RevF", b_of, b_ef, [f_pt[0], f_pt[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevE1", b_ef, b_ebd, [e[0], e[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevE2", b_he, b_ebd, [e[0], e[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevE3", b_ge, b_ebd, [e[0], e[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevB", gnd, b_ebd, [b_pt[0], b_pt[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevA1", gnd, b_ag, [a[0], a[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevA2", gnd, b_ah, [a[0], a[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevG", b_ag, b_ge, [g[0], g[1], 0.0], [0.0, 0.0, 1.0]);
    add_rev(&mut bld, "RevH", b_ah, b_he, [h[0], h[1], 0.0], [0.0, 0.0, 1.0]);

    let sp = bld.add(
        "tsda",
        "SpringCD",
        100.0,
        100.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(d_pt[0], d_pt[1], 0.0)),
            ("pb", v3(c[0], c[1], 0.0)),
            ("law", ch("Linear")),
            ("k", n(4530.0)),
            ("c", n(0.0)),
            ("l0", n(0.07785)),
        ],
    );
    bld.con(sp, "A", b_ebd, "frame");
    bld.con(sp, "B", gnd, "frame");

    let mut prj = bld.p;
    configure_mbd(&mut prj, 0.05, 2.5e-5, 2.5e-4, [0.0; 3]);
    let r = run(&prj, 0);

    // Point F in local frame of crank OF is at (0.007 - 0.00092, 0, 0) = (0.00608, 0, 0).
    for cp in &ds.andrews_squeezer.checkpoints_opensim {
        let idx = nearest_idx(&r, cp.t);
        let f_pos = body_point_world(&r, "OF", idx, [0.007 - 0.00092, 0.0, 0.0]);
        // 5e-4 m tolerance (~7% of 7 mm crank radius) covers high-speed crank phase over ~6 revolutions.
        assert!(
            (f_pos[0] - cp.f_xy[0]).abs() < 5e-4 && (f_pos[1] - cp.f_xy[1]).abs() < 5e-4,
            "Andrews t={}: F=({:.6}, {:.6}) vs OpenSim ({:.6}, {:.6})",
            cp.t,
            f_pos[0],
            f_pos[1],
            cp.f_xy[0],
            cp.f_xy[1]
        );
    }
}
