//! Four-axis articulated robot arm guiding a flexible ANCF cable harness between base and end-effector.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

const H0: f64 = 0.20; // turret height to shoulder pitch axis [m]
const L1: f64 = 0.50; // upper arm length [m]
const L2: f64 = 0.40; // forearm length [m]
const L3: f64 = 0.12; // end-effector length [m]
const Y_CABLE: f64 = 0.06; // lateral offset of cable harness along +Y [m]
const L_CABLE: f64 = 0.88; // unstretched cable arc length [m]
const D_CABLE: f64 = 0.008; // cable diameter [m]
const E_CABLE: f64 = 1.5e8; // effective cable jacket/conductor bending modulus [Pa]
const RHO_CABLE: f64 = 1800.0; // effective cable density [kg/m^3]
const G: f64 = 9.81;

/// Solves 2*a*sinh(span / (2*a)) = arc_len for catenary parameter `a` and returns `(a, sag)`.
fn catenary_params(span: f64, arc_len: f64) -> (f64, f64) {
    let ratio = (arc_len / span).max(1.0 + 1e-9);
    // Newton solve for u = span / (2*a) in sinh(u) / u = ratio
    let mut u = (6.0 * (ratio - 1.0)).sqrt().max(1e-4);
    for _ in 0..40 {
        let f = u.sinh() / u - ratio;
        let df = (u * u.cosh() - u.sinh()) / (u * u);
        let du = f / df;
        u -= du;
        if du.abs() < 1e-13 {
            break;
        }
    }
    let a = span / (2.0 * u);
    let sag = a * (u.cosh() - 1.0);
    (a, sag)
}

/// Samples `n_pts` points along an inextensible catenary hanging between level anchors at height `z0`.
fn catenary_points(x0: f64, x1: f64, y: f64, z0: f64, arc_len: f64, n_pts: usize) -> Vec<[f64; 3]> {
    let span = x1 - x0;
    let (a, sag) = catenary_params(span, arc_len);
    let xm = 0.5 * (x0 + x1);
    let z_low = z0 - sag;
    (0..n_pts)
        .map(|k| {
            let s = k as f64 / (n_pts - 1) as f64;
            let x = x0 + span * s;
            let z = z_low + a * (((x - xm) / a).cosh() - 1.0);
            [x, y, z]
        })
        .collect()
}

pub fn build() -> Project {
    // Initial home pose: exact 3-4-5 upper arm triangle (sin = 0.8, cos = 0.6) so elbow, wrist, and TCP start at z = 0.60 m.
    let q2_0 = 0.8_f64.atan2(0.6); // 53.1301 deg
    let shoulder = [0.0, 0.0, H0];
    let elbow = [L1 * q2_0.cos(), 0.0, H0 + L1 * q2_0.sin()]; // (0.30, 0.0, 0.60)
    let wrist = [elbow[0] + L2, 0.0, elbow[2]]; // (0.70, 0.0, 0.60)
    let ee_com = [wrist[0] + 0.5 * L3, 0.0, wrist[2]]; // (0.76, 0.0, 0.60)
    let tcp_0 = [wrist[0] + L3, 0.0, wrist[2]]; // (0.82, 0.0, 0.60)

    // Smooth joint-angle displacements from t = 0.4 s to 1.6 s (then held steady to 2.4 s):
    let dq1 = 45.0_f64.to_radians(); // base yaw +45 deg about +Z
    let dq2 = (-15.0_f64).to_radians(); // shoulder pitch -15 deg (about -Y)
    let dq3 = 25.0_f64.to_radians(); // elbow pitch +25 deg (about -Y)
    let dq4 = (-10.0_f64).to_radians(); // wrist pitch -10 deg (keeps EndEffector horizontal)

    // Exact analytic forward kinematics at the target pose:
    let th1_f = q2_0 + dq2;
    let th2_f = dq2 + dq3; // +10 deg
    let r_w = L1 * th1_f.cos() + L2 * th2_f.cos();
    let z_w = H0 + L1 * th1_f.sin() + L2 * th2_f.sin();
    let r_c4 = r_w + 0.5 * L3;
    let r_tcp = r_w + L3;
    let tcp_f = [r_tcp * dq1.cos(), r_tcp * dq1.sin(), z_w];
    let p_a = [0.0, Y_CABLE, ee_com[2]];
    let p_b_f = [r_c4 * dq1.cos() - Y_CABLE * dq1.sin(), r_c4 * dq1.sin() + Y_CABLE * dq1.cos(), z_w];

    // Exact inextensible catenary checks at home and target poses:
    let span_0 = ee_com[0] - p_a[0];
    let (a_0, sag_0) = catenary_params(span_0, L_CABLE);
    let z_mid_0 = p_a[2] - sag_0;
    let span_f = ((p_b_f[0] - p_a[0]).powi(2) + (p_b_f[1] - p_a[1]).powi(2)).hypot(p_b_f[2] - p_a[2]);
    let (a_f, sag_f) = catenary_params(span_f, L_CABLE);
    let area = std::f64::consts::FRAC_PI_4 * D_CABLE * D_CABLE;
    let w_lin = RHO_CABLE * area * G;
    let h_tens_0 = w_lin * a_0;
    let h_tens_f = w_lin * a_f;

    let mut b = B::new(
        "Four-axis robot arm with flexible ANCF cable harness",
        &format!(
            "A 4-DOF articulated robot arm (turret yaw J1, shoulder pitch J2, elbow pitch J3, wrist pitch J4; \
             L1 = {L1:.2} m, L2 = {L2:.2} m, L3 = {L3:.2} m) carries a flexible 8 mm ANCF cable harness \
             (ChElementCableANCF, L = {L_CABLE:.2} m, E = 150 MPa, ρ = 1800 kg/m³, 20 elements) pinned between \
             the fixed base at (0, {Y_CABLE:.2}, 0.60) m and the end-effector at a {Y_CABLE:.2} m lateral offset, \
             solved monolithically in Chrono. The arm dwells at home for 0.4 s so the harness settles under gravity, \
             executes smooth minimum-velocity-boundary steps on all four angle-controlled Rotary Motors \
             (Δq1 = +45°, Δq2 = −15°, Δq3 = +25°, Δq4 = −10°, keeping the end-effector level) from 0.4 s to 1.6 s, \
             and holds the target pose until 1.8 s. Analytic checks: (1) during the initial dwell over level span \
             S0 = {span_0:.2} m, the inextensible catenary 2a·sinh(S0/(2a)) = L gives a0 = {a_0:.3} m, static sag \
             f0 = a0·(cosh(S0/(2a0)) − 1) = {:.1} mm (midpoint z = {z_mid_0:.3} m) and horizontal tension \
             H0 = w·a0 = {h_tens_0:.3} N (w = {w_lin:.3} N/m); (2) exact forward kinematics places 'ToolProbe' \
             from ({:.3}, 0.000, {:.3}) m at home to ({:.3}, {:.3}, {:.3}) m at target; (3) the longer target \
             anchor chord S1 = {span_f:.3} m < L keeps the harness slack while tightening the catenary \
             (inextensible sag f1 ≈ {:.1} mm, tension H1 ≈ {h_tens_f:.3} N).",
            sag_0 * 1e3,
            tcp_0[0],
            tcp_0[2],
            tcp_f[0],
            tcp_f[1],
            tcp_f[2],
            sag_f * 1e3,
        ),
    );

    let base = b.add("ground", "Base", 60.0, 200.0, &[]);
    let floor = b.add("floor", "Floor", 60.0, 360.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.35, 0.15, -0.03], [1.40, 1.20, 0.06], [0.0; 3]));
    // Grounded cable support mast reaching up to the ANCF harness base anchor at (0, 0.06, 0.60) m
    let mast = b.add("body", "CableMast", 60.0, 460.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(
        mast,
        GeometryAsset {
            name: "CableMast".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([-0.08, Y_CABLE, 0.30]),
                    size: pv3([0.04, 0.04, 0.60]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.04, Y_CABLE, 0.60]),
                    size: pv3([0.10, 0.04, 0.03]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.04, 0.02, 0.01]),
                    size: pv3([0.24, 0.22, 0.02]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(mast).unwrap().material = Some("steel_s355".into());

    let turret = b.add("body", "Turret", 300.0, 200.0, &[("mass", n(6.0)), ("pos", v3(0.0, 0.0, 0.5 * H0))]);
    b.set_geom(turret, cyl_asset("Turret", [0.0, 0.0, -0.5 * H0], [0.0, 0.0, 0.5 * H0], 0.07));
    b.p.comp_mut(turret).unwrap().material = Some("steel_s355".into());

    let upper = b.add(
        "body",
        "UpperArm",
        540.0,
        200.0,
        &[
            ("mass", n(4.5)),
            ("pos", v3(0.5 * elbow[0], 0.0, H0 + 0.5 * (elbow[2] - H0))),
            ("rot", v3(0.0, -q2_0.to_degrees(), 0.0)),
        ],
    );
    b.set_geom(upper, box_asset("UpperArm", [0.0; 3], [L1, 0.07, 0.07], [0.0; 3]));
    b.p.comp_mut(upper).unwrap().material = Some("al_6061_t6".into());

    let forearm = b.add("body", "Forearm", 780.0, 200.0, &[("mass", n(3.0)), ("pos", v3(elbow[0] + 0.5 * L2, 0.0, elbow[2]))]);
    b.set_geom(forearm, box_asset("Forearm", [0.0; 3], [L2, 0.06, 0.06], [0.0; 3]));
    b.p.comp_mut(forearm).unwrap().material = Some("steel_aisi304".into());

    let ee = b.add("body", "EndEffector", 1020.0, 200.0, &[("mass", n(1.5)), ("pos", v3(ee_com[0], ee_com[1], ee_com[2]))]);
    // End-effector housing + side cable clamp lug reaching y = Y_CABLE (0.06 m)
    b.set_geom(
        ee,
        GeometryAsset {
            name: "EndEffector".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.0, 0.0]),
                    size: pv3([L3, 0.07, 0.05]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.5 * Y_CABLE + 0.018, 0.0]),
                    size: pv3([0.036, Y_CABLE, 0.032]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(ee).unwrap().material = Some("cfrp_t300_epoxy".into());

    let j1 = b.add(
        "motor_rot",
        "J1",
        180.0,
        200.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Step { t0: 0.4, y0: 0.0, t1: 1.6, y1: dq1 })),
        ],
    );
    let j2 = b.add(
        "motor_rot",
        "J2",
        420.0,
        200.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(shoulder[0], shoulder[1], shoulder[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.4, y0: 0.0, t1: 1.6, y1: dq2 })),
        ],
    );
    let j3 = b.add(
        "motor_rot",
        "J3",
        660.0,
        200.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(elbow[0], elbow[1], elbow[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.4, y0: 0.0, t1: 1.6, y1: dq3 })),
        ],
    );
    let j4 = b.add(
        "motor_rot",
        "J4",
        900.0,
        200.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(wrist[0], wrist[1], wrist[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.4, y0: 0.0, t1: 1.6, y1: dq4 })),
        ],
    );

    let cable_pts = catenary_points(p_a[0], ee_com[0], Y_CABLE, p_a[2], L_CABLE, 21);
    let p_mid = cable_pts[cable_pts.len() / 2];
    let harness = b.add(
        "fe_line",
        "Harness",
        540.0,
        360.0,
        &[
            ("element", ch("ANCF cable")),
            ("d", n(D_CABLE)),
            ("E", n(E_CABLE)),
            ("rho", n(RHO_CABLE)),
            ("beta", n(5e-3)),
        ],
    );
    let mut cable_asset = line_asset(cable_pts, vec![near_iface("mid", p_mid)], L_CABLE / 20.0);
    cable_asset.name = "Harness".into();
    b.set_geom(harness, cable_asset);

    let tool_probe = b.add("point_probe", "ToolProbe", 1160.0, 200.0, &[("point", v3(0.5 * L3, 0.0, 0.0))]);
    let mid_probe = b.add("point_probe", "MidCableProbe", 540.0, 480.0, &[]);

    b.con(j1, "rotor", turret, "frame");
    b.con(j1, "stator", base, "frame");
    b.con(j2, "rotor", upper, "frame");
    b.con(j2, "stator", turret, "frame");
    b.con(j3, "rotor", forearm, "frame");
    b.con(j3, "stator", upper, "frame");
    b.con(j4, "rotor", ee, "frame");
    b.con(j4, "stator", forearm, "frame");

    b.con(harness, "end A", base, "frame");
    b.con(harness, "end B", ee, "frame");
    b.con(tool_probe, "at", ee, "frame");
    b.con(mid_probe, "at", harness, "mid");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.8;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -G];
    s.integrator = Integrator::Hht;
    if LinearSolver::PardisoMkl.available() {
        s.solver = Some(LinearSolver::PardisoMkl);
    } else {
        s.solver_qr = true;
    }
    b.p
}
