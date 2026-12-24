//! Parallel closed-loop bipedal leg with proximal pushrod knee and ankle four-bar linkages and foot-ground contact.
use crate::prelude::*;
use std::f64::consts::PI;

// Leg geometry [m] and masses [kg]:
// Equal thigh and shank lengths (L = 0.40 m) with symmetric initial bend (+20 deg / -20 deg) keep the
// ankle directly below the hip (x_ankle = 0) at every squat depth when dq_knee = -2*dq_hip and dq_ankle = +dq_hip.
const L_LINK: f64 = 0.40; // thigh and shank length
const TH0_DEG: f64 = 20.0; // initial thigh forward angle from -Z (shank = -20 deg)
const H_FOOT: f64 = 0.04; // foot thickness (ankle height above floor at z = 0)

// Closed-loop four-bar pushrod lever arms [m] (perpendicular to parent link at t = 0):
// Neutral transmission ratio d(beta)/d(alpha) = r_crank / r_horn = 2/3 = 0.6667 (1.5x torque multiplication).
const R_KC: f64 = 0.08; // knee actuator crank arm mounted at the hip on Thigh
const R_KH: f64 = 0.12; // knee follower horn on Shank
const R_AC: f64 = 0.06; // ankle actuator crank arm mounted at the knee on Shank
const R_AH: f64 = 0.09; // ankle follower horn on Foot

const M_PELVIS: f64 = 8.0;
const M_THIGH: f64 = 3.0;
const M_SHANK: f64 = 2.0;
const M_FOOT: f64 = 1.0;
const M_KCRANK: f64 = 0.25;
const M_ACRANK: f64 = 0.18;
const M_TOTAL: f64 = M_PELVIS + M_THIGH + M_SHANK + M_FOOT + M_KCRANK + M_ACRANK; // 14.43 kg

// Cyclic squat motion: 1.5 cycles over 3.0 s (f = 0.5 Hz), peak hip flexion +18 deg (knee -36 deg, ankle +18 deg).
const SQUAT_HIP_DEG: f64 = 18.0;
const SQUAT_FREQ: f64 = 0.5;
const T_END: f64 = 3.0;
const TAB_DT: f64 = 0.01;

/// Exact four-bar loop closure for a pushrod connecting a crank of radius `r1` and a follower horn of
/// radius `r2`, both starting perpendicular to a ground link of length `l`.
/// Returns `(beta, dbeta_dalpha)` for input crank rotation `alpha` [rad].
fn solve_fourbar(alpha: f64, r1: f64, r2: f64, l: f64) -> (f64, f64) {
    let l_rod2 = (r2 - r1).powi(2) + l * l;
    let mut beta = alpha * (r1 / r2);
    for _ in 0..30 {
        let dx = r1 * alpha.cos() - r2 * beta.cos();
        let dz = l + r2 * beta.sin() - r1 * alpha.sin();
        let f = dx * dx + dz * dz - l_rod2;
        let df = 2.0 * dx * (r2 * beta.sin()) + 2.0 * dz * (r2 * beta.cos());
        beta -= f / df;
    }
    let dx = r1 * alpha.cos() - r2 * beta.cos();
    let dz = l + r2 * beta.sin() - r1 * alpha.sin();
    let tr = (dx * r1 * alpha.sin() + dz * r1 * alpha.cos()) / (dx * r2 * beta.sin() + dz * r2 * beta.cos());
    (beta, tr)
}

/// Inverse four-bar closure: exact crank angle `alpha` [rad] that achieves follower angle `beta_target` [rad].
fn invert_fourbar(beta_target: f64, r1: f64, r2: f64, l: f64) -> f64 {
    let mut alpha = beta_target * (r2 / r1);
    for _ in 0..30 {
        let (beta, tr) = solve_fourbar(alpha, r1, r2, l);
        alpha -= (beta - beta_target) / tr;
    }
    alpha
}

/// Tabulated actuator angles `[t, q]` for HipMotor, KneeDrive and AnkleDrive over a smooth squat cycle.
fn squat_tables() -> (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = ((T_END / TAB_DT).round() as usize).max(1);
    let qh_max = SQUAT_HIP_DEG.to_radians();
    let mut hip = Vec::with_capacity(n + 1);
    let mut knee_crank = Vec::with_capacity(n + 1);
    let mut ankle_crank = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f64) * TAB_DT;
        let s = 0.5 * (1.0 - (2.0 * PI * SQUAT_FREQ * t).cos()); // smooth 0 -> 1 -> 0, zero start velocity
        let dq_h = qh_max * s;
        let dq_k = -2.0 * dq_h;
        let dq_a = dq_h;
        let ak = invert_fourbar(dq_k, R_KC, R_KH, L_LINK);
        let aa = invert_fourbar(dq_a, R_AC, R_AH, L_LINK);
        hip.push([t, dq_h]);
        knee_crank.push([t, ak]);
        ankle_crank.push([t, aa]);
    }
    (hip, knee_crank, ankle_crank)
}

/// Test stand: a floor plate with bolt heads, the guide post with its rail and an end stop.
fn stand_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Floor plate", block([0.04, 0.0, 0.015], [0.24, 0.24, 0.03])),
        ("Post", block([0.0, 0.0, 0.48], [0.05, 0.06, 0.96])),
        ("Guide rail", block([0.029, 0.0, 0.53], [0.01, 0.024, 0.82])),
        ("End stop", block([0.008, 0.0, 0.968], [0.07, 0.08, 0.016])),
    ];
    for (name, x, y) in [("Bolt 1", -0.055, 0.095), ("Bolt 2", -0.055, -0.095), ("Bolt 3", 0.135, 0.095), ("Bolt 4", 0.135, -0.095)]
    {
        shapes.push((name, cyl([x, y, 0.028], [x, y, 0.04], 0.012)));
    }
    cad_union("TestStand", shapes)
}

/// Pelvis about the hip axis: the carriage on the test-stand post, a side arm and the hip drive beside the thigh.
fn pelvis_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_union(
        "Pelvis",
        vec![
            ("Carriage", block([-0.18, 0.0, 0.0], [0.09, 0.11, 0.12])),
            ("Side arm", block([-0.085, -0.064, 0.0], [0.17, 0.028, 0.075])),
            ("Arm root", block([-0.145, -0.045, 0.0], [0.05, 0.04, 0.095])),
            ("Hip drive", cyl([0.0, -0.092, 0.0], [0.0, -0.04, 0.0], 0.062)),
            ("Drive cap", cyl([0.0, -0.104, 0.0], [0.0, -0.09, 0.0], 0.036)),
        ],
    )
}

/// Thigh along local Z (hip at +L/2): hip hub with the shaft of the knee drive, a tapered beam and the knee fork.
fn thigh_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * L_LINK;
    let beam = GeomOp::Cone { a: pv3([0.0, 0.0, h]), b: pv3([0.0, 0.0, -h + 0.045]), ra: pnum(0.028), rb: pnum(0.022) };
    cad_union(
        "Thigh",
        vec![
            ("Hip hub", cyl([0.0, -0.038, h], [0.0, 0.04, h], 0.034)),
            ("Hip shaft", cyl([0.0, 0.0, h], [0.0, 0.058, h], 0.016)),
            ("Beam", beam),
            ("Fork bridge", cyl([0.0, -0.034, -h + 0.045], [0.0, 0.034, -h + 0.045], 0.018)),
            ("Fork cheek left", cyl([0.0, 0.022, -h], [0.0, 0.034, -h], 0.028)),
            ("Fork cheek right", cyl([0.0, -0.034, -h], [0.0, -0.022, -h], 0.028)),
            ("Fork web left", cyl([0.0, 0.028, -h], [0.0, 0.028, -h + 0.05], 0.009)),
            ("Fork web right", cyl([0.0, -0.028, -h], [0.0, -0.028, -h + 0.05], 0.009)),
        ],
    )
}

/// Shank along local Z (knee at +L/2): knee hub and pin, the knee follower horn ending at `horn`, a tapered beam and
/// the ankle hub.
fn shank_asset(horn: [f64; 3]) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * L_LINK;
    let beam = GeomOp::Cone { a: pv3([0.0, 0.0, h]), b: pv3([0.0, 0.0, -h]), ra: pnum(0.024), rb: pnum(0.017) };
    cad_union(
        "Shank",
        vec![
            ("Knee hub", cyl([0.0, -0.02, h], [0.0, 0.02, h], 0.027)),
            ("Knee pin", cyl([0.0, -0.058, h], [0.0, 0.058, h], 0.013)),
            ("Beam", beam),
            ("Knee horn", cyl([0.0, 0.05, h], horn, 0.012)),
            ("Horn eye", cyl([horn[0], horn[1] - 0.011, horn[2]], [horn[0], horn[1] + 0.011, horn[2]], 0.016)),
            ("Ankle hub", cyl([0.0, -0.022, -h], [0.0, 0.022, -h], 0.02)),
        ],
    )
}

/// Drive crank of length `len` along local X: the shaft hub at +len/2 and the pushrod eye at -len/2.
fn crank_asset(name: &str, len: f64) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * len;
    cad_union(
        name,
        vec![
            ("Shaft hub", cyl([h, -0.012, 0.0], [h, 0.012, 0.0], 0.018)),
            ("Web", GeomOp::Box { center: pv3([0.0; 3]), size: pv3([len, 0.012, 0.018]), rot_deg: pv3([0.0; 3]) }),
            ("Pushrod eye", cyl([-h, -0.01, 0.0], [-h, 0.01, 0.0], 0.012)),
        ],
    )
}

/// Parallel closed-loop bipedal leg with pushrod knee and ankle four-bar mechanisms on a contact floor.
///
/// Analytic checks:
/// - Zero redundant constraints: 6 moving bodies (Pelvis, Thigh, Shank, Foot, KneeCrank, AnkleCrank) = 36 DOF;
///   1 prismatic guide (5) + 2 revolute joints (10) + 3 angle motors (18) + 2 pushrod distance constraints (2) = 35
///   independent constraints, leaving 1 global vertical heave DOF supported by Foot-on-Floor SMC contact.
/// - Four-bar transmission ratios:
///   * Standing (alpha = 0): d(q_knee)/d(alpha_k) = r_kc / r_kh = 0.08 / 0.12 = 0.6667 (1.50x torque gain);
///     d(q_ankle)/d(alpha_a) = r_ac / r_ah = 0.06 / 0.09 = 0.6667.
///   * Peak squat (t = 1.0 s): KneeDrive alpha_k = -59.06 deg drives KneeJoint = -36.00 deg (instantaneous ratio 0.4746);
///     AnkleDrive alpha_a = +27.80 deg drives AnkleJoint = +18.00 deg (instantaneous ratio 0.6104).
/// - Pelvis heave on flat foot contact: z_hip(t) = H_foot + 2*L*cos(20 deg + dq_h(t)), descending from 0.7918 m
///   at standing to 0.6704 m at peak squat (exact vertical stroke -0.1213 m, zero foot slip).
/// - FP64 maximal-coordinate loop closure: KneePushrod | constraint violation and AnklePushrod | constraint violation
///   remain below 1e-11 m (zero loop-closure drift throughout the squat cycles).
pub fn build() -> Project {
    let th0 = TH0_DEG.to_radians();
    let s0 = th0.sin();
    let c0 = th0.cos();

    let ankle_pos = [0.0, 0.0, H_FOOT];
    let knee_pos = [L_LINK * s0, 0.0, H_FOOT + L_LINK * c0];
    let hip_pos = [0.0, 0.0, H_FOOT + 2.0 * L_LINK * c0];

    let th_pk = (TH0_DEG + SQUAT_HIP_DEG).to_radians();
    let z_hip_pk = H_FOOT + 2.0 * L_LINK * th_pk.cos();
    let ak_pk = invert_fourbar((-2.0 * SQUAT_HIP_DEG).to_radians(), R_KC, R_KH, L_LINK);
    let (_, tr_k_pk) = solve_fourbar(ak_pk, R_KC, R_KH, L_LINK);
    let aa_pk = invert_fourbar(SQUAT_HIP_DEG.to_radians(), R_AC, R_AH, L_LINK);
    let (_, tr_a_pk) = solve_fourbar(aa_pk, R_AC, R_AH, L_LINK);
    let l_rod_k = (R_KH - R_KC).hypot(L_LINK);
    let l_rod_a = (R_AH - R_AC).hypot(L_LINK);
    let weight = M_TOTAL * 9.81;

    let desc = format!(
        "Parallel closed-loop bipedal leg mechanism (Pelvis 8 kg on a vertical prismatic bench guide, \
         Thigh 3 kg / 0.40 m, Shank 2 kg / 0.40 m, Foot 1 kg in SMC Hertz contact on a rigid Floor; total \
         mass {M_TOTAL:.2} kg, weight {weight:.1} N) showcasing Chrono's exact FP64 maximal-coordinate \
         closed-loop constraint satisfaction. Instead of distal knee and ankle actuators, two proximal \
         four-bar pushrod linkages close kinematic loops across the thigh and shank: KneeDrive (mounted at \
         the hip on Thigh) turns KneeCrank (r = 0.08 m) to push Shank's knee horn (r = 0.12 m) through \
         KneePushrod (Distance Constraint, L = {l_rod_k:.4} m), and AnkleDrive (mounted at the knee on Shank) \
         turns AnkleCrank (r = 0.06 m) to drive Foot's heel horn (r = 0.09 m) through AnklePushrod \
         (Distance Constraint, L = {l_rod_a:.4} m). Both loops have zero redundant constraints (35 independent \
         constraints on 36 body DOFs, leaving vertical pelvis heave supported by floor contact). The actuators \
         execute 1.5 smooth 0.5 Hz squat cycles (hip 0 -> +18 deg, knee 0 -> -36 deg, ankle 0 -> +18 deg). \
         Analytic checks: (1) four-bar transmission ratio d(beta)/d(alpha) = 0.6667 (2/3, 1.50x torque gain) \
         at standing for both loops, evolving nonlinearly to {tr_k_pk:.4} at peak knee squat \
         (KneeDrive = {ak_deg:.2} deg -> KneeJoint = -36.00 deg) and {tr_a_pk:.4} at peak ankle dorsiflexion \
         (AnkleDrive = {aa_deg:+.2} deg -> AnkleJoint = +18.00 deg); (2) Pelvis | position z descends from \
         {z0:.4} m to {z_hip_pk:.4} m (stroke {dz:.4} m) while Foot stays flat on the floor carrying ~{weight:.1} N; \
         (3) KneePushrod | constraint violation and AnklePushrod | constraint violation remain near FP64 machine \
         precision (< 1e-11 m, zero loop-closure drift). HipMotor shows a start-up torque in the first 5 ms (-458 N·m, later within ±17 N·m): plot torques from 0.05 s. Plot KneeDrive | angle vs. KneeJoint | relative rotation z, \
         Pelvis | position z, Foot | contact force z, and both pushrod constraint violation channels.",
        ak_deg = ak_pk.to_degrees(),
        aa_deg = aa_pk.to_degrees(),
        z0 = hip_pos[2],
        dz = z_hip_pk - hip_pos[2],
    );

    let mut b = B::new("Parallel closed-loop bipedal leg - pushrod knee and ankle linkages", &desc);
    b.note(
        40.0,
        20.0,
        "Two closed-loop four-bar pushrod transmissions (KneePushrod and AnklePushrod) actuate the knee and ankle from proximal cranks while SparseQR enforces exact FP64 loop closure.",
    );

    let (hip_tab, knee_tab, ankle_tab) = squat_tables();

    // Floor & vertical pelvis rail
    let floor = b.add(
        "floor",
        "Floor",
        80.0,
        460.0,
        &[("friction", n(0.8)), ("restitution", n(0.05)), ("young", n(5e6))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [2.0, 2.0, 0.10], [0.0; 3]));

    // Grounded vertical test-stand guide post behind the leg (touching Floor at z = 0)
    let stand = b.add("body", "TestStand", 80.0, 340.0, &[("fixed", yes()), ("pos", v3(-0.18, 0.0, 0.0))]);
    b.set_geom(stand, stand_asset());
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());

    let pelvis = b.add(
        "body",
        "Pelvis",
        280.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_PELVIS)),
            // of a 0.18 x 0.18 x 0.12 m box with a 0.16 x 0.09 x 0.08 m block reaching back to the post
            ("com", v3(-0.019285718, 0.0, 0.0)),
            ("inertia", v3(0.028123805, 0.045976869, 0.056424492)),
            ("pos", v3(hip_pos[0], hip_pos[1], hip_pos[2])),
        ],
    );
    b.set_geom(pelvis, pelvis_asset());
    b.p.comp_mut(pelvis).unwrap().material = Some("steel_aisi304".into());

    let guide = b.add(
        "prismatic",
        "PelvisGuide",
        140.0,
        280.0,
        &[("pos", v3(hip_pos[0], hip_pos[1], hip_pos[2])), ("axis", v3(0.0, 0.0, 1.0))],
    );

    // Thigh: starts +20 deg forward from -Z (rot_y = -20 deg)
    let thigh_com = [0.5 * (hip_pos[0] + knee_pos[0]), 0.0, 0.5 * (hip_pos[2] + knee_pos[2])];
    let thigh = b.add(
        "body",
        "Thigh",
        560.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_THIGH)),
            // of a 60 x 60 x 400 mm beam with the crank shaft boss at its top
            ("com", v3(0.0, 0.0009945943, 0.0059486536)),
            ("inertia", v3(0.043337409, 0.043223499, 0.0018752674)),
            ("inertia_xy", v3(0.0, 0.0, -0.00058251821)),
            ("pos", v3(thigh_com[0], thigh_com[1], thigh_com[2])),
            ("rot", v3(0.0, -TH0_DEG, 0.0)),
        ],
    );
    b.set_geom(thigh, thigh_asset());
    b.p.comp_mut(thigh).unwrap().material = Some("al_6061_t6".into());

    // Shank: starts -20 deg backward from -Z (rot_y = +20 deg); its knee follower horn reaches
    // kh_tip at local (-R_KH*cos 40, +0.05, 0.5*L - R_KH*sin 40).
    let shank_com = [0.5 * (knee_pos[0] + ankle_pos[0]), 0.0, 0.5 * (knee_pos[2] + ankle_pos[2])];
    let shank = b.add(
        "body",
        "Shank",
        860.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SHANK)),
            // of a 50 x 50 x 400 mm beam with the knee pin and the follower horn
            ("com", v3(-0.0021878931, 0.0021572322, 0.019884815)),
            ("inertia", v3(0.031225202, 0.031108003, 0.0014030561)),
            ("inertia_xy", v3(0.00020939686, 0.00056205503, -0.00059347912)),
            ("pos", v3(shank_com[0], shank_com[1], shank_com[2])),
            ("rot", v3(0.0, TH0_DEG, 0.0)),
        ],
    );
    let two_th0 = 2.0 * th0;
    let kh_loc = [-R_KH * two_th0.cos(), 0.05, 0.5 * L_LINK - R_KH * two_th0.sin()];
    b.set_geom(shank, shank_asset(kh_loc));
    b.p.comp_mut(shank).unwrap().material = Some("al_6061_t6".into());

    // Foot: flat sole resting on Floor (z in [0, H_FOOT]), plus elevated heel horn bracket reaching
    // AnklePushrod attachment ah_loc = (-0.03 - R_AH*cos 20, -0.05, +0.02 + R_AH*sin 20).
    let foot = b.add(
        "body",
        "Foot",
        1160.0,
        140.0,
        &[
            ("mass", n(M_FOOT)),
            ("pos", v3(0.03, 0.0, 0.5 * H_FOOT)),
            ("collide", yes()),
            ("friction", n(0.8)),
            ("restitution", n(0.05)),
            ("young", n(2e6)),
        ],
    );
    let ah_loc = [-0.03 - R_AH * c0, -0.05, 0.5 * H_FOOT + R_AH * s0];
    b.set_geom(
        foot,
        GeometryAsset {
            name: "Foot".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.0, 0.0]),
                    size: pv3([0.24, 0.11, H_FOOT]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Cylinder {
                    a: pv3([-0.03, -0.05, 0.5 * H_FOOT]),
                    b: pv3(ah_loc),
                    radius: pnum(0.011),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(foot).unwrap().material = Some("cfrp_t300_epoxy".into());

    // Serial backbone joints (all pitch axes along -Y: positive rotation swings downward link forward in +X)
    let hip_mot = b.add(
        "motor_rot",
        "HipMotor",
        420.0,
        140.0,
        &[
            ("mode", ch("Angle")),
            ("pos", v3(hip_pos[0], hip_pos[1], hip_pos[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: hip_tab })),
        ],
    );
    let knee_j = b.add(
        "revolute",
        "KneeJoint",
        710.0,
        140.0,
        &[("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])), ("axis", v3(0.0, -1.0, 0.0))],
    );
    let ankle_j = b.add(
        "revolute",
        "AnkleJoint",
        1010.0,
        140.0,
        &[("pos", v3(ankle_pos[0], ankle_pos[1], ankle_pos[2])), ("axis", v3(0.0, -1.0, 0.0))],
    );

    // ------------------------------------------------------------------ Closed Loop 1: Knee 4-bar pushrod
    // Posterior unit normal strictly perpendicular to Thigh axis u_t = [sin 20, 0, -cos 20]:
    // n_t = [-cos 20, 0, -sin 20], offset slightly in +Y (y = +0.05 m) for clean 3D visibility.
    let nt = [-c0, 0.0, -s0];
    let y_kloop = 0.05;
    let kc_tip = [hip_pos[0] + R_KC * nt[0], y_kloop, hip_pos[2] + R_KC * nt[2]];
    let kh_tip = [knee_pos[0] + R_KH * nt[0], y_kloop, knee_pos[2] + R_KH * nt[2]];
    let kc_com = [hip_pos[0] + 0.5 * R_KC * nt[0], y_kloop, hip_pos[2] + 0.5 * R_KC * nt[2]];

    let k_crank = b.add(
        "body",
        "KneeCrank",
        560.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_KCRANK)),
            ("inertia", box_inertia(M_KCRANK, [R_KC, 0.02, 0.025])),
            ("pos", v3(kc_com[0], kc_com[1], kc_com[2])),
            ("rot", v3(0.0, -TH0_DEG, 0.0)),
        ],
    );
    b.set_geom(k_crank, crank_asset("KneeCrank", R_KC));
    b.p.comp_mut(k_crank).unwrap().material = Some("brass_c360".into());

    let k_drive = b.add(
        "motor_rot",
        "KneeDrive",
        420.0,
        340.0,
        &[
            ("mode", ch("Angle")),
            ("pos", v3(hip_pos[0], y_kloop, hip_pos[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: knee_tab })),
        ],
    );
    let k_rod = b.add(
        "distance",
        "KneePushrod",
        710.0,
        340.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(kc_tip[0], kc_tip[1], kc_tip[2])),
            ("pb", v3(kh_tip[0], kh_tip[1], kh_tip[2])),
        ],
    );

    // ------------------------------------------------------------------ Closed Loop 2: Ankle 4-bar pushrod
    // Posterior unit normal strictly perpendicular to Shank axis u_s = [-sin 20, 0, -cos 20]:
    // n_s = [-cos 20, 0, +sin 20], offset slightly in -Y (y = -0.05 m) for clean 3D visibility.
    let ns = [-c0, 0.0, s0];
    let y_aloop = -0.05;
    let ac_tip = [knee_pos[0] + R_AC * ns[0], y_aloop, knee_pos[2] + R_AC * ns[2]];
    let ah_tip = [ankle_pos[0] + R_AH * ns[0], y_aloop, ankle_pos[2] + R_AH * ns[2]];
    let ac_com = [knee_pos[0] + 0.5 * R_AC * ns[0], y_aloop, knee_pos[2] + 0.5 * R_AC * ns[2]];

    let a_crank = b.add(
        "body",
        "AnkleCrank",
        860.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_ACRANK)),
            ("inertia", box_inertia(M_ACRANK, [R_AC, 0.02, 0.022])),
            ("pos", v3(ac_com[0], ac_com[1], ac_com[2])),
            ("rot", v3(0.0, TH0_DEG, 0.0)),
        ],
    );
    b.set_geom(a_crank, crank_asset("AnkleCrank", R_AC));
    b.p.comp_mut(a_crank).unwrap().material = Some("brass_c360".into());

    let a_drive = b.add(
        "motor_rot",
        "AnkleDrive",
        710.0,
        460.0,
        &[
            ("mode", ch("Angle")),
            ("pos", v3(knee_pos[0], y_aloop, knee_pos[2])),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("guide", ch("Revolute")),
            ("fn", f(FnSpec::Table { pts: ankle_tab })),
        ],
    );
    let a_rod = b.add(
        "distance",
        "AnklePushrod",
        1010.0,
        340.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(ac_tip[0], ac_tip[1], ac_tip[2])),
            ("pb", v3(ah_tip[0], ah_tip[1], ah_tip[2])),
        ],
    );

    // Wire mechanical topology
    b.con(guide, "A", pelvis, "frame");
    b.con(guide, "B", floor, "frame");
    b.con(hip_mot, "rotor", thigh, "frame");
    b.con(hip_mot, "stator", pelvis, "frame");
    b.con(knee_j, "A", shank, "frame");
    b.con(knee_j, "B", thigh, "frame");
    b.con(ankle_j, "A", foot, "frame");
    b.con(ankle_j, "B", shank, "frame");

    b.con(k_drive, "rotor", k_crank, "frame");
    b.con(k_drive, "stator", thigh, "frame");
    b.con(k_rod, "A", k_crank, "frame");
    b.con(k_rod, "B", shank, "frame");

    b.con(a_drive, "rotor", a_crank, "frame");
    b.con(a_drive, "stator", shank, "frame");
    b.con(a_rod, "A", a_crank, "frame");
    b.con(a_rod, "B", foot, "frame");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.integrator = Integrator::Hht;
    st.tol = 1e-6;
    st.max_iters = 40;
    st.contact_method = ContactMethod::Smc;
    st.contact_model = ContactModel::Hertz;
    st.solver = Some(LinearSolver::SparseQR);
    st.gravity = [0.0, 0.0, -9.81];
    st.t_end = T_END;
    st.dt = 5e-4;
    st.out_dt = 5e-3;
    b.p
}
