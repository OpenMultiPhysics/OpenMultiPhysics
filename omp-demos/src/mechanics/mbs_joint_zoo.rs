//! Side-by-side 3D joint gallery showcasing seven core multibody joint types.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

// Physical parameters (SI):
// Seven independent 1.0 kg rigid bodies spaced 1.20 m apart along +X (x = 0.0, 1.2, ..., 7.2 m),
// each connected to Ground at pivot height z_0 = 0.60 m via one representative joint type under
// gravity g = 9.81 m/s^2 along -Z:
//   0. RevJoint   (revolute,    1 DOF, 5 constraints): horizontal 0.40 m rod, I_y = 0.05347 kg*m^2
//   1. PrisJoint  (prismatic,   1 DOF, 5 constraints): 15 deg Y-Z rail, a = g*sin(15 deg) = 2.539 m/s^2
//   2. SphJoint   (spherical,   3 DOF, 3 constraints): 0.20 m diagonal spherical pendulum (r = 0.06 m)
//   3. UJoint     (universal,   2 DOF, 4 constraints): Cardan gimbal rod (X/Y tilt free, Z twist locked)
//   4. LockJoint  (fixed_joint, 0 DOF, 6 constraints): statically welded block, |F_z| = m*g = 9.810 N
//   5. BushJoint  (bushing,     6 compliant DOFs):     k_t = 1000 N/m, c_t = 40 N*s/m -> sag -9.810 mm
//   6. DistLink   (distance,    5 DOF, 1 constraint):  0.20 m massless rod, v_max = sqrt(2*g*L) = 1.981 m/s
const G: f64 = 9.81;
const M: f64 = 1.0;
const Z0: f64 = 0.60;
const SPACING: f64 = 1.20;
const ROD_L: f64 = 0.40;
const ROD_W: f64 = 0.04;
const PEND_L: f64 = 0.20;
const SPH_R: f64 = 0.06;
const RAIL_DEG: f64 = 15.0;
const K_BUSH: f64 = 1000.0;
const C_BUSH: f64 = 40.0;

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

fn ball(c: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Sphere { center: pv3(c), radius: pnum(r) }
}

/// Box in the frame of the inclined guide: `u` along the travel, `h` normal to it, both from the joint point.
fn inclined(x: f64, u: f64, h: f64, size: [f64; 3]) -> GeomOp {
    let (s, c) = RAIL_DEG.to_radians().sin_cos();
    GeomOp::Box { center: pv3([x, u * c + h * s, h * c - u * s]), size: pv3(size), rot_deg: pv3([-RAIL_DEG, 0.0, 0.0]) }
}

/// Rod of the revolute station, with a hub eye at the pivot end.
fn hinge_rod_asset() -> GeometryAsset {
    let y_cyl = |x: f64, h: f64, r: f64| rod([x, -h, 0.0], [x, h, 0.0], r);
    let half = 0.5 * ROD_L;
    cad_union(
        "Rod",
        vec![
            ("Bar", block([0.0; 3], [ROD_L, 0.024, 0.036])),
            ("Hub eye", y_cyl(-half, 0.022, 0.035)),
            ("End boss", y_cyl(half, 0.016, 0.022)),
        ],
    )
}

/// Rod of the universal-joint station, with a fork and the cross of the Cardan joint at the pivot end.
fn cardan_rod_asset() -> GeometryAsset {
    let x = -0.5 * ROD_L;
    cad_union(
        "CardanRod",
        vec![
            ("Bar", block([0.03, 0.0, 0.0], [ROD_L - 0.06, 0.03, 0.036])),
            ("Fork bridge", block([x + 0.065, 0.0, 0.0], [0.025, 0.09, 0.036])),
            ("Fork cheek 1", block([x + 0.027, 0.038, 0.0], [0.07, 0.014, 0.036])),
            ("Fork cheek 2", block([x + 0.027, -0.038, 0.0], [0.07, 0.014, 0.036])),
            ("Cross pin across", rod([x, -0.052, 0.0], [x, 0.052, 0.0], 0.011)),
            ("Cross pin upright", rod([x, 0.0, -0.045], [x, 0.0, 0.045], 0.011)),
        ],
    )
}

/// Saddle of the prismatic station on the inclined rail.
fn saddle_asset() -> GeometryAsset {
    cad_union(
        "PrisBlock",
        vec![
            ("Saddle", inclined(0.0, 0.0, 0.011, [0.12, 0.12, 0.078])),
            ("Front skirt", inclined(0.041, 0.0, -0.043, [0.018, 0.12, 0.034])),
            ("Rear skirt", inclined(-0.041, 0.0, -0.043, [0.018, 0.12, 0.034])),
        ],
    )
}

/// The inclined rail on two posts, down to just above the floor, at the station origin (pivot height `Z0`).
fn rail_asset() -> GeometryAsset {
    let (s, c) = RAIL_DEG.to_radians().sin_cos();
    let post = |u: f64| {
        let (y, z) = (u * c - 0.056 * s, Z0 - 0.056 * c - u * s);
        block([0.0, y, 0.5 * z], [0.04, 0.04, z])
    };
    let rail = GeomOp::Box {
        center: pv3([0.0, 1.14 * c - 0.043 * s, Z0 - 0.043 * c - 1.14 * s]),
        size: pv3([0.06, 2.44, 0.032]),
        rot_deg: pv3([-RAIL_DEG, 0.0, 0.0]),
    };
    cad_union(
        "PrisRail",
        vec![("Rail", rail), ("Upper post", post(0.15)), ("Middle post", post(0.85)), ("Lower post", post(1.5))],
    )
}

/// Stand of the rail station: a column beside the travel with an arm under the rail.
fn rail_stand_asset() -> GeometryAsset {
    cad_union(
        "RailStand",
        vec![
            ("Foot plate", block([0.0, -0.14, 0.015], [0.18, 0.18, 0.03])),
            ("Column", block([0.0, -0.14, 0.27], [0.05, 0.05, 0.54])),
            ("Arm to rail", block([0.0, -0.07, 0.535], [0.05, 0.14, 0.03])),
        ],
    )
}

/// Ball of the spherical station with its stem to the socket at the pivot.
fn ball_pendulum_asset() -> GeometryAsset {
    let pivot = [-0.16, -0.12, 0.0];
    cad_union(
        "SphPend",
        vec![
            ("Ball", ball([0.0; 3], SPH_R)),
            ("Stem", rod([0.0; 3], pivot, 0.009)),
            ("Joint ball", ball(pivot, 0.024)),
        ],
    )
}

/// Welded block with a bolted flange on the side of the arm.
fn flange_block_asset() -> GeometryAsset {
    let bolt = |x: f64, z: f64| rod([x, -0.075, z], [x, -0.04, z], 0.012);
    cad_union(
        "LockBlock",
        vec![
            ("Block", block([0.0, 0.01, 0.0], [0.12, 0.12, 0.12])),
            ("Flange", block([0.0, -0.059, 0.0], [0.17, 0.02, 0.17])),
            ("Bolt 1", bolt(-0.063, -0.063)),
            ("Bolt 2", bolt(0.063, -0.063)),
            ("Bolt 3", bolt(-0.063, 0.063)),
            ("Bolt 4", bolt(0.063, 0.063)),
        ],
    )
}

/// Block of the bushing station on a rubber sleeve around the arm.
fn bush_block_asset() -> GeometryAsset {
    let ring = |y: f64| GeomOp::Torus {
        center: pv3([0.0, y, 0.0]),
        axis: pv3([0.0, 1.0, 0.0]),
        major: pnum(0.04),
        minor: pnum(0.015),
    };
    cad_csg(
        "BushBlock",
        vec![
            ("Block", Union, block([0.0, 0.01, 0.0], [0.14, 0.11, 0.14])),
            ("Sleeve", Union, rod([0.0, -0.085, 0.0], [0.0, -0.04, 0.0], 0.05)),
            ("Sleeve bore", Subtract, rod([0.0, -0.1, 0.0], [0.0, -0.06, 0.0], 0.034)),
            ("Rubber ring", Union, ring(-0.085)),
        ],
    )
}

/// Side-by-side 3D joint gallery (`revolute`, `prismatic`, `spherical`, `universal`, `fixed_joint`,
/// `bushing`, `distance`) with analytic DOF count and equilibrium/kinematic verification.
///
/// Analytic checks (m = 1.0 kg each, g = 9.81 m/s^2, total spatial Grübler-Kutzbach mobility
/// M = 6*7 - (5 + 5 + 3 + 4 + 6 + 0 + 1) = 18 DOFs: 12 kinematic + 6 compliant):
/// 1. `RevPend` on `RevJoint` (revolute, 1 DOF): rod L = 0.40 m, w = 0.04 m released horizontally ->
///    I_y = m*(L^2 + w^2)/12 + m*(L/2)^2 = 0.053467 kg*m^2; peak bottom angular speed
///    omega_max = sqrt(m*g*L / I_y) = 8.567 rad/s; y = 0 and omega_x = omega_z = 0 identically.
/// 2. `PrisBlock` on `PrisJoint` (prismatic, 1 DOF along 15 deg Y-Z incline): acceleration
///    a = g*sin(15 deg) = 2.5390 m/s^2 -> at t = 1.0 s displacement s = 1.2695 m
///    (y = 1.2263 m, z = 0.2714 m), normal reaction |F_n| = m*g*cos(15 deg) = 9.476 N, zero rotation.
/// 3. `SphPend` on `SphJoint` (spherical, 3 DOF): sphere r = 0.06 m released at (0.16, 0.12, 0) m from
///    pivot (radius L = 0.200 m) swings in diagonal plane y = 0.75*(x - 2.40) at constant radius
///    0.200 m; I = (2/5)*m*r^2 + m*L^2 = 0.04144 kg*m^2 -> omega_max = sqrt(2*m*g*L / I) = 9.731 rad/s.
/// 4. `UJArm` on `UJoint` (universal / Cardan, 2 DOF, axis +Z): rod released horizontally in the
///    principal X-Z plane swings purely about the Y cross arm with zero Hooke-gimbal twist coupling;
///    CoM stays on radius 0.200 m with y = 0 and reaches omega_max = 8.567 rad/s (matching `RevPend`).
/// 5. `LockBlock` on `LockJoint` (fixed_joint / lock, 0 DOF): zero motion, static reaction
///    |F_z| = m*g = 9.810 N.
/// 6. `BushBlock` on `BushJoint` (6-DOF compliant bushing, k_t = 1000 N/m, c_t = 40 N*s/m):
///    omega_n = 31.62 rad/s, zeta = 0.632; settles to static sag Delta_z = -m*g/k_t = -9.810 mm
///    (z_eq = 0.59019 m) with zero lateral drift or tilt.
/// 7. `DistBob` on `DistLink` (distance, 5 DOF / 1 constraint, L = 0.20 m): point-like sphere
///    swings without spin at constant length 0.200 m, reaching bottom speed
///    v_max = sqrt(2*g*L) = 1.981 m/s and peak rod tension T_max = 3*m*g = 29.43 N.
pub fn build() -> Project {
    let i_rod = M * (ROD_L * ROD_L + ROD_W * ROD_W) / 12.0 + M * (0.5 * ROD_L).powi(2);
    let omega_rod = (M * G * ROD_L / i_rod).sqrt();
    let phi = RAIL_DEG.to_radians();
    let a_rail = G * phi.sin();
    let s_1s = 0.5 * a_rail;
    let fn_rail = M * G * phi.cos();
    let i_sph = 0.4 * M * SPH_R * SPH_R + M * PEND_L * PEND_L;
    let omega_sph = (2.0 * M * G * PEND_L / i_sph).sqrt();
    let dz_bush = M * G / K_BUSH;
    let z_bush_eq = Z0 - dz_bush;
    let v_dist = (2.0 * G * PEND_L).sqrt();
    let t_dist = 3.0 * M * G;

    let desc = format!(
        "Side-by-side 3D gallery of seven core multibody joint types spaced {SPACING:.1} m apart along +X \
         (all bodies m = {M:.1} kg, pivot z = {Z0:.2} m, g = {G:.2} m/s^2, total Grübler-Kutzbach mobility \
         M = 6*7 - 24 = 18 DOFs: 12 kinematic + 6 compliant): \
         (1) RevJoint (revolute, 1 DOF): horizontal 0.40 m rod reaches omega_max = {omega_rod:.3} rad/s \
         (I_y = {i_rod:.5} kg·m^2) with y = 0; \
         (2) PrisJoint (prismatic, 1 DOF on {RAIL_DEG:.0} deg Y-Z incline): a = g*sin({RAIL_DEG:.0} deg) = \
         {a_rail:.3} m/s^2, s(1 s) = {s_1s:.4} m, normal reaction |F_n| = {fn_rail:.3} N, zero rotation; \
         (3) SphJoint (spherical, 3 DOF): sphere (r = 0.06 m) swings in diagonal vertical plane at constant \
         radius L = {PEND_L:.3} m with omega_max = {omega_sph:.3} rad/s; \
         (4) UJoint (universal / Cardan, 2 DOF, axis +Z): rod released horizontally in the X-Z principal \
         plane swings purely about the Y cross arm at radius {PEND_L:.3} m with omega_max = {omega_rod:.3} rad/s \
         and zero Hooke-gimbal axial twist; \
         (5) LockJoint (fixed_joint, 0 DOF): zero motion and static vertical reaction |F_z| = m*g = {w:.3} N; \
         (6) BushJoint (compliant 6-DOF bushing, k_t = {K_BUSH:.0} N/m, c_t = {C_BUSH:.0} N·s/m, zeta = 0.632): \
         settles to static sag Delta_z = -m*g/k_t = -{dz_mm:.3} mm (z_eq = {z_bush_eq:.5} m); \
         (7) DistLink (distance, 5 DOF / 1 constraint, L = {PEND_L:.2} m): massless rod holds constant length \
         0.200 m with zero spin, bottom speed v_max = sqrt(2*g*L) = {v_dist:.3} m/s and peak tension \
         T_max = 3*m*g = {t_dist:.2} N. Each body is drawn with the hardware of its joint (hub eye, saddle on a rail, ball and stem, cross and fork, bolted flange, rubber sleeve). \
         Plot RevPend | angular velocity y, PrisBlock | position y, \
         LockJoint | reaction force z, BushBlock | position z and DistBob | speed |v|.",
        w = M * G,
        dz_mm = dz_bush * 1e3,
    );

    let mut b =
        B::new("3D joint gallery - revolute, prismatic, spherical, universal, lock, bushing and distance", &desc);
    b.note(
        40.0,
        20.0,
        "Seven 1 kg bodies side-by-side along +X testing revolute (1 DOF), prismatic (1 DOF), spherical (3 DOF), universal (2 DOF), lock (0 DOF), bushing (6 compliant DOFs) and distance (5 DOF) joints.",
    );

    let gnd = b.add("ground", "Ground", 560.0, 420.0, &[]);
    // Grounded gallery floor (z = 0) and 7 rear support pedestals reaching up to each joint pivot at z = Z0
    let floor = b.add("floor", "Floor", 560.0, 520.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [3.6, 0.30, -0.04], [8.6, 2.4, 0.08], [0.0; 3]));
    let stand_geom = b.add_geom(GeometryAsset {
        name: "JointStand".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box {
                center: pv3([0.0, -0.14, 0.5 * Z0]),
                size: pv3([0.05, 0.05, Z0]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.0, -0.07, Z0]),
                size: pv3([0.05, 0.16, 0.04]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.0, -0.10, 0.015]),
                size: pv3([0.18, 0.18, 0.03]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        ..Default::default()
    });
    for k in 0..7 {
        let st = b.add(
            "body",
            &format!("Stand{}", k + 1),
            80.0 + 160.0 * (k as f32),
            350.0,
            &[("fixed", yes()), ("pos", v3((k as f64) * SPACING, 0.0, 0.0))],
        );
        // the slider of station 2 passes through the pivot: its column stays below the rail
        if k == 1 {
            b.set_geom(st, rail_stand_asset());
        } else {
            b.bind_geom(st, stand_geom);
        }
        b.p.comp_mut(st).unwrap().material = Some("steel_s355".into());
    }

    // mass properties of the plain shapes the values above refer to: a ROD_L x ROD_W x ROD_W rod and cubes of side a
    let given = |i: [f64; 3]| {
        [("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(M)), ("inertia", v3(i[0], i[1], i[2]))]
    };
    let rod_i = [M * ROD_W * ROD_W / 6.0, i_rod - M * (0.5 * ROD_L).powi(2), i_rod - M * (0.5 * ROD_L).powi(2)];
    let cube = |a: f64| [M * a * a / 6.0; 3];

    // Station 0: Revolute (1 DOF, 5 constraints)
    let x0 = 0.0 * SPACING;
    let rev_b =
        b.add("body", "RevPend", 80.0, 120.0, &[&given(rod_i)[..], &[("pos", v3(x0 + 0.5 * ROD_L, 0.0, Z0))]].concat());
    b.set_geom(rev_b, hinge_rod_asset());
    let rev_j = b.add("revolute", "RevJoint", 80.0, 260.0, &[("pos", v3(x0, 0.0, Z0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(rev_j, "A", rev_b, "frame");
    b.con(rev_j, "B", gnd, "frame");

    // Station 1: Prismatic (1 DOF, 5 constraints) along a 15 deg Y-Z incline (zero X encroachment)
    let x1 = 1.0 * SPACING;
    let pris_b =
        b.add("body", "PrisBlock", 240.0, 120.0, &[&given(cube(0.12))[..], &[("pos", v3(x1, 0.0, Z0))]].concat());
    b.set_geom(pris_b, saddle_asset());
    let pris_j = b.add(
        "prismatic",
        "PrisJoint",
        240.0,
        260.0,
        &[("pos", v3(x1, 0.0, Z0)), ("axis", v3(0.0, phi.cos(), -phi.sin()))],
    );
    b.con(pris_j, "A", pris_b, "frame");
    b.con(pris_j, "B", gnd, "frame");

    // Station 2: Spherical (3 DOF, 3 constraints) releasing from a 3-4-5 diagonal horizontal offset
    let x2 = 2.0 * SPACING;
    let sph_b = b.add(
        "body",
        "SphPend",
        400.0,
        120.0,
        &[&given([0.4 * M * SPH_R * SPH_R; 3])[..], &[("pos", v3(x2 + 0.16, 0.12, Z0))]].concat(),
    );
    b.set_geom(sph_b, ball_pendulum_asset());
    let sph_j = b.add("spherical", "SphJoint", 400.0, 260.0, &[("pos", v3(x2, 0.0, Z0))]);
    b.con(sph_j, "A", sph_b, "frame");
    b.con(sph_j, "B", gnd, "frame");

    // Station 3: Universal / Cardan (2 DOF, 4 constraints: X and Y tilt free, Z twist locked)
    // Released horizontally in the X-Z principal plane so it swings purely about Ground's Y cross arm
    let x3 = 3.0 * SPACING;
    let uj_b =
        b.add("body", "UJArm", 560.0, 120.0, &[&given(rod_i)[..], &[("pos", v3(x3 + 0.5 * ROD_L, 0.0, Z0))]].concat());
    b.set_geom(uj_b, cardan_rod_asset());
    let uj_j = b.add("universal", "UJoint", 560.0, 260.0, &[("pos", v3(x3, 0.0, Z0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(uj_j, "A", uj_b, "frame");
    b.con(uj_j, "B", gnd, "frame");

    // Station 4: Lock / Fixed (0 DOF, 6 constraints)
    let x4 = 4.0 * SPACING;
    let lock_b =
        b.add("body", "LockBlock", 720.0, 120.0, &[&given(cube(0.14))[..], &[("pos", v3(x4, 0.0, Z0))]].concat());
    b.set_geom(lock_b, flange_block_asset());
    let lock_j = b.add("fixed_joint", "LockJoint", 720.0, 260.0, &[("pos", v3(x4, 0.0, Z0))]);
    b.con(lock_j, "A", lock_b, "frame");
    b.con(lock_j, "B", gnd, "frame");

    // Station 5: Compliant 6-DOF Bushing (ChLoadBodyBodyBushingGeneric)
    let x5 = 5.0 * SPACING;
    let bush_b =
        b.add("body", "BushBlock", 880.0, 120.0, &[&given(cube(0.14))[..], &[("pos", v3(x5, 0.0, Z0))]].concat());
    b.set_geom(bush_b, bush_block_asset());
    let bush_j = b.add(
        "bushing",
        "BushJoint",
        880.0,
        260.0,
        &[
            ("pos", v3(x5, 0.0, Z0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("kt", v3(K_BUSH, K_BUSH, K_BUSH)),
            ("ct", v3(C_BUSH, C_BUSH, C_BUSH)),
            ("kr", v3(100.0, 100.0, 100.0)),
            ("cr", v3(5.0, 5.0, 5.0)),
        ],
    );
    b.con(bush_j, "A", bush_b, "frame");
    b.con(bush_j, "B", gnd, "frame");

    // Station 6: Distance constraint (5 DOF, 1 constraint: massless rigid rod)
    let x6 = 6.0 * SPACING;
    let dist_b = b.add(
        "body",
        "DistBob",
        1040.0,
        120.0,
        &[&given([0.4 * M * 0.07 * 0.07; 3])[..], &[("pos", v3(x6 + PEND_L, 0.0, Z0))]].concat(),
    );
    b.set_geom(dist_b, sphere_asset("DistBob", [0.0; 3], 0.07));
    let dist_j = b.add(
        "distance",
        "DistLink",
        1040.0,
        260.0,
        &[("pt_mode", ch("Absolute")), ("pa", v3(x6 + PEND_L, 0.0, Z0)), ("pb", v3(x6, 0.0, Z0))],
    );
    b.con(dist_j, "A", dist_b, "frame");
    b.con(dist_j, "B", gnd, "frame");

    let rail = b.add("body", "PrisRail", 240.0, 600.0, &[("fixed", yes()), ("pos", v3(x1, 0.0, 0.0))]);
    b.p.comp_mut(rail).unwrap().material = Some("steel_s355".into());
    b.set_geom(rail, rail_asset());

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
