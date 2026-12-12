#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Unified Vertex Block Descent (`vbd_body`, `Soft Tet Block`) hyperelastic Neo-Hookean elastomer
/// cube pinched and lifted by two opposing kinematic rigid gripper pads on prismatic rails.
///
/// Analytic / physical references (Chen et al. 2024; Smith, de Goes & Kim 2018):
/// - Soft Neo-Hookean cube: 0.12 m x 0.12 m x 0.12 m (V = 1.728e-3 m^3), nx = ny = nz = 4
///   (125 vertices, 320 Stable Neo-Hookean Tet4 elements), rho = 1000 kg/m^3 =>
///   total mass m = 1.7280 kg, weight W = m * g = 16.952 N, E = 40 kPa, nu = 0.35.
/// - Opposing gripper pads (`LeftPad`, `RightPad`, mu = 0.80, effective VBD interface friction
///   mu_eff = 0.5 * (0.80 + 0.80) = 0.80) ride horizontally on `prismatic` rails (`LeftRail`,
///   `RightRail`) attached to a vertically guided `Carriage` (`LiftRail`), driven by three
///   position-controlled `motor_lin` actuators (`guide = "Free"` to avoid redundant constraints):
///   - Phase 1 (t in [0.05, 0.30] s): each pad closes 12 mm (5 mm initial gap + 7 mm squeeze
///     per side => 14 mm total compression, nominal engineering strain eps_x = 11.7%).
///   - Uniaxial compression normal-force estimate: F_n ~= E * eps_x * A = 40e3 * 0.1167 * 0.0144
///     = 67.2 N (slightly higher with lateral friction confinement and Neo-Hookean stiffening).
///   - Coulomb no-slip hold condition: minimum required normal force is
///     F_n,min = m * g / (2 * mu) = 16.952 / (2 * 0.80) = 10.60 N; applied pinch provides
///     2 * mu * F_n >= 107.5 N >> m * g = 16.95 N (safety factor > 6x).
///   - Phase 2 (t in [0.35, 0.70] s): `LiftDrive` raises `Carriage` and both pads by +0.16 m
///     along +Z, lifting `SoftCube | com_z` cleanly from 0.060 m to ~0.21-0.22 m while holding
///     static vertical reaction balance `SoftCube | rigid_fz -> -m * g = -16.95 N` (downward load
///     transferred onto the pads) and `LiftDrive | force -> (m_carriage + 2*m_pad + m_cube)*g
///     = 46.38 N` during elevated dwell (t in [0.70, 1.05] s).
pub fn build() -> Project {
    let mut b = B::new(
        "VBD soft hyperelastic block pinch and vertical lift (GPU)",
        "A 0.12 m x 0.12 m x 0.12 m hyperelastic Stable Neo-Hookean elastomer cube (vbd_body \
         Soft Tet Block, 4x4x4 grid -> 125 vertices and 320 Tet4 elements, rho = 1000 kg/m^3, \
         m = 1.728 kg, weight W = 16.95 N, E = 40 kPa, nu = 0.35, mu = 0.80) rests on a flat \
         floor (z = 0 m) between two opposing rigid gripper pads (LeftPad and RightPad, mu = 0.80, \
         0.5 kg each) mounted on horizontal prismatic rails (LeftRail, RightRail) on a vertically \
         guided Carriage (2.0 kg, LiftRail). Three position-controlled linear actuators \
         (LeftDrive, RightDrive, LiftDrive; guide = Free) first close each pad by 12 mm over \
         0.05..0.30 s (closing a 5 mm gap and compressing the block by 14 mm total, eps_x = 11.7%) \
         and then lift the gripped block by +0.16 m along +Z over 0.35..0.70 s before holding \
         steady until 1.05 s (Chen et al. 2024; Smith et al. 2018). Analytic checks: (1) Coulomb \
         hold condition 2 * mu * F_n >= m * g requires F_n >= 10.60 N, well satisfied by the \
         elastic squeeze F_n ~= E * eps_x * A >= 60 N (2 * mu * F_n >= 96 N >> 16.95 N, \
         measurable on LeftDrive | force and RightDrive | force); (2) SoftCube | com_z lifts \
         cleanly from 0.060 m to ~0.21-0.22 m with zero slip or element inversion; (3) elevated \
         static equilibrium gives SoftCube | rigid_fz -> -m * g = -16.95 N and \
         LiftDrive | force -> (2.0 + 1.0 + 1.728) * 9.81 = 46.38 N.",
    );

    let gnd = b.add("ground", "Ground", 80.0, 260.0, &[]);

    let carriage = b.add(
        "body",
        "Carriage",
        420.0,
        260.0,
        &[("mass", n(2.0)), ("pos", v3(0.0, 0.0, 0.22))],
    );
    b.set_geom(
        carriage,
        box_asset("Carriage", [0.0; 3], [0.24, 0.05, 0.04], [0.0; 3]),
    );

    let lift_rail = b.add(
        "prismatic",
        "LiftRail",
        240.0,
        200.0,
        &[("pos", v3(0.0, 0.0, 0.22)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    let lift_drive = b.add(
        "motor_lin",
        "LiftDrive",
        240.0,
        320.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Free")),
            ("pos", v3(0.0, 0.0, 0.22)),
            ("axis", v3(0.0, 0.0, 1.0)),
            (
                "fn",
                f(FnSpec::Step {
                    t0: 0.35,
                    y0: 0.0,
                    t1: 0.70,
                    y1: 0.16,
                }),
            ),
        ],
    );
    b.con(lift_rail, "A", carriage, "frame");
    b.con(lift_rail, "B", gnd, "frame");
    b.con(lift_drive, "slider", carriage, "frame");
    b.con(lift_drive, "guide", gnd, "frame");

    // Opposing gripper pads: 24 mm thick in X, 140 mm wide in Y, 100 mm tall in Z centered at
    // z = 0.065 m (15 mm clearance above floor z = 0). Inner faces start at x = +-0.065 m
    // (5 mm gap from the 0.12 m cube faces at x = +-0.060 m).
    let pad_geom = b.add_geom(box_asset(
        "GripperPad",
        [0.0; 3],
        [0.024, 0.14, 0.10],
        [0.0; 3],
    ));

    let left_pad = b.add(
        "body",
        "LeftPad",
        780.0,
        155.0,
        &[
            ("mass", n(0.5)),
            ("pos", v3(-0.077, 0.0, 0.065)),
            ("collide", yes()),
            ("friction", n(0.80)),
            ("restitution", n(0.05)),
        ],
    );
    b.bind_geom(left_pad, pad_geom);

    let right_pad = b.add(
        "body",
        "RightPad",
        780.0,
        365.0,
        &[
            ("mass", n(0.5)),
            ("pos", v3(0.077, 0.0, 0.065)),
            ("collide", yes()),
            ("friction", n(0.80)),
            ("restitution", n(0.05)),
        ],
    );
    b.bind_geom(right_pad, pad_geom);

    let grip_stroke = FnSpec::Step {
        t0: 0.05,
        y0: 0.0,
        t1: 0.30,
        y1: 0.012,
    };

    let left_rail = b.add(
        "prismatic",
        "LeftRail",
        600.0,
        110.0,
        &[
            ("pos", v3(-0.077, 0.0, 0.065)),
            ("axis", v3(1.0, 0.0, 0.0)),
        ],
    );
    let left_drive = b.add(
        "motor_lin",
        "LeftDrive",
        600.0,
        200.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Free")),
            ("pos", v3(-0.077, 0.0, 0.065)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(grip_stroke.clone())),
        ],
    );
    b.con(left_rail, "A", left_pad, "frame");
    b.con(left_rail, "B", carriage, "frame");
    b.con(left_drive, "slider", left_pad, "frame");
    b.con(left_drive, "guide", carriage, "frame");

    let right_rail = b.add(
        "prismatic",
        "RightRail",
        600.0,
        320.0,
        &[
            ("pos", v3(0.077, 0.0, 0.065)),
            ("axis", v3(-1.0, 0.0, 0.0)),
        ],
    );
    let right_drive = b.add(
        "motor_lin",
        "RightDrive",
        600.0,
        410.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Free")),
            ("pos", v3(0.077, 0.0, 0.065)),
            ("axis", v3(-1.0, 0.0, 0.0)),
            ("fn", f(grip_stroke)),
        ],
    );
    b.con(right_rail, "A", right_pad, "frame");
    b.con(right_rail, "B", carriage, "frame");
    b.con(right_drive, "slider", right_pad, "frame");
    b.con(right_drive, "guide", carriage, "frame");

    b.add(
        "vbd_body",
        "SoftCube",
        980.0,
        200.0,
        &[
            ("kind", ch("Soft Tet Block")),
            ("dims", v3(0.12, 0.12, 0.12)),
            ("pos", v3(0.0, 0.0, 0.06)),
            ("nx", i(4)),
            ("ny", i(4)),
            ("nz", i(4)),
            ("rho", n(1000.0)),
            ("young", n(4.0e4)),
            ("nu", n(0.35)),
            ("bending", n(0.0)),
            ("damping", n(0.008)),
            ("substeps", i(3)),
            ("iterations", i(14)),
            ("pin_mode", ch("None")),
            ("friction", n(0.80)),
            ("floor_z", n(0.0)),
            ("coupled_bodies", txt("LeftPad; RightPad")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let floor = b.add(
        "floor",
        "Floor",
        980.0,
        360.0,
        &[("friction", n(0.80)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.0, 0.0, -0.05], [0.80, 0.80, 0.10], [0.0; 3]),
    );

    b.note(
        80.0,
        35.0,
        "Opposing gripper pads on prismatic rails pinch (14 mm squeeze, 2*mu*F_n >> 16.95 N) and lift VBD Soft Tet Block (+0.16 m): SoftCube | com_z -> ~0.22 m, rigid_fz -> -16.95 N",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.05;
    s.dt = 3.0e-3;
    s.out_dt = 6.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
