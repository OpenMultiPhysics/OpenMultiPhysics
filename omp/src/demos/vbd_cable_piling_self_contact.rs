#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind};

/// Unified Vertex Block Descent (`vbd_body`) flexible elastic cable dropped vertically onto a
/// rigid floor with deterministic 3D spatial-hash rod-to-rod self-collision and convex IRLS
/// sliding friction.
///
/// Analytic / physical references (Chen et al. 2024; Giles et al. 2025; Mahadevan & Keller 1996;
/// Ribe 2004):
/// - Elastic silicone/elastomer cable: length L = 1.00 m, radius R = 0.006 m (diameter D = 0.012 m),
///   nx = 32 segments (33 vertices, rest segment length l0 = 0.03125 m = 2.60 * D), density
///   rho = 1200 kg/m^3 -> cross-section A = pi * R^2 = 1.1310e-4 m^2, linear mass density
///   lambda_m = rho * A = 0.1357 kg/m, total mass m = 0.1357 kg, weight W = m * g = 1.331 N.
/// - Released vertically along +Z from z_bot = 0.03 m to z_top = 1.03 m (initial COM z0 = 0.53 m)
///   above floor_z = 0.0 m: bottom-tip touchdown occurs at
///   t_hit = sqrt(2 * (0.03 - 0.006) / 9.81) = 0.070 s; top-tip free-fall duration is
///   t_fall = sqrt(2 * 1.00 / 9.81) = 0.452 s.
/// - Flexural rigidity B = 2.5e-3 N*m^2 gives gravitational-bending length
///   l_gb = (B / (rho * A * g))^(1/3) = 0.123 m and natural elastic coiling radius
///   R_coil ~= 0.4 * l_gb ~= 0.05 m (circumference ~= 0.31 m -> ~3 stacked coils on the floor).
/// - With self_collision = true and contact_thickness = 0.012 m (= 2 * R, spatial-hash cell size
///   2 * contact_thickness = 0.024 m), rod-to-rod segment contact prevents interpenetration so the
///   coiled pile settles cleanly to a bounded COM elevation (~0.012-0.08 m, max pile height
///   < 0.20 m), decaying kinetic energy, and zero NaN.
pub fn build() -> Project {
    let mut b = B::new(
        "VBD elastic cable piling with self-collision (GPU)",
        "A 1.00 m flexible elastic cable (radius R = 6 mm, diameter D = 12 mm, rho = 1200 kg/m^3, \
         mass m = 0.1357 kg, weight W = 1.331 N, E = 2 MPa, flexural rigidity B = 2.5e-3 N*m^2, \
         nx = 32 segments -> 33 vertices) is released vertically from z = 0.03..1.03 m onto a rigid \
         floor (floor_z = 0 m, mu = 0.45) with deterministic 3D spatial-hash rod-to-rod \
         self-collision enabled (contact_thickness = 0.012 m, cell size = 0.024 m) and convex IRLS \
         sliding friction (Chen et al. 2024; Giles et al. 2025). Analytic checks: (1) bottom-tip \
         touchdown at t_hit = sqrt(2*0.024/9.81) = 0.070 s, top-tip arrival around t = 0.45 s; \
         (2) gravitational-bending length l_gb = (B/(rho*A*g))^(1/3) = 0.123 m predicts ~3 stacked \
         coils of radius ~5 cm; (3) Cable | com_z drops from 0.53 m and settles to a bounded pile \
         height above the single-layer floor radius (0.006 m < com_z < 0.15 m) with finite elastic \
         energy, decaying kinetic energy, and zero NaN.",
    );

    b.add(
        "vbd_body",
        "Cable",
        300.0,
        140.0,
        &[
            ("kind", ch("Cable Rod")),
            ("dims", v3(1.0, 0.006, 2.0)),
            ("pos", v3(0.0, 0.0, 0.03)),
            ("nx", i(32)),
            ("ny", i(1)),
            ("nz", i(1)),
            ("rho", n(1200.0)),
            ("young", n(2.0e6)),
            ("nu", n(0.3)),
            ("bending", n(2.5e-3)),
            ("damping", n(0.008)),
            ("substeps", i(4)),
            ("iterations", i(10)),
            ("pin_mode", ch("None")),
            ("friction", n(0.45)),
            ("floor_z", n(0.0)),
            ("self_collision", yes()),
            ("contact_thickness", n(0.012)),
            ("coupled_bodies", txt("")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let floor = b.add(
        "floor",
        "Floor",
        300.0,
        290.0,
        &[("friction", n(0.45)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.0, 0.0, -0.05], [1.2, 1.2, 0.1], [0.0; 3]),
    );

    b.note(
        80.0,
        40.0,
        "Vertical VBD Cable (L = 1.0 m, D = 12 mm, 32 segs, self_collision = true) coiling on floor: l_gb = 0.123 m, bounded 3-coil pile",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.2;
    s.dt = 4.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
