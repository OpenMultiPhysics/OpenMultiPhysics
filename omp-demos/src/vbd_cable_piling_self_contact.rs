#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, StudyKind};

/// Unified Vertex Block Descent (`vbd_body`) flexible elastic cable dropped vertically onto a
/// rigid floor with deterministic 3D spatial-hash rod-to-rod self-collision and convex IRLS
/// sliding friction.
///
/// Analytic / physical references (Chen et al. 2024; Giles et al. 2025; Mahadevan & Keller 1996;
/// Ribe 2004):
/// - Flexible silicone/elastomer cable: length L = 1.60 m, radius R = 0.008 m (diameter D = 0.016 m),
///   nx = 48 segments (49 vertices, rest segment length l0 = 0.0333 m = 2.08 * D), density
///   rho = 1200 kg/m^3 -> cross-section A = pi * R^2 = 2.0106e-4 m^2, linear mass density
///   lambda_m = rho * A = 0.2413 kg/m, total mass m = 0.3860 kg, weight W = m * g = 3.787 N.
/// - Released vertically along +Z from z_bot = 0.012 m to z_top = 1.612 m (initial COM z0 = 0.812 m)
///   into an open-top 0.14 m x 0.14 m x 0.10 m transparent polycarbonate coiling bin on floor_z = 0.0 m:
///   bottom-tip touchdown occurs at t_hit = sqrt(2 * (0.012 - 0.008) / 9.81) = 0.029 s; top-tip
///   free-fall duration is t_fall = sqrt(2 * 1.60 / 9.81) = 0.571 s.
/// - Flexural rigidity B = 6.0e-4 N*m^2 gives gravitational-bending length
///   l_gb = (B / (rho * A * g))^(1/3) = 0.0633 m and tight natural elastic coiling radius
///   R_coil ~= 0.4 * l_gb ~= 0.025 m (circumference ~= 0.16 m -> 6-10 stacked coils).
/// - With self_collision = true, contact_thickness = 0.016 m (= 2 * R), floor friction mu = 0.70,
///   and the 0.14 m x 0.14 m polycarbonate tray preventing flat lateral sprawl, rod-to-rod contact
///   stacks the cable 2-3+ layers high so Cable | com_z settles cleanly above 2 * R = 0.016 m
///   (typically 0.022-0.045 m) with decaying kinetic energy and zero NaN.
pub fn build() -> Project {
    let mut b = B::new(
        "VBD elastic cable piling with self-collision (GPU)",
        "A 1.60 m flexible elastic cable (radius R = 8 mm, diameter D = 16 mm, rho = 1200 kg/m^3, \
         mass m = 0.386 kg, weight W = 3.79 N, E = 1.5 MPa, flexural rigidity B = 6.0e-4 N*m^2, \
         nx = 48 segments -> 49 vertices) is released vertically from z = 0.012..1.612 m into an \
         open-top 0.14 m x 0.14 m transparent polycarbonate coiling tray on a frictional floor \
         (floor_z = 0 m, mu = 0.70) with deterministic 3D spatial-hash rod-to-rod self-collision \
         enabled (contact_thickness = 0.016 m, cell size = 0.032 m) and convex IRLS sliding friction \
         (Chen et al. 2024; Giles et al. 2025). Analytic checks: (1) bottom-tip touchdown at \
         t_hit = 0.029 s, top-tip arrival around t = 0.57 s; (2) gravitational-bending length \
         l_gb = (B/(rho*A*g))^(1/3) = 0.063 m predicts tight ~2.5 cm coils stacking 2-3+ layers \
         inside the 14 cm tray; (3) Cable | com_z drops from 0.812 m and settles well above the \
         single-layer diameter (com_z > 2*R = 0.016 m, typically 0.022-0.045 m) with bounded \
         elastic energy, decaying kinetic energy, and zero NaN.",
    );

    b.add(
        "vbd_body",
        "Cable",
        300.0,
        140.0,
        &[
            ("kind", ch("Cable Rod")),
            ("dims", v3(1.60, 0.008, 2.0)),
            ("pos", v3(0.0, 0.0, 0.012)),
            ("nx", i(48)),
            ("ny", i(1)),
            ("nz", i(1)),
            ("rho", n(1200.0)),
            ("young", n(1.5e6)),
            ("nu", n(0.3)),
            ("bending", n(6.0e-4)),
            ("damping", n(0.006)),
            ("substeps", i(4)),
            ("iterations", i(12)),
            ("pin_mode", ch("None")),
            ("friction", n(0.70)),
            ("floor_z", n(0.0)),
            ("self_collision", yes()),
            ("contact_thickness", n(0.016)),
            ("coupled_bodies", txt("BinWallPosX;BinWallNegX;BinWallPosY;BinWallNegY")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    // Open-top transparent polycarbonate coiling bin (inner cavity 0.14 x 0.14 m, height 0.10 m)
    let bin_walls: [(&str, [f64; 3], [f64; 3], f32); 4] = [
        ("BinWallPosX", [0.076, 0.0, 0.05], [0.012, 0.164, 0.10], 60.0),
        ("BinWallNegX", [-0.076, 0.0, 0.05], [0.012, 0.164, 0.10], 140.0),
        ("BinWallPosY", [0.0, 0.076, 0.05], [0.140, 0.012, 0.10], 220.0),
        ("BinWallNegY", [0.0, -0.076, 0.05], [0.140, 0.012, 0.10], 300.0),
    ];
    for (name, pos, size, y_ui) in bin_walls {
        let w = b.add(
            "body",
            name,
            560.0,
            y_ui,
            &[
                ("fixed", yes()),
                ("pos", v3(pos[0], pos[1], pos[2])),
                ("collide", yes()),
                ("friction", n(0.45)),
                ("restitution", n(0.05)),
            ],
        );
        b.set_geom(w, box_asset(name, [0.0; 3], size, [0.0; 3]));
        b.p.comp_mut(w).unwrap().material = Some("polycarbonate".into());
    }

    let floor = b.add(
        "floor",
        "Floor",
        300.0,
        290.0,
        &[("friction", n(0.70)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.0, 0.0, -0.05], [0.80, 0.80, 0.10], [0.0; 3]),
    );

    b.note(
        80.0,
        40.0,
        "Vertical VBD Cable (L = 1.60 m, D = 16 mm, 48 segs, self_collision = true) piling 2-3+ layers in a 14 cm polycarbonate bin",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.4;
    s.dt = 4.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
