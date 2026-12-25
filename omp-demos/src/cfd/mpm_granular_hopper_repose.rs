use crate::prelude::*;

/// 3D Drucker-Prager granular sand discharge through a converging twin-wall hopper onto a flat
/// floor using `mpm_domain` (Klar et al. 2016; Hu et al. 2018; Beverloo et al. 1961).
///
/// Analytic / physical references:
/// - Seeded elevated sand block: 0.36 m x 0.20 m x 0.24 m (x in [0.42, 0.78], y in [0.30, 0.50],
///   z in [0.52, 0.76], V_0 = 0.017280 m^3, initial com_z = 0.640 m) at dx = 0.04 m, ppc = 8
///   (step = 0.02 m) => 18 x 10 x 12 = 2,160 Lagrangian material points; exact mass conservation
///   Sand | total_mass = rho_0 * V_0 = 1800.0 * 0.01728 = 31.1040 kg and
///   Sand | particle_count = 2160 across all steps.
/// - Hopper geometry: two fixed rigid chute slabs (0.44 m x 0.68 m x 0.08 m, mu = 0.20) tilted
///   50 deg from horizontal (steeper than both phi = 32 deg and wall friction angle atan(0.20) =
///   11.3 deg for smooth mass-flow discharge), forming a 0.16 m wide (= 4 * dx) throat at
///   z_lip = 0.30 m (6.5 cm initial clearance from the elevated seed block).
/// - Drucker-Prager internal friction angle phi = 32 deg:
///   yield cone parameter alpha_DP = sqrt(2/3) * 2*sin(32 deg)/(3 - sin(32 deg)) = 0.3503,
///   automatic base floor friction mu_w = tan(32 deg) = 0.6249.
/// - Discharge & repose heap: sand funnels through the orifice (initially transferring downward
///   chute reaction Sand | rigid_fz < 0 onto LeftWall and RightWall) and settles onto the flat
///   floor into a heap approaching the angle of repose theta_r ~= 32 deg (equivalent-volume
///   circular cone R_f = (3*V_0/(pi*tan 32 deg))^(1/3) = 0.298 m, H_f = 0.186 m < z_lip = 0.30 m,
///   exact cone centroid H_f / 4 = 0.0465 m), dropping Sand | com_z from 0.640 m down to a
///   settled floor heap (~0.04-0.06 m).
pub fn build() -> Project {
    let mut b = B::new(
        "MPM granular sand hopper discharge and angle of repose (Drucker-Prager)",
        "An elevated 0.36 m x 0.20 m x 0.24 m block of 3D Drucker-Prager granular sand (rho_0 = \
         1800 kg/m^3, m = 31.104 kg, E = 200 kPa, nu = 0.25, internal friction angle phi = 32 deg, \
         dx = 0.04 m, ppc = 8, 2,160 particles, initial com_z = 0.640 m) pours under gravity \
         between two 50 deg angled rigid hopper walls (LeftWall and RightWall, smooth chute \
         mu = 0.20, 0.16 m throat at z = 0.30 m) onto a flat collector floor (automatic base \
         friction mu_w = tan 32 deg = 0.6249). Simulated with the 3D MLS-MPM / APIC continuum \
         solver (mpm_domain, Klar et al. 2016 Hencky-strain Drucker-Prager elastoplasticity + \
         Hu et al. 2018 two-way rigid-body SDF coupling). Analytic checks: (1) exact Lagrangian \
         mass conservation Sand | total_mass = 31.1040 kg and Sand | particle_count = 2160; \
         (2) sand discharges cleanly through the 0.16 m orifice onto the floor, dropping \
         Sand | com_z from 0.640 m to a settled heap (~0.04-0.06 m, matching the 32 deg cone \
         centroid H_f / 4 = 0.0465 m) as hopper wall vertical load Sand | rigid_fz peaks negatively \
         during chute flow and decays toward zero after emptying; (3) Drucker-Prager cone \
         alpha_DP = 0.3503 arrests lateral spreading near the 32 deg angle of repose (equivalent \
         circular cone R_f = 0.298 m, H_f = 0.186 m < throat z = 0.30 m).",
    );

    b.add(
        "mpm_domain",
        "Sand",
        200.0,
        220.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(1.20, 0.80, 0.84)),
            ("dx", n(0.04)),
            ("rho", n(1800.0)),
            ("young", n(2.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(32.0)),
            ("wall_friction", n(-1.0)),
            ("seed_min", v3(0.42, 0.30, 0.52)),
            ("seed_max", v3(0.78, 0.50, 0.76)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", txt("LeftWall; RightWall; FrontWall; BackWall")),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    // Symmetrical 50 deg hopper walls: slab length L = 0.44 m, width W = 0.68 m, thickness T = 0.08 m.
    // Inner lower lips sit at x = 0.52 m (left) and x = 0.68 m (right), z = 0.30 m (0.16 m orifice).
    let alpha = 50.0_f64.to_radians();
    let half_l = 0.22;
    let half_t = 0.04;
    let x_lip_l = 0.52;
    let z_lip = 0.30;
    let x_l = x_lip_l - half_l * alpha.cos() - half_t * alpha.sin();
    let z_l = z_lip + half_l * alpha.sin() - half_t * alpha.cos();
    let x_r = 1.20 - x_l;

    let wall_geom = b.add_geom(box_asset(
        "HopperWall",
        [0.0; 3],
        [0.44, 0.34, 0.08],
        [0.0; 3],
    ));

    let left_wall = b.add(
        "body",
        "LeftWall",
        480.0,
        80.0,
        &[
            ("fixed", yes()),
            ("pos", v3(x_l, 0.40, z_l)),
            ("rot", v3(0.0, 50.0, 0.0)),
            ("collide", yes()),
            ("friction", n(0.20)),
            ("restitution", n(0.05)),
        ],
    );
    b.bind_geom(left_wall, wall_geom);
    b.p.comp_mut(left_wall).unwrap().material = Some("al_6061_t6".into());

    let right_wall = b.add(
        "body",
        "RightWall",
        480.0,
        170.0,
        &[
            ("fixed", yes()),
            ("pos", v3(x_r, 0.40, z_l)),
            ("rot", v3(0.0, -50.0, 0.0)),
            ("collide", yes()),
            ("friction", n(0.20)),
            ("restitution", n(0.05)),
        ],
    );
    b.bind_geom(right_wall, wall_geom);
    b.p.comp_mut(right_wall).unwrap().material = Some("al_6061_t6".into());

    // Transparent polycarbonate front & back (+-Y) confining chute walls so sand funnels only
    // through the bottom throat at z = 0.30 m while keeping the flow 100% visible.
    let side_geom = b.add_geom(box_asset(
        "ChuteSideWall",
        [0.0; 3],
        [0.76, 0.04, 0.48],
        [0.0; 3],
    ));
    for (name, y_pos, y_ui) in [("FrontWall", 0.55, 260.0_f32), ("BackWall", 0.25, 350.0_f32)] {
        let sw = b.add(
            "body",
            name,
            480.0,
            y_ui,
            &[
                ("fixed", yes()),
                ("pos", v3(0.60, y_pos, 0.54)),
                ("collide", yes()),
                ("friction", n(0.15)),
                ("restitution", n(0.05)),
            ],
        );
        b.bind_geom(sw, side_geom);
        b.p.comp_mut(sw).unwrap().material = Some("polycarbonate".into());
    }

    // Four grounded steel frame legs supporting the hopper down to z = 0 (non-colliding with heap)
    let leg_part = |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let leg_geom = b.add_geom(cad_union(
        "HopperLeg",
        vec![
            ("Post", leg_part([0.0, 0.0, 0.0], [0.04, 0.04, 0.62])),
            ("Foot plate", leg_part([0.0, 0.0, -0.304], [0.10, 0.10, 0.012])),
            ("Foot gusset x", leg_part([0.0, 0.0, -0.283], [0.07, 0.008, 0.035])),
            ("Foot gusset y", leg_part([0.0, 0.0, -0.283], [0.008, 0.07, 0.035])),
            ("Head plate", leg_part([0.0, 0.0, 0.305], [0.07, 0.07, 0.014])),
        ],
    ));
    for (idx, (lx, ly)) in [
        (0.24_f64, 0.24_f64),
        (0.96, 0.24),
        (0.24, 0.56),
        (0.96, 0.56),
    ]
    .into_iter()
    .enumerate()
    {
        let leg = b.add(
            "body",
            &format!("Leg{}", idx + 1),
            680.0,
            80.0 + 80.0 * (idx as f32),
            &[("fixed", yes()), ("pos", v3(lx, ly, 0.31))],
        );
        b.bind_geom(leg, leg_geom);
        b.p.comp_mut(leg).unwrap().material = Some("steel_s355".into());
    }

    let floor = b.add(
        "floor",
        "Floor",
        480.0,
        360.0,
        &[("friction", n(0.625)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.60, 0.40, -0.05], [1.40, 1.00, 0.10], [0.0; 3]),
    );

    b.note(
        80.0,
        35.0,
        "Drucker-Prager sand (phi = 32 deg, 2,160 particles, M = 31.10 kg) pouring through 50 deg twin hopper walls onto Floor (theta_r ~= 32 deg)",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.90;
    s.dt = 2.0e-3;
    s.out_dt = 5.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
