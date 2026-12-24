use crate::prelude::*;
use std::f64::consts::PI;

/// Floor-mounted side rail of the pusher: a slotted section on a foot flange with a round way on top and end stops.
/// `inward` is the sign of y toward the cables; the slotted face stands 2 mm off the end of the pusher.
fn guide_rail_asset(name: &str, inward: f64) -> GeometryAsset {
    use BoolOpOrMod::{Subtract, Union};
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let way = GeomOp::Cylinder {
        a: pv3([-0.385, -0.004 * inward, 0.045]),
        b: pv3([0.385, -0.004 * inward, 0.045]),
        radius: pnum(0.009),
    };
    cad_csg(
        name,
        vec![
            ("Rail section", Union, bx([0.0, 0.0065 * inward, -0.004], [0.76, 0.043, 0.088])),
            ("Drive slot", Subtract, bx([0.0, 0.028 * inward, 0.0], [0.70, 0.014, 0.024])),
            ("Foot flange", Union, bx([0.0, -0.01 * inward, -0.051], [0.78, 0.056, 0.008])),
            ("Top way", Union, way),
            ("End stop near", Union, bx([-0.39, -0.006 * inward, 0.005], [0.02, 0.05, 0.12])),
            ("End stop far", Union, bx([0.39, -0.006 * inward, 0.005], [0.02, 0.05, 0.12])),
        ],
    )
}

/// Three-strand elastic `vbd_body` `Cable Rod` array draping and coiling onto a frictional floor
/// in separated parallel lanes with intra-strand rod-to-rod self-collision (`self_collision = true`)
/// and two-way lateral sweeping contact from a rail-guided Chrono rigid `Pusher` bar.
///
/// Analytic / physical reference (Chen et al. 2024; Giles et al. 2025; Mahadevan & Keller 1996;
/// Ribe 2004):
/// - Three parallel strands (`Strand1`, `Strand2`, `Strand3`) spaced in separate lanes at
///   `y = -0.14, 0.0, +0.14 m` (exceeding the ~6 cm coil diameter so separate `vbd_body` strands
///   coil without inter-body overlap): each strand has length `L = 0.90 m`, radius `R = 0.006 m`
///   (`D = 0.012 m`), `nx = 30` segments (31 vertices, `l0 = 0.030 m = 2.50 * D`), `rho = 1200 kg/m^3`
///   -> `A = pi * R^2 = 1.1310e-4 m^2`, strand mass `m_1 = 0.1221 kg` (weight `W_1 = 1.198 N`),
///   3-strand total mass `M_tot = 0.3664 kg` (`W_tot = 3.595 N`).
/// - Released vertically from `z = 0.012..0.912 m` (COM `z0 = 0.462 m`, initial potential energy
///   `U_g,1 = m_1 * g * z0 = 0.554 J` per strand, `1.661 J` total) above `floor_z = 0.0 m`:
///   top-tip free-fall duration is `t_fall = sqrt(2*0.90/9.81) = 0.428 s`, so all 3 strands coil
///   and settle cleanly on the floor before `t = 0.65 s`.
/// - Flexural rigidity `B = 6.0e-4 N*m^2` gives gravitational-bending coiling length
///   `l_gb = (B / (rho * A * g))^(1/3) = 0.0767 m` (tight ~3 cm coils with `self_collision = true`,
///   `contact_thickness = 0.012 m`).
/// - Coupled rigid `Pusher` blade (`mass = 1.0 kg`, box `0.04 x 0.44 x 0.10 m`, `z = 0.055 m`, front
///   face initially at `x = -0.18 m`) runs between two floor-mounted side guide rails (`GuideRailL/R`,
///   drawn only) and holds stationary during `0..0.65 s`, then executes a
///   smooth `+0.32 m` sweep (`FnSpec::Step`, `0.65..1.30 s`, front face advancing to `x = +0.14 m`)
///   and holds stationary through `t = 1.60 s` while Coulomb friction arrests all 3 coils.
/// - Frictional & energy bounds:
///   - Quasi-static Coulomb sliding drag per strand `F_slide,1 = mu * W_1 = 0.659 N` (`1.977 N` total
///     for the 3-strand array), transmitted two-way onto `Pusher` (`Strand_k | rigid_fx`).
///   - All 3 strands shift cleanly in `+X` (`com_x > +0.08 m`), settle above the single-layer floor
///     radius (`0.006 m < com_z < 0.12 m`), and damp kinetic energy well below `U_g,1` by `t = 1.60 s`.
pub fn build() -> Project {
    let length = 0.90;
    let radius = 0.006;
    let diam = 2.0 * radius;
    let rho = 1200.0;
    let bending = 6.0e-4;
    let mu_floor = 0.55;
    let g = 9.81;

    let area = PI * radius * radius;
    let m_strand = rho * area * length;
    let w_strand = m_strand * g;
    let w_total = 3.0 * w_strand;
    let z_bot = 0.012;
    let z0_com = z_bot + 0.5 * length;
    let ug_strand = w_strand * z0_com;
    let l_gb = (bending / (rho * area * g)).cbrt();
    let f_slide_1 = mu_floor * w_strand;
    let f_slide_tot = mu_floor * w_total;

    let mut b = B::new(
        "VBD elastic cable bundle pushed on a frictional floor (GPU)",
        &format!(
            "A 3-strand parallel array of flexible elastic cables (Strand1..3, each L = {length:.2} m, \
             R = 6 mm, D = 12 mm, 0.14 m lane pitch so separate VBD coils stay clear of one another, \
             nx = 30 segments -> 31 vertices, rho = {rho:.0} kg/m^3, m = {m_strand:.4} kg, \
             W = {w_strand:.3} N per strand, total weight {w_total:.3} N, E = 1.5 MPa, \
             B = {bending:.1e} N*m^2) drops vertically from z = 0.012..0.912 m onto a frictional floor \
             (mu = {mu_floor:.2}) with deterministic 3D spatial-hash rod-to-rod self-collision \
             (contact_thickness = {diam:.3} m) and convex IRLS sliding friction (Chen et al. 2024; \
             Giles et al. 2025). After all 3 strands coil and settle (t < 0.65 s, l_gb = {l_gb:.3} m), \
             a Chrono rigid Pusher bar running between two floor-mounted side guide rails holds during \
             0..0.65 s, sweeps +0.32 m along +X (0.65..1.30 s, front face reaching x = +0.14 m), and \
             holds to 1.60 s while friction arrests the coils. Analytic checks: (1) quasi-static Coulomb \
             floor drag is mu*W = {f_slide_1:.3} N per strand ({f_slide_tot:.3} N total); (2) all 3 \
             strands shift cleanly in +X (Strand1..3 | com_x > +0.08 m) while maintaining bounded coil \
             height (0.006 m < com_z < 0.12 m); (3) frictional dissipation damps kinetic energy well \
             below initial potential energy U_g = {ug_strand:.3} J/strand during the final hold.",
        ),
    );

    let offsets_y = [-0.14_f64, 0.0_f64, 0.14_f64];
    let map_ys = [80.0_f32, 200.0_f32, 320.0_f32];

    for (k, (&y_off, &y_map)) in offsets_y.iter().zip(map_ys.iter()).enumerate() {
        b.add(
            "vbd_body",
            &format!("Strand{}", k + 1),
            560.0,
            y_map,
            &[
                ("kind", ch("Cable Rod")),
                ("dims", v3(length, radius, 2.0)),
                ("pos", v3(0.0, y_off, z_bot)),
                ("nx", i(30)),
                ("ny", i(1)),
                ("nz", i(1)),
                ("rho", n(rho)),
                ("young", n(1.5e6)),
                ("nu", n(0.3)),
                ("bending", n(bending)),
                ("damping", n(0.006)),
                ("substeps", i(4)),
                ("iterations", i(12)),
                ("pin_mode", ch("None")),
                ("friction", n(mu_floor)),
                ("floor_z", n(0.0)),
                ("self_collision", yes()),
                ("contact_thickness", n(diam)),
                ("coupled_bodies", txt("Pusher")),
                ("backend", ch("Auto (GPU)")),
            ],
        );
    }

    let gnd = b.add("ground", "Frame", 60.0, 200.0, &[]);
    let drive = b.add(
        "motor_lin",
        "PusherDrive",
        200.0,
        200.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Prismatic")),
            ("pos", v3(-0.20, 0.0, 0.055)),
            ("axis", v3(1.0, 0.0, 0.0)),
            (
                "fn",
                f(FnSpec::Step {
                    t0: 0.65,
                    y0: 0.0,
                    t1: 1.30,
                    y1: 0.32,
                }),
            ),
        ],
    );
    let pusher = b.add(
        "body",
        "Pusher",
        360.0,
        200.0,
        &[
            ("mass", n(1.0)),
            ("pos", v3(-0.20, 0.0, 0.055)),
            ("collide", yes()),
            ("friction", n(0.40)),
        ],
    );
    b.set_geom(
        pusher,
        box_asset("Pusher", [0.0; 3], [0.04, 0.44, 0.10], [0.0; 3]),
    );
    b.p.comp_mut(pusher).unwrap().material = Some("al_6061_t6".into());

    // Grounded linear actuator guide rails flanking the cable sweep zone (touching z = 0)
    for (name, y_rail, y_ui) in [("GuideRailL", 0.25, 420.0_f32), ("GuideRailR", -0.25, 490.0_f32)] {
        let rail = b.add(
            "body",
            name,
            200.0,
            y_ui,
            &[("fixed", yes()), ("pos", v3(0.0, y_rail, 0.055))],
        );
        b.set_geom(rail, guide_rail_asset(name, -y_rail.signum()));
        b.p.comp_mut(rail).unwrap().material = Some("steel_s355".into());
    }

    b.con(drive, "guide", gnd, "frame");
    b.con(drive, "slider", pusher, "frame");

    let floor = b.add(
        "floor",
        "Floor",
        360.0,
        360.0,
        &[("friction", n(mu_floor)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.0, 0.0, -0.05], [1.2, 1.0, 0.1], [0.0; 3]),
    );

    b.note(
        80.0,
        20.0,
        "3-strand VBD cable array (L = 0.90 m, D = 12 mm, 0.14 m lanes, self_collision = true, mu = 0.55) coiled then pushed +0.32 m along grounded guide rails",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.6;
    s.dt = 4.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -g];
    b.p
}
