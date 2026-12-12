#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind};
use std::f64::consts::PI;

/// Three-strand elastic `vbd_body` `Cable Rod` bundle draping and coiling onto a frictional floor
/// with rod-to-rod self-collision (`self_collision = true`) and two-way lateral sweeping contact
/// from a coupled Chrono rigid `Pusher` bar.
///
/// Analytic / physical reference (Chen et al. 2024; Giles et al. 2025; Mahadevan & Keller 1996;
/// Ribe 2004):
/// - Three closely spaced parallel strands (`Strand1`, `Strand2`, `Strand3`) at lateral offsets
///   `y = -0.024, 0.0, +0.024 m` (`2 * D` pitch): each strand has length `L = 0.60 m`, radius
///   `R = 0.006 m` (`D = 0.012 m`), `nx = 20` segments (21 vertices, `l0 = 0.030 m = 2.50 * D`),
///   `rho = 1200 kg/m^3` -> `A = pi * R^2 = 1.1310e-4 m^2`, strand mass `m_1 = 0.08143 kg`
///   (weight `W_1 = 0.7988 N`), 3-strand bundle mass `M_tot = 0.2443 kg` (`W_tot = 2.396 N`).
/// - Released vertically from `z = 0.012..0.612 m` (COM `z0 = 0.312 m`, initial potential energy
///   `U_g,1 = m_1 * g * z0 = 0.249 J` per strand, `0.748 J` total) above `floor_z = 0.0 m`:
///   bottom-tip touchdown is immediate (`t_hit = 0.035 s`) and top-tip free-fall duration is
///   `t_fall = sqrt(2*0.60/9.81) = 0.350 s`, so all 3 strands coil and settle on the floor before
///   `t = 0.60 s`.
/// - Flexural rigidity `B = 2.5e-3 N*m^2` gives gravitational-bending coiling length
///   `l_gb = (B / (rho * A * g))^(1/3) = 0.123 m` (coiling radius `~5 cm`, ~2 stacked coils per
///   strand prevented from self-interpenetration by `self_collision = true`, `contact_thickness = 0.012 m`).
/// - Coupled rigid `Pusher` bar (`mass = 1.0 kg`, box `0.04 x 0.24 x 0.10 m`, `z = 0.06 m`, front face
///   initially at `x = -0.18 m`) holds stationary during `0..0.65 s` while the strands coil, then
///   executes a smooth one-way `+0.32 m` sweep (`FnSpec::Step`, `0.65..1.30 s`, front face advancing to
///   `x = +0.14 m`) and holds stationary through `t = 1.60 s` so Coulomb friction arrests the bundle.
/// - Frictional & energy bounds:
///   - Quasi-static Coulomb sliding drag per strand `F_slide,1 = mu * W_1 = 0.359 N` (`1.078 N` total
///     for the 3-strand bundle), transmitted two-way onto `Pusher` (`Strand_k | rigid_fx`).
///   - All 3 strands shift cleanly in `+X` (`com_x > +0.08 m`), settle above the single-layer floor
///     radius (`0.006 m < com_z < 0.12 m`), maintain bounded elastic energy, and damp to near-zero
///     kinetic energy (`kinetic_energy << U_g,1 = 0.249 J`) by `t = 1.60 s`.
pub fn build() -> Project {
    let length = 0.60;
    let radius = 0.006;
    let diam = 2.0 * radius;
    let rho = 1200.0;
    let bending = 2.5e-3;
    let mu_floor = 0.45;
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
            "A 3-strand parallel bundle of flexible elastic cables (Strand1..3, each L = {length:.2} m, \
             R = 6 mm, D = 12 mm, lateral pitch 24 mm, nx = 20 segments -> 21 vertices, rho = {rho:.0} kg/m^3, \
             m = {m_strand:.4} kg, W = {w_strand:.3} N per strand, total bundle weight {w_total:.3} N, \
             E = 2 MPa, B = {bending:.1e} N*m^2) drops vertically from z = 0.012..0.612 m onto a frictional \
             floor (mu = {mu_floor:.2}) with deterministic 3D spatial-hash rod-to-rod self-collision \
             (contact_thickness = {diam:.3} m) and convex IRLS sliding friction (Chen et al. 2024; Giles et al. \
             2025). After all 3 strands coil and settle on the floor (t < 0.60 s, gravitational-bending length \
             l_gb = {l_gb:.3} m), a coupled Chrono rigid Pusher bar driven along +X by a Linear Actuator holds \
             during 0..0.65 s, then executes a smooth one-way +0.32 m push (0.65..1.30 s, front face reaching \
             x = +0.14 m) and holds to 1.60 s while friction arrests the strands. Analytic checks: (1) quasi-static \
             Coulomb floor drag is mu*W = {f_slide_1:.3} N per strand ({f_slide_tot:.3} N bundle total); \
             (2) all 3 strands shift cleanly in +X (Strand1..3 | com_x > +0.08 m) while maintaining a bounded \
             coil height (0.006 m < com_z < 0.12 m); (3) frictional dissipation damps kinetic energy well below \
             initial gravitational potential energy U_g = {ug_strand:.3} J/strand during the final hold.",
        ),
    );

    let offsets_y = [-0.024_f64, 0.0_f64, 0.024_f64];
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
                ("nx", i(20)),
                ("ny", i(1)),
                ("nz", i(1)),
                ("rho", n(rho)),
                ("young", n(2.0e6)),
                ("nu", n(0.3)),
                ("bending", n(bending)),
                ("damping", n(0.008)),
                ("substeps", i(4)),
                ("iterations", i(10)),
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
            ("pos", v3(-0.20, 0.0, 0.06)),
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
            ("pos", v3(-0.20, 0.0, 0.06)),
            ("collide", yes()),
            ("friction", n(0.40)),
        ],
    );
    b.set_geom(
        pusher,
        box_asset("Pusher", [0.0; 3], [0.04, 0.24, 0.10], [0.0; 3]),
    );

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
        box_asset("Floor", [0.0, 0.0, -0.05], [1.4, 1.4, 0.1], [0.0; 3]),
    );

    b.note(
        80.0,
        20.0,
        "3-strand VBD cable bundle (L = 0.60 m, D = 12 mm, self_collision = true, mu = 0.45) coiled then pushed +0.32 m in +X: F_slide ~= 1.08 N total, bounded energy",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.6;
    s.dt = 4.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -g];
    b.p
}
