use crate::prelude::*;

/// Rigid sphere resting on a plane through a hydroelastic pressure-patch contact.
///
/// Reference (pressure-field integral; the contact pressure is `p = E_h * (-phi) / d_ref`, with `phi`
/// the signed distance of the sphere surface to the plane): for a sphere of radius `R` pressed into
/// the plane by `delta`, the penetration at horizontal distance `r` is `sqrt(R^2 - r^2) - (R - delta)`
/// inside the circle `r^2 <= 2 R delta - delta^2`, and integrating over the projected patch gives
///   `F = pi * E_h * delta^2 * (R - delta/3) / d_ref`,   peak pressure `E_h * delta / d_ref`,
///   patch area `pi * (2 R delta - delta^2)`.
/// With `R = d_ref = 0.10 m`, `E_h = 1 MPa` and a sphere of mass `m = 2 kg` (`m g = 19.62 N`) at rest:
/// `delta = 2.50 mm`, peak pressure `25.0 kPa`, patch area `1.55e-3 m^2`, `F_n = m g`.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydroelastic sphere on a plane - normal force from the pressure field",
        "A 2 kg rigid sphere (R = 0.10 m) is released on the ground plane through a hydroelastic \
         contact (E_h = 1 MPa, d_ref = 0.10 m, Hunt-Crossley dissipation 0.5 s/m, no friction). The \
         contact pressure p = E_h (-phi) / d_ref integrates over the circular patch to \
         F_n = pi E_h delta^2 (R - delta/3) / d_ref, so at rest F_n = m g = 19.62 N requires a \
         penetration delta = 2.50 mm, a peak pressure E_h delta / d_ref = 25.0 kPa and a patch area \
         pi (2 R delta - delta^2) = 1.55e-3 m^2 ('Contact | max_penetration', 'peak_pressure', \
         'patch_area', 'fz'). Doubling E_h reduces delta by sqrt(2). The FloorSlab is only a visual of the plane z = 0 (fixed, no collision); the contact acts on the analytic ground plane.",
    );

    let ball = b.add(
        "body",
        "Ball",
        140.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.008, 0.008, 0.008)),
            ("pos", v3(0.0, 0.0, 0.0975)),
            ("collide", no()),
        ],
    );
    b.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.10));

    // Visual floor only (fixed, no collision): the contact below acts on the analytic plane z = 0, the top face of this slab.
    let floor = b.add(
        "body",
        "FloorSlab",
        140.0,
        360.0,
        &[("fixed", yes()), ("collide", no()), ("pos", v3(0.0, 0.0, -0.01))],
    );
    b.set_geom(floor, box_asset("FloorSlab", [0.0; 3], [0.6, 0.6, 0.02], [0.0; 3]));

    b.add(
        "hydroelastic_contact",
        "Contact",
        420.0,
        220.0,
        &[
            ("body_a", txt("Ball")),
            ("body_b", txt("ground")),
            ("shape_a", ch("Sphere")),
            ("dims_a", v3(0.10, 0.0, 0.0)),
            ("shape_b", ch("Plane")),
            ("dims_b", v3(0.0, 0.0, 1.0)),
            ("hydro_modulus", n(1.0e6)),
            ("d_ref", n(0.10)),
            ("dissipation", n(0.5)),
            ("friction", n(0.0)),
            ("samples", i(16)),
        ],
    );

    b.note(
        140.0,
        60.0,
        "R = d_ref = 0.10 m, E_h = 1 MPa, m = 2 kg: delta = 2.50 mm, F_n = m g = 19.62 N",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 1.5;
    s.dt = 0.001;
    s.out_dt = 0.01;
    b.p
}
