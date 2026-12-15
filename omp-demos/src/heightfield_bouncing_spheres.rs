//! Standalone heightfield terrain collider with bouncing and rolling sphere, capsule and cone primitives.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, ContactModel, Integrator, Project, StudyKind, Value};
use std::f64::consts::PI;

// Physical parameters (SI):
// - Sinusoidal heightfield terrain: z(x, y) = A * sin(k*x) * cos(k*y), A = 0.25 m, wavelength = 4.0 m
//   (k = pi/2 rad/m), extents 8.0 x 6.0 m (49 x 37 grid), swept_radius = 2 mm, e = 0.8, mu = 0.5, E = 20 MPa.
// - Four isolated sinusoidal valleys (z_min = -0.25 m, grad z = 0, curvature kappa = A*k^2 = 0.61685 m^-1):
//     Valley A (-1.0,  0.0): DropSphere (R = 0.10 m, e = 0.8) dropped H0 = 0.80 m vertically.
//     Valley B (+1.0, +2.0): RollSphere (R = 0.10 m, e = 0.2) rolling from slope at x = 0.40 m into valley.
//     Valley C (+1.0, -2.0): Capsule (R = 0.08 m, H = 0.22 m, Y-axis, e = 0.5) bouncing/rolling down slope.
//     Valley D (+3.0,  0.0): Cone (R = 0.10 m, H = 0.24 m, Z-axis, tilted 15 deg, e = 0.4) tumbling into valley.
const G: f64 = 9.81;
const AMP: f64 = 0.25;
const WL: f64 = 4.0;
const SWEPT: f64 = 0.002;
const R_SPH: f64 = 0.10;
const H_DROP: f64 = 0.80;
const E_DROP: f64 = 0.80;

/// Unbinds the auto-created default box asset from a body using a native Capsule or Cone primitive.
fn unbind_default_geom(p: &mut Project, id: u32) {
    if let Some(aid) = p.comp(id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) {
        if let Some(c) = p.comp_mut(id) {
            c.geom = None;
        }
        if !p.is_geometry_referenced(aid) {
            p.geometries.retain(|g| g.id != aid);
        }
    }
}

/// Standalone `heightfield` terrain collider with bouncing and rolling sphere, `Capsule`, and `Cone`
/// rigid bodies under SMC Hertz contact.
///
/// Analytic reference (A = 0.25 m, lambda = 4.0 m -> k = pi/2, kappa = A*k^2 = 0.61685 m^-1, g = 9.81 m/s^2):
/// - `DropSphere` (R = 0.10 m, e = 0.8) dropped H_0 = 0.80 m onto flat valley floor (-1.0, 0.0)
///   where z_surf = -0.250 + 0.002 = -0.248 m (resting CoM z_rest = -0.148 m, z_0 = 0.652 m):
///     impact time t_imp = sqrt(2*H_0 / g) = 0.4039 s, impact speed v_imp = sqrt(2*g*H_0) = 3.962 m/s;
///     idealized single-point instantaneous rebound upper bound is z_rest + e^2 * H_0 = 0.364 m;
///     on the concave 6-triangle valley vertex of the triangle-mesh collider under SMC Hertz contact
///     at dt = 2e-4 s, simultaneous multi-triangle viscoelastic damping lowers effective restitution
///     to e_eff ~ 0.65 (first CoM rebound peak ~ 0.187 m).
/// - `RollSphere` (R = 0.10 m, e = 0.2) released on the slope at (0.40, 2.0) m (z_terrain = -0.1469 m,
///   elevation drop Delta_z = 0.1031 m to Valley B at (1.0, 2.0)):
///     no-slip peak speed at valley bottom v_max = sqrt((10/7)*g*Delta_z) = 1.202 m/s;
///     small-amplitude rolling oscillation period in valley
///     T_roll = 2*pi / sqrt(5*g*kappa / (7*(1 - kappa*R))) = 2.928 s (quarter-period ~ 0.73 s).
/// - `Capsule` (R = 0.08 m, H = 0.22 m, Y-axis) and `Cone` (R = 0.10 m, H = 0.24 m, Z-axis) exercise
///   native Chrono capsule and cone collision primitives against the connected triangle-mesh heightfield.
///   Rigid-body mechanical energy (`Energy | total energy`, KE + PE) dips transiently during Hertz
///   contact compression (while strain energy is stored elastically in the Hertz contact springs) and
///   drops to strictly lower plateaus after each inelastic rebound.
pub fn build() -> Project {
    let k = 2.0 * PI / WL;
    let kappa = AMP * k * k;
    let z_rest_drop = -AMP + SWEPT + R_SPH;
    let z0_drop = z_rest_drop + H_DROP;
    let t_imp = (2.0 * H_DROP / G).sqrt();
    let v_imp = (2.0 * G * H_DROP).sqrt();
    let z_peak1_ideal = z_rest_drop + E_DROP * E_DROP * H_DROP;

    let z_slope_roll = AMP * (k * 0.40).sin() * (k * 2.0).cos(); // -0.14695 m
    let dz_roll = z_slope_roll - (-AMP);
    let v_roll_max = ((10.0 / 7.0) * G * dz_roll).sqrt();
    let omega_roll = (5.0 * G * kappa / (7.0 * (1.0 - kappa * R_SPH))).sqrt();
    let t_roll = 2.0 * PI / omega_roll;

    let desc = format!(
        "Standalone Sinusoidal Heightfield Terrain (z = {AMP:.2}*sin(pi*x/2)*cos(pi*y/2) m on 8 x 6 m, \
         49 x 37 watertight triangle mesh, swept_radius = 2 mm, mu = 0.5, e = {E_DROP:.1}, E = 20 MPa) \
         exercising SMC Hertz contact against four isolated rigid colliders placed in separate valleys: \
         DropSphere (sphere R = 0.10 m, e = 0.8), RollSphere (sphere R = 0.10 m, e = 0.2), native \
         Capsule (R = 0.08 m, H = 0.22 m, Y-axis, e = 0.5), and native Cone (R = 0.10 m, H = 0.24 m, \
         Z-axis, e = 0.4). Analytic checks (g = {G:.2} m/s^2, valley curvature kappa = A*k^2 = \
         {kappa:.4} m^-1): \
         (1) DropSphere falls H_0 = {H_DROP:.2} m onto flat Valley A (-1, 0) (resting CoM z = {z_rest_drop:.3} m), \
         impacting at t_imp = sqrt(2*H_0/g) = {t_imp:.4} s (v_imp = {v_imp:.3} m/s); idealized single-point \
         rebound upper bound is z_rest + e^2*H_0 = {z_peak1_ideal:.3} m, while simultaneous multi-triangle \
         SMC Hertz viscoelastic damping at the concave valley vertex yields first rebound peak ~0.187 m \
         (e_eff ~ 0.65); \
         (2) RollSphere rolls down Valley B (1, 2) slope (Delta_z = {dz_roll:.4} m) to peak speed \
         v_max = sqrt(10*g*Delta_z/7) = {v_roll_max:.3} m/s and oscillates with small-amplitude period \
         T_roll = 2*pi/sqrt(5*g*kappa/(7*(1-kappa*R))) = {t_roll:.3} s; \
         (3) Capsule and Cone bounce and roll into Valleys C (1, -2) and D (3, 0); rigid-body \
         Energy | total energy (KE + PE) dips transiently during elastic Hertz contact compression and \
         steps down to lower plateaus across successive inelastic impacts. Plot DropSphere | position z, \
         RollSphere | speed |v|, Capsule | position z, Cone | position z and Energy | total energy."
    );

    let mut b = B::new(
        "Heightfield terrain - bouncing and rolling sphere, capsule and cone (SMC Hertz)",
        &desc,
    );
    b.note(
        40.0,
        20.0,
        "Sinusoidal Heightfield Terrain (49x37 trimesh, SMC Hertz) with DropSphere (vertical rebound), RollSphere (valley rolling), native Capsule and native Cone in four separate valleys.",
    );

    // Standalone rigid heightfield terrain collider
    let _terrain = b.add(
        "heightfield",
        "Terrain",
        380.0,
        360.0,
        &[
            ("preset", ch("Sinusoidal")),
            ("nx", i(49)),
            ("ny", i(37)),
            ("lx", n(8.0)),
            ("ly", n(6.0)),
            ("amplitude", n(AMP)),
            ("wavelength", n(WL)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 0.0)),
            ("fixed", yes()),
            ("swept_radius", n(SWEPT)),
            ("friction", n(0.5)),
            ("restitution", n(E_DROP)),
            ("young", n(2.0e7)),
        ],
    );

    let sph_geom = b.add_geom(sphere_asset("Sphere", [0.0; 3], R_SPH));

    // 1. Vertically dropped sphere above Valley A (-1.0, 0.0)
    let drop_s = b.add(
        "body",
        "DropSphere",
        100.0,
        140.0,
        &[
            ("mass", n(2.0)),
            ("pos", v3(-1.0, 0.0, z0_drop)),
            ("collide", yes()),
            ("friction", n(0.5)),
            ("restitution", n(E_DROP)),
            ("young", n(2.0e7)),
        ],
    );
    b.bind_geom(drop_s, sph_geom);

    // 2. Rolling sphere placed 5 mm above the slope into Valley B (+1.0, +2.0)
    let roll_s = b.add(
        "body",
        "RollSphere",
        280.0,
        140.0,
        &[
            ("mass", n(2.0)),
            ("pos", v3(0.40, 2.0, -0.035)),
            ("collide", yes()),
            ("friction", n(0.5)),
            ("restitution", n(0.2)),
            ("young", n(2.0e7)),
        ],
    );
    b.bind_geom(roll_s, sph_geom);

    // 3. Native Chrono Capsule primitive bouncing and rolling into Valley C (+1.0, -2.0)
    let cap = b.add(
        "body",
        "Capsule",
        460.0,
        140.0,
        &[
            ("shape", ch("Capsule")),
            ("radius", n(0.08)),
            ("height", n(0.22)),
            ("axis", ch("Y")),
            ("mass", n(2.0)),
            ("pos", v3(0.35, -2.0, 0.30)),
            ("collide", yes()),
            ("friction", n(0.5)),
            ("restitution", n(0.5)),
            ("young", n(2.0e7)),
        ],
    );
    unbind_default_geom(&mut b.p, cap);

    // 4. Native Chrono Cone primitive dropping and tumbling into Valley D (+3.0, 0.0)
    let cone = b.add(
        "body",
        "Cone",
        640.0,
        140.0,
        &[
            ("shape", ch("Cone")),
            ("radius", n(0.10)),
            ("height", n(0.24)),
            ("axis", ch("Z")),
            ("mass", n(1.5)),
            ("pos", v3(2.65, 0.0, 0.35)),
            ("rot", v3(0.0, 15.0, 0.0)),
            ("collide", yes()),
            ("friction", n(0.5)),
            ("restitution", n(0.4)),
            ("young", n(2.0e7)),
        ],
    );
    unbind_default_geom(&mut b.p, cone);

    b.add("energy_probe", "Energy", 640.0, 360.0, &[]);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Smc;
    s.contact_model = ContactModel::Hertz;
    s.stiff_contact = false;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    b.p
}
