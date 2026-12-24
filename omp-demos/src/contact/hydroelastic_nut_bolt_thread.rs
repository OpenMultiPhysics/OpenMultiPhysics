use crate::prelude::*;
use std::f64::consts::PI;

/// Threaded M20x3 nut-on-bolt rundown under axial load using analytical helical
/// `hydroelastic_contact` (`ThreadedNut` + `ThreadedBolt`).
///
/// Analytic reference (ISO 261 / ISO 724 M20x3 60° V-thread, Budynas & Nisbett):
/// - Major radius r_major = 0.010 m, minor radius r_minor = 0.008376 m, pitch P = 0.003 m
/// - Mean pitch radius r_m = 0.5 * (r_major + r_minor) = 0.009188 m
/// - Lead angle tan(lambda) = P / (2 * pi * r_m) = 0.051966 => lambda = 2.975 deg
/// - 60° V-thread flank half-angle alpha = 30 deg, friction mu = 0.15
///   => mu' = mu / cos(30 deg) = 0.173205, phi' = atan(mu') = 9.827 deg
/// - Torque-to-axial-load mechanical advantage:
///   tau / F_z = r_m * tan(lambda + phi') = 0.009188 * 0.227216 = 2.088e-3 m (2.088 mm)
/// - Under F_z = 50.0 N axial load: tau_drive = 0.1044 N*m (efficiency eta = 22.87%, self-locking)
/// - Helical lead coupling at omega_z = 4*pi rad/s (2 rev/s):
///   dz/dt = P * omega_z / (2*pi) = 6.000 mm/s, Delta z = P = 3.000 mm per full revolution (0.5 s).
pub fn build() -> Project {
    let mut b = B::new(
        "Hydroelastic nut-on-bolt thread rundown (ISO M20x3)",
        "An ISO-metric M20x3 threaded nut (major radius 10.0 mm, minor radius 8.376 mm, pitch P = 3.0 mm, \
         9.0 mm engaged length = 3 pitches) runs up a fixed threaded bolt (24.0 mm threaded length) under a \
         steady 50.0 N downward axial load while a cylindrical-guide rotary motor drives the nut at 2 rev/s \
         (4*pi rad/s, 1 full revolution in 0.5 s). Contact is resolved by pure-Rust analytical helical \
         hydroelastic pressure-patch quadrature (Elandt et al. 2019; Masterjohn et al. 2022) with \
         Hunt-Crossley normal dissipation (d = 4.0 s/m) and Coulomb thread friction (mu = 0.15, v_eps = 0.1 mm/s), \
         eliminating faceted polygon snagging along the helix. Analytic checks (mean pitch radius r_m = 9.188 mm, \
         lead angle lambda = 2.975 deg, 60 deg V-thread flank half-angle alpha = 30 deg, effective friction angle \
         phi' = atan(mu / cos 30 deg) = 9.827 deg): (1) helical lead coupling advances the nut smoothly along +z by \
         Delta z = P * Delta theta / (2*pi) = 3.000 mm over one revolution (dz/dt = 6.000 mm/s); (2) steady axial \
         support ThreadContact | fz = +50.0 N balances the applied axial load; (3) V-thread mechanical advantage \
         |tau| / F_z = r_m * tan(lambda + atan(mu / cos 30 deg)) = 2.088 mm, giving steady driving torque \
         |ThreadContact | tz| = 0.1044 N*m (thread efficiency eta = 22.9%, self-locking since lambda < phi'). \
         The drawn parts are a 30 mm hex nut and a hex-head bolt with the helix on its free end; only the analytic \
         thread surfaces of ThreadContact take part in the contact.",
    );

    let load = b.add(
        "force",
        "AxialLoad",
        80.0,
        200.0,
        &[
            ("type", ch("Force")),
            ("dir", v3(0.0, 0.0, -50.0)),
            ("fn", fc(1.0)),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", no()),
        ],
    );

    let nut = b.add(
        "body",
        "Nut",
        260.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.0e-4, 2.0e-4, 2.0e-4)),
            ("pos", v3(0.0, 0.0, -0.00009)),
            ("collide", no()),
        ],
    );
    import_step(&mut b, nut, "m20_nut");

    let spindle = b.add(
        "motor_rot",
        "Spindle",
        440.0,
        200.0,
        &[
            ("mode", ch("Speed")),
            ("guide", ch("Cylindrical")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: 4.0 * PI })),
        ],
    );

    let bolt = b.add(
        "body",
        "Bolt",
        620.0,
        200.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    import_step(&mut b, bolt, "m20_bolt");

    b.add(
        "hydroelastic_contact",
        "ThreadContact",
        440.0,
        360.0,
        &[
            ("body_a", txt("Nut")),
            ("body_b", txt("Bolt")),
            ("shape_a", ch("ThreadedNut")),
            ("dims_a", v3(0.010, 0.008376, 0.009)),
            ("shape_b", ch("ThreadedBolt")),
            ("dims_b", v3(0.010, 0.008376, 0.024)),
            ("pitch", n(0.003)),
            ("hydro_modulus", n(4.0e6)),
            ("d_ref", n(0.0)),
            ("dissipation", n(4.0)),
            ("friction", n(0.15)),
            ("v_eps", n(1.0e-4)),
            ("samples", i(16)),
        ],
    );

    b.con(load, "to", nut, "frame");
    b.con(spindle, "rotor", nut, "frame");
    b.con(spindle, "stator", bolt, "frame");

    b.note(
        80.0,
        40.0,
        "M20x3 ISO V-thread (P = 3 mm, mu = 0.15, F_z = 50 N): Delta z = 3.00 mm/rev, tau/F_z = 2.088 mm (tau = 0.1044 N*m)",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 5.0e-4;
    s.out_dt = 5.0e-3;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
