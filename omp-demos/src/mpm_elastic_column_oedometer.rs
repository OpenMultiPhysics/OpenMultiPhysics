#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, StudyKind};

/// Elastic column confined laterally (oedometer) and compressed by its own weight, in the MPM solver.
///
/// Reference (one-dimensional confined compression, small strain): the lateral strains vanish, so
/// the axial stress `rho g (h - z)` is carried by the constrained modulus
/// `M = E (1 - nu) / ((1 + nu)(1 - 2 nu))`, and the centre of mass of the column moves down by
/// `rho g h^2 / (3 M)`. For `rho = 1000 kg/m^3`, `h = 0.20 m`, `E = 200 kPa`, `nu = 0.3`:
/// `M = 269.2 kPa` and a centre-of-mass drop of `0.486 mm`. The column mass is `rho * 0.1 * 0.1 * 0.2 = 2.0 kg`.
/// A released elastic column rings about this static state, so the reference is the time average.
pub fn build() -> Project {
    let mut b = B::new(
        "MPM elastic column - confined compression under self weight",
        "A 0.10 m x 0.10 m x 0.20 m column of a Neo-Hookean solid (MPM, rho = 1000 kg/m^3, \
         E = 200 kPa, nu = 0.3, Delta x = 20 mm, 8 particles per cell, 2.0 kg) fills a 0.10 m x \
         0.10 m domain with frictionless walls, so it is compressed in one dimension under \
         g = 9.81 m/s^2. The constrained modulus is M = E (1 - nu) / ((1 + nu)(1 - 2 nu)) = 269.2 kPa \
         and the centre of mass settles by rho g h^2 / (3 M) = 0.486 mm below its initial height \
         0.100 m. The released column rings about this equilibrium, so read the average of \
         'Sand | com_z' over the last 0.3 s; the particle count and the mass stay constant.",
    );

    b.add(
        "mpm_domain",
        "Sand",
        300.0,
        200.0,
        &[
            ("material", ch("Soft Solid (Neo-Hookean)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.10, 0.10, 0.30)),
            ("dx", n(0.02)),
            ("rho", n(1000.0)),
            ("young", n(2.0e5)),
            ("nu", n(0.3)),
            ("wall_friction", n(0.0)),
            ("seed_min", v3(0.0, 0.0, 0.0)),
            ("seed_max", v3(0.10, 0.10, 0.20)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("backend", ch("CPU")),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.6;
    s.dt = 0.002;
    s.out_dt = 0.002;
    b.p
}
