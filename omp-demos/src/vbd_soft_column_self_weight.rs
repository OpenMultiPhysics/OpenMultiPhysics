#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, StudyKind};

/// Soft elastic column resting on a frictionless floor, compressed by its own weight.
///
/// Reference (uniaxial stress, small strain): the axial stress at height `z` is
/// `sigma = rho g (h - z)` and the strain `sigma / E` is uniform over the cross-section (free sides,
/// no floor friction), so the point at height `z` moves down by `u(z) = rho g (h z - z^2/2) / E`:
/// the top by `rho g h^2 / (2E)` and the centre of mass by `rho g h^2 / (3E)`. For `rho = 1000 kg/m^3`,
/// `h = 0.20 m` and `E = 100 kPa`: `1.96 mm` at the top and `1.308 mm` for the centre of mass. The
/// strain at the base is `rho g h / E = 2 %`, so geometric nonlinearity is a percent-level effect.
pub fn build() -> Project {
    let mut b = B::new(
        "VBD soft column - compression under self weight",
        "A 0.05 m x 0.05 m x 0.20 m column of a Stable Neo-Hookean solid (VBD soft tet block, 2 x 2 x 8 \
         cells, rho = 1000 kg/m^3, E = 100 kPa, nu = 0.3) stands on a frictionless floor under \
         g = 9.81 m/s^2. With free sides the stress is uniaxial: sigma = rho g (h - z), so the top \
         moves down by rho g h^2 / (2E) = 1.96 mm and the centre of mass by rho g h^2 / (3E) = 1.31 mm \
         ('Column | max_disp' and 'Column | com_z', 0.100 m at the start). Doubling E halves both.",
    );

    b.add(
        "vbd_body",
        "Column",
        300.0,
        200.0,
        &[
            ("kind", ch("Soft Tet Block")),
            ("dims", v3(0.05, 0.05, 0.20)),
            ("pos", v3(0.0, 0.0, 0.10)),
            ("nx", i(2)),
            ("ny", i(2)),
            ("nz", i(8)),
            ("rho", n(1000.0)),
            ("young", n(1.0e5)),
            ("nu", n(0.3)),
            ("bending", n(0.0)),
            ("damping", n(0.05)),
            ("substeps", i(4)),
            ("iterations", i(12)),
            ("pin_mode", ch("None")),
            ("friction", n(0.0)),
            ("floor_z", n(0.0)),
            ("self_collision", no()),
            ("contact_thickness", n(0.008)),
            ("backend", ch("CPU")),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 1.5;
    s.dt = 0.004;
    s.out_dt = 0.05;
    b.p
}
