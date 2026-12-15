#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, StudyKind};

/// Elastic cable hanging between two fixed supports at the same height: static sag against the
/// elastic catenary.
///
/// Reference (Irvine, *Cable Structures*, 1981; the elastic catenary): for a cable of unstretched
/// length `L`, weight per unstretched length `w = rho A g` and axial stiffness `EA`, the tension is
/// `T(s) = sqrt(H^2 + (w L / 2 - w s)^2)` with horizontal component `H`, the strain is `T / EA`, and
/// `dx/ds = (H / T)(1 + T / EA)`, `dz/ds = -((w L / 2 - w s) / T)(1 + T / EA)`. `H` follows from
/// `x(L) = span`. Here `L = span = 1.00 m`, `rho = 1200 kg/m^3`, `R = 10 mm` (`A = 3.1416e-4 m^2`,
/// `w = 3.698 N/m`), `E = 1.5 MPa` (`EA = 471.2 N`): `H = 6.373 N`, maximum sag `0.07205 m`, mean
/// height drop of the cable (its centre of mass) `0.04784 m`.
pub fn build() -> Project {
    let mut b = B::new(
        "VBD hanging cable - elastic catenary sag",
        "A 1.00 m cable (radius 10 mm, rho = 1200 kg/m^3, E = 1.5 MPa, EA = 471 N, 40 segments, solved \
         with Vertex Block Descent on the CPU) is pinned at both ends 1.00 m apart at the same height \
         and sags under g = 9.81 m/s^2. The elastic catenary (tension T = sqrt(H^2 + (w L/2 - w s)^2), \
         strain T/EA, horizontal tension H from the span) gives H = 6.373 N, a maximum sag of 0.0721 m \
         and a centre-of-mass drop of 0.0478 m: 'Cable | com_z' settles to 0.5 - 0.0478 = 0.4522 m and \
         'Cable | max_disp' to 0.0721 m. A stiffer cable (E = 6 MPa) sags less.",
    );

    b.add(
        "vbd_body",
        "Cable",
        300.0,
        200.0,
        &[
            ("kind", ch("Cable Rod")),
            ("dims", v3(1.0, 0.01, 0.0)),
            ("pos", v3(0.0, 0.0, 0.5)),
            ("nx", i(40)),
            ("ny", i(1)),
            ("nz", i(1)),
            ("rho", n(1200.0)),
            ("young", n(1.5e6)),
            ("nu", n(0.3)),
            ("bending", n(1.0e-5)),
            ("damping", n(0.01)),
            ("substeps", i(4)),
            ("iterations", i(12)),
            ("pin_mode", ch("Both Ends")),
            ("friction", n(0.3)),
            ("floor_z", n(-5.0)),
            ("self_collision", no()),
            ("contact_thickness", n(0.02)),
            ("backend", ch("CPU")),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 3.0;
    s.dt = 0.004;
    s.out_dt = 0.05;
    b.p
}
