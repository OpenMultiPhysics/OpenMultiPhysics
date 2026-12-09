#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind, Value};

/// Lid-driven square cavity at Re = 100 with the native finite-volume flow solver (`fvm_flow_2d`,
/// steady SIMPLEC, linear-upwind convection, 64 × 64 quadrilaterals).
///
/// Reference: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48:387, Tables I and II (u on the vertical and
/// v on the horizontal centreline). Prototype of this setup: max deviation 0.0043 U (u) and 0.0092 U
/// (v), minimum centreline u/U = −0.2134 (Ghia −0.2109), 340 iterations, about 1.5 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Lid-driven cavity at Re = 100 - finite-volume flow versus Ghia et al. (1982)",
        "Square cavity 0.1 m x 0.1 m filled with a viscous silicone oil (rho = 1000 kg/m^3, mu = 1 Pa s) whose top wall slides at \
1 m/s: Re = rho U L / mu = 100. Steady incompressible Navier-Stokes on 64 x 64 finite volumes (Flow 2D, SIMPLEC, linear upwind). \
Check against the benchmark of Ghia, Ghia & Shin (1982): the metrics 'max |u/U - Ghia 1982|' and 'max |v/U - Ghia 1982|' are \
about 0.004 and 0.009 (curves 'u / U on the vertical centreline' with the Ghia points overlaid); the minimum centreline \
velocity is -0.213 U (Ghia -0.211 U); every cell conserves mass to about 1e-11 of its throughput. The Fields view shows speed, \
velocity components and pressure: the primary vortex sits at about (0.062, 0.074) m.",
    );
    b.add(
        "fvm_flow_2d",
        "Cavity",
        200.0,
        160.0,
        &[
            ("shape", ch("Lid-driven cavity")),
            ("length", n(0.1)),
            ("height", n(0.1)),
            ("nx", i(64)),
            ("ny", i(64)),
            ("grading", n(1.0)),
            ("rho", n(1000.0)),
            ("mu", n(1.0)),
            ("u_wall", v3(1.0, 0.0, 0.0)),
            ("turbulence", ch("Laminar")),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.9)),
            ("max_iter", i(3000)),
            ("tol", n(1e-6)),
            ("probe", v3(0.05, 0.05, 0.0)),
            ("profile_x", n(0.05)),
        ],
    );
    b.note(200.0, 60.0, "Top wall slides at 1 m/s, Re = 100. Centreline velocities within 0.01 U of Ghia et al. (1982).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
