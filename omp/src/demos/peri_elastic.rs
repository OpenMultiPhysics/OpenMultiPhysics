#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    peri_impact(
        "Peridynamic elastic slab",
        "After demo_PERI_elastic: a bond-based peridynamic slab (ChMatterPeriBB), clamped along one edge, is hit by a heavy sphere and vibrates elastically. Particles at the surface collide with the sphere (smooth contact). Checks: before contact the sphere falls freely, v = -5.5 - 9.81 t (run: -6.48 m/s at 0.1 s, as expected); it hits the slab at about 0.12 s with 0.2 MJ of kinetic energy and rebounds with +3.0 m/s at 0.2 s while the slab rings (no bond can break, max stretch 0). The explicit step must stay below the lattice crossing time of the P wave: spacing / c = 0.267 m / sqrt((lambda + 2 mu) / rho) = 0.267 / 232 m/s = 1.15 ms for E = 45 MPa, nu = 1/4 (the example uses 0.5 ms).",
        "Bond-based (ChMatterPeriBB)",
        45e6,
        0.0,
        4.0 / 15.0,
        -5.5,
        1.0,
        5e-4,
    )
}

/// Slab of peridynamic matter (3 × 3 × 1.5 m) clamped at x < -1.3, hit by a steel sphere.
#[allow(clippy::too_many_arguments)]
pub fn peri_impact(title: &str, desc: &str, material: &str, e: f64, max_stretch: f64, spacing: f64, v: f64, t_end: f64, dt: f64) -> Project {
    let mut b = B::new(title, desc);
    b.add("floor", "Floor", 520.0, 360.0, &[("height", n(-2.6)), ("size", n(6.0)), ("friction", n(0.2)), ("young", n(1e8))]);
    let slab = b.add(
        "peri_solid",
        "Slab",
        300.0,
        200.0,
        &[
            ("material", ch(material)),
            ("E", n(e)),
            ("damping", n(1e-4)),
            ("max_stretch", n(max_stretch)),
            ("density", n(1000.0)),
            ("size", v3(3.0, 3.0, 1.5)),
            ("pos", v3(0.0, 0.0, 1.0)),
            ("spacing", n(spacing)),
            ("horizon", n(1.6)),
            ("collision", n(0.4)),
            ("region_lo", v3(-10.0, -10.0, -10.0)),
            ("region_hi", v3(-1.3, 10.0, 10.0)),
            ("young", n(1e8)),
        ],
    );
    b.fix(slab, "region", 100.0, 200.0);
    b.add(
        "body",
        "Sphere",
        520.0,
        120.0,
        &[("shape", ch("Sphere")), ("radius", n(0.7)), ("density", n(7000.0)), ("pos", v3(0.0, 0.0, 2.9)), ("vel", v3(0.0, 0.0, v)), ("collide", Value::Bool(true)), ("young", n(1e8)), ("friction", n(0.2))],
    );
    let s = &mut b.p.study;
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = (t_end / 100.0).max(dt);
    s.solver_qr = false;
    b.p
}
