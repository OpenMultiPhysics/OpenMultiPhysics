#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomSelector};
use omp_core::library::Domain;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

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
    let floor = b.add("floor", "Floor", 520.0, 360.0, &[("friction", n(0.2)), ("young", n(1e8))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -2.7], [12.0, 12.0, 0.2], [0.0; 3]));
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
            ("pos", v3(0.0, 0.0, 1.0)),
            ("spacing", n(spacing)),
            ("horizon", n(1.6)),
            ("collision", n(0.4)),
            ("young", n(1e8)),
        ],
    );
    let mut slab_asset = box_asset("Slab", [0.0; 3], [3.0, 3.0, 1.5], [0.0; 3]);
    slab_asset.interfaces = vec![GeomInterfaceDef {
        name: "region".into(),
        entity_kind: GeomEntityKind::Volume,
        selectors: vec![GeomSelector::Box { min: [-10.0, -10.0, -10.0], max: [-1.3, 10.0, 10.0] }],
        surface_only: false,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    }];
    b.set_geom(slab, slab_asset);
    b.fix(slab, "region", 100.0, 200.0);
    let sphere = b.add(
        "body",
        "Sphere",
        520.0,
        120.0,
        &[("density", n(7000.0)), ("pos", v3(0.0, 0.0, 2.9)), ("vel", v3(0.0, 0.0, v)), ("collide", Value::Bool(true)), ("young", n(1e8)), ("friction", n(0.2))],
    );
    b.set_geom(sphere, sphere_asset("Sphere", [0.0; 3], 0.7));
    let s = &mut b.p.study;
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = (t_end / 100.0).max(dt);
    s.solver_qr = false;
    b.p
}
