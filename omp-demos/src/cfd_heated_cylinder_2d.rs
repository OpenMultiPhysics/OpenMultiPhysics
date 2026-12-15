#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Heated cylinders in cross-flow: CFD heat transfer coupled to the lumped thermal network.
pub fn build() -> Project {
    let mut b = B::new(
        "Heated cylinders in cross-flow - resolved CFD heat transfer vs. correlation (2D CFD + thermal network)",
        "Two electrically heated rods (D = 10 mm, 5 W per metre each, 2 J/K per metre) in air at U∞ = 0.15 m/s (Re ≈ 100) with buoyancy. The lumped thermal network holds the rod temperatures; `omp-lbm` (D2Q9 with a temperature field) computes the flow. The upstream rod uses the resolved LBM heat transfer: the fluid cells at its wall are held at the rod temperature and the conduction into the flow is the heat flow. The downstream-side rod uses the forced-convection correlation (Churchill–Bernstein) with the flow speed sampled next to it. The correlation rod (approach speed ≈ 0.13 m/s, h ≈ 12 W/(m²·K)) heats up to ≈ 12 K above the air, the resolved one (h ≈ 19 W/(m²·K): its fixed-temperature cells sit half a cell to a cell outside the 16-cell staircase wall, a ≈ 10 % larger heated surface, and its thermal boundary layer is under-resolved) to ≈ 8 K; time constants ≈ 3–5 s. CFD view: temperature field with the warm wakes and the plume.",
    );
    let dom = b.add(
        "cfd_domain",
        "Air channel",
        360.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(640)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("thermal", Value::Bool(true)),
            ("T0", n(293.15)),
            ("t_span", n(20.0)),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Air channel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let r1 = b.add("cfd_body", "Rod resolved", 120.0, 120.0, &[("source", ch("Geometry asset")), ("heat", ch("Resolved (LBM temperature field)"))]);
    b.set_geom(r1, circle_asset("Rod resolved", [-0.12, 0.02], 0.005));
    let r2 = b.add("cfd_body", "Rod correlation", 600.0, 120.0, &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))]);
    b.set_geom(r2, circle_asset("Rod correlation", [-0.12, -0.03], 0.005));
    let m1 = b.add("th_mass", "Rod 1 mass", 120.0, 300.0, &[("c", n(2.0)), ("T0", n(293.15))]);
    let m2 = b.add("th_mass", "Rod 2 mass", 600.0, 300.0, &[("c", n(2.0)), ("T0", n(293.15))]);
    let q1 = b.add("th_heat_source", "Heater 1", 40.0, 420.0, &[("P", f(FnSpec::Const { v: 5.0 }))]);
    let q2 = b.add("th_heat_source", "Heater 2", 680.0, 420.0, &[("P", f(FnSpec::Const { v: 5.0 }))]);
    for (r, m, q) in [(r1, m1, q1), (r2, m2, q2)] {
        b.con(r, "domain", dom, "objects");
        b.con(r, "heat", m, "node");
        b.con(q, "node", m, "node");
    }
    let probe = b.add("cfd_probe", "Wake probe", 360.0, 120.0, &[("pos", v3(-0.06, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 15.0;
    s.dt = 5e-3;
    s.out_dt = 0.05;
    b.p
}
